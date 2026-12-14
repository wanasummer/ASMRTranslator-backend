"""MiniMax TTS adapter — T2A v2 synchronous synthesis (Hex/JSON).

API: POST https://api.minimaxi.com/v1/t2a_v2  (fallback api-bj.minimaxi.com)
Auth: Bearer token in Authorization header (MINIMAX_API_KEY env or api_key=).

Models: speech-02-hd (default) and speech-02-turbo are exposed by the Tauri UI.
        The adapter retains the 2.8/2.6 identifiers for legacy backend callers.
        Expressiveness on 2.8 is driven by
        voice-effect tags ((laughs) (sighs) ...). The emotion constructor
        argument is retained for API compatibility but intentionally omitted
        from synthesis requests because it produced poor results in this app.

Non-streaming responses carry the audio as a HEX string under
``data.audio`` (status 2 = finished). Errors surface in
``base_resp.status_code`` (0 = ok, 1004 = auth, 1039 = TPM rate limit,
2013 = bad params). ``data`` itself may be null and must be checked.

Voices come from MiniMax's system voice catalog (see the docs
`/faq/system-voice-id`). Speaker→voice mapping follows the project's
voice_map convention; a ``default_voice`` override (via tts_engine) wins.
"""

import asyncio
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Optional

import httpx

from ..network import NetworkPolicy, async_client

from ..ffmpeg import get_audio_duration
from ..error import TTSError, _RetryableTTSError
from ..io import open_write
from ..text_normalization import strip_emotion_tags
from .base import TTSAdapter
from .minimax_voice_client import MiniMaxVoiceClient
from .models import VoiceInfo
from .provider import (
    AvailabilityResult,
    TTSProviderSpec,
    bearer_headers,
    config_text,
    raise_for_probe_status,
)

# MiniMax 语气词标签（speech-2.6 等不支持，需剥离以免被朗读出来）
_MINIMAX_VOICE_TAG_RE = re.compile(
    r"\((?:laughs|chuckle|coughs|clear-throat|groans|breath|pant|inhale|"
    r"exhale|gasps|sniffs|sighs|snorts|burps|lip-smacking|humming|hissing|"
    r"emm|sneezes)\)"
)

# ---- Global request throttle ----------------------------------------------
# MiniMax enforces a per-minute request cap (error 1002 "rate limit exceeded
# (RPM)"). The pipeline synthesizes many segments concurrently (8 parallel
# chunks × up to 8 workers), so a naive burst blows past the cap and every
# segment fails. This module-level gate enforces a minimum interval between
# requests ACROSS all threads/event loops (threading lock, not asyncio), so
# the aggregate rate stays under the cap regardless of concurrency.
_throttle_lock = threading.Lock()
_last_request_ts = 0.0


def _global_throttle(min_interval_sec: float) -> None:
    """Block (async-sleep) until ``min_interval_sec`` elapsed since the last
    request anywhere in the process. Call before each API request."""
    global _last_request_ts
    while True:
        with _throttle_lock:
            now = time.monotonic()
            wait = min_interval_sec - (now - _last_request_ts)
            if wait <= 0:
                _last_request_ts = now
                return
        time.sleep(wait)  # sync sleep: safe across threads/loops

# MiniMax system voice catalog — 只保留适配 ASMR 的中文（普通话）女声：
# 温柔/甜美/御姐/少女系，排除成熟女性、大婶/奶奶、以及带口音的音色（如港普空姐）。
# 来源：官方系统音色列表（platform.minimaxi.com/docs/faq/system-voice-id）。
_KNOWN_VOICES: dict[str, str] = {
    # 基础系（jingpin 为 beta 精修版）
    "female-shaonv": "少女音色",
    "female-yujie": "御姐音色",
    "female-tianmei": "甜美女性音色",
    "female-shaonv-jingpin": "少女音色-beta",
    "female-yujie-jingpin": "御姐音色-beta",
    "female-tianmei-jingpin": "甜美女性音色-beta",
    # 角色系（ASMR 向）
    "lovely_girl": "萌萌女童",
    "tianxin_xiaoling": "甜心小玲",
    "qiaopi_mengmei": "俏皮萌妹",
    "wumei_yujie": "妩媚御姐",
    "diadia_xuemei": "嗲嗲学妹",
    "danya_xuejie": "淡雅学姐",
    "Arrogant_Miss": "嚣张小姐",
    "Chinese (Mandarin)_Mature_Woman": "傲娇御姐",
    "Chinese (Mandarin)_Warm_Bestie": "温暖闺蜜",
    "Chinese (Mandarin)_Sweet_Lady": "甜美女声",
    "Chinese (Mandarin)_Warm_Girl": "温暖少女",
    "Chinese (Mandarin)_Crisp_Girl": "清脆少女",
    "Chinese (Mandarin)_Soft_Girl": "柔和少女",
    "Chinese (Mandarin)_Gentle_Senior": "温柔学姐",
}

# T2A models exposed by this app for the /v1/t2a_v2 endpoint.
_MODELS = (
    "speech-2.8-hd", "speech-2.8-turbo", "speech-2.6-hd", "speech-2.6-turbo",
    "speech-02-hd", "speech-02-turbo",
)

# Status codes that warrant a retry (transient / rate limiting).
_RETRYABLE_CODES = {1001, 1002, 1039}


class MiniMaxTTSAdapter(TTSAdapter):
    """MiniMax T2A v2 synchronous synthesis backend.

    Examples:
        tts = MiniMaxTTSAdapter(
            voice_map={"default": "Chinese (Mandarin)_Warm_Girl",
                       "瑠衣": "Chinese (Mandarin)_Soft_Girl"},
            api_key="...", model="speech-02-hd",
        )
        path = await tts.synthesize("你好世界", "Chinese (Mandarin)_Warm_Girl",
                                    "out.mp3", rate="+0%")
    """

    _API_URL = "https://api.minimaxi.com/v1/t2a_v2"
    _API_URL_BJ = "https://api-bj.minimaxi.com/v1/t2a_v2"
    _DESIGN_URL = "https://api.minimaxi.com/v1/voice_design"
    _DESIGN_URL_BJ = "https://api-bj.minimaxi.com/v1/voice_design"
    _UPLOAD_URL = "https://api.minimaxi.com/v1/files/upload"
    _UPLOAD_URL_BJ = "https://api-bj.minimaxi.com/v1/files/upload"
    _CLONE_URL = "https://api.minimaxi.com/v1/voice_clone"
    _CLONE_URL_BJ = "https://api-bj.minimaxi.com/v1/voice_clone"
    _VOICES_URL = "https://api.minimaxi.com/v1/get_voice"
    _VOICES_URL_BJ = "https://api-bj.minimaxi.com/v1/get_voice"
    _DELETE_VOICE_URL = "https://api.minimaxi.com/v1/delete_voice"
    _DELETE_VOICE_URL_BJ = "https://api-bj.minimaxi.com/v1/delete_voice"

    def __init__(
        self,
        voice_map: Optional[dict[str, str]] = None,
        api_key: Optional[str] = None,
        model: str = "speech-02-hd",
        base_url: Optional[str] = None,
        speed: float = 1.0,
        vol: float = 1.0,
        pitch: int = 0,
        emotion: Optional[str] = None,
        language_boost: Optional[str] = None,
        sample_rate: int = 32000,
        bitrate: int = 128000,
        audio_format: str = "mp3",
        channel: int = 1,
        max_retries: int = 3,
        min_interval_sec: float = 3.0,
    ):
        """Initialize the MiniMax TTS adapter.

        Args:
            voice_map: Speaker→voice_id mapping (falls back to "default").
            api_key: MiniMax API key (defaults to MINIMAX_API_KEY env var).
            model: T2A model id, e.g. "speech-02-hd" (default).
            base_url: Override API base URL (e.g. the Beijing endpoint).
            speed: Voice speed [0.5, 2]; used only when rate="+0%".
            vol: Voice volume (0, 10].
            pitch: Voice pitch [-12, 12] semitones (0 = original).
            emotion: Retained for compatibility but intentionally ignored;
                this app does not send the field to MiniMax.
            language_boost: Optional language hint for pronunciation
                normalization. Defaults to None, so the field is omitted and
                MiniMax decides automatically. Set e.g. "Chinese",
                "Japanese" or "Chinese,Yue" only when explicitly required.
            sample_rate: Output sample rate (8000/16000/22050/24000/32000/44100).
            bitrate: Output bitrate for mp3 (32000/64000/128000/256000).
            audio_format: "mp3", "wav", "flac", "pcm", ...
            channel: 1 or 2.
            max_retries: Max attempts on transient/rate-limit errors.
            min_interval_sec: Minimum interval between API requests (global,
                across all threads/instances). Default 3.0 → ≤20 RPM, matching
                MiniMax's per-minute cap on common accounts (e.g. 20 RPM).
                Raise it if 1002 rate-limit errors still appear.
        """
        super().__init__(voice_map)
        self._network_policy = NetworkPolicy()
        self._api_key = api_key or os.environ.get("MINIMAX_API_KEY", "")
        if model not in _MODELS:
            raise ValueError(
                f"Unknown MiniMax T2A model '{model}'. "
                f"Available: {', '.join(_MODELS)}"
            )
        self._model = model
        self._base_url = (base_url or self._API_URL).rstrip("/")
        # 音色设计/文件上传/音色复刻端点与 T2A 同一节点（北京节点若配置则跟随）。
        is_bj = "api-bj" in self._base_url
        self._design_url = self._DESIGN_URL_BJ if is_bj else self._DESIGN_URL
        self._upload_url = self._UPLOAD_URL_BJ if is_bj else self._UPLOAD_URL
        self._clone_url = self._CLONE_URL_BJ if is_bj else self._CLONE_URL
        self._voices_url = self._VOICES_URL_BJ if is_bj else self._VOICES_URL
        self._delete_voice_url = (
            self._DELETE_VOICE_URL_BJ if is_bj else self._DELETE_VOICE_URL)
        self._speed = speed
        self._vol = vol
        self._pitch = pitch
        self._emotion = emotion
        self._language_boost = language_boost
        self._sample_rate = sample_rate
        self._bitrate = bitrate
        self._audio_format = audio_format
        self._channel = channel
        self._max_retries = max_retries
        self._min_interval_sec = max(0.0, float(min_interval_sec))

    @property
    def name(self) -> str:
        return "minimax-tts"

    def prepare_text(self, text: str) -> str:
        """Keep parenthetical voice tags only on MiniMax 2.8 models."""
        model = getattr(self, "_model", "") or ""
        if model in ("speech-2.8-hd", "speech-2.8-turbo"):
            return strip_emotion_tags(text)
        return strip_emotion_tags(_MINIMAX_VOICE_TAG_RE.sub("", text))

    async def synthesize(
        self,
        text: str,
        voice: str,
        output_path: str,
        rate: str = "+0%",
        pitch: str = "+0Hz",
    ) -> str:
        """Synthesize speech via the MiniMax T2A v2 API.

        Args:
            text: Text to speak (Chinese/Japanese/English; supports MiniMax
                inline tags like ``<#0.5#>`` pauses and ``(laughs)`` on 2.8).
            voice: MiniMax voice_id.
            output_path: Where to save the audio file.
            rate: Speed adjustment "+10%" / "-5%"; mapped onto MiniMax's
                ``voice_setting.speed`` [0.5, 2] (clamped).
            pitch: Not supported by this backend (MiniMax pitch is fixed via
                the constructor) — accepted for API parity, ignored.

        Returns:
            Path to the generated audio file.
        """
        if not self._api_key:
            raise TTSError(
                "MINIMAX_API_KEY not set. Pass api_key= or set MINIMAX_API_KEY env var."
            )

        last_error = None
        for attempt in range(self._max_retries):
            try:
                audio_bytes = await self._call_api(text, voice, rate)
                return self._save_audio(audio_bytes, output_path)
            except _RetryableTTSError as e:
                # Transient (rate limit / timeout): retry with backoff.
                last_error = e
                if attempt < self._max_retries - 1:
                    wait = 2 ** attempt
                    detail = str(e)[:200]
                    print(
                        f"       [retry {attempt + 1}] MiniMax '{text[:20]}...' "
                        f"-> wait {wait}s ({type(e).__name__}: {detail})"
                    , file=sys.stderr)
                    await asyncio.sleep(wait)
            except httpx.HTTPError as e:
                # Network-level failure (connection reset, timeout, ...).
                last_error = e
                if attempt < self._max_retries - 1:
                    wait = 2 ** attempt
                    detail = str(e)[:200]
                    print(
                        f"       [retry {attempt + 1}] MiniMax '{text[:20]}...' "
                        f"-> wait {wait}s ({type(e).__name__}: {detail})"
                    , file=sys.stderr)
                    await asyncio.sleep(wait)
            # Anything else (auth, bad params, malformed response) is permanent:
            # surface it immediately instead of wasting retries.

        raise TTSError(
            f"MiniMax TTS failed after retries: {last_error}"
        ) from last_error

    _CLONE_AUDIO_EXTS = MiniMaxVoiceClient.CLONE_AUDIO_EXTS
    _CLONE_MAX_BYTES = MiniMaxVoiceClient.CLONE_MAX_BYTES
    _CLONE_MIN_SEC = MiniMaxVoiceClient.CLONE_MIN_SEC
    _CLONE_MAX_SEC = MiniMaxVoiceClient.CLONE_MAX_SEC
    _PROMPT_MAX_SEC = MiniMaxVoiceClient.PROMPT_MAX_SEC
    _DEMO_MAX_BYTES = MiniMaxVoiceClient.DEMO_MAX_BYTES

    def _voice_client(self) -> MiniMaxVoiceClient:
        return MiniMaxVoiceClient(
            api_key=self._api_key,
            network_policy=self._network_policy,
            design_url=self._design_url,
            upload_url=self._upload_url,
            clone_url=self._clone_url,
            voices_url=self._voices_url,
            delete_voice_url=self._delete_voice_url,
            known_voices=_KNOWN_VOICES,
            max_retries=self._max_retries,
            min_interval_sec=self._min_interval_sec,
            throttle_fn=_global_throttle,
            save_audio_fn=self._save_audio,
            log_api_fn=self._log_api,
            brief_text_fn=self._brief_text,
            download_demo_fn=self._download_demo_audio,
        )

    async def design_voice(
        self,
        prompt: str,
        preview_text: str,
        output_path: str,
        voice_id: Optional[str] = None,
        aigc_watermark: bool = False,
    ) -> str:
        """Design a custom voice from a text description (POST /v1/voice_design)."""
        return await self._voice_client().design_voice(
            prompt,
            preview_text,
            output_path,
            voice_id=voice_id,
            aigc_watermark=aigc_watermark,
        )

    async def upload_voice_file(self, file_path: str, purpose: str = "voice_clone") -> int:
        """Upload an audio file for voice cloning (POST /v1/files/upload)."""
        return await self._voice_client().upload_voice_file(
            file_path,
            purpose=purpose,
            duration_fn=get_audio_duration,
        )

    async def clone_voice(
        self,
        file_id: int,
        voice_id: Optional[str] = None,
        text: Optional[str] = None,
        model: Optional[str] = None,
        prompt_audio_id: Optional[int] = None,
        prompt_text: Optional[str] = None,
        language_boost: Optional[str] = None,
        text_validation: Optional[str] = None,
        accuracy: Optional[float] = None,
        need_noise_reduction: bool = False,
        need_volume_normalization: bool = False,
        output_path: Optional[str] = None,
    ) -> str:
        """Clone a voice from an uploaded file (POST /v1/voice_clone)."""
        return await self._voice_client().clone_voice(
            file_id,
            voice_id=voice_id,
            text=text,
            model=model,
            prompt_audio_id=prompt_audio_id,
            prompt_text=prompt_text,
            language_boost=language_boost,
            text_validation=text_validation,
            accuracy=accuracy,
            need_noise_reduction=need_noise_reduction,
            need_volume_normalization=need_volume_normalization,
            output_path=output_path,
        )

    async def _download_demo_audio(self, url: str, output_path: str) -> None:
        """Download the demo_audio URL from MiniMax (size-capped)."""
        await self._voice_client().download_demo_audio(url, output_path)

    async def get_voices(self) -> list[dict]:
        """List the user's own generated voices (POST /v1/get_voice)."""
        return await self._voice_client().get_voices()

    async def delete_voice(self, voice_id: str, voice_type: str) -> None:
        """Delete a user-generated voice (POST /v1/delete_voice)."""
        await self._voice_client().delete_voice(voice_id, voice_type)

    # ---- Internals ----

    @staticmethod
    def _log_api(label: str, **fields):
        """Print one MiniMax API call summary (脱敏：不打印 api_key / 音频数据).

        String values are truncated to 120 chars so payloads stay readable.
        Goes to stderr — the IPC helper modes (--list-voices / --design-voice /
        --clone-voice / --delete-voice) must keep stdout a pure JSON payload.
        """
        parts = [f"{k}={v}" for k, v in fields.items() if v is not None]
        print(f"       [minimax] {label}: {' '.join(parts)}", file=sys.stderr)

    @staticmethod
    def _brief_text(text: str, limit: int = 60) -> str:
        if not text:
            return ""
        t = text if len(text) <= limit else text[:limit] + "…"
        return repr(t)

    @staticmethod
    def _rate_to_speed(rate: str, default_speed: float) -> float:
        """Map "+10%" / "-5%" onto MiniMax speed [0.5, 2] (clamped)."""
        try:
            factor = 1.0 + float(rate.replace("%", "")) / 100.0
        except ValueError:
            factor = default_speed
        return max(0.5, min(2.0, factor))

    async def _call_api(self, text: str, voice: str, rate: str) -> bytes:
        """POST /v1/t2a_v2 (non-streaming) and return decoded audio bytes."""
        voice_setting: dict = {"voice_id": voice if voice else ""}
        voice_setting["speed"] = self._rate_to_speed(rate, self._speed)
        voice_setting["vol"] = self._vol
        voice_setting["pitch"] = self._pitch
        # emotion intentionally omitted: testing showed worse output quality.

        payload: dict = {
            "model": self._model,
            "text": text,
            "stream": False,
            "voice_setting": voice_setting,
            "audio_setting": {
                "sample_rate": self._sample_rate,
                "bitrate": self._bitrate,
                "format": self._audio_format,
                "channel": self._channel,
            },
            "subtitle_enable": False,
            "output_format": "hex",
        }
        if self._language_boost:
            payload["language_boost"] = self._language_boost

        # API 调用日志（脱敏）：明确显示实际使用的 voice_id，便于核对
        # 生成音频用的是自定义音色还是系统音色。
        self._log_api(
            "T2A 请求", model=self._model,
            voice_id=voice_setting.get("voice_id"),
            speed=voice_setting.get("speed"), vol=voice_setting.get("vol"),
            pitch=voice_setting.get("pitch"),
            language_boost=self._language_boost,
            text=self._brief_text(text),
        )

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        # Global rate gate: keeps the aggregate request rate under MiniMax's
        # RPM cap regardless of pipeline concurrency.
        if self._min_interval_sec > 0:
            await asyncio.to_thread(_global_throttle, self._min_interval_sec)

        async with async_client(client_factory=httpx.AsyncClient, network_policy=self._network_policy, timeout=180.0) as client:
            response = await client.post(
                self._base_url, headers=headers, json=payload
            )
            if response.status_code == 429:
                raise _RetryableTTSError("MiniMax API rate limited (429)")
            if response.status_code != 200:
                body = response.text[:500]
                raise TTSError(
                    f"MiniMax API returned {response.status_code}: {body}"
                )
            result = response.json()

        base_resp = result.get("base_resp") or {}
        status_code = base_resp.get("status_code", 0)
        if status_code != 0:
            trace_id = result.get("trace_id", "")
            msg = base_resp.get("status_msg", "")
            self._log_api("T2A 返回", http=response.status_code,
                          status_code=status_code, status_msg=msg,
                          trace_id=trace_id)
            if status_code in _RETRYABLE_CODES:
                raise _RetryableTTSError(
                    f"MiniMax transient error {status_code}: {msg} "
                    f"(trace_id={trace_id})"
                )
            raise TTSError(
                f"MiniMax API error {status_code}: {msg} (trace_id={trace_id})"
            )
        data = result.get("data")
        if not data or not data.get("audio"):
            raise TTSError(
                f"MiniMax returned no audio data "
                f"(trace_id={result.get('trace_id', '')})"
            )
        try:
            audio_bytes = bytes.fromhex(data["audio"])
        except ValueError as e:
            raise TTSError(
                f"MiniMax returned malformed hex audio: {e} "
                f"(trace_id={result.get('trace_id', '')})"
            ) from e
        extra = result.get("extra_info") or {}
        self._log_api(
            "T2A 返回", status_code=0, audio_bytes=len(audio_bytes),
            audio_length_ms=extra.get("audio_length"),
            audio_format=extra.get("audio_format"),
            usage_chars=extra.get("usage_characters"),
            trace_id=result.get("trace_id"),
        )
        return audio_bytes

    def _save_audio(self, audio_bytes: bytes, output_path: str) -> str:
        """Persist audio bytes (MP3 default) to ``output_path``."""
        if len(audio_bytes) < 200:
            raise TTSError(
                f"MiniMax returned only {len(audio_bytes)} bytes of audio"
            )
        with open_write(output_path, "wb") as f:
            f.write(audio_bytes)
        return output_path

    def get_available_voices(self) -> list[VoiceInfo]:
        """Return the MiniMax system voice catalog (from the docs)."""
        return [
            VoiceInfo(
                id=vid,
                name=desc.split(" · ")[-1],
                description=desc,
                gender="female" if "女" in desc or "少女" in desc else "male",
                language="zh-CN",
            )
            for vid, desc in _KNOWN_VOICES.items()
        ]


DEFAULT_VOICE_MAP: dict[str, str] = {
    "default": "Chinese (Mandarin)_Warm_Girl",
    "female": "Chinese (Mandarin)_Warm_Girl",
}


def evaluate_availability(config, _plugins) -> AvailabilityResult:
    """Report whether MiniMax API credentials are configured."""
    if config_text(config, "minimax_api_key"):
        return True, "config", []
    return False, "none", ["MiniMax API Key 未配置"]


async def check_connection_config(config, *, client_ctx=async_client, **_ignored) -> None:
    """Probe the MiniMax T2A voice listing endpoint."""
    probe_only = bool(config.get("probe_only", False))
    api_key = config_text(config, "minimax_api_key")
    voice = config_text(config, "minimax_voice")
    if not api_key or (not probe_only and not voice):
        raise TTSError("MiniMax API Key 或音色未配置")
    async with client_ctx(client_factory=httpx.AsyncClient, timeout=120.0) as client:
        response = await client.post(
            "https://api.minimaxi.com/v1/get_voice",
            headers={**bearer_headers(api_key), "Content-Type": "application/json"},
            json={"voice_type": "all"},
        )
    raise_for_probe_status(response, "MiniMax TTS")
    payload = response.json()
    base_response = payload.get("base_resp") or {}
    if int(base_response.get("status_code", 0)) != 0:
        raise TTSError(f"MiniMax TTS：{base_response.get('status_msg') or '服务不可用'}")


TTS_PROVIDER_SPEC = TTSProviderSpec(
    id="minimax-tts",
    label="MiniMax",
    kind="online",
    adapter_cls=MiniMaxTTSAdapter,
    requires_verification=True,
    supports_voice_catalog=True,
    default_voice_map=DEFAULT_VOICE_MAP,
    concurrency_cap=8,
    model_config_key="minimax_model",
    prepare_text_for_adapter=MiniMaxTTSAdapter.prepare_text,
    evaluate_availability=evaluate_availability,
    check_connection=check_connection_config,
)
