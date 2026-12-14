"""MiniMax voice design, upload, cloning, listing, and deletion client."""
from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import time
from typing import Callable, Optional

import httpx

from ..error import TTSError, _RetryableTTSError
from ..io import open_write
from ..network import NetworkPolicy, async_client

_RETRYABLE_CODES = {1001, 1002, 1039}


class MiniMaxVoiceClient:
    """Voice-management HTTP client extracted from MiniMaxTTSAdapter."""

    CLONE_AUDIO_EXTS = {".mp3", ".m4a", ".wav"}
    CLONE_MAX_BYTES = 20 * 1024 * 1024
    CLONE_MIN_SEC = 10.0
    CLONE_MAX_SEC = 300.0
    PROMPT_MAX_SEC = 8.0
    DEMO_MAX_BYTES = 50 * 1024 * 1024

    def __init__(
        self,
        *,
        api_key: str,
        network_policy: NetworkPolicy,
        design_url: str,
        upload_url: str,
        clone_url: str,
        voices_url: str,
        delete_voice_url: str,
        known_voices: dict[str, str],
        max_retries: int,
        min_interval_sec: float,
        throttle_fn: Callable[[float], None],
        save_audio_fn: Callable[[bytes, str], str],
        log_api_fn: Callable[..., None],
        brief_text_fn: Callable[..., str],
        download_demo_fn: Optional[Callable[[str, str], object]] = None,
    ) -> None:
        self._api_key = api_key
        self._network_policy = network_policy
        self._design_url = design_url
        self._upload_url = upload_url
        self._clone_url = clone_url
        self._voices_url = voices_url
        self._delete_voice_url = delete_voice_url
        self._known_voices = known_voices
        self._max_retries = max_retries
        self._min_interval_sec = min_interval_sec
        self._throttle = throttle_fn
        self._save_audio = save_audio_fn
        self._log_api = log_api_fn
        self._brief_text = brief_text_fn
        self._download_demo_fn = download_demo_fn or self.download_demo_audio

    def _require_key(self) -> None:
        if not self._api_key:
            raise TTSError(
                "MINIMAX_API_KEY not set. Pass api_key= or set MINIMAX_API_KEY env var."
            )

    def _json_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    async def _throttle_if_needed(self) -> None:
        if self._min_interval_sec > 0:
            await asyncio.to_thread(self._throttle, self._min_interval_sec)

    async def design_voice(
        self,
        prompt: str,
        preview_text: str,
        output_path: str,
        voice_id: Optional[str] = None,
        aigc_watermark: bool = False,
    ) -> str:
        self._require_key()
        payload: dict = {
            "prompt": prompt,
            "preview_text": preview_text,
            "aigc_watermark": aigc_watermark,
        }
        if voice_id:
            payload["voice_id"] = voice_id

        self._log_api(
            "voice_design 请求",
            voice_id=voice_id,
            prompt=self._brief_text(prompt),
            preview_text=self._brief_text(preview_text),
        )
        headers = self._json_headers()
        await self._throttle_if_needed()

        last_error: Optional[Exception] = None
        for attempt in range(self._max_retries):
            try:
                async with async_client(
                    client_factory=httpx.AsyncClient,
                    network_policy=self._network_policy,
                    timeout=180.0,
                ) as client:
                    response = await client.post(self._design_url, headers=headers, json=payload)
                    if response.status_code == 429:
                        raise _RetryableTTSError("MiniMax API rate limited (429)")
                    if response.status_code != 200:
                        raise TTSError(f"MiniMax API returned {response.status_code}: {response.text[:500]}")
                    result = response.json()
                base_resp = result.get("base_resp") or {}
                status_code = base_resp.get("status_code", 0)
                if status_code != 0:
                    msg = base_resp.get("status_msg", "")
                    trace_id = result.get("trace_id", "")
                    if status_code in _RETRYABLE_CODES:
                        raise _RetryableTTSError(f"MiniMax transient error {status_code}: {msg} (trace_id={trace_id})")
                    raise TTSError(f"MiniMax API error {status_code}: {msg} (trace_id={trace_id})")
                new_voice_id = result.get("voice_id")
                if not new_voice_id:
                    raise TTSError(f"MiniMax voice_design returned no voice_id (trace_id={result.get('trace_id', '')})")
                trial = result.get("trial_audio")
                if not trial:
                    raise TTSError(f"MiniMax voice_design returned no trial_audio (trace_id={result.get('trace_id', '')})")
                try:
                    audio_bytes = bytes.fromhex(trial)
                except ValueError as e:
                    raise TTSError(
                        f"MiniMax returned malformed hex trial audio: {e} (trace_id={result.get('trace_id', '')})"
                    ) from e
                self._save_audio(audio_bytes, output_path)
                self._log_api(
                    "voice_design 返回",
                    status_code=0,
                    voice_id=new_voice_id,
                    trial_audio_bytes=len(audio_bytes),
                    trace_id=result.get("trace_id"),
                )
                return new_voice_id
            except (_RetryableTTSError, httpx.HTTPError) as e:
                last_error = e
                if attempt < self._max_retries - 1:
                    wait = 2 ** attempt
                    print(
                        f"       [retry {attempt + 1}] MiniMax voice_design -> wait {wait}s ({type(e).__name__}: {str(e)[:200]})",
                        file=sys.stderr,
                    )
                    await asyncio.sleep(wait)

        raise TTSError(f"MiniMax voice_design failed after retries: {last_error}") from last_error

    async def upload_voice_file(
        self,
        file_path: str,
        purpose: str = "voice_clone",
        *,
        duration_fn: Callable[[str], float],
    ) -> int:
        self._require_key()
        path = Path(file_path)
        if not path.exists():
            raise TTSError(f"复刻音频不存在: {file_path}")
        ext = path.suffix.lower()
        if ext not in self.CLONE_AUDIO_EXTS:
            raise TTSError(f"复刻音频格式不支持（{ext}），仅支持 mp3/m4a/wav")
        size = path.stat().st_size
        if size > self.CLONE_MAX_BYTES:
            raise TTSError(f"复刻音频过大（{size // (1024 * 1024)}MB），最大 20MB")
        try:
            duration = duration_fn(str(path))
        except Exception as e:
            raise TTSError(f"无法读取复刻音频时长: {e}") from e
        if purpose == "prompt_audio":
            if duration >= self.PROMPT_MAX_SEC:
                raise TTSError(f"示例音频时长 {duration:.1f}s 需小于 8s")
        elif duration < self.CLONE_MIN_SEC or duration > self.CLONE_MAX_SEC:
            raise TTSError(f"复刻音频时长 {duration:.1f}s 需在 10s–5min 之间")

        headers = {"Authorization": f"Bearer {self._api_key}"}
        self._log_api(
            "files/upload 请求",
            purpose=purpose,
            filename=path.name,
            size_bytes=size,
            duration_s=round(duration, 2),
        )
        await self._throttle_if_needed()

        last_error: Optional[Exception] = None
        for attempt in range(self._max_retries):
            try:
                with open(path, "rb") as f:
                    files = {"file": (path.name, f, "application/octet-stream")}
                    async with async_client(
                        client_factory=httpx.AsyncClient,
                        network_policy=self._network_policy,
                        timeout=300.0,
                    ) as client:
                        response = await client.post(
                            self._upload_url,
                            headers=headers,
                            data={"purpose": purpose},
                            files=files,
                        )
                        if response.status_code == 429:
                            raise _RetryableTTSError("MiniMax API rate limited (429)")
                        if response.status_code != 200:
                            raise TTSError(f"MiniMax API returned {response.status_code}: {response.text[:500]}")
                        result = response.json()
                base_resp = result.get("base_resp") or {}
                status_code = base_resp.get("status_code", 0)
                if status_code != 0:
                    msg = base_resp.get("status_msg", "")
                    if status_code in _RETRYABLE_CODES:
                        raise _RetryableTTSError(f"MiniMax transient error {status_code}: {msg}")
                    raise TTSError(f"MiniMax upload error {status_code}: {msg}")
                file_id = (result.get("file") or {}).get("file_id")
                if not file_id:
                    raise TTSError("MiniMax upload returned no file_id")
                self._log_api("files/upload 返回", status_code=0, file_id=file_id)
                return int(file_id)
            except (_RetryableTTSError, httpx.HTTPError) as e:
                last_error = e
                if attempt < self._max_retries - 1:
                    wait = 2 ** attempt
                    print(
                        f"       [retry {attempt + 1}] MiniMax upload -> wait {wait}s ({type(e).__name__}: {str(e)[:200]})",
                        file=sys.stderr,
                    )
                    await asyncio.sleep(wait)

        raise TTSError(f"MiniMax upload failed after retries: {last_error}") from last_error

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
        self._require_key()
        if not voice_id:
            voice_id = f"CloneVoice{int(time.time() * 1000)}"
        if not (8 <= len(voice_id) <= 256):
            raise TTSError("克隆音色 ID 长度必须在 8–256 位之间")
        if (
            not voice_id[0].isalpha()
            or not all(ch.isalnum() or ch in "-_" for ch in voice_id)
            or voice_id[-1] in "-_"
        ):
            raise TTSError("克隆音色 ID 必须以字母开头，仅含字母、数字、-、_，且不能以 - 或 _ 结尾")
        if bool(prompt_audio_id) != bool(prompt_text and prompt_text.strip()):
            raise TTSError("增强示例音频和对应文本必须同时提供")
        if text_validation and len(text_validation) > 200:
            raise TTSError("音频预期文本不能超过 200 字符")
        if accuracy is not None and not 0 <= float(accuracy) <= 1:
            raise TTSError("ASR 相似度阈值必须在 0–1 之间")
        payload: dict = {"file_id": int(file_id), "voice_id": voice_id}
        if prompt_audio_id and prompt_text:
            payload["clone_prompt"] = {
                "prompt_audio": int(prompt_audio_id),
                "prompt_text": prompt_text,
            }
        if text:
            if not model:
                raise TTSError("复刻试听文本（text）提供时必须同时指定 model")
            payload["text"] = text
            payload["model"] = model
        if language_boost:
            payload["language_boost"] = language_boost
        if text_validation:
            payload["text_validation"] = text_validation
            if accuracy is not None:
                payload["accuracy"] = float(accuracy)
        if need_noise_reduction:
            payload["need_noise_reduction"] = True
        if need_volume_normalization:
            payload["need_volume_normalization"] = True

        self._log_api(
            "voice_clone 请求",
            file_id=file_id,
            voice_id=voice_id,
            has_prompt=bool(prompt_audio_id and prompt_text),
            text=self._brief_text(text),
            model=model,
            language_boost=language_boost,
            has_text_validation=bool(text_validation),
            accuracy=accuracy,
            need_noise_reduction=need_noise_reduction,
            need_volume_normalization=need_volume_normalization,
        )
        headers = self._json_headers()
        await self._throttle_if_needed()

        last_error: Optional[Exception] = None
        for attempt in range(self._max_retries):
            try:
                async with async_client(
                    client_factory=httpx.AsyncClient,
                    network_policy=self._network_policy,
                    timeout=300.0,
                ) as client:
                    response = await client.post(self._clone_url, headers=headers, json=payload)
                    if response.status_code == 429:
                        raise _RetryableTTSError("MiniMax API rate limited (429)")
                    if response.status_code != 200:
                        raise TTSError(f"MiniMax API returned {response.status_code}: {response.text[:500]}")
                    result = response.json()
                base_resp = result.get("base_resp") or {}
                status_code = base_resp.get("status_code", 0)
                if status_code != 0:
                    msg = base_resp.get("status_msg", "")
                    if status_code == 2038:
                        raise TTSError("无复刻权限（2038）：请在 MiniMax 平台完成个人/企业认证后重试")
                    if status_code in _RETRYABLE_CODES:
                        raise _RetryableTTSError(f"MiniMax transient error {status_code}: {msg}")
                    raise TTSError(f"MiniMax clone error {status_code}: {msg}")
                if output_path:
                    demo = result.get("demo_audio")
                    if not demo:
                        raise TTSError(f"MiniMax clone returned no demo_audio (trace_id={result.get('trace_id', '')})")
                    await self._download_demo_fn(demo, output_path)
                self._log_api(
                    "voice_clone 返回",
                    status_code=0,
                    voice_id=voice_id,
                    demo_downloaded=bool(output_path),
                    trace_id=result.get("trace_id"),
                )
                return voice_id
            except (_RetryableTTSError, httpx.HTTPError) as e:
                last_error = e
                if attempt < self._max_retries - 1:
                    wait = 2 ** attempt
                    print(
                        f"       [retry {attempt + 1}] MiniMax clone -> wait {wait}s ({type(e).__name__}: {str(e)[:200]})",
                        file=sys.stderr,
                    )
                    await asyncio.sleep(wait)

        raise TTSError(f"MiniMax clone failed after retries: {last_error}") from last_error

    async def download_demo_audio(self, url: str, output_path: str) -> None:
        async with async_client(
            client_factory=httpx.AsyncClient,
            network_policy=self._network_policy,
            timeout=180.0,
        ) as client:
            async with client.stream("GET", url) as resp:
                if resp.status_code != 200:
                    raise TTSError(f"试听音频下载失败（HTTP {resp.status_code}）")
                size = 0
                with open_write(output_path, "wb") as f:
                    async for chunk in resp.aiter_bytes():
                        size += len(chunk)
                        if size > self.DEMO_MAX_BYTES:
                            raise TTSError("试听音频超过 50MB 上限，已中止下载")
                        f.write(chunk)
                if size < 200:
                    raise TTSError(f"试听音频过小（{size} bytes）")

    async def get_voices(self) -> list[dict]:
        self._require_key()
        headers = self._json_headers()
        await self._throttle_if_needed()

        last_error: Optional[Exception] = None
        for attempt in range(self._max_retries):
            try:
                async with async_client(
                    client_factory=httpx.AsyncClient,
                    network_policy=self._network_policy,
                    timeout=180.0,
                ) as client:
                    response = await client.post(self._voices_url, headers=headers, json={"voice_type": "all"})
                    if response.status_code == 429:
                        raise _RetryableTTSError("MiniMax API rate limited (429)")
                    if response.status_code != 200:
                        raise TTSError(f"MiniMax API returned {response.status_code}: {response.text[:500]}")
                    result = response.json()
                base_resp = result.get("base_resp") or {}
                status_code = base_resp.get("status_code", 0)
                if status_code != 0:
                    msg = base_resp.get("status_msg", "")
                    if status_code in _RETRYABLE_CODES:
                        raise _RetryableTTSError(f"MiniMax transient error {status_code}: {msg}")
                    raise TTSError(f"MiniMax get_voice error {status_code}: {msg}")
                voices: list[dict] = []
                for vtype in ("voice_cloning", "voice_generation"):
                    for v in result.get(vtype) or []:
                        if not isinstance(v, dict) or not v.get("voice_id"):
                            continue
                        if v["voice_id"] in self._known_voices:
                            continue
                        item = dict(v)
                        item.setdefault("voice_type", vtype)
                        voices.append(item)
                self._log_api(
                    "get_voice 返回",
                    status_code=0,
                    user_voices=len(voices),
                    system_dropped=len(result.get("system_voice") or []),
                )
                return voices
            except (_RetryableTTSError, httpx.HTTPError) as e:
                last_error = e
                if attempt < self._max_retries - 1:
                    wait = 2 ** attempt
                    print(
                        f"       [retry {attempt + 1}] MiniMax get_voice -> wait {wait}s ({type(e).__name__}: {str(e)[:200]})",
                        file=sys.stderr,
                    )
                    await asyncio.sleep(wait)

        raise TTSError(f"MiniMax get_voice failed after retries: {last_error}") from last_error

    async def delete_voice(self, voice_id: str, voice_type: str) -> None:
        if voice_type not in ("voice_cloning", "voice_generation"):
            raise TTSError(f"不支持的 voice_type: {voice_type}")
        self._require_key()
        headers = self._json_headers()
        await self._throttle_if_needed()

        last_error: Optional[Exception] = None
        for attempt in range(self._max_retries):
            try:
                async with async_client(
                    client_factory=httpx.AsyncClient,
                    network_policy=self._network_policy,
                    timeout=180.0,
                ) as client:
                    response = await client.post(
                        self._delete_voice_url,
                        headers=headers,
                        json={"voice_type": voice_type, "voice_id": voice_id},
                    )
                    if response.status_code == 429:
                        raise _RetryableTTSError("MiniMax API rate limited (429)")
                    if response.status_code != 200:
                        raise TTSError(f"MiniMax API returned {response.status_code}: {response.text[:500]}")
                    result = response.json()
                base_resp = result.get("base_resp") or {}
                status_code = base_resp.get("status_code", 0)
                if status_code != 0:
                    msg = base_resp.get("status_msg", "")
                    if status_code in _RETRYABLE_CODES:
                        raise _RetryableTTSError(f"MiniMax transient error {status_code}: {msg}")
                    raise TTSError(f"MiniMax delete_voice error {status_code}: {msg}")
                self._log_api("delete_voice 返回", status_code=0, voice_id=voice_id)
                return None
            except (_RetryableTTSError, httpx.HTTPError) as e:
                last_error = e
                if attempt < self._max_retries - 1:
                    wait = 2 ** attempt
                    print(
                        f"       [retry {attempt + 1}] MiniMax delete_voice -> wait {wait}s ({type(e).__name__}: {str(e)[:200]})",
                        file=sys.stderr,
                    )
                    await asyncio.sleep(wait)

        raise TTSError(f"MiniMax delete_voice failed after retries: {last_error}") from last_error
