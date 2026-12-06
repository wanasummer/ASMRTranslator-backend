"""Pipeline service preflight checks executed by the Python sidecar.

The desktop client calls one check at a time so it can render sequential
progress.  Network checks live here instead of in the WebView/Tauri HTTP
plugin, which keeps proxy handling and TLS behavior aligned with the real
pipeline's Python clients.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from .network import async_client

from .asr.consumer import check_asr_connection
from .error import ASRError, LLMError, TTSError
from .llm import LLMRuntime, LLMConfig, is_configured
from .tts.consumer import check_tts_connection, resolve_tts_model_from_config


class PreflightError(RuntimeError):
    """A configuration or connectivity failure safe to show to the user."""


@dataclass(frozen=True)
class PreflightResult:
    success: bool
    message: str

    def to_payload(self) -> dict[str, Any]:
        return {"success": self.success, "message": self.message}


_CAMEL_TO_SNAKE: tuple[tuple[str, str], ...] = (
    ("llmProvider", "llm_provider"),
    ("llmBaseUrl", "llm_base_url"),
    ("llmApiKey", "llm_api_key"),
    ("llmModel", "llm_model"),
    ("ttsBackend", "tts_backend"),
    ("fishModel", "fish_model"),
    ("minimaxModel", "minimax_model"),
    ("asrEngine", "asr_engine"),
    ("asrApiKey", "asr_api_key"),
    ("qwenAsrApiKey", "qwen_asr_api_key"),
    ("qwenAsrWorkspaceId", "qwen_asr_workspace_id"),
    ("mimoAsrApiKey", "mimo_asr_api_key"),
    ("deepseekAsrApiKey", "deepseek_asr_api_key"),
    ("asrBaseUrl", "asr_base_url"),
    ("asrPort", "asr_port"),
    ("asrCustomApiKey", "asr_custom_api_key"),
    ("chickenRiceBaseUrl", "chicken_rice_base_url"),
    ("chickenRicePort", "chicken_rice_port"),
    ("chickenRiceApiKey", "chicken_rice_api_key"),
    ("chickenRiceTranslationEnabled", "chicken_rice_translation_enabled"),
    ("chickenRiceVadEnabled", "chicken_rice_vad_enabled"),
    ("probeOnly", "probe_only"),
    ("commonTtsManifest", "common_tts_manifest"),
    ("commonTtsBaseUrl", "common_tts_base_url"),
    ("commonTtsApiKey", "common_tts_api_key"),
    ("commonTtsParameters", "common_tts_parameters"),
    ("edgeVoice", "edge_voice"),
    ("fishApiKey", "fish_api_key"),
    ("fishReferenceId", "fish_reference_id"),
    ("minimaxApiKey", "minimax_api_key"),
    ("minimaxVoice", "minimax_voice"),
    ("mimoApiKey", "mimo_api_key"),
    ("qwenAlignEndpoint", "qwen_align_endpoint"),
    ("uvrEndpoint", "uvr_endpoint"),
)


def _normalize_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize boundary config payloads onto canonical backend snake_case keys."""
    normalized = dict(raw)
    for camel, snake in _CAMEL_TO_SNAKE:
        if snake not in normalized and camel in normalized:
            normalized[snake] = normalized[camel]
    return normalized


def _text(config: Mapping[str, Any], key: str) -> str:
    value = config.get(key, "")
    return str(value).strip() if value is not None else ""


def _port(config: Mapping[str, Any], key: str) -> int:
    try:
        value = int(config.get(key, 0))
    except (TypeError, ValueError) as exc:
        raise PreflightError("服务端口格式无效") from exc
    if not 1 <= value <= 65535:
        raise PreflightError("服务端口必须在 1 到 65535 之间")
    return value


def _endpoint(base_url: str, port: int) -> str:
    raw = base_url.strip().rstrip("/")
    if not raw:
        raise PreflightError("服务地址未配置")
    normalized = raw if "://" in raw else f"http://{raw}"
    parsed = urlsplit(normalized)
    if not parsed.hostname:
        raise PreflightError("服务地址格式无效")
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    netloc = f"{host}:{port}"
    return urlunsplit((parsed.scheme, netloc, parsed.path.rstrip("/"), "", ""))


def _headers(api_key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def _raise_for_status(response: httpx.Response, label: str) -> None:
    if response.is_success:
        return
    if response.status_code in (401, 403):
        raise PreflightError(f"{label}鉴权失败，请检查 API Key")
    if response.status_code == 429:
        raise PreflightError(f"{label}请求过于频繁，请稍后重试")
    body = response.text.strip()[:300]
    detail = f"：{body}" if body else ""
    raise PreflightError(f"{label}连接失败（HTTP {response.status_code}）{detail}")


async def _check_llm(config: Mapping[str, Any]) -> None:
    tts_backend = _text(config, "tts_backend")
    llm_config = LLMConfig(
        provider=_text(config, "llm_provider"),
        base_url=_text(config, "llm_base_url"),
        api_key=_text(config, "llm_api_key"),
        model=_text(config, "llm_model"),
        tts_backend=tts_backend,
        tts_model=resolve_tts_model_from_config(tts_backend, config),
    )
    if not is_configured(llm_config):
        raise PreflightError("大模型配置不完整，请填写 Provider、模型和 API Key")
    try:
        await LLMRuntime(llm_config).check_connection()
    except LLMError as exc:
        status = exc.context.get("status")
        if status == 503:
            raise PreflightError("大模型服务暂时繁忙（HTTP 503），请稍后重试或更换模型") from exc
        if status == 429:
            raise PreflightError("大模型请求达到频率或额度上限（HTTP 429），请稍后重试") from exc
        raise PreflightError(f"大模型：{exc}") from exc
    except Exception as exc:
        raise PreflightError(f"大模型：{exc}") from exc


async def _check_asr(config: Mapping[str, Any]) -> None:
    try:
        await check_asr_connection(config, client_ctx=async_client)
    except (ASRError, ValueError) as exc:
        raise PreflightError(str(exc)) from exc


async def _check_chickenrice(config: Mapping[str, Any]) -> None:
    endpoint = _endpoint(
        _text(config, "chicken_rice_base_url"),
        _port(config, "chicken_rice_port"),
    )
    async with async_client(client_factory=httpx.AsyncClient, timeout=120.0) as client:
        response = await client.get(
            f"{endpoint}/health",
            headers=_headers(_text(config, "chicken_rice_api_key")),
        )
    _raise_for_status(response, "海南鸡服务")
    payload = response.json()
    if payload.get("status") != "ready":
        raise PreflightError("海南鸡服务：服务可访问，但运行环境尚未就绪")
    capabilities = payload.get("capabilities") or {}
    if not capabilities.get("japanese_asr"):
        raise PreflightError("海南鸡服务：缺少日语 ASR 能力")
    if bool(config.get("chicken_rice_translation_enabled", False)) and not capabilities.get("chinese_translation"):
        raise PreflightError("海南鸡服务：缺少海南鸡翻译能力")
    if bool(config.get("chicken_rice_vad_enabled", False)) and not capabilities.get("chickenrice_vad"):
        raise PreflightError("海南鸡服务：缺少海南鸡专属 VAD 能力")


async def _check_tts(config: Mapping[str, Any]) -> None:
    try:
        await check_tts_connection(config, client_ctx=async_client)
    except (TTSError, ValueError) as exc:
        raise PreflightError(str(exc)) from exc


async def _check_analysis(config, *, service, api_version, key, default):
    from .analysis_plugins import validate_endpoint
    endpoint = validate_endpoint(_text(config, key) or default)
    async with async_client(client_factory=httpx.AsyncClient, timeout=15.0) as client:
        response = await client.get(endpoint + "/health")
    _raise_for_status(response, service)
    body = response.json()
    if (body.get("service") != service or body.get("api_version") != api_version
            or body.get("status") != "ok" or body.get("ready") is not True):
        raise PreflightError("分析插件未就绪或服务类型不匹配")


async def _check_vad(config):
    from .vad.local_runtime import check_local_vad
    await asyncio.to_thread(check_local_vad)


async def _check_alignment(config):
    await _check_analysis(config, service="qwen-force-align", api_version="qwen-force-align/1",
                          key="qwen_align_endpoint", default="http://127.0.0.1:8007")


async def _check_uvr(config):
    await _check_analysis(config, service="uvr", api_version="uvr/1",
                          key="uvr_endpoint", default="http://127.0.0.1:8008")


_CHECKS: dict[str, Callable[[Mapping[str, Any]], Awaitable[None]]] = {
    "vad": _check_vad,
    "alignment": _check_alignment,
    "uvr": _check_uvr,
    "llm": _check_llm,
    "asr": _check_asr,
    "chickenrice": _check_chickenrice,
    "tts": _check_tts,
}


async def run_preflight_check(service: str, config: Mapping[str, Any]) -> PreflightResult:
    check = _CHECKS.get(service)
    if check is None:
        return PreflightResult(False, f"不支持的预检服务：{service or '未指定'}")
    try:
        await check(_normalize_config(config))
        return PreflightResult(True, "本地 ASMR VAD 模型已就绪" if service == "vad" else "配置正确，服务连接正常")
    except PreflightError as exc:
        return PreflightResult(False, str(exc))
    except (httpx.HTTPError, OSError, ValueError, TypeError) as exc:
        return PreflightResult(False, f"{type(exc).__name__}：{exc}")
    except Exception as exc:  # noqa: BLE001 - sidecar boundary must return JSON
        return PreflightResult(False, f"{type(exc).__name__}：{exc}")


def run_preflight_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    service = str(payload.get("service", "")).strip()
    config = payload.get("config")
    if not isinstance(config, Mapping):
        return PreflightResult(False, "预检配置格式无效").to_payload()
    return asyncio.run(run_preflight_check(service, config)).to_payload()
