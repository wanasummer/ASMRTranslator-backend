"""Shared config normalization and endpoint helpers for provider discovery."""

from __future__ import annotations

from typing import Any, Mapping, Sequence
from urllib.parse import urlsplit, urlunsplit

import httpx


def normalize_config_aliases(
    raw: Mapping[str, Any],
    aliases: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Normalize explicit config alias keys onto canonical `snake_case` keys."""
    normalized = dict(raw)
    for alias, canonical in aliases:
        if canonical not in normalized and alias in normalized:
            normalized[canonical] = normalized[alias]
    return normalized


def config_text(config: Mapping[str, Any], key: str) -> str:
    """Extract a stripped string field from a normalized config mapping."""
    value = config.get(key, "")
    return str(value).strip() if value is not None else ""


def has_valid_port(config: Mapping[str, Any], key: str) -> bool:
    """Return True when the configured port parses to an integer in `[1, 65535]`."""
    try:
        value = int(config.get(key, 0))
    except (TypeError, ValueError):
        return False
    return 1 <= value <= 65535


def parse_port(config: Mapping[str, Any], key: str, error_cls: type[Exception]) -> int:
    """Parse and validate a TCP port in `[1, 65535]`, raising `error_cls` on failure."""
    try:
        value = int(config.get(key, 0))
    except (TypeError, ValueError) as exc:
        raise error_cls("服务端口格式无效") from exc
    if not 1 <= value <= 65535:
        raise error_cls("服务端口必须在 1 到 65535 之间")
    return value


def build_http_endpoint(base_url: str, port: int, error_cls: type[Exception]) -> str:
    """Combine a base URL and port into a normalized `scheme://host:port` endpoint."""
    raw = base_url.strip().rstrip("/")
    if not raw:
        raise error_cls("服务地址未配置")
    normalized = raw if "://" in raw else f"http://{raw}"
    parsed = urlsplit(normalized)
    if not parsed.hostname:
        raise error_cls("服务地址格式无效")
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    return urlunsplit((parsed.scheme, f"{host}:{port}", parsed.path.rstrip("/"), "", ""))


def bearer_headers(api_key: str) -> dict[str, str]:
    """Return Bearer Authorization headers when an API key is provided."""
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def raise_for_probe_status(
    response: httpx.Response,
    label: str,
    error_cls: type[Exception],
) -> None:
    """Translate HTTP failure responses during service probes into `error_cls`."""
    if response.is_success:
        return
    if response.status_code in (401, 403):
        raise error_cls(f"{label}鉴权失败，请检查 API Key")
    if response.status_code == 429:
        raise error_cls(f"{label}请求过于频繁，请稍后重试")
    body = response.text.strip()[:300]
    detail = f"：{body}" if body else ""
    raise error_cls(f"{label}连接失败（HTTP {response.status_code}）{detail}")


def has_ready_plugin(plugins: Sequence[Mapping[str, Any]], api_version: str) -> bool:
    """Return True if at least one plugin matches `api_version` with no discovery error."""
    for plugin in plugins:
        version = plugin.get("api_version") or plugin.get("apiVersion")
        error = plugin.get("discovery_error") or plugin.get("discoveryError")
        if version == api_version and not error:
            return True
    return False
