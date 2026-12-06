"""Shared `.asmrts` config normalization and local plugin discovery helpers."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from urllib.parse import urlsplit, urlunsplit

import httpx


def normalize_config_aliases(
    raw: Mapping[str, Any],
    aliases: Sequence[tuple[str, str]],
) -> dict[str, Any]:
    """Normalize `.asmrts` and camelCase keys onto canonical `snake_case` keys."""
    normalized = dict(raw)
    for alias, canonical in aliases:
        if canonical not in normalized and alias in normalized:
            normalized[canonical] = normalized[alias]
    return normalized


def read_asmrts_entries(
    aliases: Sequence[tuple[str, str]] = (),
    *,
    env_path: Optional[Path] = None,
) -> dict[str, str]:
    """Read key-value entries from `~/.asmrts`, overlaid by live environment vars."""
    path = env_path or (Path.home() / ".asmrts")
    entries: dict[str, str] = {}
    if path.is_file():
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip()
                if len(value) > 1 and value[0] == value[-1] and value[0] in ('"', "'"):
                    value = value[1:-1]
                entries[key] = value
    for _, canonical in aliases:
        env_key = canonical.upper()
        if env_key in os.environ and env_key not in entries:
            entries[env_key] = os.environ[env_key]
    for key in list(entries):
        if key in os.environ:
            entries[key] = os.environ[key]
    return entries


def load_installed_plugins(appdata_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    """Read local plugin metadata from `%APPDATA%/ASMRTranstor/plugins.json` if present."""
    base = appdata_dir
    if base is None:
        appdata = os.environ.get("APPDATA", "").strip()
        if not appdata:
            return []
        base = Path(appdata)
    registry_path = base / "ASMRTranstor" / "plugins.json"
    if not registry_path.is_file():
        return []
    try:
        registry = json.loads(registry_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    plugins_map = registry.get("plugins") if isinstance(registry, dict) else None
    if not isinstance(plugins_map, dict):
        return []
    discovered: list[dict[str, Any]] = []
    for config_key, entry in plugins_map.items():
        if not isinstance(entry, dict) or not entry.get("enabled"):
            continue
        port = entry.get("port", 0)
        plugin_id = str(entry.get("id") or "").strip()
        if (not isinstance(port, int) or port <= 0) and plugin_id != "asmr-vad":
            continue
        record: dict[str, Any] = {
            "config_key": config_key,
            "id": plugin_id,
            "name": str(entry.get("name") or plugin_id),
            "port": port,
            "api_version": None,
            "kind": None,
            "discovery_error": None,
        }
        raw_path = str(entry.get("path") or "").strip()
        if raw_path:
            plugin_dir = Path(raw_path)
            if not plugin_dir.is_absolute():
                record["discovery_error"] = "插件安装路径必须是绝对路径"
            else:
                manifest_file = plugin_dir / "plugin-manifest.json"
                try:
                    metadata = json.loads(manifest_file.read_text(encoding="utf-8"))
                    if isinstance(metadata, dict) and metadata.get("id") == plugin_id:
                        record["api_version"] = metadata.get("apiVersion")
                        record["kind"] = metadata.get("kind")
                    else:
                        record["discovery_error"] = "插件标识与安装器记录不一致"
                except (OSError, ValueError) as exc:
                    record["discovery_error"] = str(exc)
        discovered.append(record)
    return discovered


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
