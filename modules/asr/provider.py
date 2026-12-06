"""Provider contracts and shared discovery helpers for ASR backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Mapping, Optional, Sequence

import httpx

from ..error import ASRError
from ..service_discovery import (
    bearer_headers,
    build_http_endpoint as _build_http_endpoint,
    config_text,
    has_ready_plugin,
    has_valid_port,
    load_installed_plugins,
    normalize_config_aliases,
    parse_port,
    raise_for_probe_status as _raise_for_probe_status,
    read_asmrts_entries,
)
from .base import ASRAdapter

AvailabilityResult = tuple[bool, Literal["builtin", "config", "plugin", "none"], list[str]]

_CONFIG_ALIASES: tuple[tuple[str, str], ...] = (
    ("ASR_ENGINE", "asr_engine"),
    ("asrEngine", "asr_engine"),
    ("ASR_API_KEY", "asr_api_key"),
    ("asrApiKey", "asr_api_key"),
    ("QWEN_ASR_API_KEY", "qwen_asr_api_key"),
    ("qwenAsrApiKey", "qwen_asr_api_key"),
    ("QWEN_ASR_WORKSPACE_ID", "qwen_asr_workspace_id"),
    ("qwenAsrWorkspaceId", "qwen_asr_workspace_id"),
    ("MIMO_ASR_API_KEY", "mimo_asr_api_key"),
    ("mimoAsrApiKey", "mimo_asr_api_key"),
    ("DEEPSEEK_ASR_API_KEY", "deepseek_asr_api_key"),
    ("deepseekAsrApiKey", "deepseek_asr_api_key"),
    ("ASR_BASE_URL", "asr_base_url"),
    ("asrBaseUrl", "asr_base_url"),
    ("ASR_PORT", "asr_port"),
    ("asrPort", "asr_port"),
    ("ASR_CUSTOM_API_KEY", "asr_custom_api_key"),
    ("asrCustomApiKey", "asr_custom_api_key"),
)


@dataclass(frozen=True)
class ASRProviderInfo:
    """Discovery snapshot describing one ASR backend for UI/CLI consumers."""

    id: str
    label: str
    kind: Literal["online", "plugin"]
    available: bool
    config_source: Literal["builtin", "config", "plugin", "none"]
    requires_verification: bool = True
    supports_asr_boost: bool = False
    missing_requirements: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize provider info into a JSON-compatible dictionary."""
        return {
            "id": self.id,
            "label": self.label,
            "kind": self.kind,
            "available": self.available,
            "config_source": self.config_source,
            "requires_verification": self.requires_verification,
            "supports_asr_boost": self.supports_asr_boost,
            "missing_requirements": list(self.missing_requirements),
        }


@dataclass(frozen=True)
class ASRProviderSpec:
    """Static definition linking an ASR backend id to availability and probe hooks."""

    id: str
    label: str
    kind: Literal["online", "plugin"]
    adapter_cls: type[ASRAdapter]
    evaluate_availability: Callable[[Mapping[str, Any], Sequence[Mapping[str, Any]]], AvailabilityResult]
    check_connection: Callable[..., Awaitable[None]]
    requires_verification: bool = True
    supports_asr_boost: bool = False
    selectable: bool = True
    plugin_api_version: Optional[str] = None


def normalize_asr_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize `.asmrts`, camelCase, and snake_case ASR config keys."""
    return normalize_config_aliases(raw, _CONFIG_ALIASES)


def load_user_config_mapping(
    config: Optional[Mapping[str, Any]] = None,
    *,
    env_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Build a normalized config dictionary from caller input or `~/.asmrts` + env."""
    if config is not None:
        return normalize_asr_config(config)
    return normalize_asr_config(read_asmrts_entries(_CONFIG_ALIASES, env_path=env_path))


def config_port(config: Mapping[str, Any], key: str) -> int:
    """Parse and validate a TCP port in `[1, 65535]`."""
    return parse_port(config, key, ASRError)


def build_http_endpoint(base_url: str, port: int) -> str:
    """Combine a base URL and port into a normalized `scheme://host:port` endpoint."""
    return _build_http_endpoint(base_url, port, ASRError)


def raise_for_probe_status(response: httpx.Response, label: str) -> None:
    """Translate HTTP failure responses during ASR probes into `ASRError`."""
    _raise_for_probe_status(response, label, ASRError)


__all__ = [
    "ASRProviderInfo",
    "ASRProviderSpec",
    "AvailabilityResult",
    "bearer_headers",
    "build_http_endpoint",
    "config_port",
    "config_text",
    "has_ready_plugin",
    "has_valid_port",
    "load_installed_plugins",
    "load_user_config_mapping",
    "normalize_asr_config",
    "raise_for_probe_status",
]
