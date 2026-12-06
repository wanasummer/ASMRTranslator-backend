"""Provider contracts and shared discovery helpers for TTS backends."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Literal, Mapping, Optional, Sequence

import httpx

from ..error import TTSError
from ..service_discovery import (
    bearer_headers,
    config_text,
    has_ready_plugin,
    load_installed_plugins,
    normalize_config_aliases,
    raise_for_probe_status as _raise_for_probe_status,
    read_asmrts_entries,
)
from .base import TTSAdapter

AvailabilityResult = tuple[bool, Literal["builtin", "config", "plugin", "none"], list[str]]

_CONFIG_ALIASES: tuple[tuple[str, str], ...] = (
    ("TTS_BACKEND", "tts_backend"),
    ("ttsBackend", "tts_backend"),
    ("COMMON_TTS_MANIFEST", "common_tts_manifest"),
    ("commonTtsManifest", "common_tts_manifest"),
    ("COMMON_TTS_BASE_URL", "common_tts_base_url"),
    ("commonTtsBaseUrl", "common_tts_base_url"),
    ("COMMON_TTS_API_KEY", "common_tts_api_key"),
    ("commonTtsApiKey", "common_tts_api_key"),
    ("COMMON_TTS_PARAMETERS", "common_tts_parameters"),
    ("commonTtsParameters", "common_tts_parameters"),
    ("EDGE_VOICE", "edge_voice"),
    ("edgeVoice", "edge_voice"),
    ("MIMO_API_KEY", "mimo_api_key"),
    ("mimoApiKey", "mimo_api_key"),
    ("FISH_API_KEY", "fish_api_key"),
    ("fishApiKey", "fish_api_key"),
    ("FISH_MODEL", "fish_model"),
    ("fishModel", "fish_model"),
    ("FISH_REFERENCE_ID", "fish_reference_id"),
    ("fishReferenceId", "fish_reference_id"),
    ("MINIMAX_API_KEY", "minimax_api_key"),
    ("minimaxApiKey", "minimax_api_key"),
    ("MINIMAX_MODEL", "minimax_model"),
    ("minimaxModel", "minimax_model"),
    ("MINIMAX_VOICE", "minimax_voice"),
    ("minimaxVoice", "minimax_voice"),
    ("PROBE_ONLY", "probe_only"),
    ("probeOnly", "probe_only"),
)


@dataclass(frozen=True)
class TTSProviderInfo:
    """Discovery snapshot describing one TTS backend for UI/CLI consumers."""

    id: str
    label: str
    kind: Literal["builtin", "online", "plugin"]
    available: bool
    config_source: Literal["builtin", "config", "plugin", "none"]
    requires_verification: bool = False
    supports_voice_catalog: bool = False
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
            "supports_voice_catalog": self.supports_voice_catalog,
            "missing_requirements": list(self.missing_requirements),
        }


@dataclass(frozen=True)
class TTSProviderSpec:
    """Static definition linking a TTS backend id to defaults, text policy, and probes."""

    id: str
    label: str
    kind: Literal["builtin", "online", "plugin"]
    adapter_cls: Optional[type[TTSAdapter]]
    evaluate_availability: Callable[[Mapping[str, Any], Sequence[Mapping[str, Any]]], AvailabilityResult]
    check_connection: Callable[..., Awaitable[None]]
    requires_verification: bool = True
    supports_voice_catalog: bool = False
    default_voice_map: Mapping[str, str] = field(default_factory=lambda: {"default": ""})
    concurrency_cap: int = 6
    model_config_key: str = ""
    plugin_api_version: Optional[str] = None
    prepare_text_for_adapter: Optional[Callable[[Any, str], str]] = None


def normalize_tts_config(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize `.asmrts`, camelCase, and snake_case TTS config keys."""
    normalized = normalize_config_aliases(raw, _CONFIG_ALIASES)
    for json_key in ("common_tts_manifest", "common_tts_parameters"):
        val = normalized.get(json_key)
        if isinstance(val, str):
            stripped = val.strip()
            if stripped:
                try:
                    normalized[json_key] = json.loads(stripped)
                except ValueError:
                    pass
            else:
                normalized[json_key] = {}
    return normalized


def load_tts_user_config_mapping(
    config: Optional[Mapping[str, Any]] = None,
    *,
    env_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Build a normalized TTS config dictionary from caller input or `~/.asmrts` + env."""
    if config is not None:
        return normalize_tts_config(config)
    return normalize_tts_config(read_asmrts_entries(_CONFIG_ALIASES, env_path=env_path))


def raise_for_probe_status(response: httpx.Response, label: str) -> None:
    """Translate HTTP failure responses during TTS probes into `TTSError`."""
    _raise_for_probe_status(response, label, TTSError)


def _subtitles_only_availability(
    _config: Mapping[str, Any],
    _plugins: Sequence[Mapping[str, Any]],
) -> AvailabilityResult:
    return True, "builtin", []


async def _subtitles_only_check_connection(
    _config: Mapping[str, Any],
    **_ignored,
) -> None:
    return None


SUBTITLES_ONLY_PROVIDER_SPEC = TTSProviderSpec(
    id="subtitles-only",
    label="只生成字幕",
    kind="builtin",
    adapter_cls=None,
    requires_verification=False,
    supports_voice_catalog=False,
    default_voice_map={"default": ""},
    concurrency_cap=6,
    evaluate_availability=_subtitles_only_availability,
    check_connection=_subtitles_only_check_connection,
)

__all__ = [
    "AvailabilityResult",
    "SUBTITLES_ONLY_PROVIDER_SPEC",
    "TTSProviderInfo",
    "TTSProviderSpec",
    "bearer_headers",
    "config_text",
    "has_ready_plugin",
    "load_installed_plugins",
    "load_tts_user_config_mapping",
    "normalize_tts_config",
    "raise_for_probe_status",
]
