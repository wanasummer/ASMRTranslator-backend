"""Consumer APIs over registered TTS providers."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from ..error import TTSError
from ..network import async_client
from ..text_normalization import strip_emotion_tags
from .provider import (
    SUBTITLES_ONLY_PROVIDER_SPEC,
    TTSProviderInfo,
    TTSProviderSpec,
    config_text,
    load_installed_plugins,
    load_tts_user_config_mapping,
    normalize_tts_config,
)

_PROVIDER_REGISTRY: dict[str, TTSProviderSpec] = {}


def _builtin_specs() -> tuple[TTSProviderSpec, ...]:
    from .common_tts_adapter import TTS_PROVIDER_SPEC as common_spec
    from .edge_tts_adapter import TTS_PROVIDER_SPEC as edge_spec
    from .fish_audio_adapter import TTS_PROVIDER_SPEC as fish_spec
    from .mimo_tts_adapter import TTS_PROVIDER_SPEC as mimo_spec
    from .minimax_tts_adapter import TTS_PROVIDER_SPEC as minimax_spec

    return (
        SUBTITLES_ONLY_PROVIDER_SPEC,
        edge_spec,
        mimo_spec,
        fish_spec,
        minimax_spec,
        common_spec,
    )


def _ensure_providers() -> None:
    if not _PROVIDER_REGISTRY:
        for spec in _builtin_specs():
            _PROVIDER_REGISTRY[spec.id] = spec


def register_tts_provider(spec: TTSProviderSpec) -> None:
    """Register or replace a TTS provider specification."""
    _ensure_providers()
    _PROVIDER_REGISTRY[spec.id] = spec


def get_tts_provider(backend_id: str) -> Optional[TTSProviderSpec]:
    """Return the registered provider specification for `backend_id`, if any."""
    _ensure_providers()
    return _PROVIDER_REGISTRY.get(backend_id)


def list_tts_provider_specs() -> list[TTSProviderSpec]:
    """List all registered TTS provider specifications."""
    _ensure_providers()
    return list(_PROVIDER_REGISTRY.values())


def list_available_tts_providers(
    config: Optional[Mapping[str, Any]] = None,
    plugins: Optional[Sequence[Mapping[str, Any]]] = None,
) -> list[TTSProviderInfo]:
    """Evaluate all registered TTS providers against config and discovered plugins."""
    _ensure_providers()
    resolved_config = load_tts_user_config_mapping(config)
    resolved_plugins = list(plugins) if plugins is not None else load_installed_plugins()
    items: list[TTSProviderInfo] = []
    for spec in _PROVIDER_REGISTRY.values():
        available, config_source, missing = spec.evaluate_availability(resolved_config, resolved_plugins)
        items.append(
            TTSProviderInfo(
                id=spec.id,
                label=spec.label,
                kind=spec.kind,
                available=available,
                config_source=config_source,
                requires_verification=spec.requires_verification,
                supports_voice_catalog=spec.supports_voice_catalog,
                missing_requirements=list(missing),
            )
        )
    return items


def get_default_voice_map(backend_id: str) -> dict[str, str]:
    """Return a fresh copy of the default voice map for `backend_id`."""
    spec = get_tts_provider(backend_id) or get_tts_provider("edge-tts")
    return dict(spec.default_voice_map) if spec else {"default": ""}


def get_tts_concurrency_cap(backend_id: str, default: int = 6) -> Optional[int]:
    """Return the configured concurrency cap for `backend_id`, or `None` if unknown."""
    spec = get_tts_provider(backend_id)
    if spec is None:
        return None
    return spec.concurrency_cap or default


def resolve_tts_model_from_config(backend_id: str, config: Mapping[str, Any]) -> str:
    """Resolve the active model identifier for `backend_id` from a normalized config."""
    spec = get_tts_provider(backend_id)
    key = spec.model_config_key if spec and spec.model_config_key else "fish_model"
    return config_text(normalize_tts_config(config), key)


def get_tts_cli_choices() -> list[str]:
    """List CLI-selectable TTS backend IDs from registered providers."""
    return [spec.id for spec in list_tts_provider_specs()]


def prepare_text_for_adapter(adapter: Any, text: str) -> str:
    """Delegate synthesis text normalization to an adapter or its registered provider spec."""
    prepare_fn = getattr(type(adapter), "prepare_text", None)
    if callable(prepare_fn):
        return adapter.prepare_text(text)
    spec = get_tts_provider(getattr(adapter, "name", ""))
    if spec is not None and spec.prepare_text_for_adapter is not None:
        return spec.prepare_text_for_adapter(adapter, text)
    return strip_emotion_tags(text)


async def check_tts_connection(config: Mapping[str, Any], *, client_ctx=async_client) -> None:
    """Run the provider-specific connection probe for the selected TTS backend."""
    normalized = normalize_tts_config(config)
    backend = config_text(normalized, "tts_backend")
    spec = get_tts_provider(backend)
    if spec is None:
        raise TTSError(f"不支持的 TTS 引擎：{backend or '未配置'}")
    await spec.check_connection(normalized, client_ctx=client_ctx)
