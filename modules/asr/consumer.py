"""Consumer APIs over registered ASR providers."""

from __future__ import annotations

from typing import Any, Mapping, Optional, Sequence

from ..error import ASRError
from ..network import async_client
from .provider import (
    ASRProviderInfo,
    ASRProviderSpec,
    config_text,
    load_installed_plugins,
    load_user_config_mapping,
    normalize_asr_config,
)

_PROVIDER_REGISTRY: dict[str, ASRProviderSpec] = {}


def _builtin_specs() -> tuple[ASRProviderSpec, ...]:
    from .fish_asr_adapter import ASR_PROVIDER_SPEC as fish_spec
    from .qwen_asr_adapter import (
        FUN_ASR_PROVIDER_SPEC as fun_spec,
        QWEN_FLASH_PROVIDER_SPEC as qwen_flash_spec,
    )
    from .mimo_asr_adapter import ASR_PROVIDER_SPEC as mimo_spec
    from .deepseek_asr_adapter import ASR_PROVIDER_SPEC as deepseek_spec
    from .common_asr_adapter import ASR_PROVIDER_SPEC as common_spec
    from .moss_adapter import ASR_PROVIDER_SPEC as moss_spec

    return (
        fish_spec,
        qwen_flash_spec,
        fun_spec,
        mimo_spec,
        deepseek_spec,
        common_spec,
        moss_spec,
    )


def _ensure_providers() -> None:
    if not _PROVIDER_REGISTRY:
        for spec in _builtin_specs():
            _PROVIDER_REGISTRY[spec.id] = spec


def register_asr_provider(spec: ASRProviderSpec) -> None:
    """Register or replace an ASR provider specification."""
    _ensure_providers()
    _PROVIDER_REGISTRY[spec.id] = spec


def get_asr_provider(engine_id: str) -> Optional[ASRProviderSpec]:
    """Return the registered provider specification for `engine_id`, if any."""
    _ensure_providers()
    return _PROVIDER_REGISTRY.get(engine_id)


def list_asr_provider_specs() -> list[ASRProviderSpec]:
    """List all registered ASR provider specifications."""
    _ensure_providers()
    return list(_PROVIDER_REGISTRY.values())


def list_available_asr_providers(
    config: Optional[Mapping[str, Any]] = None,
    plugins: Optional[Sequence[Mapping[str, Any]]] = None,
) -> list[ASRProviderInfo]:
    """Evaluate all registered ASR providers against config and discovered plugins."""
    _ensure_providers()
    resolved_config = load_user_config_mapping(config)
    resolved_plugins = list(plugins) if plugins is not None else load_installed_plugins()
    items: list[ASRProviderInfo] = []
    for spec in _PROVIDER_REGISTRY.values():
        if not spec.selectable:
            continue
        available, config_source, missing = spec.evaluate_availability(resolved_config, resolved_plugins)
        items.append(
            ASRProviderInfo(
                id=spec.id,
                label=spec.label,
                kind=spec.kind,
                available=available,
                config_source=config_source,
                requires_verification=spec.requires_verification,
                supports_asr_boost=spec.supports_asr_boost,
                missing_requirements=list(missing),
            )
        )
    return items


def supports_asr_boost(engine_id: str) -> bool:
    """Return whether `engine_id` declares ASR-boost support."""
    spec = get_asr_provider(engine_id)
    return bool(spec and spec.supports_asr_boost)


async def check_asr_connection(config: Mapping[str, Any], *, client_ctx=async_client) -> None:
    """Run the provider-specific connection probe for the selected ASR engine."""
    normalized = normalize_asr_config(config)
    engine = config_text(normalized, "asr_engine")
    spec = get_asr_provider(engine)
    if spec is None:
        raise ASRError(f"不支持的 ASR 引擎：{engine or '未配置'}")
    await spec.check_connection(normalized, client_ctx=client_ctx)
