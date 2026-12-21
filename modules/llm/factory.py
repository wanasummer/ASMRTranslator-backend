"""Compose registered LLM capabilities around one task-owned runtime."""

from dataclasses import dataclass
from .config import LLMConfig
from .contracts import (
    AsrBoundary,
    AsrDetect,
    AsrResolve,
    Polish,
    Restructure,
    SegmentOptimize,
    Summary,
    TextGenerator,
    Translation,
)
from .runtime import LLMRuntime
from .capabilities.capSummary import SummaryCapability
from .capabilities.capTranslation import TranslationCapability
from .capabilities.capPolish import PolishCapability
from .capabilities.capRestructure import RestructureCapability
from .capabilities.capSegmentOptimize import SegmentOptimizeCapability
from .capabilities.capAsrDetect import AsrDetectCapability
from .capabilities.capAsrBoundary import AsrBoundaryCapability
from .capabilities.capAsrResolve import AsrResolveCapability


CAPABILITIES = {
    "summary": SummaryCapability,
    "translation": TranslationCapability,
    "polish": PolishCapability,
    "restructure": RestructureCapability,
    "segment_optimize": SegmentOptimizeCapability,
    "asr_detect": AsrDetectCapability,
    "asr_boundary": AsrBoundaryCapability,
    "asr_resolve": AsrResolveCapability,
}


@dataclass(frozen=True)
class LLMCapabilities:
    runtime: TextGenerator
    summary: Summary
    translation: Translation
    polish: Polish
    restructure: Restructure
    segment_optimize: SegmentOptimize
    asr_detect: AsrDetect
    asr_boundary: AsrBoundary
    asr_resolve: AsrResolve


def create_capability(
    name: str,
    runtime: TextGenerator,
    config: LLMConfig,
) -> Summary | Translation | Polish | Restructure | SegmentOptimize | AsrDetect | AsrBoundary | AsrResolve:
    try:
        factory = CAPABILITIES[name]
    except KeyError as error:
        raise ValueError(f"Unknown LLM capability: {name}") from error
    return factory(runtime, config)


def create_capabilities(config: LLMConfig, cache_dir: str | None = None, *,
                        runtime: TextGenerator | None = None) -> LLMCapabilities:
    runtime = runtime if runtime is not None else LLMRuntime(config, cache_dir)
    return LLMCapabilities(
        runtime,
        create_capability("summary", runtime, config),
        create_capability("translation", runtime, config),
        create_capability("polish", runtime, config),
        create_capability("restructure", runtime, config),
        create_capability("segment_optimize", runtime, config),
        create_capability("asr_detect", runtime, config),
        create_capability("asr_boundary", runtime, config),
        create_capability("asr_resolve", runtime, config),
    )
