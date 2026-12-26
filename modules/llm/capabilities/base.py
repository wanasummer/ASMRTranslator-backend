"""Shared capability mechanics: incomplete-segment errors and single-text validation."""
from typing import NoReturn
from ...error import PipelineError
from ..config import LLMConfig
from ..contracts import TextGenerator
from ..parsing import _parse_single_optimized_text


class BatchedCapability:
    def __init__(self, runtime: TextGenerator, config: LLMConfig):
        self.runtime = runtime
        self.cfg = config
        self.cache = runtime.cache

    def _raise_incomplete(self, keys: dict[int, str], missing: set[int],
                          code: str, errors: list[PipelineError]) -> NoReturn:
        from ...error import LlmError, descriptor, safe_detail
        error = errors[0] if errors else LlmError(
            descriptor(code), detail=f"missing segments after retries: {sorted(missing)}")
        label = "missing optimized rows after retries" if code == "LLM_OPTIMIZE_INCOMPLETE" else "missing slices after retries"
        error.detail = safe_detail(f"{label}: {sorted(missing)}; {error.detail}")
        error.context.update({"missing_segments": sorted(missing)})
        if self.cache:
            for idx in missing:
                self.cache.fail(keys[idx], error)
        raise error


    async def _optimize_single_text(self, system: str, text: str, operation: str) -> str:
        raw = await self.runtime.complete(system, text, max_tokens=max(self.cfg.max_tokens, 512 + len(text) * 3))
        result = _parse_single_optimized_text(raw)
        if not result:
            from ...error import LlmError, descriptor
            raise LlmError(descriptor("LLM_OPTIMIZE_INCOMPLETE"),
                           detail=f"{operation}未返回有效单段文本；响应片段：{raw[:800]!r}",
                           context={"operation": operation})
        return result
