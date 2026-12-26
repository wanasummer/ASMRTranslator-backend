"""LLM capability diagnosing left/right 0.5s ASR clip expansion."""
from __future__ import annotations

from typing import Sequence

from ....error import LLMError
from ...contracts import AsrBoundaryDecision
from ..base import BatchedCapability
from .parsing import parse_asr_boundary_response
from .prompts import ASR_BOUNDARY_SYSTEM, format_asr_boundary_user


class AsrBoundaryCapability(BatchedCapability):
    """Decide whether retry #3 should expand the ASR recognition window."""

    async def diagnose(
        self,
        current_attempts: Sequence[str],
        prev_texts: Sequence[str],
        next_texts: Sequence[str],
        *,
        start_ms: int,
        end_ms: int,
    ) -> AsrBoundaryDecision:
        user_text = format_asr_boundary_user(
            current_attempts,
            prev_texts,
            next_texts,
            start_ms=start_ms,
            end_ms=end_ms,
        )
        budget = max(self.cfg.max_tokens, 256)
        for attempt in range(self.cfg.max_retries + 1):
            try:
                raw = await self.runtime.complete(
                    ASR_BOUNDARY_SYSTEM,
                    user_text,
                    max_tokens=budget,
                )
            except LLMError as error:
                if not error.descriptor.retryable or attempt == self.cfg.max_retries:
                    print(f"       [asr-boundary-warn] 边界诊断失败，回退为不扩窗: {error}")
                    return AsrBoundaryDecision(False, False, "fallback")
                continue
            except Exception as error:  # noqa: BLE001
                print(f"       [asr-boundary-warn] 边界诊断异常，回退为不扩窗: {error}")
                return AsrBoundaryDecision(False, False, "fallback")

            decision = parse_asr_boundary_response(raw)
            if decision is not None:
                return decision
            if attempt == self.cfg.max_retries:
                print(f"       [asr-boundary-warn] 边界诊断返回格式无效，回退为不扩窗: {raw[:200]!r}")
                return AsrBoundaryDecision(False, False, "fallback")
        return AsrBoundaryDecision(False, False, "fallback")
