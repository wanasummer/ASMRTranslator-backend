"""LLM capability arbitrating final Japanese text or noise deletion."""
from __future__ import annotations

from typing import Sequence

from ....error import LLMError
from ...contracts import AsrResolveDecision
from ..base import BatchedCapability
from .parsing import parse_asr_resolve_response
from .prompts import ASR_RESOLVE_SYSTEM, format_asr_resolve_user


class AsrResolveCapability(BatchedCapability):
    """Arbitrate the most likely Japanese utterance or delete pure-noise blocks."""

    async def resolve(
        self,
        attempts: Sequence[str],
        summary: str,
        prev_texts: Sequence[str],
        next_texts: Sequence[str],
    ) -> AsrResolveDecision:
        user_text = format_asr_resolve_user(attempts, summary, prev_texts, next_texts)
        budget = max(self.cfg.max_tokens, 256)
        for attempt in range(self.cfg.max_retries + 1):
            try:
                raw = await self.runtime.complete(
                    ASR_RESOLVE_SYSTEM,
                    user_text,
                    max_tokens=budget,
                )
            except LLMError as error:
                if not error.descriptor.retryable or attempt == self.cfg.max_retries:
                    print(f"       [asr-resolve-warn] 最终仲裁失败，按纯噪移除: {error}")
                    return AsrResolveDecision("delete", "", "fallback_unresolved")
                continue
            except Exception as error:  # noqa: BLE001
                print(f"       [asr-resolve-warn] 最终仲裁异常，按纯噪移除: {error}")
                return AsrResolveDecision("delete", "", "fallback_unresolved")

            decision = parse_asr_resolve_response(raw)
            if decision is not None:
                return decision
            if attempt == self.cfg.max_retries:
                print(f"       [asr-resolve-warn] 最终仲裁返回格式无效，按纯噪移除: {raw[:200]!r}")
                return AsrResolveDecision("delete", "", "fallback_unresolved")
        return AsrResolveDecision("delete", "", "fallback_unresolved")
