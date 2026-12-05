"""Per-segment translation/polish/deletion decision service with prefix caching."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import hashlib
from typing import Literal, Sequence

from ....error import LLMError, PipelineError, descriptor
from ....task_cache import cache_key, public_settings
from ...contracts import SegmentDecision, TextRow
from ..base import BatchedCapability
from .parsing import parse_segment_decision
from .prompts import build_segment_system, format_full_context, format_segment_user


def _load_cached_decision(raw: object, index: int) -> SegmentDecision | None:
    if not isinstance(raw, dict):
        return None
    action = raw.get("action")
    reason = raw.get("reason") if isinstance(raw.get("reason"), str) else ""
    if action == "delete":
        return SegmentDecision(index=index, action="delete", sentences=(), reason=reason)
    if action == "keep":
        sentences = raw.get("sentences")
        if (isinstance(sentences, list) and sentences
                and all(isinstance(item, str) and item.strip() for item in sentences)):
            return SegmentDecision(
                index=index,
                action="keep",
                sentences=tuple(item.strip() for item in sentences),
                reason=reason,
            )
    return None


class SegmentOptimizeCapability(BatchedCapability):
    """Run one-step per-segment translation/optimization + keep/delete decisions."""

    async def process(
        self,
        blocks: Sequence[TextRow],
        summary: str,
        *,
        source: Literal["asr", "subtitles"] = "asr",
        user_prompt: str = "",
        allow_split: bool = True,
    ) -> dict[int, SegmentDecision]:
        if not blocks:
            return {}

        full_context = format_full_context(blocks)
        system = build_segment_system(
            summary,
            full_context,
            source=source,
            user_prompt=user_prompt,
            tts_backend=self.cfg.tts_backend,
            tts_model=self.cfg.tts_model,
            allow_split=allow_split,
        )
        system_hash = hashlib.sha256(system.encode("utf-8")).hexdigest()
        settings_snapshot = public_settings(asdict(self.cfg))

        keys = {
            block.index: cache_key({
                "operation": "segment-optimize",
                "version": 1,
                "source": source,
                "index": block.index,
                "speaker": getattr(block, "speaker", None),
                "text": block.text,
                "summary": summary,
                "system_hash": system_hash,
                "settings": settings_snapshot,
            })
            for block in blocks
        }

        decisions: dict[int, SegmentDecision] = {}
        if self.cache:
            for block in blocks:
                loaded = _load_cached_decision(self.cache.load(keys[block.index]), block.index)
                if loaded is not None:
                    decisions[block.index] = loaded

        pending = [block for block in blocks if block.index not in decisions]
        recovery_errors: dict[int, PipelineError] = {}

        async def _process_one(block: TextRow) -> None:
            user_text = format_segment_user(block)
            budget = max(self.cfg.max_tokens, 512)
            for attempt in range(self.cfg.max_retries + 1):
                try:
                    raw = await self.runtime.complete(system, user_text, max_tokens=budget)
                except LLMError as error:
                    recovery_errors[block.index] = error
                    if not error.descriptor.retryable:
                        print(f"       [warn] LLM 片段 {block.index} 请求失败: {error}")
                        return
                    if attempt == self.cfg.max_retries:
                        print(f"       [warn] LLM 片段 {block.index} 请求重试耗尽: {error}")
                    continue

                decision = parse_segment_decision(raw, block.index)
                if decision is not None:
                    decisions[block.index] = decision
                    if self.cache:
                        self.cache.save(keys[block.index], {
                            "action": decision.action,
                            "sentences": list(decision.sentences),
                            "reason": decision.reason,
                        })
                    return

                parse_error = LLMError(
                    descriptor("LLM_RESPONSE_INVALID"),
                    detail=f"片段 {block.index} 返回格式无效：{raw[:300]!r}",
                    context={"segment": block.index, "operation": "segment-optimize"},
                )
                recovery_errors[block.index] = parse_error
                if self.cache:
                    self.cache.fail(self.runtime.request_key(system, user_text, budget), parse_error)
                print(f"       [warn] LLM 片段 {block.index} 响应解析失败（第 {attempt + 1} 次）")

        if pending:
            # Warm the provider prefix cache with the first request before fanning out.
            await _process_one(pending[0])
            if len(pending) > 1:
                semaphore = asyncio.Semaphore(self.cfg.max_concurrent)

                async def _bounded(block: TextRow) -> None:
                    async with semaphore:
                        await _process_one(block)

                await asyncio.gather(*(_bounded(block) for block in pending[1:]))

        wanted = {block.index for block in blocks}
        missing = wanted - set(decisions)
        if missing:
            errors = [recovery_errors[idx] for idx in sorted(missing) if idx in recovery_errors]
            incomplete_code = "LLM_TRANSLATION_INCOMPLETE" if source == "asr" else "LLM_OPTIMIZE_INCOMPLETE"
            self._raise_incomplete(keys, missing, incomplete_code, errors)

        return decisions
