"""Batched LLM capability detecting Chinese hallucinations in Japanese ASR."""
from __future__ import annotations

import asyncio
from typing import Sequence

from ....error import LLMError
from ...contracts import TextRow
from ..base import BatchedCapability
from .parsing import parse_asr_detect_response
from .prompts import ASR_DETECT_SYSTEM, format_asr_detect_user

_DEFAULT_BATCH_SIZE = 60


class AsrDetectCapability(BatchedCapability):
    """Detect Japanese ASR lines contaminated with Chinese hallucinations."""

    async def detect_chinese(self, rows: Sequence[TextRow]) -> set[int]:
        active = [row for row in rows if (row.text or "").strip()]
        if not active:
            return set()

        batches = [
            active[i:i + _DEFAULT_BATCH_SIZE]
            for i in range(0, len(active), _DEFAULT_BATCH_SIZE)
        ]
        semaphore = asyncio.Semaphore(max(1, self.cfg.max_concurrent))
        flagged: set[int] = set()

        async def _run_batch(batch: Sequence[TextRow]) -> set[int]:
            user_text = format_asr_detect_user(batch)
            valid_indices = {row.index for row in batch}
            budget = max(self.cfg.max_tokens, 256)
            async with semaphore:
                for attempt in range(self.cfg.max_retries + 1):
                    try:
                        raw = await self.runtime.complete(
                            ASR_DETECT_SYSTEM,
                            user_text,
                            max_tokens=budget,
                        )
                    except LLMError as error:
                        if not error.descriptor.retryable or attempt == self.cfg.max_retries:
                            print(f"       [asr-detect-warn] 语义检测批次失败（跳过该批 LLM 检测）: {error}")
                            return set()
                        continue
                    except Exception as error:  # noqa: BLE001
                        print(f"       [asr-detect-warn] 语义检测批次异常（跳过该批 LLM 检测）: {error}")
                        return set()

                    parsed = parse_asr_detect_response(raw, valid_indices)
                    if parsed is not None:
                        return parsed
                    if attempt == self.cfg.max_retries:
                        print(f"       [asr-detect-warn] 语义检测返回格式无效（跳过该批）: {raw[:200]!r}")
                        return set()
            return set()

        results = await asyncio.gather(*(_run_batch(batch) for batch in batches))
        for item in results:
            flagged.update(item)
        return flagged
