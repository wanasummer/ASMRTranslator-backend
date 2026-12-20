"""Per-segment translation/polish/deletion decision service with prefix caching."""

from __future__ import annotations

import asyncio
from dataclasses import asdict
import hashlib
from typing import Callable, Literal, Sequence

from ....error import LLMError, PipelineError, descriptor
from ....task_cache import cache_key, public_settings
from ...contracts import Proofreading, SegmentDecision, TextRow
from ..base import BatchedCapability
from .chunking import partition_proofreading_chunks, select_script_candidates
from .parsing import parse_proofreading_chunk_decisions, parse_segment_decision
from .prompts import (
    build_proofreading_chunk_system,
    build_segment_system,
    format_full_context,
    format_proofreading_chunk_user,
    format_segment_user,
)


def _load_cached_decision(raw: object, index: int) -> SegmentDecision | None:
    if not isinstance(raw, dict):
        return None
    action = raw.get("action")
    reason = raw.get("reason") if isinstance(raw.get("reason"), str) else ""
    script_line = raw.get("script_line") if isinstance(raw.get("script_line"), str) else ""
    if action == "delete":
        return SegmentDecision(
            index=index, action="delete", sentences=(), reason=reason, script_line=script_line
        )
    if action == "merge":
        sentences = raw.get("sentences")
        raw_merged = raw.get("merged_indices")
        if (
            isinstance(sentences, list) and sentences
            and all(isinstance(item, str) and item.strip() for item in sentences)
            and isinstance(raw_merged, list) and len(raw_merged) >= 2
            and all(type(x) is int for x in raw_merged)
        ):
            return SegmentDecision(
                index=index,
                action="merge",
                sentences=tuple(item.strip() for item in sentences),
                reason=reason,
                script_line=script_line,
                merged_indices=tuple(raw_merged),
            )
        return None
    if action == "keep":
        sentences = raw.get("sentences")
        if (isinstance(sentences, list) and sentences
                and all(isinstance(item, str) and item.strip() for item in sentences)):
            return SegmentDecision(
                index=index,
                action="keep",
                sentences=tuple(item.strip() for item in sentences),
                reason=reason,
                script_line=script_line,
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
        proof: Proofreading | None = None,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[int, SegmentDecision]:
        if not blocks:
            return {}

        if proof is not None:
            return await self._process_proofreading_chunks(
                blocks,
                summary,
                user_prompt=user_prompt,
                proof=proof,
                on_progress=on_progress,
            )

        full_context = format_full_context(blocks)
        system = build_segment_system(
            summary,
            full_context,
            source=source,
            user_prompt=user_prompt,
            allow_split=allow_split,
        )
        system_hash = hashlib.sha256(system.encode("utf-8")).hexdigest()
        settings_snapshot = public_settings(asdict(self.cfg))

        keys: dict[int, str] = {}
        decisions: dict[int, SegmentDecision] = {}
        recovery_errors: dict[int, PipelineError] = {}
        total_blocks = len(blocks)
        done_blocks = 0
        if on_progress is not None:
            on_progress(0, total_blocks)

        async def _process_one(block: TextRow) -> None:
            nonlocal done_blocks
            try:
                user_text = format_segment_user(block)
                key = cache_key({
                    "operation": "segment-optimize", "version": 1, "source": source,
                    "index": block.index, "speaker": getattr(block, "speaker", None),
                    "text": block.text, "summary": summary, "system_hash": system_hash,
                    "settings": settings_snapshot,
                })
                keys[block.index] = key
                if self.cache:
                    loaded = _load_cached_decision(self.cache.load(key), block.index)
                    if loaded is not None:
                        decisions[block.index] = loaded
                        return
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
            finally:
                done_blocks += 1
                if on_progress is not None:
                    on_progress(done_blocks, total_blocks)

        # Warm the provider prefix cache with the first request before fanning out.
        await _process_one(blocks[0])
        if len(blocks) > 1:
            semaphore = asyncio.Semaphore(self.cfg.max_concurrent)

            async def _bounded(block: TextRow) -> None:
                async with semaphore:
                    await _process_one(block)

            await asyncio.gather(*(_bounded(block) for block in blocks[1:]))

        wanted = {block.index for block in blocks}
        missing = wanted - set(decisions)
        if missing:
            errors = [recovery_errors[idx] for idx in sorted(missing) if idx in recovery_errors]
            incomplete_code = "LLM_TRANSLATION_INCOMPLETE" if source == "asr" else "LLM_OPTIMIZE_INCOMPLETE"
            self._raise_incomplete(keys, missing, incomplete_code, errors)

        return decisions

    async def _process_proofreading_chunks(
        self,
        blocks: Sequence[TextRow],
        summary: str,
        *,
        user_prompt: str,
        proof: Proofreading,
        on_progress: Callable[[int, int], None] | None = None,
    ) -> dict[int, SegmentDecision]:
        full_context = format_full_context(blocks)
        has_script = bool(proof.lines)
        allow_merge = proof.allow_merge
        system_no_merge = build_proofreading_chunk_system(
            summary,
            full_context,
            user_prompt=user_prompt,
            allow_merge=False,
            has_script=has_script,
        )
        system_merge = (
            build_proofreading_chunk_system(
                summary,
                full_context,
                user_prompt=user_prompt,
                allow_merge=True,
                has_script=has_script,
            )
            if allow_merge
            else system_no_merge
        )
        system_hash = hashlib.sha256(system_merge.encode("utf-8")).hexdigest()
        settings_snapshot = public_settings(asdict(self.cfg))

        chunks = partition_proofreading_chunks(blocks, proof.transcripts)
        total_blocks = len(blocks)
        total_chunks = len(chunks)
        decisions: dict[int, SegmentDecision] = {}
        keys: dict[int, str] = {}
        recovery_errors: dict[int, PipelineError] = {}

        def _block_cache_key(block: TextRow, script_candidates: dict[int, str]) -> str:
            start_ms = getattr(block, "start_ms", None)
            end_ms = getattr(block, "end_ms", None)
            ref_spans_ctx = [
                (s.backend, s.start_ms, s.end_ms, s.text)
                for s in proof.reference_spans
                if not (isinstance(start_ms, int) and isinstance(end_ms, int))
                or (s.end_ms > start_ms and s.start_ms < end_ms)
            ]
            return cache_key({
                "operation": "segment-optimize-proofread",
                "version": 3,
                "index": block.index,
                "speaker": getattr(block, "speaker", None),
                "text": block.text,
                "asr": proof.transcripts.get(block.index, {}),
                "ref_spans": ref_spans_ctx,
                "script_candidates": script_candidates,
                "allow_merge": allow_merge,
                "summary": summary,
                "system_hash": system_hash,
                "settings": settings_snapshot,
            })

        def _save_decision(block_idx: int, decision: SegmentDecision) -> None:
            if not self.cache or decision.degraded or block_idx not in keys:
                return
            self.cache.save(keys[block_idx], {
                "action": decision.action,
                "sentences": list(decision.sentences),
                "reason": decision.reason,
                "script_line": decision.script_line,
                "merged_indices": list(decision.merged_indices),
            })

        async def _complete_subchunk(
            sub_chunk: Sequence[TextRow],
            previous: list[str],
            script_candidates: dict[int, str],
            *,
            sub_allow_merge: bool,
            allow_split_half: bool,
        ) -> dict[int, SegmentDecision]:
            effective_allow_merge = bool(sub_allow_merge and len(sub_chunk) > 1)
            active_system = system_merge if effective_allow_merge else system_no_merge
            user_text = format_proofreading_chunk_user(
                sub_chunk,
                proof.transcripts,
                proof.reference_spans,
                previous,
                script_candidates,
            )
            budget = max(self.cfg.max_tokens, 512, min(8192, 220 * len(sub_chunk) + 512))
            parsed: dict[int, SegmentDecision] | None = None
            last_error: PipelineError | None = None

            for attempt in range(self.cfg.max_retries + 1):
                try:
                    raw = await self.runtime.complete(active_system, user_text, max_tokens=budget)
                except LLMError as error:
                    last_error = error
                    if not error.descriptor.retryable:
                        break
                    continue
                except Exception as error:  # noqa: BLE001
                    last_error = LLMError(
                        descriptor("LLM_RESPONSE_INVALID"),
                        detail=str(error),
                    )
                    break

                parsed = parse_proofreading_chunk_decisions(
                    raw,
                    sub_chunk,
                    script_candidates=script_candidates,
                    allow_merge=effective_allow_merge,
                )
                if parsed is not None:
                    break
                last_error = LLMError(
                    descriptor("LLM_RESPONSE_INVALID"),
                    detail=f"分块返回格式无效（含 {len(sub_chunk)} 段）：{raw[:300]!r}",
                )

            if parsed is None:
                if allow_split_half and len(sub_chunk) > 1:
                    mid = len(sub_chunk) // 2
                    left = await _complete_subchunk(
                        sub_chunk[:mid],
                        previous,
                        script_candidates,
                        sub_allow_merge=effective_allow_merge,
                        allow_split_half=True,
                    )
                    next_prev = list(previous)
                    for b in sub_chunk[:mid]:
                        d = left.get(b.index)
                        if d and not d.degraded and d.action in ("keep", "merge"):
                            next_prev.extend(d.sentences)
                    right = await _complete_subchunk(
                        sub_chunk[mid:],
                        next_prev,
                        script_candidates,
                        sub_allow_merge=effective_allow_merge,
                        allow_split_half=True,
                    )
                    return {**left, **right}

                out: dict[int, SegmentDecision] = {}
                err_text = str(last_error or "LLM 分块响应无效")
                for b in sub_chunk:
                    if last_error is not None:
                        recovery_errors[b.index] = last_error
                    if proof.fail_open:
                        print(f"       [llm-warn] 片段 {b.index} 校对翻译失败，已保留原声跳过配音: {err_text}")
                        out[b.index] = SegmentDecision(
                            index=b.index,
                            action="keep",
                            sentences=(),
                            reason=f"llm_degraded:{err_text[:120]}",
                            degraded=True,
                        )
                return out

            out = dict(parsed)
            if any(b.index not in out for b in sub_chunk):
                runs: list[tuple[list[TextRow], list[str]]] = []
                cur_run: list[TextRow] = []
                rolling_prev = list(previous)
                run_prev = list(previous)
                for b in sub_chunk:
                    d = out.get(b.index)
                    if d is None:
                        if not cur_run:
                            run_prev = list(rolling_prev)
                        cur_run.append(b)
                    else:
                        if cur_run:
                            runs.append((cur_run, run_prev))
                            cur_run = []
                        if not d.degraded and d.action in ("keep", "merge"):
                            rolling_prev.extend(d.sentences)
                if cur_run:
                    runs.append((cur_run, run_prev))

                for run_blocks, prev_ctx in runs:
                    recovered = await _complete_subchunk(
                        run_blocks,
                        prev_ctx,
                        script_candidates,
                        sub_allow_merge=effective_allow_merge and len(run_blocks) > 1,
                        allow_split_half=len(run_blocks) > 1,
                    )
                    out.update(recovered)
            return out

        previous: list[str] = []
        last_match: int | None = None
        done_blocks = 0
        if on_progress is not None:
            on_progress(0, total_blocks)

        for chunk_pos, chunk in enumerate(chunks):
            chunk_texts: list[str] = []
            for b in chunk:
                if (b.text or "").strip():
                    chunk_texts.append(b.text)
                for txt in proof.transcripts.get(b.index, {}).values():
                    if txt and txt.strip():
                        chunk_texts.append(txt)
            if proof.reference_spans:
                c_starts = [getattr(b, "start_ms", None) for b in chunk]
                c_ends = [getattr(b, "end_ms", None) for b in chunk]
                if all(isinstance(x, int) for x in c_starts) and all(isinstance(x, int) for x in c_ends):
                    c_lo, c_hi = min(c_starts), max(c_ends)  # type: ignore[type-var]
                    for s in proof.reference_spans:
                        if s.end_ms > c_lo and s.start_ms < c_hi and s.text.strip():
                            chunk_texts.append(s.text)

            script_candidates = (
                select_script_candidates(
                    proof.lines,
                    chunk_pos,
                    total_chunks,
                    last_match,
                    chunk_texts,
                )
                if has_script
                else {}
            )

            chunk_indices = {b.index for b in chunk}
            for b in chunk:
                keys[b.index] = _block_cache_key(b, script_candidates)

            cached_chunk: dict[int, SegmentDecision] = {}
            if self.cache:
                all_cached = True
                for b in chunk:
                    loaded = _load_cached_decision(self.cache.load(keys[b.index]), b.index)
                    if loaded is None:
                        all_cached = False
                        break
                    if loaded.action == "merge" and not set(loaded.merged_indices).issubset(chunk_indices):
                        all_cached = False
                        break
                    cached_chunk[b.index] = loaded
                if not all_cached:
                    cached_chunk = {}

            if cached_chunk:
                chunk_decisions = cached_chunk
            else:
                print(
                    f"       [llm] 顺序校对翻译第 {chunk_pos + 1}/{total_chunks} 块"
                    f"（{len(chunk)} 段）"
                )
                chunk_decisions = await _complete_subchunk(
                    chunk,
                    previous,
                    script_candidates,
                    sub_allow_merge=allow_merge,
                    allow_split_half=True,
                )
                for b in chunk:
                    if b.index in chunk_decisions:
                        _save_decision(b.index, chunk_decisions[b.index])

            decisions.update(chunk_decisions)
            for b in chunk:
                d = chunk_decisions.get(b.index)
                if d is None:
                    continue
                if not d.degraded and d.action in ("keep", "merge"):
                    previous.extend(d.sentences)
                if d.script_line and script_candidates:
                    matched_line_nos = [
                        line_no for line_no, text in script_candidates.items()
                        if text == d.script_line
                    ]
                    if matched_line_nos:
                        ref_center = last_match if last_match is not None else 0
                        best_no = min(matched_line_nos, key=lambda n: abs((n - 1) - ref_center))
                        last_match = best_no - 1

            done_blocks += len(chunk)
            if on_progress is not None:
                on_progress(done_blocks, total_blocks)

        wanted = {block.index for block in blocks}
        missing = wanted - set(decisions)
        if missing:
            if proof.fail_open:
                for idx in sorted(missing):
                    decisions[idx] = SegmentDecision(
                        index=idx,
                        action="keep",
                        sentences=(),
                        reason="llm_degraded:missing_decision",
                        degraded=True,
                    )
            else:
                errors = [recovery_errors[idx] for idx in sorted(missing) if idx in recovery_errors]
                self._raise_incomplete(keys, missing, "LLM_TRANSLATION_INCOMPLETE", errors)

        return decisions
