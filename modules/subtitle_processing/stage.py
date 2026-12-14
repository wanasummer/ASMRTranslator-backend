"""Subtitle transformation: copied blocks in, translated/polished blocks out."""
import asyncio
from copy import copy
from ..error import LLMError, PipelineError
from ..llm import LLMConfig, is_configured
from ..llm.contracts import Proofreading
from ..llm.factory import LLMCapabilities
from ..pipeline_logger import print_progress
from .artifacts import write_segment_decisions_audit
from .contracts import SubtitleStageInput, SubtitleStageResult
from .timeline import _build_sentence_blocks

class LLMSubtitleStage:
    def __init__(self, config: LLMConfig, capabilities: LLMCapabilities | None,
                 output_dir: str | None = None):
        self.cfg = config
        self.capabilities = capabilities
        self.output_dir = output_dir
        if capabilities is not None:
            self.summarizer = capabilities.summary
            self.translator = capabilities.translation
            self.polisher = capabilities.polish
            self.segment_optimizer = capabilities.segment_optimize

    def run(self, value: SubtitleStageInput) -> SubtitleStageResult:
        return asyncio.run(self.run_async(value))

    async def run_async(self, value: SubtitleStageInput) -> SubtitleStageResult:
        if value.source not in {'asr', 'subtitles'}:
            raise ValueError('Unknown subtitle source')
        blocks = [copy(block) for block in value.blocks]
        if not is_configured(self.cfg) or (value.source == 'subtitles' and not self.cfg.optimize_enabled):
            return SubtitleStageResult(tuple(blocks), {'enabled': False, 'translated': 0, 'rewritten': 0,
                'kept': len(blocks), 'deleted': 0, 'total': len(blocks), 'failed_batches': 0, 'summary_ok': False})
        if value.source == 'asr' and not self.cfg.translate_enabled:
            print("       [llm] 自动翻译未启用，保留日语原文并跳过翻译与中文润色")
            return SubtitleStageResult(tuple(blocks), {'enabled': False, 'translated': 0, 'rewritten': 0,
                'kept': len(blocks), 'deleted': 0, 'total': len(blocks), 'failed_batches': 0, 'summary_ok': False})
        if self.capabilities is None:
            raise ValueError('Configured subtitle stage requires LLM capabilities')
        if value.source == 'asr':
            has_proofreading = bool(value.transcripts or value.script_lines or value.reference_spans)
            proof = (
                Proofreading(
                    transcripts=value.transcripts,
                    lines=value.script_lines,
                    reference_spans=value.reference_spans,
                    allow_merge=True,
                    fail_open=value.fail_open or has_proofreading,
                )
                if has_proofreading
                else None
            )
            blocks, stats, warnings = await self._translate_asr(
                blocks,
                value.preserve_timeline,
                value.preserve_source_timeline or bool(proof),
                proof,
            )
            return SubtitleStageResult(tuple(blocks), stats, tuple(warnings))
        else:
            blocks, stats = await self._polish_existing(blocks)
            return SubtitleStageResult(tuple(blocks), stats)

    async def _summarize_with_fallback(self, blocks) -> tuple[str, LLMError | None]:
        try:
            summary = await self.summarizer.summarize(blocks)
            print("       [llm] 整体情节分析完成")
            print(f"       [llm-summary] 剧情摘要：{summary}")
            return summary, None
        except LLMError as error:
            print(f"       [llm-summary-failed] 摘要不可用，继续逐片处理: {error}")
            return "", error

    async def _polish_existing(self, blocks) -> tuple[list, dict]:
        """Run plot summary + one-step per-segment keep/delete/polish decisions."""
        print(f"       [llm] 大模型字幕优化已启用 ({self.cfg.provider}: {self.cfg.model})")
        print_progress("llm", "正在分析整体情节", 0, 1)
        summary, summary_error = await self._summarize_with_fallback(blocks)

        def _llm_progress(done: int, total: int) -> None:
            if total > 0:
                print_progress("llm", "正在优化字幕", done, total)

        try:
            decisions = await self.segment_optimizer.process(
                blocks,
                summary,
                source="subtitles",
                user_prompt=self.cfg.translation_prompt,
                allow_split=False,
                on_progress=_llm_progress,
            )
        except PipelineError:
            if summary_error:
                raise summary_error
            raise

        if self.output_dir:
            write_segment_decisions_audit(
                self.output_dir, blocks, decisions,
                source="subtitles", summary=summary, user_prompt=self.cfg.translation_prompt,
            )

        kept_blocks = []
        rewritten = 0
        deleted = 0
        for b in blocks:
            decision = decisions.get(b.index)
            if decision and decision.action == "delete":
                deleted += 1
                continue
            if decision and decision.action == "keep":
                new_text = "".join(decision.sentences)
                if new_text and new_text != b.text:
                    b.text = new_text
                    rewritten += 1
            kept_blocks.append(b)

        print(
            f"       [llm] 逐段决策完成：保留 {len(kept_blocks)} 段（改写 {rewritten} 段），"
            f"删除 {deleted} 段（不生成字幕与配音）"
        )
        return kept_blocks, {
            "enabled": True,
            "rewritten": rewritten,
            "kept": len(kept_blocks),
            "deleted": deleted,
            "total": len(kept_blocks),
            "failed_batches": 0,
            "summary_ok": summary_error is None,
        }

    async def _translate_asr(
        self,
        slice_blocks,
        preserve_timeline=False,
        preserve_source_timeline=False,
        proof: Proofreading | None = None,
    ):
        """Translate, optimize, and decide keep/delete per ASR segment in one pass."""
        print(f"       [llm] 大模型逐段翻译与优化已启用 ({self.cfg.provider}: {self.cfg.model})")
        translatable = [
            block for block in slice_blocks
            if not block.skip_tts and (block.text or "").strip()
        ]
        if not translatable:
            print("       [llm] 没有需要翻译的字幕，全部片段保留原声")
            blocks = _build_sentence_blocks(
                slice_blocks, {}, preserve_timeline, preserve_source_timeline
            )
            return blocks, {"enabled": True, "translated": 0,
                            "untranslated": 0, "rewritten": 0,
                            "kept": len(blocks), "deleted": 0,
                            "merged": 0, "degraded": 0,
                            "total": len(blocks), "failed_batches": 0,
                            "summary_ok": False}, []

        print_progress("llm", "正在分析整体情节", 0, 1)
        summary, summary_error = await self._summarize_with_fallback(translatable)
        warnings: list[str] = []
        if summary_error is not None:
            warnings.append(f"剧情摘要生成失败，已继续校对翻译: {summary_error}")

        progress_label = "正在校对与翻译" if proof is not None else "正在翻译与优化字幕"

        def _llm_progress(done: int, total: int) -> None:
            if total > 0:
                print_progress("llm", progress_label, done, total)

        try:
            process_kwargs: dict[str, object] = {
                "source": "asr",
                "user_prompt": self.cfg.translation_prompt,
                "allow_split": not preserve_source_timeline,
                "proof": proof,
                "on_progress": _llm_progress,
            }
            decisions = await self.segment_optimizer.process(
                translatable,
                summary,
                **process_kwargs,
            )
        except PipelineError as exc:
            if proof is not None and proof.fail_open:
                msg = f"大模型校对阶段异常，已保留原声继续: {exc}"
                print(f"       [llm-warn] {msg}")
                warnings.append(msg)
                decisions = {}
            else:
                if summary_error:
                    raise summary_error
                raise

        for idx in sorted(decisions):
            d = decisions[idx]
            if d.degraded:
                warnings.append(f"片段 {idx} 校对翻译降级保留原声 ({d.reason})")

        if self.output_dir:
            write_segment_decisions_audit(
                self.output_dir,
                translatable,
                decisions,
                source="asr",
                summary=summary,
                user_prompt=self.cfg.translation_prompt,
                transcripts=proof.transcripts if proof else None,
                reference_spans=proof.reference_spans if proof else (),
                warnings=warnings,
            )

        per_slice = {
            idx: list(decision.sentences)
            for idx, decision in decisions.items()
            if decision.action in ("keep", "merge") and not decision.degraded
        }
        merged_groups = {
            idx: decision.merged_indices
            for idx, decision in decisions.items()
            if decision.action == "merge" and len(decision.merged_indices) >= 2 and not decision.degraded
        }
        deleted_indices = {
            idx for idx, decision in decisions.items()
            if decision.action == "delete"
        }
        fallback_skip_indices = {
            idx for idx, decision in decisions.items()
            if decision.degraded
        } | (
            {block.index for block in translatable if block.index not in decisions}
            if proof is not None and proof.fail_open
            else set()
        )
        translated = sum(len(v) for v in per_slice.values())
        kept_slices = len(per_slice)
        deleted_slices = len(deleted_indices)
        merged_slices = len(merged_groups)
        degraded_slices = len(fallback_skip_indices)

        blocks = _build_sentence_blocks(
            slice_blocks,
            per_slice,
            preserve_timeline,
            preserve_source_timeline,
            deleted_indices=deleted_indices,
            merged_groups=merged_groups,
            fallback_skip_indices=fallback_skip_indices,
        )
        print(
            f"       [llm] 逐段决策完成：保留 {kept_slices} 个片段（{translated} 句，合并 {merged_slices} 组），"
            f"删除 {deleted_slices} 个片段，降级保留原声 {degraded_slices} 个片段"
        )
        return blocks, {
            "enabled": True,
            "translated": translated,
            "untranslated": degraded_slices,
            "rewritten": translated,
            "kept": kept_slices,
            "deleted": deleted_slices,
            "merged": merged_slices,
            "degraded": degraded_slices,
            "total": len(blocks),
            "failed_batches": 0,
            "summary_ok": summary_error is None,
        }, warnings
