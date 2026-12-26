"""ASR stage orchestrator: VAD slicing, unified document transcription, and coarse references."""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import tempfile
import threading
from typing import Any, Optional

from ..error import ASRError, VadError, descriptor
from ..pipeline_logger import print_progress
from ..vad.models import SpeechRegion
from ..vad import stage as vad_stage
from ..vad.timeline import speech_bounds_ms
from ..vtt_parser import VTTBlock
from .artifacts import write_asr_subtitles
from .base import DocumentASRAdapter
from .document_artifacts import write_document_artifacts
from .no_speech import ASRNoSpeechError
from .references import (
    LOCAL_GPU_BACKENDS,
    ParallelReferenceStage,
    RawReferenceRun,
    ReferenceEngine,
    ReferenceInput,
    ReferenceStageResult,
    create_reference_stage,
    project_reference_results,
    promote_fallback_blocks,
    write_reference_audit,
)
from .segmentation import extraction
from .sliced_document_adapter import SlicedDocumentASRAdapter, create_document_asr


@dataclass(frozen=True)
class AsrStageInput:
    audio_path: str
    output_dir: str
    asr_backend: str
    asr_kwargs: dict[str, Any]
    vad_cfg: dict[str, Any]
    with_vad_lineage: bool = False
    max_concurrent: int = 3
    proofreading_enabled: bool = False
    proofreading_engines: tuple[ReferenceEngine, ...] = ()
    cache_dir: str | None = None
    artifacts_dir: str | None = None


@dataclass(frozen=True)
class AsrStageResult:
    blocks: tuple[VTTBlock, ...]
    language: str
    preserve_source_timeline: bool
    final_slices: tuple[SpeechRegion, ...]
    primary_degraded: bool
    raw_ref_run: RawReferenceRun | None
    warnings: tuple[str, ...]


class AsrStage:
    """Run primary ASR and optional parallel reference ASR behind one contract."""

    def run(self, stage_input: AsrStageInput) -> AsrStageResult:
        if not stage_input.asr_kwargs:
            raise ValueError("未提供字幕文件且未配置 ASR 参数（--asr-kwargs），无法继续。")

        print_progress("asr", "正在生成字幕", 0, 1)
        warnings: list[str] = []
        primary_degraded = False
        raw_ref_run: RawReferenceRun | None = None
        preserve_source_timeline = False
        proofreading_active = stage_input.proofreading_enabled or bool(stage_input.proofreading_engines)
        ref_stage: ParallelReferenceStage | None = (
            create_reference_stage(
                stage_input.proofreading_engines,
                stage_input.output_dir,
                stage_input.max_concurrent,
                cache_dir=stage_input.cache_dir,
            )
            if stage_input.proofreading_engines
            else None
        )

        adapter: DocumentASRAdapter = create_document_asr(
            stage_input.asr_backend,
            stage_input.asr_kwargs,
            output_dir=stage_input.output_dir,
            max_workers=stage_input.max_concurrent,
            fault_tolerant=proofreading_active,
            cache_dir=stage_input.cache_dir,
            artifacts_dir=stage_input.artifacts_dir,
        )
        is_sliced = isinstance(adapter, SlicedDocumentASRAdapter)
        needs_project_vad = adapter.uses_project_vad()

        if needs_project_vad:
            if stage_input.with_vad_lineage:
                final_slices, _ = vad_stage.run_analysis_stage(
                    stage_input.audio_path, stage_input.vad_cfg, stage_input.output_dir
                )
            else:
                final_slices = vad_stage.run_vad_stage(
                    stage_input.audio_path, stage_input.vad_cfg, stage_input.output_dir
                )
        else:
            final_slices = []

        if needs_project_vad and not final_slices:
            raise VadError(descriptor("VAD_NO_SPEECH"))

        parallel_refs_active = bool(
            ref_stage is not None and needs_project_vad and final_slices
        )
        local_gpu_lock = threading.Lock()
        shared_chunks = None
        temp_shared_dir: tempfile.TemporaryDirectory | None = None
        if parallel_refs_active and (
            is_sliced
            or any(e.backend not in LOCAL_GPU_BACKENDS for e in stage_input.proofreading_engines)
        ):
            try:
                temp_shared_dir = tempfile.TemporaryDirectory(prefix="asmr_asr_shared_")
                print_progress("asr.extract", "正在提取音频切片", 0, 1)
                shared_chunks = extraction.extract_ranges(
                    stage_input.audio_path,
                    [(r.start, r.end) for r in final_slices],
                    temp_shared_dir.name,
                    sample_rate=16000,
                    channels=1,
                    max_workers=8,
                )
                print_progress("asr.extract", "正在提取音频切片", 1, 1)
            except Exception:
                shared_chunks = None
                if temp_shared_dir is not None:
                    temp_shared_dir.cleanup()
                    temp_shared_dir = None

        if is_sliced and shared_chunks is not None:
            adapter.pre_extracted_chunks = shared_chunks

        primary_done = threading.Event() if parallel_refs_active else None
        ref_executor = ThreadPoolExecutor(max_workers=1) if parallel_refs_active else None
        ref_future = (
            ref_executor.submit(
                ref_stage.run_coarse,
                stage_input.audio_path,
                final_slices,
                pre_extracted_chunks=shared_chunks,
                local_gpu_lock=local_gpu_lock,
                progress_gate=primary_done,
            )
            if ref_executor is not None and ref_stage is not None
            else None
        )

        blocks: list[VTTBlock] = []
        language = "ja"
        try:
            gpu_locked = False
            if parallel_refs_active and stage_input.asr_backend in LOCAL_GPU_BACKENDS:
                local_gpu_lock.acquire()
                gpu_locked = True
            try:
                if is_sliced:
                    doc_result = adapter.transcribe_document_sync(stage_input.audio_path, final_slices)
                else:
                    doc_result = asyncio.run(adapter.transcribe_document(stage_input.audio_path, final_slices))
            except ASRNoSpeechError:
                blocks = []
                language = stage_input.asr_kwargs.get(
                    "output_language", stage_input.asr_kwargs.get("language", "ja")
                )
                print("       [asr] 整段音频未识别到文字，按空字幕继续")
            except Exception as exc:
                if not proofreading_active:
                    raise
                primary_degraded = True
                blocks = []
                language = "ja"
                msg = f"主 ASR 引擎 {stage_input.asr_backend} 失败，将尝试使用校对/台本降级继续: {exc}"
                print(f"       [asr-primary-warn] {msg}")
                warnings.append(msg)
            else:
                if not is_sliced and stage_input.artifacts_dir:
                    write_document_artifacts(doc_result, stage_input.artifacts_dir)
                blocks = list(doc_result.blocks)
                preserve_source_timeline = getattr(doc_result, "preserve_source_timeline", False) is True
                language = str(getattr(doc_result, "language", "ja") or "ja")
                issues = getattr(doc_result, "issues", ()) or ()
                if issues:
                    primary_degraded = True
                    for issue in issues:
                        warnings.append(
                            f"主 ASR {issue.get('backend', stage_input.asr_backend)} "
                            f"切片 {issue.get('segment', '?')} 失败: {issue.get('error', '')}"
                        )
                if not is_sliced:
                    print(
                        f"       [asr] 服务来源 {getattr(doc_result, 'source', stage_input.asr_backend)}，"
                        f"时间轴 {getattr(doc_result, 'timeline_source', 'model')}"
                    )
                    if not primary_degraded:
                        print_progress("asr.transcribe", "正在识别语音", 1, 1)
                print_progress("asr", "正在生成字幕", 1, 1)
            finally:
                if gpu_locked:
                    local_gpu_lock.release()
        finally:
            if ref_future is not None:
                if not ref_future.done():
                    print_progress("asr.reference", "正在校对语音", 0, 1)
                if primary_done is not None:
                    primary_done.set()
                try:
                    raw_ref_run = ref_future.result()
                except Exception as exc:
                    msg = f"校对 ASR 调度异常，已跳过: {exc}"
                    print(f"       [asr-ref-warn] {msg}")
                    warnings.append(msg)
                else:
                    print_progress("asr.reference", "语音校对完成", 1, 1)
            elif primary_done is not None:
                primary_done.set()
            if ref_executor is not None:
                ref_executor.shutdown(wait=True)
            if temp_shared_dir is not None:
                temp_shared_dir.cleanup()

        if proofreading_active and raw_ref_run is not None and final_slices:
            blocks, fallback_issues = promote_fallback_blocks(
                blocks, final_slices, raw_ref_run, stage_input.asr_backend
            )
            if fallback_issues:
                primary_degraded = True
                warnings.extend(issue.error for issue in fallback_issues)

        if proofreading_active and not blocks and final_slices:
            primary_degraded = True
            msg = "主 ASR 与校对 ASR 均未返回有效文本，已按原声占位继续"
            print(f"       [asr-warn] {msg}")
            warnings.append(msg)
            for region in final_slices:
                s_start, s_end = speech_bounds_ms(region)
                if s_end > s_start:
                    blocks.append(VTTBlock(
                        index=len(blocks),
                        start_ms=s_start,
                        end_ms=s_end,
                        text="",
                        skip_tts=True,
                        asr_slice=region.asr_slice,
                        source_text="",
                    ))

        print(f"       ASR 生成 {len(blocks)} 个字幕块")
        if stage_input.artifacts_dir:
            try:
                asr_vtt = write_asr_subtitles(stage_input.artifacts_dir, blocks)
                print(f"       [asr] 原始字幕已保存: {asr_vtt}")
            except Exception as e:
                print(f"       [warn] ASR 字幕保存失败: {e}")

        return AsrStageResult(
            blocks=tuple(blocks),
            language=language,
            preserve_source_timeline=preserve_source_timeline,
            final_slices=tuple(final_slices),
            primary_degraded=primary_degraded,
            raw_ref_run=raw_ref_run,
            warnings=tuple(warnings),
        )


def resolve_post_detect_references(
    *,
    output_dir: str,
    audio_path: str,
    asr_backend: str,
    blocks: list[VTTBlock] | tuple[VTTBlock, ...],
    engines: tuple[ReferenceEngine, ...],
    max_concurrent: int,
    raw_ref_run: RawReferenceRun | None,
    cached_coarse_slices: tuple[SpeechRegion, ...],
    warnings: list[str],
    cache_dir: str | None = None,
    artifacts_dir: str | None = None,
) -> ReferenceStageResult:
    """Project coarse reference ASR results onto final (possibly detected) blocks."""
    ref_result = ReferenceStageResult({})
    if not engines:
        return ref_result
    if raw_ref_run is not None:
        ref_result = project_reference_results(raw_ref_run, blocks, asr_backend)
        if artifacts_dir:
            write_reference_audit(
                artifacts_dir,
                ref_result,
                raw_ref_run.engine_stats,
                extra_warnings=warnings,
            )
    else:
        ref_stage = create_reference_stage(engines, output_dir, max_concurrent, cache_dir=cache_dir)
        try:
            ref_result = ref_stage.run(
                ReferenceInput(
                    audio_path,
                    asr_backend,
                    tuple(blocks),
                    coarse_slices=cached_coarse_slices,
                )
            )
            if artifacts_dir:
                write_reference_audit(
                    artifacts_dir,
                    ref_result,
                    ref_result.engine_stats,
                    extra_warnings=warnings,
                )
        except Exception as exc:
            msg = f"校对 ASR 阶段异常，已继续后续流程: {exc}"
            print(f"       [asr-ref-warn] {msg}")
            warnings.append(msg)
    for issue in ref_result.issues:
        if issue.scope != "primary_fallback":
            warnings.append(issue.error)
    return ref_result
