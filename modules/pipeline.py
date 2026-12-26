"""Main pipeline orchestrator for ASMR dubbing."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import tempfile
import time
from typing import Any, Optional

from .asr import artifacts as asr_artifacts
from .asr.calibration import AsrCalibrationInput, AsrCalibrationStage, write_calibration_audit
from .asr.stage import AsrStage, AsrStageInput, resolve_post_detect_references
from .audio.preprocessing import create_audio_preprocessor
from . import detect as detect_mod
from .detect import (
    DetectConfig,
    detect_cache_signature,
    detect_eligible,
    validate_detect_selection,
)
from .detect.atom_detectors import atom_detector_for_backend
from .detect.contracts import DetectStageInput
from .error import ExportError, PipelineError, TtsError, descriptor, run_required_stage as _required_stage, unexpected_error
from .ffmpeg import get_audio_duration
from .io import intermediate_dir
from .llm import LLMConfig, is_configured
from .llm.contracts import ReferenceSpan
from .llm.factory import create_capabilities
from .pipeline_logger import print_progress
from .pool_manager import PoolConfig
from .proofreading import resolve_proofreading
from .storage import delete_document, initialize_project, read_text, save_text
from . import subtitle_processing
from .subtitle_processing import SubtitleStageInput
from .subtitles.artifacts import (
    save_imported_subtitles,
    save_subtitle_source,
    write_optimized_subtitles,
    write_parsed_vtt_snapshot,
)
from .subtitles import final_export
from .subtitles.final_export import FinalSubtitleError
from .task_cache import cache_key, file_digest, public_settings
from .tts.artifact_check import run_tts_artifact_check
from .tts.batch_engine import generate_tts
from .tts.references import extract_tts_references, supports_parent_reference, write_reference_profile
from .vad.factory import resolve_vad_config
from .vad.models import SpeechRegion
from .vtt_parser import VTTBlock, parse_vtt


@dataclass(frozen=True)
class TtsStageConfig:
    """Configuration for standalone per-segment TTS synthesis (no audio mixdown)."""

    tts_backend: str = "edge-tts"
    tts_backend_kwargs: dict[str, Any] | None = None
    tts_rate: str = "+0%"
    tts_pitch: str = "+0Hz"
    tts_max_concurrent: int = 0
    tts_check_artifact: bool = True


@dataclass(frozen=True)
class PipelineConfig:
    """Explicit stage-grouped configuration for a single AI/NLP/TTS pipeline execution."""

    vad_cfg: dict[str, Any]
    detect_config: DetectConfig
    detect_enabled: bool | None
    tts: TtsStageConfig
    pool: PoolConfig
    asr_backend: str = "fish-asr"
    asr_kwargs: dict[str, Any] | None = None
    asr_max_concurrent: int = 3
    asr_references: tuple[dict[str, Any], ...] = ()
    llm_kwargs: dict[str, Any] | None = None
    script_path: str | None = None
    uvr_enabled: bool = False
    uvr_endpoint: str = "http://127.0.0.1:8008"
    cache_dir: str | None = None
    artifacts_dir: str | None = None
    stop_after_subtitles: bool = False
    resume_blocks: tuple[dict[str, Any], ...] | None = None


def _run_subtitles_only_export(
    *,
    blocks: list[VTTBlock],
    output_dir: str,
    speakers: set[str],
    detect_summary: Any,
    proofreading_warnings: list[str],
    proof_active: bool,
    start_time: float,
) -> dict[str, Any]:
    print_progress("subtitle.export", "正在生成最终字幕", 0, 1)
    try:
        cues = _required_stage("SUBTITLE_FINAL_EMPTY", final_export.build_final_subtitles, blocks, include_skipped=True)
        final_vtt = _required_stage("OUTPUT_WRITE_DENIED", final_export.write_final_vtt, cues, output_dir)
        cue_count = len(cues)
    except (FinalSubtitleError, PipelineError) as exc:
        if not proof_active or (
            getattr(getattr(exc, "descriptor", None), "code", None) != "SUBTITLE_FINAL_EMPTY"
            and not isinstance(exc, FinalSubtitleError)
        ):
            raise
        initialize_project(output_dir)
        final_vtt = save_text(os.path.join(output_dir, "llm_subtitles", "final.vtt"), "WEBVTT\n", encoding="utf-8")
        cue_count = 0
        msg = "所有片段均未产出有效字幕文本，已导出空字幕文件并记录日志"
        print(f"       [proofreading-warn] {msg}")
        proofreading_warnings.append(msg)
    final_vtt_text = read_text(final_vtt)
    serialized_blocks = [asr_artifacts.serialize_subtitle_block(b) for b in blocks]
    print_progress("subtitle.export", "正在生成最终字幕", 1, 1)
    elapsed = time.time() - start_time
    if proofreading_warnings:
        print(f"       [proofreading-summary] 任务已完成，共记录 {len(proofreading_warnings)} 条降级/告警提示：")
        for w in proofreading_warnings:
            print(f"         - {w}")
    print(f"       [subtitle.export] {cue_count} cues → {final_vtt}")
    print(f"  Pipeline complete!\n  Subtitle: {final_vtt}\n  Time: {elapsed:.1f} seconds")
    return {
        "output_mode": "subtitles-only",
        "final_vtt": final_vtt,
        "final_vtt_text": final_vtt_text,
        "num_segments": 0,
        "speakers": list(speakers),
        "elapsed_seconds": elapsed,
        "blocks": serialized_blocks,
        "segments": [],
        "detect_summary": detect_summary,
        "vad_realignment_summary": detect_summary,
        "warnings": list(proofreading_warnings),
    }


def run_pipeline_with_config(
    audio_path: str,
    vtt_path: Optional[str],
    output_dir: str,
    config: PipelineConfig,
) -> dict[str, Any]:
    """Orchestrate preprocessing, ASR/VTT, detection, LLM subtitles, audio dubbing, and export."""
    resuming = config.resume_blocks is not None
    proof = None if resuming else resolve_proofreading(
        output_dir,
        vtt_path,
        config.asr_backend,
        config.asr_kwargs,
        list(config.asr_references),
        config.llm_kwargs,
        script_path=config.script_path,
    )
    detect_enabled = False if resuming else detect_eligible(
        config.detect_enabled,
        vtt_path,
        config.asr_backend,
        (config.asr_kwargs or {}).get("output_language", (config.asr_kwargs or {}).get("language", "ja")),
        sentence_aligner=config.detect_config.aligner,
    )
    detect_config = (
        validate_detect_selection(config.detect_config, config.asr_backend)
        if detect_enabled
        else config.detect_config
    )
    detect_stage = None
    detect_summary = None

    output_dir = os.path.abspath(output_dir)
    os.makedirs(output_dir, exist_ok=True)
    # Invalidate any stale final subtitle before running so failed runs never leave exportable artifacts.
    delete_document(os.path.join(output_dir, "llm_subtitles", "final.vtt"))
    cache_dir = os.path.abspath(config.cache_dir) if config.cache_dir else None
    artifacts_dir = os.path.abspath(config.artifacts_dir) if config.artifacts_dir else None
    start_time = time.time()

    s = 0
    step_times: list[tuple[str, float]] = []
    total = 1 if (config.tts.tts_backend == "subtitles-only" or config.stop_after_subtitles) else 2

    def ps(msg: str) -> None:
        nonlocal s
        s += 1
        if step_times:
            step_times[-1] = (step_times[-1][0], time.time() - step_times[-1][1])
        print(f"\n[{s}/{total}] {msg}")
        step_times.append((msg, time.time()))

    try:
        with tempfile.TemporaryDirectory(prefix="asmr_scratch_") as scratch_dir:
            stage_artifacts_dir = artifacts_dir or scratch_dir
            print("=" * 60)
            print("  ASMR Dubbing Pipeline")
            print(f"  Resources: {config.pool}")
            print("=" * 60)

            ps("Resuming reviewed subtitles..." if resuming else "Preparing subtitles (VTT / ASR)...")
            asr_output_language = None
            asr_preserve_timeline = False
            proofreading_warnings: list[str] = []
            raw_ref_run = None
            primary_degraded = False
            cached_coarse_slices: tuple[SpeechRegion, ...] = ()

            preparation = create_audio_preprocessor(
                "uvr" if config.uvr_enabled and not vtt_path else "original",
                **(
                    {
                        "endpoint": config.uvr_endpoint,
                        "cache_dir": cache_dir,
                        "artifacts_dir": artifacts_dir,
                    }
                    if config.uvr_enabled and not vtt_path
                    else {}
                ),
            )
            if config.uvr_enabled and not vtt_path:
                print_progress("prepare", "正在进行人声分离", 0, 1)
            analysis_audio = _required_stage("AUDIO_DSP_FAILED", preparation.prepare, audio_path, Path(stage_artifacts_dir))
            if config.uvr_enabled and not vtt_path:
                print_progress("prepare", "正在进行人声分离", 1, 1)

            enhance_stats = None
            if resuming:
                blocks = asr_artifacts.deserialize_subtitle_blocks(list(config.resume_blocks or ()))
                speakers = set(b.speaker for b in blocks if b.speaker)
                print(f"       [review-resume] 使用已核对的 {len(blocks)} 条字幕继续后续流程")
                if not blocks:
                    if config.tts.tts_backend == "subtitles-only":
                        raise ExportError(descriptor("SUBTITLE_FINAL_EMPTY"))
                    raise ValueError("没有可用于配音的字幕块（核对结果为空）。")
            else:
                llm_calibration_cfg: LLMConfig | None = None
                if config.llm_kwargs:
                    candidate_llm_cfg = LLMConfig(**config.llm_kwargs)
                    if is_configured(candidate_llm_cfg) and candidate_llm_cfg.translate_enabled:
                        llm_calibration_cfg = candidate_llm_cfg
                llm_calibration_active = llm_calibration_cfg is not None

                asr_cache_key = None
                if not vtt_path and os.path.isfile(audio_path):
                    vad_cache_cfg = {k: v for k, v in config.vad_cfg.items() if k != "worker_root"}
                    asr_cache_key = cache_key({
                        "stage_contract_version": 10,
                        "asr_calibration_llm": llm_calibration_active,
                        "analysis_audio": analysis_audio.identity,
                        "audio": file_digest(audio_path),
                        "backend": config.asr_backend,
                        "settings": public_settings(config.asr_kwargs),
                        "detect": detect_cache_signature(detect_config) if detect_enabled else None,
                        "vad": vad_cache_cfg,
                    })

                cached_asr = (
                    asr_artifacts.load_cached_asr_with_meta(
                        stage_artifacts_dir,
                        config.asr_kwargs,
                        asr_cache_key,
                        cache_dir=cache_dir,
                    )
                    if not vtt_path
                    else None
                )
                if cached_asr is not None:
                    print_progress("asr", "正在恢复字幕缓存", 0, 1)
                    blocks, asr_output_language, cached_asr_path, cached_metadata = cached_asr
                    if asr_cache_key:
                        asr_preserve_timeline = cached_metadata.get("preserve_source_timeline") is True
                        detect_summary = cached_metadata.get("detect_summary")
                        raw_coarse = cached_metadata.get("coarse_slices")
                        if isinstance(raw_coarse, list):
                            cached_coarse_slices = tuple(
                                SpeechRegion(
                                    start=float(item["start"]),
                                    end=float(item["end"]),
                                    speech_start_ms=item.get("speech_start_ms"),
                                    speech_end_ms=item.get("speech_end_ms"),
                                )
                                for item in raw_coarse
                                if isinstance(item, dict) and "start" in item and "end" in item
                            )
                    print(f"       [cached-asr] 复用 {len(blocks)} 个字幕块: {cached_asr_path}")
                    print_progress("asr", "正在恢复字幕缓存", 1, 1)
                elif vtt_path:
                    print_progress("parsing", "正在解析字幕", 0, 1)
                    if artifacts_dir:
                        _required_stage("OUTPUT_WRITE_DENIED", save_subtitle_source, artifacts_dir, vtt_path)
                    blocks = parse_vtt(vtt_path)
                    if artifacts_dir:
                        _required_stage("OUTPUT_WRITE_DENIED", save_imported_subtitles, artifacts_dir, blocks)
                    print(f"       Found {len(blocks)} subtitle blocks")
                    print_progress("parsing", "正在解析字幕", 1, 1)
                else:
                    if detect_enabled:
                        detect_stage = detect_mod.create_detect_stage(detect_config, analysis_audio.path)
                    asr_res = AsrStage().run(AsrStageInput(
                        audio_path=analysis_audio.path,
                        output_dir=stage_artifacts_dir,
                        asr_backend=config.asr_backend,
                        asr_kwargs=dict(config.asr_kwargs or {}),
                        vad_cfg=config.vad_cfg,
                        with_vad_lineage=bool(detect_enabled),
                        max_concurrent=config.asr_max_concurrent,
                        proofreading_enabled=bool(proof),
                        proofreading_engines=proof.engines if proof else (),
                        cache_dir=cache_dir,
                        artifacts_dir=artifacts_dir,
                    ))
                    blocks = list(asr_res.blocks)
                    asr_output_language = asr_res.language
                    asr_preserve_timeline = asr_res.preserve_source_timeline
                    final_slices = asr_res.final_slices
                    primary_degraded = asr_res.primary_degraded
                    raw_ref_run = asr_res.raw_ref_run
                    proofreading_warnings.extend(asr_res.warnings)

                    if asr_output_language == "ja" and blocks:
                        cal_caps = (
                            create_capabilities(llm_calibration_cfg, cache_dir=cache_dir)
                            if llm_calibration_cfg is not None
                            else None
                        )
                        cal_res = AsrCalibrationStage(
                            llm_detect=cal_caps.asr_detect if cal_caps else None,
                            boundary_analyzer=cal_caps.asr_boundary if cal_caps else None,
                            resolver=cal_caps.asr_resolve if cal_caps else None,
                            summarizer=cal_caps.summary if cal_caps else None,
                        ).run(AsrCalibrationInput(
                            audio_path=analysis_audio.path,
                            blocks=tuple(blocks),
                            asr_backend=config.asr_backend,
                            asr_kwargs=dict(config.asr_kwargs or {}),
                            language=asr_output_language,
                        ))
                        blocks = list(cal_res.blocks)
                        proofreading_warnings.extend(cal_res.warnings)
                        if cal_res.stats.flagged > 0:
                            st = cal_res.stats
                            print(
                                f"       [asr-calibrate] 检出 {st.flagged} 段异常："
                                f"重试恢复 {st.recovered_retry2}，扩窗恢复 {st.recovered_retry3}，"
                                f"LLM 裁决保留 {st.resolved_keep}，移除纯噪 {st.removed_noise}"
                            )
                        if artifacts_dir and cal_res.audit_records:
                            try:
                                write_calibration_audit(artifacts_dir, cal_res)
                            except Exception as exc:
                                print(f"       [warn] ASR 校准审计写入失败: {exc}")

                    if (
                        asr_output_language == "ja"
                        and detect_stage is not None
                        and any(not getattr(b, "skip_tts", False) and (b.text or "").strip() for b in blocks)
                    ):
                        try:
                            print_progress("asr.detect", "正在优化断句与时间轴", 0, 1)
                            detected = detect_stage.run(DetectStageInput(tuple(blocks)), stage_artifacts_dir)
                            blocks = list(detected.blocks)
                            detect_summary = detected.summary
                            if artifacts_dir:
                                asr_artifacts.write_asr_subtitles(artifacts_dir, blocks, "detected.vtt")
                            print_progress("asr.detect", "正在优化断句与时间轴", 1, 1)
                        except Exception as exc:
                            if not proof:
                                raise
                            primary_degraded = True
                            msg = f"句界检测异常，已回退使用粗切片时间轴: {exc}"
                            print(f"       [detect-warn] {msg}")
                            proofreading_warnings.append(msg)

                    if asr_output_language == "zh":
                        if detect_enabled:
                            print("       [detect] ASR 已直出中文，没有日语原文，跳过日语句界检测")
                        print("       [asr] 海南鸡已直出中文，跳过总结和翻译")
                    elif asr_output_language != "ja":
                        raise ValueError(f"ASR 返回了不支持的语言：{asr_output_language}")

                    if asr_cache_key and not primary_degraded:
                        asr_preserve_timeline = asr_preserve_timeline or detect_stage is not None
                        filename = "detected.vtt" if (asr_output_language == "ja" and detect_stage is not None) else "raw.vtt"
                        asr_artifacts.save_cached_asr(
                            stage_artifacts_dir,
                            asr_cache_key,
                            filename=filename,
                            preserve_source_timeline=asr_preserve_timeline,
                            detect_summary=detect_summary,
                            coarse_slices=final_slices,
                            blocks=blocks,
                            cache_dir=cache_dir,
                        )

                ref_result = resolve_post_detect_references(
                    output_dir=stage_artifacts_dir,
                    audio_path=analysis_audio.path,
                    asr_backend=config.asr_backend,
                    blocks=blocks,
                    engines=proof.engines if proof else (),
                    max_concurrent=config.asr_max_concurrent,
                    raw_ref_run=raw_ref_run,
                    cached_coarse_slices=cached_coarse_slices,
                    warnings=proofreading_warnings,
                    cache_dir=cache_dir,
                    artifacts_dir=artifacts_dir,
                )
                reference_spans = tuple(
                    ReferenceSpan(s.backend, s.start_ms, s.end_ms, s.text)
                    for s in ref_result.coarse_spans
                )
                speakers = set(b.speaker for b in blocks if b.speaker)
                if speakers:
                    print(f"       Detected speakers: {', '.join(speakers)}")

                if config.llm_kwargs:
                    subtitle_result = subtitle_processing.create_subtitle_stage(
                        dict(config.llm_kwargs),
                        cache_dir,
                        artifacts_dir=artifacts_dir,
                    ).run(
                        SubtitleStageInput(
                            tuple(blocks),
                            source="subtitles" if vtt_path or asr_output_language == "zh" else "asr",
                            preserve_source_timeline=detect_stage is not None or asr_preserve_timeline,
                            transcripts=ref_result.transcripts,
                            script_lines=proof.lines if proof else (),
                            reference_spans=reference_spans,
                            fail_open=bool(proof),
                        )
                    )
                    blocks = list(subtitle_result.blocks)
                    enhance_stats = subtitle_result.stats
                    proofreading_warnings.extend(subtitle_result.warnings)

                if not blocks:
                    if proof:
                        try:
                            fallback_dur_ms = max(1000, int(get_audio_duration(audio_path) * 1000))
                        except Exception:
                            fallback_dur_ms = 1000
                        msg = "校对与翻译后没有可配音字幕，已生成原声占位继续完成流程"
                        print(f"       [proofreading-warn] {msg}")
                        proofreading_warnings.append(msg)
                        blocks = [VTTBlock(0, 0, fallback_dur_ms, "", skip_tts=True, source_text="")]
                    elif config.tts.tts_backend == "subtitles-only":
                        raise ExportError(descriptor("SUBTITLE_FINAL_EMPTY"))
                    else:
                        raise ValueError("没有可用于配音的字幕块（字幕为空，或全部片段已按翻译 Prompt 决策删除/未能翻译）。")

                if config.stop_after_subtitles:
                    serialized_blocks = [asr_artifacts.serialize_subtitle_block(b) for b in blocks]
                    print_progress("review", "字幕翻译完成，等待手动核对", 1, 1)
                    elapsed = time.time() - start_time
                    if proofreading_warnings:
                        print(f"       [proofreading-summary] 任务已完成，共记录 {len(proofreading_warnings)} 条降级/告警提示：")
                        for w in proofreading_warnings:
                            print(f"         - {w}")
                    print(f"  Subtitle review checkpoint ready! Blocks: {len(serialized_blocks)}\n  Time: {elapsed:.1f} seconds")
                    return {
                        "output_mode": "awaiting-review",
                        "num_segments": 0,
                        "speakers": list(speakers),
                        "elapsed_seconds": elapsed,
                        "blocks": serialized_blocks,
                        "segments": [],
                        "detect_summary": detect_summary,
                        "vad_realignment_summary": detect_summary,
                        "warnings": list(proofreading_warnings),
                    }

            if config.tts.tts_backend == "subtitles-only":
                return _run_subtitles_only_export(
                    blocks=blocks,
                    output_dir=output_dir,
                    speakers=speakers,
                    detect_summary=detect_summary,
                    proofreading_warnings=proofreading_warnings,
                    proof_active=bool(proof),
                    start_time=start_time,
                )

            serialized_blocks = [asr_artifacts.serialize_subtitle_block(b) for b in blocks]
            if artifacts_dir:
                _required_stage(
                    "OUTPUT_WRITE_DENIED",
                    write_parsed_vtt_snapshot,
                    artifacts_dir,
                    serialized_blocks,
                )
                if enhance_stats and enhance_stats.get("enabled") and (
                    enhance_stats.get("rewritten", 0) > 0
                    or enhance_stats.get("translated", 0) > 0
                    or enhance_stats.get("deleted", 0) > 0
                ):
                    try:
                        opt_path = write_optimized_subtitles(artifacts_dir, blocks)
                        print(f"       [llm] 优化字幕已导出: {opt_path}")
                    except Exception as e:
                        print(f"       [warn] 优化字幕导出失败，已跳过: {e}")

            ps(f"Synthesizing TTS for {len(blocks)} segments...")
            work_dir = intermediate_dir(output_dir, "chunk_0")
            os.makedirs(work_dir, exist_ok=True)
            print_progress("tts", "正在提取参考片段", 0, 1)
            segments = _required_stage(
                "AUDIO_SPLIT_FAILED",
                extract_tts_references,
                audio_path,
                blocks,
                os.path.join(work_dir, "01_segments"),
                reference_audio_path=analysis_audio.path,
                include_asr_blocks=supports_parent_reference(config.tts.tts_backend, config.tts.tts_backend_kwargs),
            )
            reference_profile = None
            if os.path.isfile(analysis_audio.path):
                reference_profile = {
                    "policy": 1,
                    "source_path": audio_path,
                    "reference_path": analysis_audio.path,
                    "analysis_identity": analysis_audio.identity,
                    "reference_sha256": file_digest(analysis_audio.path),
                    "processed": Path(audio_path).resolve() != Path(analysis_audio.path).resolve(),
                }
                if artifacts_dir:
                    _required_stage(
                        "OUTPUT_WRITE_DENIED",
                        write_reference_profile,
                        artifacts_dir,
                        audio_path,
                        analysis_audio.path,
                        analysis_audio.identity,
                    )

            def _tts_progress(done: int, total_count: int) -> None:
                print_progress("tts", "正在生成翻译片段", done, total_count)

            segments = generate_tts(
                segments,
                os.path.join(work_dir, "02_tts"),
                rate=config.tts.tts_rate,
                pitch=config.tts.tts_pitch,
                max_concurrent=config.tts.tts_max_concurrent,
                backend=config.tts.tts_backend,
                backend_kwargs=config.tts.tts_backend_kwargs,
                progress_callback=_tts_progress,
                cache_dir=cache_dir,
                artifacts_dir=artifacts_dir,
            )
            missing = [
                seg["index"] for seg in segments
                if not seg.get("tts_file") and not seg.get("skip_tts")
            ]
            if missing:
                raise TtsError(descriptor("TTS_OUTPUT_INVALID"), detail=f"missing segments: {missing}")

            if config.tts.tts_check_artifact:
                segments = _required_stage(
                    "AUDIO_DSP_FAILED",
                    run_tts_artifact_check,
                    segments,
                    os.path.join(work_dir, "02_tts"),
                    backend=config.tts.tts_backend,
                    backend_kwargs=config.tts.tts_backend_kwargs,
                    rate=config.tts.tts_rate,
                    pitch=config.tts.tts_pitch,
                    max_workers=max(1, config.pool.build_workers or 4),
                    cache_dir=cache_dir,
                    artifacts_dir=artifacts_dir,
                )

            step_times[-1] = (step_times[-1][0], time.time() - step_times[-1][1])
            elapsed = time.time() - start_time
            serialized_segments = [
                {
                    "index": int(seg["index"]),
                    "segmentId": str(seg.get("segment_id", seg["index"])),
                    "startMs": int(seg["start_ms"]),
                    "endMs": int(seg["end_ms"]),
                    "speaker": seg.get("speaker"),
                    "text": str(seg.get("text") or ""),
                    "sourceText": str(seg.get("source_text") or ""),
                    "skipTts": bool(seg.get("skip_tts", False)),
                    "ttsFile": seg.get("tts_file"),
                    "speechFile": seg.get("speech_file"),
                }
                for seg in segments
            ]
            print(f"\n{'=' * 60}\n  AI & TTS stage complete!\n  Segments: {len(serialized_segments)}")
            print(f"  Time:     {elapsed:.1f} seconds\n{'=' * 60}")
            if proofreading_warnings:
                print(f"       [proofreading-summary] 任务已完成，共记录 {len(proofreading_warnings)} 条降级/告警提示：")
                for w in proofreading_warnings:
                    print(f"         - {w}")

            return {
                "output_mode": "tts-segments",
                "num_segments": len(serialized_segments),
                "speakers": list(speakers),
                "elapsed_seconds": elapsed,
                "blocks": serialized_blocks,
                "segments": serialized_segments,
                "reference_profile": reference_profile,
                "detect_summary": detect_summary,
                "vad_realignment_summary": detect_summary,
                "warnings": list(proofreading_warnings),
            }
    except Exception as raw_error:
        import traceback
        error = unexpected_error(raw_error)
        print(f"\n!!! Pipeline failed:\n{traceback.format_exc()}")
        raise error


def run_pipeline(
    audio_path: str,
    vtt_path: str,
    output_dir: str,
    tts_rate: str = "+0%",
    tts_pitch: str = "+0Hz",
    tts_backend: str = "edge-tts",
    tts_backend_kwargs: Optional[dict] = None,
    tts_max_concurrent: int = 0,
    tts_check_artifact: bool = True,
    llm_kwargs: Optional[dict] = None,
    asr_kwargs: Optional[dict] = None,
    asr_backend: str = "fish-asr",
    asr_max_concurrent: int = 3,
    vad_enabled: bool = True,
    vad_max_end_silence_time: int = 1500,
    vad_max_single_segment_time: int = 60000,
    vad_min_sec: float = 0.3,
    vad_target_min_sec: float = 5.0,
    vad_target_max_sec: float = 25.0,
    vad_max_sec: float = 25.0,
    vad_max_merge_gap_sec: float = 2.0,
    vad_split_window_sec: float = 20.0,
    vad_split_overlap_sec: float = 4.0,
    vad_sentence_realignment_beta: bool = False,
    sentence_aligner: str = "joint-vad",
    qwen_align_endpoint: str = "http://127.0.0.1:8007",
    vad_backend: str = "fsmn-vad",
    vad_endpoint: str = "http://127.0.0.1:8006",
    vad_threshold: float = 0.5,
    vad_worker_root: str | None = None,
    sentence_detector: str = "mecab-japanese",
    detect_enabled: Optional[bool] = None,
    asr_boost_enabled: bool = True,
    moss_recalibrate: bool = False,
    uvr_enabled: bool = False,
    uvr_endpoint: str = "http://127.0.0.1:8008",
    asr_references: list[dict] | None = None,
    script_path: str | None = None,
    cache_dir: str | None = None,
    artifacts_dir: str | None = None,
    stop_after_subtitles: bool = False,
    resume_blocks: list[dict[str, Any]] | None = None,
) -> dict:
    """Build ``PipelineConfig`` and invoke ``run_pipeline_with_config``."""
    if not 0 < vad_threshold < 1:
        raise ValueError("VAD threshold must be between 0 and 1")
    pool_cfg = PoolConfig(
        tts_concurrency=tts_max_concurrent,
        tts_backend=tts_backend,
    )
    vad_cfg = resolve_vad_config({
        "enabled": vad_enabled,
        "backend": vad_backend,
        "endpoint": vad_endpoint,
        "threshold": vad_threshold,
        **({"worker_root": vad_worker_root} if vad_worker_root else {}),
        "max_end_silence_time": vad_max_end_silence_time,
        "max_single_segment_time": vad_max_single_segment_time,
        "min_sec": vad_min_sec,
        "target_min_sec": vad_target_min_sec,
        "target_max_sec": vad_target_max_sec,
        "max_sec": vad_max_sec,
        "max_merge_gap_sec": vad_max_merge_gap_sec,
        "split_window_sec": vad_split_window_sec,
        "split_overlap_sec": vad_split_overlap_sec,
    })
    detect_config = DetectConfig(
        aligner=sentence_aligner,
        qwen_endpoint=qwen_align_endpoint,
        atom_detector=atom_detector_for_backend(vad_backend),
        vad_endpoint=vad_endpoint,
        vad_threshold=vad_threshold,
        vad_worker_root=vad_worker_root,
        sentence_detector=sentence_detector,
        moss_recalibrate=moss_recalibrate,
        moss_endpoint=(asr_kwargs or {}).get("endpoint"),
        asr_backend=asr_backend,
        asr_boost_enabled=asr_boost_enabled,
    )
    tts_cfg = TtsStageConfig(
        tts_backend=tts_backend,
        tts_backend_kwargs=tts_backend_kwargs,
        tts_rate=tts_rate,
        tts_pitch=tts_pitch,
        tts_max_concurrent=pool_cfg.tts_concurrency,
        tts_check_artifact=tts_check_artifact,
    )
    resolved_detect = vad_sentence_realignment_beta if detect_enabled is None else detect_enabled
    return run_pipeline_with_config(
        audio_path,
        vtt_path,
        output_dir,
        PipelineConfig(
            vad_cfg=vad_cfg,
            detect_config=detect_config,
            detect_enabled=resolved_detect,
            tts=tts_cfg,
            pool=pool_cfg,
            asr_backend=asr_backend,
            asr_kwargs=asr_kwargs,
            asr_max_concurrent=asr_max_concurrent,
            asr_references=tuple(asr_references or ()),
            llm_kwargs=llm_kwargs,
            script_path=script_path,
            uvr_enabled=uvr_enabled,
            uvr_endpoint=uvr_endpoint,
            cache_dir=cache_dir,
            artifacts_dir=artifacts_dir,
            stop_after_subtitles=stop_after_subtitles,
            resume_blocks=tuple(resume_blocks) if resume_blocks is not None else None,
        ),
    )
