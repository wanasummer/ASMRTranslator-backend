"""Audio dubbing and mixdown stage with unified strategy dispatch."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Protocol

from ..error import ExportError, TtsError, descriptor, run_required_stage
from ..ffmpeg import get_audio_duration
from ..io import intermediate_dir
from ..pipeline_logger import print_progress
from ..subtitle_timeline import SegmentPlacement
from ..tts.batch_engine import generate_tts
from ..tts.references import supports_parent_reference, write_reference_profile
from . import high_quality_export, metadata as audio_metadata, timeline_render
from .contracts import (
    AudioRenderConfig,
    AudioSegmentRecord,
    AudioStageInput,
    AudioStageResult,
    build_cue_specs,
)
from .handlers import build_tts_handler_chain
from .joiner import apply_follow_translation_cap, enforce_tts_budget, join_audio
from .loudness import align_tts_to_original
from .mode_builders import SegmentBuilder, create_segment_builder
from .splitter import split_audio


@dataclass(frozen=True)
class MixRenderOutput:
    output_wav: str
    placements: tuple[SegmentPlacement, ...]
    high_quality_recipe: str
    segments: list[dict[str, Any]]


class MixRenderStrategy(Protocol):
    """Strategy boundary unifying timeline and segmented mixdown rendering."""

    def render(
        self,
        segments: list[dict[str, Any]],
        stage_input: AudioStageInput,
    ) -> MixRenderOutput: ...


class TimelineMixStrategy:
    """Whole-timeline renderer used by overlay and dual listen modes."""

    def __init__(self, builder: SegmentBuilder, config: AudioRenderConfig) -> None:
        self._builder = builder
        self._config = config

    def render(
        self,
        segments: list[dict[str, Any]],
        stage_input: AudioStageInput,
    ) -> MixRenderOutput:
        listen_mode = getattr(self._builder, "listen_mode", "overlay") or "overlay"
        gap_ms = getattr(self._builder, "gap_ms", 200)
        final_output = os.path.join(stage_input.output_dir, "output.wav")
        joined = run_required_stage(
            "AUDIO_JOIN_FAILED",
            timeline_render.render_initial_timeline,
            segments,
            stage_input.output_dir,
            stage_input.audio_path,
            timeline_render.TimelineRenderConfig(
                min(1.25, self._config.follow_original_rate),
                self._config.tts_volume,
                listen_mode=listen_mode,
                gap_ms=gap_ms,
            ),
        )
        recipe = run_required_stage(
            "OUTPUT_WRITE_DENIED",
            high_quality_export.write_timeline_recipe,
            stage_input.audio_path,
            joined.plan,
            stage_input.output_dir,
        )
        return MixRenderOutput(
            output_wav=final_output,
            placements=tuple(joined.placements),
            high_quality_recipe=recipe,
            segments=segments,
        )


class SegmentedMixStrategy:
    """Segmented DSP + joiner renderer used by replace and follow_translation modes."""

    def __init__(self, builder: SegmentBuilder, config: AudioRenderConfig) -> None:
        self._builder = builder
        self._config = config

    def render(
        self,
        segments: list[dict[str, Any]],
        stage_input: AudioStageInput,
    ) -> MixRenderOutput:
        cfg = self._config
        work_dir = intermediate_dir(stage_input.output_dir, "chunk_0")
        run_required_stage(
            "OUTPUT_WRITE_DENIED",
            timeline_render.publish_voice_assets,
            segments,
            Path(stage_input.output_dir),
        )
        segments = run_required_stage(
            "AUDIO_DSP_FAILED",
            align_tts_to_original,
            segments,
            tts_volume=cfg.tts_volume,
            max_workers=cfg.build_workers,
        )
        segments = run_required_stage(
            "AUDIO_DSP_FAILED",
            enforce_tts_budget,
            segments,
            max_speed=min(1.25, cfg.follow_original_rate),
            mode="follow_translation" if cfg.sync_mode == "follow_translation" else "follow_original",
            max_workers=cfg.build_workers,
        )
        for seg in segments:
            seg["vc_file"] = seg.get("tts_file")
            if seg.get("skip_tts"):
                seg["vc_file"] = seg.get("segment_file")
                print(f"       [skip-tts] seg {seg['index']}: 语气词片段，跳过翻译（保留原声）")

        segments = run_required_stage(
            "AUDIO_DSP_FAILED",
            self._builder.build,
            segments,
            os.path.join(work_dir, self._builder.subdir),
            max_workers=cfg.build_workers,
        )
        if cfg.sync_mode == "follow_translation":
            segments = run_required_stage(
                "AUDIO_DSP_FAILED",
                apply_follow_translation_cap,
                segments,
                max_overhang_ms=cfg.follow_translation_overhang_ms,
            )

        final_output = os.path.join(stage_input.output_dir, "output.wav")
        joined = run_required_stage(
            "AUDIO_JOIN_FAILED",
            join_audio,
            segments,
            final_output,
            crossfade_ms=cfg.crossfade_ms,
            return_timeline=True,
        )
        recipe = run_required_stage(
            "OUTPUT_WRITE_DENIED",
            high_quality_export.write_export_recipe,
            stage_input.audio_path,
            segments,
            self._builder.export_settings(),
            stage_input.output_dir,
            cfg.crossfade_ms,
            cfg.follow_translation_overhang_ms,
        )
        return MixRenderOutput(
            output_wav=final_output,
            placements=tuple(joined.placements),
            high_quality_recipe=recipe,
            segments=segments,
        )


def create_mix_render_strategy(builder: SegmentBuilder, config: AudioRenderConfig) -> MixRenderStrategy:
    """Select the unified mixdown renderer strategy for the active builder."""
    listen_mode = getattr(builder, "listen_mode", None)
    if listen_mode in ("overlay", "dual"):
        return TimelineMixStrategy(builder, config)
    return SegmentedMixStrategy(builder, config)


class AudioDubbingStage:
    """Split source audio, synthesize TTS, apply DSP, and mix final WAV/MP3."""

    def run(self, stage_input: AudioStageInput) -> AudioStageResult:
        cfg = stage_input.config
        try:
            total_duration_ms = int(get_audio_duration(stage_input.audio_path) * 1000)
        except Exception as e:
            print(f"       [warn] 获取音频时长失败，按末段结束时间对齐: {e}")
            total_duration_ms = max(b.end_ms for b in stage_input.blocks)

        cues = build_cue_specs(stage_input.blocks, total_duration_ms)
        print(f"       [pink] 已按pink切片连续覆盖 {total_duration_ms}ms（{len(cues)} 片）")

        builder = create_segment_builder(
            phantom_mode=cfg.phantom_mode,
            retain_original=cfg.retain_original,
            sync_mode=cfg.sync_mode,
            phantom_delay_ms=cfg.phantom_delay_ms,
            phantom_reverb_mix=cfg.phantom_reverb_mix,
            phantom_lowpass_hz=cfg.phantom_lowpass_hz,
            gap_ms=200,
            follow_original_rate=cfg.follow_original_rate,
            phantom_orig_fade_ms=cfg.phantom_orig_fade_ms,
            phantom_tts_fade_ms=cfg.phantom_tts_fade_ms,
            phantom_virtual_fade=cfg.phantom_virtual_fade,
        )

        work_dir = intermediate_dir(stage_input.output_dir, "chunk_0")
        os.makedirs(work_dir, exist_ok=True)

        print_progress("tts", "正在切分原始音频", 0, 1)
        segments = run_required_stage(
            "AUDIO_SPLIT_FAILED",
            split_audio,
            stage_input.audio_path,
            list(cues),
            os.path.join(work_dir, "01_segments"),
            max_workers=cfg.split_workers,
            include_asr_blocks=supports_parent_reference(cfg.tts_backend, cfg.tts_backend_kwargs),
            reference_audio_path=stage_input.reference_audio_path,
        )
        if os.path.isfile(stage_input.reference_audio_path):
            run_required_stage(
                "OUTPUT_WRITE_DENIED",
                write_reference_profile,
                stage_input.output_dir,
                stage_input.audio_path,
                stage_input.reference_audio_path,
                stage_input.reference_identity,
            )
        label = "原始音轨" if stage_input.reference_identity == "original" else "UVR 人声音轨"
        print(f"       [tts-reference] 自动参考使用{label}，共 {len(segments)} 段")

        def _tts_progress(done: int, total_count: int) -> None:
            print_progress("tts", "正在生成翻译片段", done, total_count)

        segments = generate_tts(
            segments,
            os.path.join(work_dir, "02_tts"),
            rate=cfg.tts_rate,
            pitch=cfg.tts_pitch,
            max_concurrent=cfg.tts_max_concurrent,
            backend=cfg.tts_backend,
            backend_kwargs=cfg.tts_backend_kwargs,
            progress_callback=_tts_progress,
        )

        missing = [
            seg["index"] for seg in segments
            if not seg.get("tts_file") and not seg.get("skip_tts")
        ]
        if missing:
            raise TtsError(descriptor("TTS_OUTPUT_INVALID"), detail=f"missing segments: {missing}")

        handler_chain = build_tts_handler_chain(
            detect_artifact=cfg.tts_check_artifact,
            phantom_mode=cfg.phantom_mode,
            tts_backend=cfg.tts_backend,
            tts_backend_kwargs=cfg.tts_backend_kwargs,
            tts_rate=cfg.tts_rate,
            tts_pitch=cfg.tts_pitch,
            phantom_delay_ms=cfg.phantom_delay_ms,
            phantom_reverb_mix=cfg.phantom_reverb_mix,
            phantom_lowpass_hz=cfg.phantom_lowpass_hz,
        )
        print_progress("building", "正在处理配音片段", 0, 1)
        segments = run_required_stage(
            "AUDIO_DSP_FAILED",
            handler_chain.run,
            segments,
            os.path.join(work_dir, "02_tts"),
            max_workers=cfg.build_workers,
        )
        print(f"       Global stages complete, {len(segments)} total segments")
        print_progress("building", "正在合成音频", 1, 1)
        print_progress("concat", "正在合并最终文件", 0, 1)

        mix_output = create_mix_render_strategy(builder, cfg).render(segments, stage_input)
        print_progress("concat", "正在合并最终文件", 1, 1)

        final_wav = mix_output.output_wav
        final_mp3 = final_wav.replace(".wav", ".mp3")
        if (
            not os.path.isfile(final_wav)
            or os.path.getsize(final_wav) <= 0
            or not os.path.isfile(final_mp3)
            or os.path.getsize(final_mp3) <= 0
        ):
            raise ExportError(descriptor("AUDIO_JOIN_FAILED"), detail="final WAV or MP3 is missing/empty")

        source_metadata = run_required_stage(
            "AUDIO_METADATA_FAILED",
            audio_metadata.create_metadata_reader().read,
            stage_input.audio_path,
        )
        metadata_report = run_required_stage(
            "AUDIO_METADATA_FAILED",
            audio_metadata.write_audio_metadata,
            source_metadata,
            (final_mp3, final_wav),
            os.path.join(stage_input.output_dir, "debug"),
        )
        return AudioStageResult(
            output_wav=final_wav,
            output_mp3=final_mp3,
            segments=tuple(AudioSegmentRecord.from_mapping(seg) for seg in mix_output.segments),
            placements=mix_output.placements,
            high_quality_recipe=mix_output.high_quality_recipe,
            metadata_report=metadata_report,
            mode_name=getattr(builder, "name", "default"),
        )
