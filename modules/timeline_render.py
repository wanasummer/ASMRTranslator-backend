"""Render the untouched studio timeline as the pipeline's first audio output.

Overlay listen modes that follow the original produce exactly what an export of
the same baseline renders: one whole-timeline overlay of the processed voices, so
a voice may extend past its pink slice up to its landing point.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from typing import Protocol

from .audio_joiner import SegmentPlacement, get_ffmpeg_path
from .speech_pace import landing_hint_ms
from .storage import address, read_bytes, read_json


class TimelineRenderError(RuntimeError):
    """Invalid baseline timeline data or unavailable source audio artifacts."""


@dataclass(frozen=True)
class ArrangedClip:
    index: int
    start_ms: int
    end_ms: int
    text: str
    path: Path | None
    volume: float
    reference_start_ms: int
    reference_end_ms: int
    sample_start_ms: int = 0
    sample_end_ms: int | None = None
    block_id: str = ""
    dual_original_start_ms: int | None = None
    dual_original_end_ms: int | None = None
    dual_tts_start_ms: int | None = None
    dual_tts_end_ms: int | None = None
    original_sample_start_ms: int = 0
    original_sample_end_ms: int | None = None
    original_deleted: bool = False
    tts_deleted: bool = False
    trailing_gap_ms: int = 0
    original_path: Path | None = None


@dataclass(frozen=True)
class ArrangementPlan:
    source_audio: Path
    clips: tuple[ArrangedClip, ...]
    global_loudness: bool
    takes: tuple = ()
    listen_mode: str = "overlay"
    gap_ms: int = 200


@dataclass(frozen=True)
class ArrangementAudioResult:
    audio: object
    clips: tuple[ArrangedClip, ...]
    origin_shift_ms: int = 0


class ArrangementAudioAdapter(Protocol):
    def render(self, plan: ArrangementPlan) -> ArrangementAudioResult: ...


def perceived_db(audio) -> float | None:
    """Same gated multi-channel 20 ms RMS reference used by studioLoudness.ts."""
    samples = audio.get_array_of_samples()
    window = max(1, int(audio.frame_rate * 0.02)) * audio.channels
    scale = float(1 << (audio.sample_width * 8 - 1))
    energies = [
        sum((sample / scale) ** 2 for sample in samples[i:i + window]) / len(samples[i:i + window])
        for i in range(0, len(samples), window)
    ]
    values = [energy for energy in energies if energy > 0]
    if not values:
        return None
    gate = max(max(values) * 0.0001, 0.000001)
    kept = [energy for energy in values if energy >= gate] or values
    return 10 * math.log10(sum(kept) / len(kept))


class _PydubTimelineBase:
    """Shared clip preparation and tempo stretching for pydub timeline adapters."""

    def _stretch_audio(self, audio, target_ms: int, index: int, label: str = "TTS"):
        required_tempo = len(audio) / max(1, target_ms)
        tempo = max(0.5, required_tempo)
        if abs(required_tempo - tempo) > 0.001:
            print(f"[arrangement] 片段 {index} ({label}): 语速限制为 {tempo:.2f}×，按试听区间截取或保留尾部原声")
        if abs(tempo - 1) > 0.001:
            audio = self.stretch(audio, max(1, round(len(audio) / tempo)))
        return audio, tempo

    def _prepare_clip_audio(self, original, clip: ArrangedClip, origin_shift_ms: int = 0, target_ms: int | None = None):
        from pydub import AudioSegment

        audio = AudioSegment.from_file(clip.path)
        if clip.sample_end_ms is not None:
            audio = audio[clip.sample_start_ms:clip.sample_end_ms]
        if not len(audio):
            raise TimelineRenderError(f"片段 {clip.index} 的 TTS 音频为空")
        desired_ms = max(1, target_ms if target_ms is not None else clip.end_ms - clip.start_ms)
        audio, tempo = self._stretch_audio(audio, desired_ms, clip.index, "TTS")
        target_db = perceived_db(
            original[clip.reference_start_ms + origin_shift_ms:clip.reference_end_ms + origin_shift_ms]
        )
        source_db = perceived_db(audio)
        if clip.volume == 0:
            audio = audio._spawn(bytes(len(audio.raw_data)))
        elif source_db is not None:
            gain_db = (target_db - source_db if target_db is not None else 0) + 20 * math.log10(clip.volume)
            ceiling_db = 20 * math.log10(0.99) - audio.max_dBFS
            audio = audio.apply_gain(min(gain_db, ceiling_db))
        return audio, tempo

    def stretch(self, audio, target_ms: int):
        from pydub import AudioSegment

        ffmpeg = get_ffmpeg_path()
        if not Path(ffmpeg).is_file():
            raise TimelineRenderError("未找到随应用提供的 ffmpeg")
        with TemporaryDirectory(prefix="asmr-timeline-") as directory:
            source, target = Path(directory) / "source.wav", Path(directory) / "target.wav"
            audio.export(source, format="wav")
            try:
                subprocess.run(
                    [ffmpeg, "-y", "-i", str(source), "-filter:a", f"atempo={len(audio) / target_ms:.8f}", str(target)],
                    check=True,
                    capture_output=True,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
                )
            except subprocess.CalledProcessError as exc:
                raise TimelineRenderError("时间轴语速处理失败") from exc
            return AudioSegment.from_wav(target)


class PydubArrangementAdapter(_PydubTimelineBase):
    def render(self, plan: ArrangementPlan) -> ArrangementAudioResult:
        from pydub import AudioSegment

        original = AudioSegment.from_file(plan.source_audio).set_channels(2)
        if plan.clips and plan.clips[0].end_ms < -5000:
            raise TimelineRenderError("首段 TTS 与原声的间隔不能超过 5 秒")
        if plan.clips and plan.clips[-1].start_ms > len(original) + 5000:
            raise TimelineRenderError("末段 TTS 与原声的间隔不能超过 5 秒")
        origin_shift_ms = max(0, -plan.clips[0].start_ms) if plan.clips else 0
        if origin_shift_ms:
            original = (
                AudioSegment.silent(duration=origin_shift_ms, frame_rate=original.frame_rate).set_channels(2)
                + original
            )
        parts: list[bytes] = []
        cursor = 0
        for clip in plan.clips:
            clip_start = clip.start_ms + origin_shift_ms
            clip_end = clip.end_ms + origin_shift_ms
            if clip_end > len(original):
                original += AudioSegment.silent(
                    duration=clip_end - len(original), frame_rate=original.frame_rate
                ).set_channels(2)
            audio, tempo = self._prepare_clip_audio(original, clip, origin_shift_ms)
            target_ms = clip.end_ms - clip.start_ms
            if clip_start < cursor:
                raise TimelineRenderError(f"片段 {clip.index} 与前一片段重叠")
            parts.append(original[cursor:clip_start].raw_data)
            parts.append(original[clip_start:clip_end].overlay(audio.set_channels(2)[:target_ms]).raw_data)
            cursor = clip_end
            print(
                f"[arrangement] 片段 {clip.index}: 区间 {clip.start_ms}–{clip.end_ms} ms，"
                f"语速 {tempo:.2f}×，响度 {clip.volume:.0%}"
            )
        parts.append(original[cursor:].raw_data)
        return ArrangementAudioResult(original._spawn(b"".join(parts)), plan.clips, origin_shift_ms)


class DualArrangementAdapter(_PydubTimelineBase):
    """Render retain-original mode per coarse group: [original -> tts -> original -> tts] canvas."""

    def _render_coarse_group(self, original, group: list[ArrangedClip]):
        from pydub import AudioSegment

        active_ends = [
            *(c.dual_original_end_ms for c in group if not c.original_deleted and c.dual_original_end_ms is not None),
            *(
                c.dual_tts_end_ms
                for c in group
                if not c.tts_deleted and c.path is not None and c.dual_tts_end_ms is not None
            ),
        ]
        group_duration_ms = max(0, max(active_ends, default=0) + sum(max(0, c.trailing_gap_ms) for c in group))
        canvas = AudioSegment.silent(duration=group_duration_ms, frame_rate=original.frame_rate).set_channels(2)
        group_clips: list[tuple[ArrangedClip, int, int]] = []
        for clip in group:
            local_starts, local_ends = [], []
            if not clip.original_deleted and clip.dual_original_start_ms is not None and clip.dual_original_end_ms is not None:
                ref_start = max(0, clip.reference_start_ms)
                ref_end = max(ref_start, min(len(original), clip.reference_end_ms))
                orig_seg = (
                    AudioSegment.from_file(clip.original_path)
                    if clip.original_path is not None
                    else original[ref_start:ref_end]
                )
                if clip.original_sample_end_ms is not None:
                    orig_seg = orig_seg[clip.original_sample_start_ms:clip.original_sample_end_ms]
                orig_target_ms = max(1, clip.dual_original_end_ms - clip.dual_original_start_ms)
                if len(orig_seg):
                    orig_seg, orig_tempo = self._stretch_audio(orig_seg, orig_target_ms, clip.index, "原声")
                    orig_seg = orig_seg.set_frame_rate(original.frame_rate).set_channels(2)[:orig_target_ms]
                    canvas = canvas.overlay(orig_seg, position=max(0, clip.dual_original_start_ms))
                    local_starts.append(clip.dual_original_start_ms)
                    local_ends.append(clip.dual_original_start_ms + len(orig_seg))
                    print(
                        f"[arrangement] 片段 {clip.index} 原声块: "
                        f"{clip.dual_original_start_ms}–{clip.dual_original_end_ms} ms，语速 {orig_tempo:.2f}×"
                    )
            if not clip.tts_deleted and clip.path is not None and clip.dual_tts_start_ms is not None and clip.dual_tts_end_ms is not None:
                tts_target_ms = max(1, clip.dual_tts_end_ms - clip.dual_tts_start_ms)
                tts_seg, tts_tempo = self._prepare_clip_audio(original, clip, origin_shift_ms=0, target_ms=tts_target_ms)
                tts_seg = tts_seg.set_frame_rate(original.frame_rate).set_channels(2)[:tts_target_ms]
                canvas = canvas.overlay(tts_seg, position=max(0, clip.dual_tts_start_ms))
                local_starts.append(clip.dual_tts_start_ms)
                local_ends.append(clip.dual_tts_start_ms + len(tts_seg))
                print(
                    f"[arrangement] 片段 {clip.index} TTS块: "
                    f"{clip.dual_tts_start_ms}–{clip.dual_tts_end_ms} ms，语速 {tts_tempo:.2f}×，响度 {clip.volume:.0%}"
                )
            if local_starts:
                group_clips.append((clip, min(local_starts), max(local_ends)))
        return canvas, group_clips

    def render(self, plan: ArrangementPlan) -> ArrangementAudioResult:
        from pydub import AudioSegment

        original = AudioSegment.from_file(plan.source_audio).set_channels(2)
        silence = AudioSegment.silent(duration=max(0, plan.gap_ms), frame_rate=original.frame_rate).set_channels(2)
        groups: dict[str, list[ArrangedClip]] = {}
        for clip in plan.clips:
            groups.setdefault(clip.block_id or f"clip-{clip.index}", []).append(clip)
        parts: list[bytes] = []
        rendered_clips: list[ArrangedClip] = []
        cursor = 0
        output_ms = 0
        used_raw_original = False
        for group in groups.values():
            has_dual_layout = any(c.dual_original_start_ms is not None or c.dual_tts_start_ms is not None for c in group)
            if has_dual_layout:
                uses_segment_files = any(c.original_path is not None for c in group)
                if not uses_segment_files:
                    used_raw_original = True
                    group_ref_start = min(max(0, c.reference_start_ms) for c in group)
                    group_ref_end = max(group_ref_start, *(min(len(original), c.reference_end_ms) for c in group))
                    if group_ref_start > cursor:
                        leading = original[cursor:group_ref_start]
                        parts.append(leading.raw_data)
                        output_ms += len(leading)
                    cursor = max(cursor, group_ref_end)
                canvas, group_clips = self._render_coarse_group(original, group)
                if len(canvas):
                    parts.append(canvas.raw_data)
                for clip, local_start, local_end in group_clips:
                    rendered_clips.append(replace(clip, start_ms=output_ms + local_start, end_ms=output_ms + local_end))
                output_ms += len(canvas)
            else:
                used_raw_original = True
                for clip in group:
                    ref_start = max(0, clip.reference_start_ms)
                    ref_end = max(ref_start, min(len(original), clip.reference_end_ms))
                    if ref_start > cursor:
                        leading = original[cursor:ref_start]
                        parts.append(leading.raw_data)
                        output_ms += len(leading)
                    orig_slice = original[ref_start:ref_end]
                    audio, tempo = self._prepare_clip_audio(original, clip, origin_shift_ms=0)
                    target_ms = max(1, clip.end_ms - clip.start_ms)
                    audio = audio.set_frame_rate(original.frame_rate).set_channels(2)[:target_ms]
                    parts.append(orig_slice.raw_data)
                    parts.append(silence.raw_data)
                    parts.append(audio.raw_data)
                    seg_end_ms = output_ms + len(orig_slice) + len(silence) + len(audio)
                    rendered_clips.append(replace(clip, start_ms=output_ms, end_ms=seg_end_ms))
                    print(
                        f"[arrangement] 片段 {clip.index} (保留原声): 原声 {len(orig_slice)} ms + "
                        f"间隔 {len(silence)} ms + TTS {len(audio)} ms，语速 {tempo:.2f}×，响度 {clip.volume:.0%}"
                    )
                    output_ms = seg_end_ms
                    cursor = max(cursor, ref_end)
        if used_raw_original and cursor < len(original):
            parts.append(original[cursor:].raw_data)
        return ArrangementAudioResult(original._spawn(b"".join(parts)), tuple(rendered_clips), 0)


_AUDIO_ADAPTERS = {
    "pydub": PydubArrangementAdapter,
    "overlay": PydubArrangementAdapter,
    "dual": DualArrangementAdapter,
}


def create_timeline_audio_adapter(name: str = "pydub") -> ArrangementAudioAdapter:
    try:
        return _AUDIO_ADAPTERS[name]()
    except KeyError as exc:
        raise TimelineRenderError(f"未知时间轴音频实现：{name}") from exc


def cached_original(work: Path, position: int) -> Path | None:
    """The per-segment pink-sliced original audio."""
    path = work / f"chunk_0/01_segments/seg_{position:04d}.wav"
    return path if path.is_file() else None


def voice_asset_path(work: Path, position: int) -> Path:
    """The processed (artifact-checked, mode-DSP) voice that the timeline renders."""
    return work / f"chunk_0/02_tts/voice_{position:04d}.wav"


def cached_tts(work: Path, position: int) -> Path | None:
    candidates = (
        voice_asset_path(work, position),
        work / f"chunk_0/02_tts/phantom_dsp_{position:04d}.wav",
        *(work / f"chunk_0/02_tts/artifact_tts_{position:04d}.{extension}" for extension in ("mp3", "wav")),
        *(work / f"chunk_0/02_tts/tts_{position:04d}.{extension}" for extension in ("mp3", "wav")),
    )
    return next((path for path in candidates if path.is_file()), None)


def pipeline_tts_rates(work: Path) -> dict[int, float]:
    target = address(work / "chunk_0/02_tts/tts_tempo_")
    rates: dict[int, float] = {}
    for key in target.store.keys(target.scope, target.key):
        value = read_json(work / key)
        index = int(Path(key).stem.removeprefix("tts_tempo_"))
        rate = float(value["rate"])
        if math.isfinite(rate) and rate > 0:
            rates[index] = rate
    return rates


def fit_default_placement(
    start: int,
    sample_length: int,
    upper: float | None,
    natural_rate: float,
    max_rate: float,
    landing: int | None = None,
) -> tuple[int, int]:
    """Return ``(end_ms, kept_sample_ms)`` for an unedited voice starting at ``start``."""
    end = start + round(sample_length / natural_rate)
    if upper is None or not start < upper < end:
        return end, sample_length
    cap = max(1.0, max_rate, natural_rate)
    room = round(upper) - start
    if sample_length / room > cap and landing is not None and start < landing < upper:
        room = landing - start
    rate = min(sample_length / room, cap)
    return start + room, min(sample_length, round(room * rate))


def _resolve_dual_entries(entries: list[dict], gap_ms: int = 200) -> list[ArrangedClip]:
    """Assign [orig -> gap -> tts] coarse-group timeline coordinates for retain-original mode."""
    groups: dict[str, list[dict]] = {}
    for entry in entries:
        groups.setdefault(entry["block_id"], []).append(entry)
    clips: list[ArrangedClip] = []
    for grp_id, group in groups.items():
        cursor = 0
        for entry in group:
            orig_len = entry["orig_length"]
            if orig_len > 0:
                d_orig_start = cursor
                d_orig_end = cursor + (entry["orig_sample_end"] - entry["orig_sample_start"])
                cursor = max(cursor, d_orig_end)
            else:
                d_orig_start = d_orig_end = None

            tts_deleted = entry["path"] is None
            if entry["path"] is not None:
                default_start = cursor + gap_ms if orig_len > 0 else cursor
                d_tts_start = default_start
                d_tts_end = default_start + max(1, entry["sample_end"] - entry["sample_start"])
                cursor = max(cursor, d_tts_end)
            else:
                d_tts_start = d_tts_end = None

            clips.append(
                ArrangedClip(
                    entry["index"],
                    entry["start"],
                    entry["end"],
                    entry["text"],
                    entry["path"],
                    entry["volume"],
                    entry["ref_start"],
                    entry["ref_end"],
                    entry["sample_start"],
                    entry["sample_end"],
                    block_id=grp_id,
                    dual_original_start_ms=d_orig_start,
                    dual_original_end_ms=d_orig_end,
                    dual_tts_start_ms=d_tts_start,
                    dual_tts_end_ms=d_tts_end,
                    original_sample_start_ms=entry["orig_sample_start"],
                    original_sample_end_ms=entry["orig_sample_end"],
                    original_deleted=False,
                    tts_deleted=tts_deleted,
                    trailing_gap_ms=0,
                    original_path=entry["orig_path"],
                )
            )
    return clips


def _clamp_volume(raw_volume: float) -> float:
    return max(0.0, min(2.0, raw_volume)) if math.isfinite(raw_volume) else 1.0


def _clamp_max_rate(raw_rate: float) -> float:
    return max(1.0, min(1.25, raw_rate)) if math.isfinite(raw_rate) else 1.15


def prepare_initial_timeline_plan(
    work: Path,
    source_audio: Path,
    config: TimelineRenderConfig,
) -> ArrangementPlan:
    """Resolve baseline subtitle rows and cached TTS assets into a whole-timeline plan."""
    from pydub import AudioSegment

    parsed_path = work / "debug/_parsed_vtt.json"
    try:
        rows = json.loads(read_bytes(parsed_path))
    except (OSError, ValueError) as exc:
        raise TimelineRenderError("没有可读取的片段字幕，请先完成自动配音") from exc
    if not isinstance(rows, list) or not rows:
        raise TimelineRenderError("片段字幕清单为空或无效")

    pipeline_rates = pipeline_tts_rates(work)
    max_rate = _clamp_max_rate(float(config.max_rate))
    voice_volume = _clamp_volume(float(config.tts_volume))
    listen_mode = config.listen_mode if config.listen_mode in ("overlay", "dual") else "overlay"
    gap_ms = max(0, int(config.gap_ms))

    clips: list[ArrangedClip] = []
    dual_entries: list[dict] = []
    previous_end = -math.inf

    for position, row in enumerate(rows):
        path = cached_tts(work, position)
        if path is None:
            is_skipped = bool(row.get("skip_tts", len(re.findall(r"[\u4e00-\u9fff]", row["text"])) <= 3))
            if is_skipped:
                if listen_mode != "dual":
                    continue
            else:
                raise TimelineRenderError(f"片段 {row['index']} 的 TTS 缓存不存在")

        start = round(row["start_ms"])
        if path is not None:
            sample_start = 0
            sample_end = len(AudioSegment.from_file(path))
            next_sentence_start = (
                None
                if listen_mode == "dual"
                else (round(rows[position + 1]["start_ms"]) if position + 1 < len(rows) else None)
            )
            natural_rate = pipeline_rates.get(row["index"], 1)
            end, kept = fit_default_placement(
                start,
                sample_end - sample_start,
                next_sentence_start,
                natural_rate,
                max_rate,
                landing_hint_ms(row["text"], start, start + round(row["end_ms"]) - round(row["start_ms"])),
            )
            sample_end = sample_start + kept
        else:
            sample_start, sample_end = 0, None
            end = round(row["end_ms"])

        if listen_mode != "dual":
            if start < previous_end:
                raise TimelineRenderError(f"片段 {row['index']} 与前一片段重叠")
            if not clips and end < -5000:
                raise TimelineRenderError("首段 TTS 与原声的间隔不能超过 5 秒")
        previous_end = end

        ref_start, ref_end = round(row["start_ms"]), round(row["end_ms"])
        if listen_mode == "dual":
            orig_path = cached_original(work, position)
            orig_length = len(AudioSegment.from_file(orig_path)) if orig_path is not None else max(0, ref_end - ref_start)
            dual_entries.append({
                "index": row["index"],
                "block_id": row.get("source_block_id") or f"row-{row['index']}",
                "dual": {},
                "start": start,
                "end": end,
                "text": row["text"],
                "path": path,
                "volume": voice_volume,
                "ref_start": ref_start,
                "ref_end": ref_end,
                "sample_start": sample_start,
                "sample_end": sample_end,
                "orig_path": orig_path,
                "orig_length": orig_length,
                "orig_sample_start": 0,
                "orig_sample_end": orig_length,
            })
        else:
            clips.append(
                ArrangedClip(
                    row["index"],
                    start,
                    end,
                    row["text"],
                    path,
                    voice_volume,
                    ref_start,
                    ref_end,
                    sample_start,
                    sample_end,
                )
            )

    if listen_mode == "dual":
        clips = _resolve_dual_entries(dual_entries, gap_ms=gap_ms)
    return ArrangementPlan(source_audio, tuple(clips), False, listen_mode=listen_mode, gap_ms=gap_ms)


@dataclass(frozen=True)
class TimelineRenderConfig:
    max_rate: float
    tts_volume: float
    listen_mode: str = "overlay"
    gap_ms: int = 200


@dataclass(frozen=True)
class TimelineRender:
    path: str
    placements: tuple[SegmentPlacement, ...]
    plan: ArrangementPlan


def publish_voice_assets(segments: list[dict], work: Path) -> dict[int, Path]:
    """Write each processed voice to the stable path the studio and timeline read.

    ``skip_tts`` segments have no voice; any stale asset at their path is removed.
    Segments are not mutated.
    """
    from pydub import AudioSegment

    published = {}
    for seg in segments:
        target = voice_asset_path(work, seg["index"])
        source = seg.get("tts_file")
        if seg.get("skip_tts") or not source or not Path(source).is_file():
            target.unlink(missing_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        AudioSegment.from_file(source).export(target, format="wav")
        published[seg["index"]] = target
    return published


def render_initial_timeline(
    segments: list[dict],
    output_dir: str,
    audio_path: str,
    config: TimelineRenderConfig,
    adapter: ArrangementAudioAdapter | None = None,
) -> TimelineRender:
    """Render untouched baseline rows through the timeline renderer into ``output.wav/mp3``."""
    work = Path(output_dir)
    published = publish_voice_assets(segments, work)
    plan = prepare_initial_timeline_plan(work, Path(audio_path), config)
    default_adapter = (
        create_timeline_audio_adapter()
        if plan.listen_mode == "overlay"
        else create_timeline_audio_adapter(plan.listen_mode)
    )
    result = (adapter or default_adapter).render(plan)
    if result.clips and result.clips is not plan.clips:
        plan = replace(plan, clips=result.clips)
    wav, mp3 = work / "output.wav", work / "output.mp3"
    result.audio.export(wav, format="wav")
    result.audio.export(mp3, format="mp3", bitrate="192k")
    shift = result.origin_shift_ms
    if plan.listen_mode == "dual":
        clip_by_id = {str(clip.index): clip for clip in result.clips}
        placements = tuple(
            SegmentPlacement(
                block_id,
                clip_by_id[block_id].start_ms + shift,
                clip_by_id[block_id].end_ms + shift,
                clip_by_id[block_id].start_ms + shift,
                clip_by_id[block_id].end_ms + shift,
            )
            for seg in segments
            if (block_id := str(seg.get("segment_id", seg["index"]))) in clip_by_id
        )
    else:
        placements = tuple(
            SegmentPlacement(
                str(seg.get("segment_id", seg["index"])),
                int(seg["start_ms"]) + shift,
                int(seg["end_ms"]) + shift,
                int(seg["original_start_ms"]) + shift,
                int(seg["original_end_ms"]) + shift,
            )
            for seg in segments
        )
    print(f"       [timeline] 发布 {len(published)} 段处理后人声，按时间轴渲染 {len(plan.clips)} 段 → {wav}")
    return TimelineRender(str(wav), placements, plan)
