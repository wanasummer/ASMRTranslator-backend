"""Typed immutable audio-stage contracts and non-mutating cue conversion."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, Iterator, Sequence

from ..subtitle_timeline import SegmentPlacement
from .pink_segments import calculate_pink_segments


@dataclass(frozen=True)
class SubtitleCueSpec:
    """Immutable subtitle cue with computed pink-timeline geometry."""

    index: int
    start_ms: int
    end_ms: int
    text: str
    speaker: str | None = None
    skip_tts: bool = False
    source_text: str = ""
    asr_slice: Any = None
    aligned_sentence: Any = None
    voice_start_ms: int | None = None
    voice_end_ms: int | None = None
    pink_start_ms: int = 0
    pink_end_ms: int = 0
    tts_delay_ms: int = 0
    max_allowed_tts_ms: int = 0


def build_cue_specs(blocks: Sequence[Any], total_duration_ms: int) -> tuple[SubtitleCueSpec, ...]:
    """Compute pink-timeline geometry without mutating caller-owned blocks."""
    pink_segments = calculate_pink_segments(blocks, total_duration_ms)
    specs: list[SubtitleCueSpec] = []
    for seg in pink_segments:
        b = seg.subtitle_data
        specs.append(
            SubtitleCueSpec(
                index=int(b.index),
                start_ms=int(b.start_ms),
                end_ms=int(b.end_ms),
                text=str(b.text or ""),
                speaker=getattr(b, "speaker", None),
                skip_tts=bool(getattr(b, "skip_tts", False)),
                source_text=str(getattr(b, "source_text", "") or ""),
                asr_slice=getattr(b, "asr_slice", None),
                aligned_sentence=getattr(b, "aligned_sentence", None),
                voice_start_ms=getattr(b, "voice_start_ms", None),
                voice_end_ms=getattr(b, "voice_end_ms", None),
                pink_start_ms=seg.pink_start_ms,
                pink_end_ms=seg.pink_end_ms,
                tts_delay_ms=seg.tts_delay_ms,
                max_allowed_tts_ms=seg.max_allowed_tts_ms,
            )
        )
    return tuple(specs)


_RECORD_FIELDS = frozenset({
    "index",
    "segment_id",
    "start_ms",
    "end_ms",
    "original_start_ms",
    "original_end_ms",
    "text",
    "speaker",
    "skip_tts",
    "segment_file",
    "speech_file",
    "tts_file",
    "vc_file",
    "phantom_dsp_file",
    "phantom_voice_src",
    "tts_delay_ms",
    "max_allowed_tts_ms",
    "overlap_ms",
    "asr_block_file",
    "source_text",
    "artifact",
    "tts_context",
})


@dataclass(frozen=True)
class AudioSegmentRecord(Mapping[str, Any]):
    """Immutable typed segment contract implementing read-only Mapping access."""

    index: int
    segment_id: str = ""
    start_ms: int = 0
    end_ms: int = 0
    original_start_ms: int = 0
    original_end_ms: int = 0
    text: str = ""
    speaker: str | None = None
    skip_tts: bool = False
    segment_file: str | None = None
    speech_file: str | None = None
    tts_file: str | None = None
    vc_file: str | None = None
    phantom_dsp_file: str | None = None
    phantom_voice_src: str | None = None
    tts_delay_ms: int = 0
    max_allowed_tts_ms: int | None = None
    overlap_ms: int = 0
    asr_block_file: str | None = None
    source_text: str = ""
    artifact: dict[str, Any] | None = None
    tts_context: dict[str, Any] | None = None
    extra: tuple[tuple[str, Any], ...] = field(default=())

    def to_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "index": self.index,
            "segment_id": self.segment_id,
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "original_start_ms": self.original_start_ms,
            "original_end_ms": self.original_end_ms,
            "text": self.text,
            "speaker": self.speaker,
            "skip_tts": self.skip_tts,
            "tts_delay_ms": self.tts_delay_ms,
            "overlap_ms": self.overlap_ms,
            "source_text": self.source_text,
        }
        for optional_key in (
            "segment_file",
            "speech_file",
            "tts_file",
            "vc_file",
            "phantom_dsp_file",
            "phantom_voice_src",
            "max_allowed_tts_ms",
            "asr_block_file",
            "artifact",
            "tts_context",
        ):
            value = getattr(self, optional_key)
            if value is not None:
                data[optional_key] = value
        for k, v in self.extra:
            data[k] = v
        return data

    def __getitem__(self, key: str) -> Any:
        if key in _RECORD_FIELDS:
            value = getattr(self, key)
            if value is None and key in {
                "segment_file",
                "speech_file",
                "tts_file",
                "vc_file",
                "phantom_dsp_file",
                "phantom_voice_src",
                "max_allowed_tts_ms",
                "asr_block_file",
                "artifact",
                "tts_context",
            }:
                raise KeyError(key)
            return value
        for extra_k, extra_v in self.extra:
            if extra_k == key:
                return extra_v
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_dict())

    def __len__(self) -> int:
        return len(self.to_dict())

    def with_updates(self, **changes: Any) -> "AudioSegmentRecord":
        known: dict[str, Any] = {}
        extra_map = dict(self.extra)
        for key, value in changes.items():
            if key in _RECORD_FIELDS:
                known[key] = value
            else:
                extra_map[key] = value
        if extra_map or self.extra:
            known["extra"] = tuple(extra_map.items())
        return replace(self, **known)

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "AudioSegmentRecord":
        if isinstance(raw, AudioSegmentRecord):
            return raw
        known: dict[str, Any] = {}
        extra: list[tuple[str, Any]] = []
        for key, value in raw.items():
            if key in _RECORD_FIELDS:
                known[key] = value
            else:
                extra.append((str(key), value))
        if "index" not in known:
            known["index"] = 0
        if "segment_id" not in known:
            known["segment_id"] = str(known["index"])
        return cls(**known, extra=tuple(extra))


@dataclass(frozen=True)
class AudioRenderConfig:
    tts_rate: str = "+0%"
    tts_pitch: str = "+0Hz"
    crossfade_ms: int = 10
    retain_original: bool = False
    sync_mode: str = "none"
    tts_volume: float = 1.0
    tts_backend: str = "edge-tts"
    tts_backend_kwargs: dict[str, Any] | None = None
    tts_max_concurrent: int = 0
    split_workers: int = 1
    build_workers: int = 4
    phantom_mode: bool = False
    phantom_delay_ms: int = 400
    phantom_reverb_mix: float = 0.4
    phantom_lowpass_hz: int = 3800
    phantom_orig_fade_ms: int = 0
    phantom_tts_fade_ms: int = 0
    phantom_virtual_fade: bool = False
    follow_translation_overhang_ms: int = 3000
    tts_check_artifact: bool = True
    follow_original_rate: float = 1.15


@dataclass(frozen=True)
class AudioStageInput:
    audio_path: str
    reference_audio_path: str
    reference_identity: str
    output_dir: str
    blocks: Sequence[Any]
    config: AudioRenderConfig


@dataclass(frozen=True)
class AudioStageResult:
    output_wav: str
    output_mp3: str
    segments: tuple[AudioSegmentRecord, ...]
    placements: tuple[SegmentPlacement, ...]
    high_quality_recipe: str
    metadata_report: Any
    mode_name: str
