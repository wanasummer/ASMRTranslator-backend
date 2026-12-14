"""Immutable subtitle-stage handoff; implementations copy legacy mutable blocks."""

from dataclasses import dataclass, field
from typing import Literal, Protocol
from ..llm.contracts import ReferenceSpan
from ..vtt_parser import VTTBlock


@dataclass(frozen=True)
class SubtitleStageInput:
    blocks: tuple[VTTBlock, ...]
    source: Literal["subtitles", "asr"] = "subtitles"
    preserve_timeline: bool = False
    preserve_source_timeline: bool = False
    transcripts: dict[int, dict[str, str]] = field(default_factory=dict)
    script_lines: tuple[str, ...] = ()
    reference_spans: tuple[ReferenceSpan, ...] = ()
    fail_open: bool = False


@dataclass(frozen=True)
class SubtitleStageResult:
    blocks: tuple[VTTBlock, ...]
    stats: dict[str, int | bool]
    warnings: tuple[str, ...] = ()


class SubtitleStage(Protocol):
    def run(self, value: SubtitleStageInput) -> SubtitleStageResult: ...
