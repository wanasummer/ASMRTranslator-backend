"""Stable ports for reusable text generation and domain-specific capabilities."""

from dataclasses import dataclass, field
from typing import Literal, Protocol, Sequence
from ..task_cache import ResultCache


class TextRow(Protocol):
    index: int
    text: str
    speaker: str | None


class TimedSourceRow(TextRow, Protocol):
    source_text: str
    start_ms: int
    end_ms: int


@dataclass(frozen=True)
class RestructureOperation:
    """One subtitle-block edit. ``indices`` are stable row identifiers in draft order."""
    kind: Literal["modify", "delete", "merge"]
    indices: tuple[int, ...]
    text: str = ""
    reason: str = ""


@dataclass(frozen=True)
class RestructurePlan:
    operations: tuple[RestructureOperation, ...]
    rejected: tuple[str, ...] = field(default=())


@dataclass(frozen=True)
class SegmentDecision:
    """Decision for one source segment: keep (with translated/polished sentences) or delete."""
    index: int
    action: Literal["keep", "delete"]
    sentences: tuple[str, ...] = ()
    reason: str = ""
    script_line: str = ""


class ScriptMatcher(Protocol):
    async def match(self, lines: tuple[str, ...], previous: Sequence[str],
                    current: dict[str, str], following: Sequence[TextRow],
                    position: int, total: int, last_match: int | None) -> int | None: ...


@dataclass(frozen=True)
class Proofreading:
    transcripts: dict[int, dict[str, str]]
    lines: tuple[str, ...]
    matcher: ScriptMatcher


class TextGenerator(Protocol):
    cache: ResultCache | None
    def request_key(self, system: str, user: str, max_tokens: int | None) -> str: ...
    async def complete(self, system: str, user: str, max_tokens: int | None = None) -> str: ...


class Summary(Protocol):
    async def summarize(self, blocks: Sequence[TextRow]) -> str: ...


class Translation(Protocol):
    async def optimize_from_japanese(self, block: TextRow, japanese: str) -> str: ...


class Polish(Protocol):
    async def optimize_chinese_text(self, block: TextRow, chinese: str) -> str: ...
    async def optimize_japanese_text(self, block: TextRow, japanese: str) -> str: ...


class Restructure(Protocol):
    async def plan(self, rows: Sequence[TimedSourceRow], summary: str, instruction: str) -> RestructurePlan: ...


class SegmentOptimize(Protocol):
    async def process(
        self,
        blocks: Sequence[TextRow],
        summary: str,
        *,
        source: Literal["asr", "subtitles"] = "asr",
        user_prompt: str = "",
        allow_split: bool = True,
        proof: Proofreading | None = None,
    ) -> dict[int, SegmentDecision]: ...


class Provider(Protocol):
    def endpoint(self) -> str: ...
    def headers(self) -> dict: ...
    def payload(self, system: str, user: str, max_tokens: int | None = None) -> dict: ...
    def parse(self, value: object) -> str: ...
    def is_direct_gemini(self) -> bool: ...
