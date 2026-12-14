"""Anti-hallucination chunk partitioning and local script candidate selection."""

from __future__ import annotations

from typing import Mapping, Sequence

from ...contracts import TextRow


def _row_char_cost(block: TextRow, transcripts: Mapping[int, Mapping[str, str]] | None) -> int:
    base = len((getattr(block, "text", "") or "").strip())
    if not transcripts:
        return base
    per_engine = transcripts.get(block.index)
    if not per_engine:
        return base
    return base + sum(len(str(v or "")) for v in per_engine.values())


def partition_proofreading_chunks(
    blocks: Sequence[TextRow],
    transcripts: Mapping[int, Mapping[str, str]] | None = None,
    *,
    max_items: int = 12,
    max_chars: int = 1800,
    min_items_for_pause_cut: int = 6,
    pause_cut_gap_ms: int = 1500,
) -> list[list[TextRow]]:
    """Split blocks into bounded chunks, preferring natural pauses before capping."""
    if not blocks:
        return []
    chunks: list[list[TextRow]] = []
    current: list[TextRow] = []
    current_chars = 0

    for block in blocks:
        cost = _row_char_cost(block, transcripts)
        if current:
            prev_end = getattr(current[-1], "end_ms", None)
            cur_start = getattr(block, "start_ms", None)
            has_pause = (
                isinstance(prev_end, int)
                and isinstance(cur_start, int)
                and (cur_start - prev_end) >= pause_cut_gap_ms
            )
            hits_cap = len(current) >= max_items or (current_chars + cost > max_chars)
            hits_pause = len(current) >= min_items_for_pause_cut and has_pause
            if hits_cap or hits_pause:
                chunks.append(current)
                current = []
                current_chars = 0

        current.append(block)
        current_chars += cost

    if current:
        chunks.append(current)
    return chunks


def select_script_candidates(
    lines: tuple[str, ...],
    position: int,
    total: int,
    last_match: int | None,
    chunk_texts: Sequence[str],
    *,
    budget: int = 8000,
) -> dict[int, str]:
    """Select a bounded 1-based candidate window of script lines for one chunk."""
    if not lines:
        return {}
    center = (
        last_match
        if last_match is not None
        else round(position * (len(lines) - 1) / max(1, total - 1))
    )
    phrases = [
        text.strip(" 。？！、!?")
        for text in chunk_texts
        if isinstance(text, str)
    ]
    phrases = sorted(
        {phrase for phrase in phrases if len(phrase) >= 5},
        key=len,
        reverse=True,
    )
    if phrases:
        hits = [i for i, line in enumerate(lines) if any(phrase in line for phrase in phrases)]
        if hits:
            center = min(hits, key=lambda i: abs(i - center))

    selected: dict[int, str] = {}
    remaining = max(0, int(budget))
    for distance in range(len(lines)):
        indices = (center,) if distance == 0 else (center + distance, center - distance)
        for i in indices:
            if 0 <= i < len(lines):
                cost = len(lines[i]) + 10
                if cost > remaining and selected:
                    return dict(sorted(selected.items()))
                selected[i + 1] = lines[i]
                remaining = max(0, remaining - cost)
    return dict(sorted(selected.items()))
