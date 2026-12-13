"""Persist audit records for per-segment subtitle decisions."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from ..llm.contracts import SegmentDecision
from ..storage import initialize_project, save_json


def write_segment_decisions_audit(
    output_dir: str,
    blocks: Sequence[object],
    decisions: dict[int, SegmentDecision],
    *,
    source: str,
    summary: str,
    user_prompt: str,
    transcripts: dict[int, dict[str, str]] | None = None,
) -> str:
    """Save keep/delete decisions and reasons into the project SQLite database."""
    initialize_project(output_dir)
    kept_count = sum(1 for d in decisions.values() if d.action == "keep")
    deleted_count = sum(1 for d in decisions.values() if d.action == "delete")
    records = []
    for block in blocks:
        idx = int(getattr(block, "index", 0))
        decision = decisions.get(idx)
        records.append({
            "index": idx,
            "startMs": int(getattr(block, "start_ms", 0)),
            "endMs": int(getattr(block, "end_ms", 0)),
            "speaker": getattr(block, "speaker", None),
            "sourceText": getattr(block, "source_text", "") or getattr(block, "text", ""),
            "action": decision.action if decision else "missing",
            "sentences": list(decision.sentences) if decision else [],
            "reason": decision.reason if decision else "",
        })
        if transcripts:
            records[-1]["asr"] = transcripts[idx]
            records[-1]["scriptLine"] = decision.script_line if decision else ""
    path = Path(output_dir) / "llm_subtitles" / "decisions.json"
    return save_json(
        str(path),
        {
            "schemaVersion": 1,
            "source": source,
            "summary": summary,
            "userPrompt": user_prompt,
            "keptCount": kept_count,
            "deletedCount": deleted_count,
            "records": records,
        },
    )
