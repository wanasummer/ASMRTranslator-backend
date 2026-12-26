"""Persist audit records for per-segment subtitle decisions."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Sequence

from ..llm.contracts import ReferenceSpan, SegmentDecision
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
    reference_spans: Sequence[ReferenceSpan] = (),
    warnings: Sequence[str] = (),
) -> str:
    """Save keep/delete/merge decisions and reasons into the project SQLite database."""
    initialize_project(output_dir)
    kept_count = sum(1 for d in decisions.values() if d.action in ("keep", "merge") and not d.degraded)
    deleted_count = sum(1 for d in decisions.values() if d.action == "delete")
    merged_count = sum(1 for d in decisions.values() if d.action == "merge")
    degraded_count = sum(1 for d in decisions.values() if d.degraded)
    records = []
    for block in blocks:
        idx = int(getattr(block, "index", 0))
        decision = decisions.get(idx)
        record = {
            "index": idx,
            "startMs": int(getattr(block, "start_ms", 0)),
            "endMs": int(getattr(block, "end_ms", 0)),
            "speaker": getattr(block, "speaker", None),
            "sourceText": getattr(block, "source_text", "") or getattr(block, "text", ""),
            "action": decision.action if decision else "missing",
            "sentences": list(decision.sentences) if decision else [],
            "reason": decision.reason if decision else "",
        }
        if decision and decision.merged_indices:
            record["mergedIndices"] = list(decision.merged_indices)
        if decision and decision.degraded:
            record["degraded"] = True
        if transcripts is not None or (decision and decision.script_line):
            record["asr"] = transcripts.get(idx, {}) if transcripts else {}
            record["scriptLine"] = decision.script_line if decision else ""
        records.append(record)
    path = Path(output_dir) / "llm_subtitles" / "decisions.json"
    return save_json(
        str(path),
        {
            "schemaVersion": 2,
            "source": source,
            "summary": summary,
            "userPrompt": user_prompt,
            "keptCount": kept_count,
            "deletedCount": deleted_count,
            "mergedCount": merged_count,
            "degradedCount": degraded_count,
            "referenceSpans": [asdict(span) for span in reference_spans],
            "warnings": list(warnings),
            "records": records,
        },
    )
