"""Response parsing for single-segment keep/delete JSON decisions."""

from __future__ import annotations

import json
import re
from typing import Mapping, Sequence

from ....text_normalization import _normalize_tags, _sanitize_symbols
from ...contracts import SegmentDecision, TextRow

_DELETE_ACTIONS = frozenset({"delete", "drop", "remove", "skip"})
_KEEP_ACTIONS = frozenset({"keep", "polish", "translate", "modify", "rewrite", ""})
_MERGE_ACTIONS = frozenset({"merge", "combine"})


def _extract_json_object(raw: str) -> dict | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = re.sub(r"^\s*```(?:json)?\s*\n?|\n?```\s*$", "", raw.strip(), flags=re.IGNORECASE)
    for candidate in (text,):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except (json.JSONDecodeError, TypeError):
            pass
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        parsed = json.loads(text[start:end + 1])
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_segment_decision(raw: str, index: int) -> SegmentDecision | None:
    """Parse one LLM JSON response into a ``SegmentDecision``, or return ``None`` if invalid.

    A malformed ``keep`` response with empty sentences always returns ``None`` so
    the caller can retry instead of silently converting it into a deletion.
    """
    obj = _extract_json_object(raw)
    if obj is None:
        return None

    reason = obj.get("reason")
    reason_text = reason.strip() if isinstance(reason, str) else ""

    raw_action = obj.get("action")
    action = raw_action.strip().lower() if isinstance(raw_action, str) else ""

    if obj.get("delete") is True or action in _DELETE_ACTIONS:
        return SegmentDecision(index=index, action="delete", sentences=(), reason=reason_text)

    if action not in _KEEP_ACTIONS:
        return None

    raw_sentences = obj.get("sentences")
    if isinstance(raw_sentences, list):
        candidates = raw_sentences
    elif isinstance(obj.get("text"), str):
        candidates = [obj["text"]]
    else:
        return None

    cleaned: list[str] = []
    for item in candidates:
        if not isinstance(item, str):
            continue
        normalized = _sanitize_symbols(_normalize_tags(item.strip()))
        if normalized:
            cleaned.append(normalized)

    if not cleaned:
        return None

    return SegmentDecision(
        index=index,
        action="keep",
        sentences=tuple(cleaned),
        reason=reason_text,
    )


def _extract_json_payload(raw: str) -> object | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = re.sub(r"^\s*```(?:json)?\s*\n?|\n?```\s*$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        pass
    obj_start, obj_end = text.find("{"), text.rfind("}")
    arr_start, arr_end = text.find("["), text.rfind("]")
    candidates: list[str] = []
    if obj_start >= 0 and obj_end > obj_start and (arr_start < 0 or obj_start < arr_start):
        candidates.append(text[obj_start:obj_end + 1])
    if arr_start >= 0 and arr_end > arr_start:
        candidates.append(text[arr_start:arr_end + 1])
    if obj_start >= 0 and obj_end > obj_start:
        candidates.append(text[obj_start:obj_end + 1])
    for candidate in candidates:
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, TypeError):
            continue
    return None


def _clean_sentences(obj: dict) -> list[str]:
    raw_sentences = obj.get("sentences")
    if isinstance(raw_sentences, list):
        candidates = raw_sentences
    elif isinstance(obj.get("text"), str):
        candidates = [obj["text"]]
    else:
        return []
    cleaned: list[str] = []
    for item in candidates:
        if not isinstance(item, str):
            continue
        normalized = _sanitize_symbols(_normalize_tags(item.strip()))
        if normalized:
            cleaned.append(normalized)
    return cleaned


def _resolve_script_line(obj: dict, script_candidates: Mapping[int, str] | None) -> str:
    if not script_candidates:
        return ""
    raw_line = obj.get("scriptLine")
    if raw_line is None:
        raw_line = obj.get("script_line")
    if type(raw_line) is int and raw_line in script_candidates:
        return script_candidates[raw_line]
    return ""


def parse_proofreading_chunk_decisions(
    raw: str,
    chunk: Sequence[TextRow],
    *,
    script_candidates: Mapping[int, str] | None = None,
    allow_merge: bool = True,
    max_merge_count: int = 8,
    max_merge_gap_ms: int = 2500,
    max_merge_duration_ms: int = 20000,
) -> dict[int, SegmentDecision] | None:
    """Parse one chunk proofreading JSON response into per-index ``SegmentDecision``s."""
    if not chunk:
        return {}
    payload = _extract_json_payload(raw)
    if payload is None:
        return None

    items: list[dict] | None = None
    if isinstance(payload, list):
        items = [item for item in payload if isinstance(item, dict)]
    elif isinstance(payload, dict):
        for key in ("items", "decisions", "results", "segments"):
            if isinstance(payload.get(key), list):
                items = [item for item in payload[key] if isinstance(item, dict)]
                break
        if items is None and len(chunk) == 1 and (
            "action" in payload or "sentences" in payload or "text" in payload or "delete" in payload
        ):
            items = [payload]

    if not items:
        return None

    chunk_indices = [block.index for block in chunk]
    pos_by_index = {idx: pos for pos, idx in enumerate(chunk_indices)}
    block_by_index = {block.index: block for block in chunk}
    decisions: dict[int, SegmentDecision] = {}

    for item in items:
        raw_action = item.get("action")
        action = raw_action.strip().lower() if isinstance(raw_action, str) else ""
        reason = item.get("reason")
        reason_text = reason.strip() if isinstance(reason, str) else ""
        matched_script = _resolve_script_line(item, script_candidates)

        if item.get("delete") is True or action in _DELETE_ACTIONS:
            raw_index = item.get("index")
            idx = raw_index if type(raw_index) is int else (chunk_indices[0] if len(chunk) == 1 and raw_index is None else None)
            if idx is None or idx not in block_by_index or idx in decisions:
                continue
            decisions[idx] = SegmentDecision(
                index=idx,
                action="delete",
                sentences=(),
                reason=reason_text,
                script_line=matched_script,
            )
            continue

        if action in _MERGE_ACTIONS:
            raw_indices = item.get("mergeIndices")
            if raw_indices is None:
                raw_indices = item.get("merge_indices")
            if raw_indices is None:
                raw_indices = item.get("indices")

            single_idx: int | None = None
            if isinstance(raw_indices, list) and len(raw_indices) == 1 and type(raw_indices[0]) is int:
                single_idx = raw_indices[0]
            elif raw_indices is None:
                raw_index = item.get("index")
                single_idx = (
                    raw_index
                    if type(raw_index) is int
                    else (chunk_indices[0] if len(chunk) == 1 and raw_index is None else None)
                )
            if single_idx is not None:
                if single_idx not in block_by_index or single_idx in decisions:
                    continue
                cleaned = _clean_sentences(item)
                if not cleaned:
                    continue
                decisions[single_idx] = SegmentDecision(
                    index=single_idx,
                    action="keep",
                    sentences=("".join(cleaned),),
                    reason=reason_text,
                    script_line=matched_script,
                )
                continue

            if not allow_merge:
                continue
            if not isinstance(raw_indices, list) or not all(type(x) is int for x in raw_indices):
                continue
            indices = list(raw_indices)
            if not (2 <= len(indices) <= max_merge_count):
                continue
            if any(x not in pos_by_index or x in decisions for x in indices):
                continue
            positions = [pos_by_index[x] for x in indices]
            if positions != list(range(positions[0], positions[0] + len(positions))):
                continue
            group = [block_by_index[x] for x in indices]
            speakers = {
                getattr(b, "speaker", "").strip()
                for b in group
                if isinstance(getattr(b, "speaker", None), str) and getattr(b, "speaker", "").strip()
            }
            if len(speakers) > 1:
                continue
            if all(
                isinstance(getattr(b, "start_ms", None), int) and isinstance(getattr(b, "end_ms", None), int)
                for b in group
            ):
                if any(
                    group[i + 1].start_ms - group[i].end_ms > max_merge_gap_ms  # type: ignore[attr-defined]
                    for i in range(len(group) - 1)
                ):
                    continue
                total_duration = group[-1].end_ms - group[0].start_ms  # type: ignore[attr-defined]
                if total_duration > max_merge_duration_ms:
                    continue
            cleaned = _clean_sentences(item)
            if not cleaned:
                continue
            lead = indices[0]
            decisions[lead] = SegmentDecision(
                index=lead,
                action="merge",
                sentences=("".join(cleaned),),
                reason=reason_text,
                script_line=matched_script,
                merged_indices=tuple(indices),
            )
            for follower in indices[1:]:
                decisions[follower] = SegmentDecision(
                    index=follower,
                    action="delete",
                    sentences=(),
                    reason=f"merged_into:{lead}",
                )
            continue

        if action in _KEEP_ACTIONS:
            raw_index = item.get("index")
            idx = raw_index if type(raw_index) is int else (chunk_indices[0] if len(chunk) == 1 and raw_index is None else None)
            if idx is None or idx not in block_by_index or idx in decisions:
                continue
            cleaned = _clean_sentences(item)
            if not cleaned:
                continue
            decisions[idx] = SegmentDecision(
                index=idx,
                action="keep",
                sentences=("".join(cleaned),),
                reason=reason_text,
                script_line=matched_script,
            )

    return decisions or None
