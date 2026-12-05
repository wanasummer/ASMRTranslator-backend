"""Response parsing for single-segment keep/delete JSON decisions."""

from __future__ import annotations

import json
import re

from ....text_normalization import _normalize_tags, _sanitize_symbols
from ...contracts import SegmentDecision

_DELETE_ACTIONS = frozenset({"delete", "drop", "remove", "skip"})
_KEEP_ACTIONS = frozenset({"keep", "polish", "translate", "modify", "rewrite", ""})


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
