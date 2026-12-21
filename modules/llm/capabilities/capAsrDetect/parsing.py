"""Response parser for ``capAsrDetect``."""
from __future__ import annotations

import json
import re


def _extract_json_object(raw: str) -> dict | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    text = re.sub(r"^\s*```(?:json)?\s*\n?|\n?```\s*$", "", raw.strip(), flags=re.IGNORECASE)
    try:
        parsed = json.loads(text)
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


def parse_asr_detect_response(raw: str, valid_indices: set[int]) -> set[int] | None:
    """Parse ``{"flagged": [int, ...]}`` into a filtered set of valid indices."""
    obj = _extract_json_object(raw)
    if obj is None:
        return None
    raw_flagged = obj.get("flagged")
    if not isinstance(raw_flagged, list):
        return None
    out: set[int] = set()
    for item in raw_flagged:
        if type(item) is int and item in valid_indices:
            out.add(item)
    return out
