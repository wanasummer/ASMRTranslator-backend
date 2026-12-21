"""Response parser for ``capAsrBoundary``."""
from __future__ import annotations

import json
import re

from ...contracts import AsrBoundaryDecision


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


def parse_asr_boundary_response(raw: str) -> AsrBoundaryDecision | None:
    """Parse strict boolean ``expandLeft`` / ``expandRight`` fields."""
    obj = _extract_json_object(raw)
    if obj is None:
        return None
    raw_left = obj.get("expandLeft") if "expandLeft" in obj else obj.get("expand_left")
    raw_right = obj.get("expandRight") if "expandRight" in obj else obj.get("expand_right")
    if not isinstance(raw_left, bool) or not isinstance(raw_right, bool):
        return None
    raw_reason = obj.get("reason")
    reason = raw_reason.strip() if isinstance(raw_reason, str) else ""
    return AsrBoundaryDecision(expand_left=raw_left, expand_right=raw_right, reason=reason)
