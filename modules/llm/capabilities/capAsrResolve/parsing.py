"""Response parser for ``capAsrResolve``."""
from __future__ import annotations

import json
import re

from ...contracts import AsrResolveDecision

_DELETE_ACTIONS = frozenset({"delete", "drop", "remove", "skip"})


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


def parse_asr_resolve_response(raw: str) -> AsrResolveDecision | None:
    """Parse ``{"action": "keep", "text": "..."}`` or ``{"action": "delete"}``."""
    obj = _extract_json_object(raw)
    if obj is None:
        return None
    raw_action = obj.get("action")
    action = raw_action.strip().lower() if isinstance(raw_action, str) else ""
    raw_reason = obj.get("reason")
    reason = raw_reason.strip() if isinstance(raw_reason, str) else ""

    if action in _DELETE_ACTIONS:
        return AsrResolveDecision(action="delete", text="", reason=reason)
    if action == "keep":
        raw_text = obj.get("text")
        if isinstance(raw_text, str) and raw_text.strip():
            return AsrResolveDecision(action="keep", text=raw_text.strip(), reason=reason)
    return None
