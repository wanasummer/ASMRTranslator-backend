"""Deterministic non-JIS Simplified Chinese character guard for Japanese ASR."""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Protocol

_CJK_HANZI_RE = re.compile(r"[\u4e00-\u9fff]")


def has_cjk_hanzi(text: str) -> bool:
    """Return True iff ``text`` contains at least one CJK unified ideograph."""
    return bool(text and _CJK_HANZI_RE.search(text))


def find_non_jis_simplified_hanzi(text: str) -> tuple[str, ...]:
    """Return unique CJK characters absent from JIS (euc_jis_2004) but present in GB2312."""
    if not text:
        return ()
    seen: set[str] = set()
    found: list[str] = []
    for ch in text:
        if ch in seen or not _CJK_HANZI_RE.match(ch):
            continue
        try:
            ch.encode("euc_jis_2004")
            continue
        except UnicodeEncodeError:
            pass
        try:
            ch.encode("gb2312")
        except UnicodeEncodeError:
            continue
        seen.add(ch)
        found.append(ch)
    return tuple(found)


@dataclass(frozen=True)
class LanguageGuardResult:
    """Outcome of checking a Japanese ASR transcript for Chinese contamination."""

    flagged: bool
    reason: str = ""
    offending_chars: tuple[str, ...] = ()


class AsrLanguageGuard(Protocol):
    """Port for deterministic Japanese-ASR Chinese-contamination guards."""

    def check(self, text: str) -> LanguageGuardResult: ...


class NonJisSimplifiedAsrGuard:
    """Flag text containing Simplified Chinese characters absent from JIS X 0208/0213."""

    def check(self, text: str) -> LanguageGuardResult:
        chars = find_non_jis_simplified_hanzi(text)
        if chars:
            return LanguageGuardResult(True, "non_jis_simplified_hanzi", chars)
        return LanguageGuardResult(False)
