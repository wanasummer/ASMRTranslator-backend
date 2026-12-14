"""Preserve imported source text and parsed rows before downstream transformation."""
import os
from pathlib import Path
from typing import Iterable, Protocol

from ..storage import initialize_project, save_bytes, save_json, save_text


class ImportedSubtitleRow(Protocol):
    index: int
    start_ms: int
    end_ms: int
    text: str
    speaker: str | None


def save_subtitle_source(output_dir: str, source: str) -> None:
    path = Path(source)
    if path.is_file():
        save_bytes(Path(output_dir) / 'inputs/subtitle-source', path.read_bytes(), 'application/octet-stream')


def save_imported_subtitles(output_dir: str, blocks: Iterable[ImportedSubtitleRow]) -> None:
    root = Path(output_dir)
    save_json(root / 'inputs/subtitle-blocks', [
        {'index': row.index, 'start_ms': row.start_ms, 'end_ms': row.end_ms,
         'text': row.text, 'speaker': row.speaker} for row in blocks
    ])


def _format_vtt_timestamp(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"


def write_optimized_subtitles(output_dir: str, blocks) -> str:
    """Persist an optimized WebVTT document for inspection."""
    initialize_project(output_dir)
    path = os.path.join(os.path.join(output_dir, "llm_subtitles"), "optimized.vtt")
    lines = ["WEBVTT", ""]
    for b in blocks:
        lines.append(str(b.index + 1))
        lines.append(
            f"{_format_vtt_timestamp(b.start_ms)} --> {_format_vtt_timestamp(b.end_ms)}"
        )
        text = b.text or ""
        if b.speaker:
            text = f"{b.speaker}：{text}"
        if getattr(b, "skip_tts", False):
            text = f"{text}【已跳过翻译】"
        lines.append(text)
        lines.append("")
    return save_text(path, "\n".join(lines))


def write_parsed_vtt_snapshot(output_dir: str, rows: list[dict]) -> str:
    """Persist serialized parsed subtitle rows for audio/timeline stages."""
    return save_json(os.path.join(output_dir, "debug", "_parsed_vtt.json"), rows)
