"""ASR stage persistence and cache boundary helpers."""
from __future__ import annotations

from dataclasses import asdict
import os

from ..storage import contains, document_digest, initialize_project, read_text, save_text
from ..subtitles.vtt_adapter import VTTAdapter
from ..task_cache import FileResultCache, create_result_cache
from ..vad.contracts import AsrSlice
from ..vad.models import SpeechRegion
from ..vtt_parser import VTTBlock


def _format_vtt_timestamp(ms: int) -> str:
    ms = max(0, int(ms))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, milli = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}.{milli:03d}"


def serialize_subtitle_block(block) -> dict:
    """Serialize a subtitle block with optional ASR parent-span lineage."""
    row = {
        "source_block_id": str(block.index),
        "source_start_ms": int(block.start_ms),
        "source_end_ms": int(block.end_ms),
        "index": block.index,
        "start_ms": block.start_ms,
        "end_ms": block.end_ms,
        "speaker": block.speaker,
        "text": block.text,
        "source_text": getattr(block, "source_text", ""),
        "skip_tts": getattr(block, "skip_tts", False),
    }
    if getattr(block, "asr_slice", None) is not None:
        row["asr_slice"] = asdict(block.asr_slice)
    aligned = getattr(block, "aligned_sentence", None)
    source_block_id = getattr(aligned, "source_block_id", None)
    if source_block_id:
        row["source_block_id"] = str(source_block_id)
        source_start_ms = getattr(aligned, "source_start_ms", None)
        source_end_ms = getattr(aligned, "source_end_ms", None)
        if source_start_ms is not None:
            row["source_start_ms"] = int(source_start_ms)
        if source_end_ms is not None:
            row["source_end_ms"] = int(source_end_ms)
    return row


def deserialize_subtitle_blocks(rows: list[dict]) -> list[VTTBlock]:
    """Reconstruct VTTBlock objects with optional ASR parent-span lineage from serialized dicts."""
    from types import SimpleNamespace

    if not isinstance(rows, list):
        raise ValueError("字幕块列表必须是 JSON 数组")
    blocks: list[VTTBlock] = []
    for pos, row in enumerate(rows):
        if not isinstance(row, dict):
            raise ValueError(f"字幕块 #{pos} 格式无效")
        raw_start = row.get("start_ms")
        raw_end = row.get("end_ms")
        raw_text = row.get("text")
        if (
            isinstance(raw_start, bool)
            or not isinstance(raw_start, (int, float))
            or isinstance(raw_end, bool)
            or not isinstance(raw_end, (int, float))
            or not isinstance(raw_text, str)
        ):
            raise ValueError(f"字幕块 #{pos} 缺少有效时间戳或文本")
        index_val = row.get("index", pos)
        if isinstance(index_val, bool) or not isinstance(index_val, int):
            index_val = pos
        start_ms = max(0, int(round(raw_start)))
        end_ms = max(start_ms, int(round(raw_end)))
        speaker_raw = row.get("speaker")
        speaker = str(speaker_raw) if speaker_raw is not None and str(speaker_raw) != "" else None
        source_text = str(row.get("source_text") or "")
        skip_tts = bool(row.get("skip_tts", False))
        block = VTTBlock(
            index=index_val,
            start_ms=start_ms,
            end_ms=end_ms,
            text=raw_text,
            speaker=speaker,
            skip_tts=skip_tts,
            source_text=source_text,
        )
        raw_slice = row.get("asr_slice")
        if isinstance(raw_slice, dict):
            value = dict(raw_slice)
            value["region_ids"] = tuple(value.get("region_ids", ()))
            block.asr_slice = AsrSlice(**value)
        source_block_id = row.get("source_block_id")
        if isinstance(source_block_id, str) and source_block_id:
            source_start = row.get("source_start_ms")
            source_end = row.get("source_end_ms")
            resolved_source_start: int | None = None
            resolved_source_end: int | None = None
            if isinstance(source_start, (int, float)) and not isinstance(source_start, bool):
                resolved_source_start = min(int(round(source_start)), start_ms)
            if isinstance(source_end, (int, float)) and not isinstance(source_end, bool):
                resolved_source_end = max(int(round(source_end)), end_ms)
            block.aligned_sentence = SimpleNamespace(
                id=f"{source_block_id}-sentence-{block.index}",
                source_block_id=source_block_id,
                start_ms=start_ms,
                end_ms=end_ms,
                text=source_text or raw_text,
                source_region_ids=(source_block_id,),
                method="reviewed-blocks",
                confidence="high",
                sentence_type="unknown",
                source_start_ms=resolved_source_start,
                source_end_ms=resolved_source_end,
            )
        blocks.append(block)
    return blocks


def write_asr_subtitles(output_dir: str, blocks, filename: str = "raw.vtt") -> str:
    """Persist ASR or detected blocks as an inspectable WebVTT document."""
    initialize_project(output_dir)
    path = os.path.join(os.path.join(output_dir, "asr_subtitles"), filename)
    lines = ["WEBVTT", ""]
    for b in blocks:
        lines.append(str(b.index + 1))
        lines.append(
            f"{_format_vtt_timestamp(b.start_ms)} --> {_format_vtt_timestamp(b.end_ms)}"
        )
        lines.append(f"{b.speaker}：{b.text or ''}" if b.speaker else b.text or "")
        lines.append("")
    return save_text(path, "\n".join(lines))


def load_cached_asr_with_meta(
    output_dir: str,
    asr_kwargs: dict | None,
    expected_key: str | None = None,
    *,
    cache_dir: str | None = None,
) -> tuple[list[VTTBlock], str, str, dict] | None:
    """Load the completed ASR stage boundary and cache record if digest matches."""
    settings = asr_kwargs or {}
    configured = str(
        settings.get("output_language", settings.get("language", "ja"))
    ).strip().lower()
    language = "zh" if configured.startswith("zh") else "ja"
    record = None
    if expected_key:
        effective_cache_dir = cache_dir
        if not effective_cache_dir:
            return None
        record = create_result_cache(effective_cache_dir, "asr_stage_results").load(expected_key)
        if not record:
            return None
    filename = "raw.vtt"
    if record:
        filename = record.get("artifact_filename", filename)
    if filename not in {"raw.vtt", "detected.vtt"}:
        return None
    path = os.path.join(output_dir, "asr_subtitles", filename)
    vtt_text = None
    if isinstance(record, dict) and isinstance(record.get("vtt_text"), str):
        import hashlib
        digest = hashlib.sha256(record["vtt_text"].encode("utf-8")).hexdigest()
        if record.get("sha256") and record.get("sha256") != digest:
            return None
        vtt_text = record["vtt_text"]
        path = f"cache:asr_stage_results/{expected_key}"
    else:
        if not contains(path) or (record and record.get("sha256") != document_digest(path)):
            return None
        try:
            vtt_text = read_text(path)
        except OSError:
            return None
    try:
        blocks = [
            VTTBlock.from_subtitle_block(block)
            for block in VTTAdapter().parse_text(vtt_text).blocks
        ]
    except (OSError, ValueError):
        return None
    if not blocks:
        return None
    lineage = record.get("block_lineage") if isinstance(record, dict) else None
    if isinstance(lineage, list) and len(lineage) == len(blocks):
        for block, meta in zip(blocks, lineage):
            if not isinstance(meta, dict):
                continue
            if isinstance(meta.get("source_text"), str) and meta["source_text"]:
                block.source_text = meta["source_text"]
            if isinstance(meta.get("skip_tts"), bool):
                block.skip_tts = meta["skip_tts"]
            if isinstance(meta.get("asr_slice"), dict):
                try:
                    value = dict(meta["asr_slice"])
                    value["region_ids"] = tuple(value.get("region_ids", ()))
                    block.asr_slice = AsrSlice(**value)
                except (TypeError, ValueError):
                    return None
            source_block_id = meta.get("source_block_id")
            if isinstance(source_block_id, str) and source_block_id:
                from types import SimpleNamespace
                block.aligned_sentence = SimpleNamespace(
                    id=f"{source_block_id}-sentence-{block.index}",
                    source_block_id=source_block_id,
                    start_ms=block.start_ms,
                    end_ms=block.end_ms,
                    text=block.source_text or block.text,
                    source_region_ids=(source_block_id,),
                    method="cached-asr",
                    confidence="medium",
                    sentence_type="unknown",
                    source_start_ms=meta.get("source_start_ms"),
                    source_end_ms=meta.get("source_end_ms"),
                )
    return blocks, language, path, (record or {})


def load_cached_asr(
    output_dir: str,
    asr_kwargs: dict | None,
    expected_key: str | None = None,
    *,
    cache_dir: str | None = None,
) -> tuple[list[VTTBlock], str, str] | None:
    """Load the completed ASR stage boundary (blocks, language, path)."""
    loaded = load_cached_asr_with_meta(output_dir, asr_kwargs, expected_key, cache_dir=cache_dir)
    if loaded is None:
        return None
    blocks, language, path, _record = loaded
    return blocks, language, path


def _render_asr_vtt(blocks: list[VTTBlock] | tuple[VTTBlock, ...]) -> str:
    lines = ["WEBVTT", ""]
    for block in blocks:
        lines.append(str(block.index + 1))
        lines.append(
            f"{_format_vtt_timestamp(block.start_ms)} --> {_format_vtt_timestamp(block.end_ms)}"
        )
        text = block.text or ""
        if block.speaker:
            text = f"{block.speaker}：{text}"
        lines.append(text)
        lines.append("")
    return "\n".join(lines)


def save_cached_asr(
    output_dir: str,
    cache_key_value: str,
    *,
    filename: str,
    preserve_source_timeline: bool,
    detect_summary: dict | None,
    coarse_slices: tuple[SpeechRegion, ...] | list[SpeechRegion],
    blocks: list[VTTBlock] | tuple[VTTBlock, ...],
    cache_dir: str | None = None,
) -> None:
    if not cache_dir:
        return
    import hashlib
    cached_path = os.path.join(output_dir, "asr_subtitles", filename)
    if contains(cached_path):
        vtt_text = read_text(cached_path)
    else:
        vtt_text = _render_asr_vtt(blocks)
    digest = hashlib.sha256(vtt_text.encode("utf-8")).hexdigest()
    FileResultCache(cache_dir, "asr_stage_results").save(
        cache_key_value,
        {
            "sha256": digest,
            "vtt_text": vtt_text,
            "artifact_filename": filename,
            "preserve_source_timeline": preserve_source_timeline,
            "detect_summary": detect_summary,
            "coarse_slices": [
                {
                    "start": r.start,
                    "end": r.end,
                    "speech_start_ms": r.speech_start_ms,
                    "speech_end_ms": r.speech_end_ms,
                }
                for r in coarse_slices
            ],
            "block_lineage": [serialize_subtitle_block(b) for b in blocks],
        },
    )
