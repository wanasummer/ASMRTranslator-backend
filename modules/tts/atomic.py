"""Stateless atomic single-segment TTS synthesis for external clients."""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Mapping
from uuid import uuid4

from ..error import TTSError
from .consumer import get_default_voice_map, prepare_text_for_adapter
from .factory import create_tts
from .models import TTSSegmentContext
from .references import arrangement_segment


def _build_segment_row(work_dir: Path, text: str, speaker: str | None, reference_ctx: Mapping[str, Any]) -> dict[str, Any]:
    index = reference_ctx.get("index")
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError("reference_context 缺少有效的整数 index")
    row: dict[str, Any] = {"index": index, "text": text}
    if speaker is not None:
        row["speaker"] = speaker
    block_id = reference_ctx.get("source_block_id", reference_ctx.get("sourceBlockId"))
    start_ms = reference_ctx.get("source_start_ms", reference_ctx.get("sourceStartMs"))
    end_ms = reference_ctx.get("source_end_ms", reference_ctx.get("sourceEndMs"))
    if block_id is not None and start_ms is not None and end_ms is not None:
        row["source_block_id"] = str(block_id)
        row["source_start_ms"] = int(start_ms)
        row["source_end_ms"] = int(end_ms)
    processing = reference_ctx.get("reference_audio_processing", reference_ctx.get("referenceAudioProcessing"))
    if processing in ("processed", "original"):
        row["reference_audio_processing"] = processing
    return arrangement_segment(work_dir, row)


def _create_fresh_adapter(backend: str, tts_kwargs: Mapping[str, Any] | None):
    voice_map = get_default_voice_map(backend)
    kwargs = dict(tts_kwargs or {})
    default_voice = kwargs.pop("default_voice", None)
    if default_voice:
        voice_map = {key: default_voice for key in voice_map}
    return create_tts(backend, voice_map=voice_map, **kwargs)


def _resolve_target_path(output_path: str | None, output_dir: str | None, extension: str) -> Path:
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    if output_dir:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        return directory / f"{uuid4().hex}{extension}"
    raise ValueError("必须提供 output_path 或 output_dir")


async def _synthesize_async(payload: Mapping[str, Any], *, adapter_factory=_create_fresh_adapter) -> dict[str, Any]:
    text = str(payload.get("text") or "")
    if not text.strip():
        raise ValueError("中文字幕为空，无法合成音频")

    backend = str(payload.get("tts_backend") or payload.get("ttsBackend") or "edge-tts").strip()
    if backend == "subtitles-only":
        raise TTSError("当前为只生成字幕模式，请先切换 TTS 引擎")

    speaker = payload.get("speaker")
    if speaker is not None:
        speaker = str(speaker)
    rate = str(payload.get("rate") or "+0%")
    pitch = str(payload.get("pitch") or "+0Hz")
    tts_kwargs = payload.get("tts_kwargs") if payload.get("tts_kwargs") is not None else payload.get("ttsKwargs")
    if tts_kwargs is not None and not isinstance(tts_kwargs, Mapping):
        raise ValueError("tts_kwargs 必须是 JSON 对象")

    root_adapter = adapter_factory(backend, tts_kwargs)
    active_adapter = root_adapter
    try:
        ref_ctx = payload.get("reference_context") or payload.get("referenceContext")
        if isinstance(ref_ctx, Mapping):
            raw_work = ref_ctx.get("work_dir") or ref_ctx.get("workDir")
            if raw_work:
                segment = _build_segment_row(Path(str(raw_work)), text, speaker, ref_ctx)
                if callable(getattr(type(active_adapter), "bind_segment", None)):
                    active_adapter = active_adapter.bind_segment(segment)
                if callable(getattr(type(active_adapter), "for_segment", None)):
                    active_adapter = active_adapter.for_segment(TTSSegmentContext.from_segment(segment))

        target = _resolve_target_path(
            payload.get("output_path") or payload.get("outputPath"),
            payload.get("output_dir") or payload.get("outputDir"),
            getattr(active_adapter, "output_extension", ".mp3"),
        )
        normalized_text = prepare_text_for_adapter(active_adapter, text)
        voice = active_adapter.get_voice_for_speaker(speaker)
        await active_adapter.synthesize(normalized_text, voice, str(target), rate=rate, pitch=pitch)
    finally:
        await active_adapter.aclose()
        if active_adapter is not root_adapter:
            await root_adapter.aclose()

    if not target.is_file() or target.stat().st_size == 0:
        raise TTSError("TTS 未返回有效音频")
    return {"success": True, "path": str(target)}


def synthesize_segment_payload(payload: Mapping[str, Any], *, adapter_factory=_create_fresh_adapter) -> dict[str, Any]:
    """Synthesize a single text segment synchronously and return ``{"success": True, "path": ...}``."""
    if not isinstance(payload, Mapping):
        raise ValueError("合成请求必须是 JSON 对象")
    return asyncio.run(_synthesize_async(payload, adapter_factory=adapter_factory))
