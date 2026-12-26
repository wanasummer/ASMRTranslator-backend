"""Stateless atomic single-segment ASR recognition for external clients."""
from __future__ import annotations

import asyncio
import os
import tempfile
import wave
from pathlib import Path
from typing import Any, Mapping

from ..error import ASRError
from ..vad.models import SpeechRegion
from .base import DocumentASRAdapter
from .cloud_audio import wav_duration
from .factory import create_asr
from .no_speech import ASRNoSpeechError
from .segmentation.extraction import extract_chunk


def _parse_positive_ms(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(label)
    numeric = float(value)
    if not (numeric == numeric) or numeric in (float("inf"), float("-inf")):
        raise ValueError(label)
    return numeric


def _measure_clip_duration(clip_path: str, fallback_sec: float) -> float:
    try:
        measured = wav_duration(clip_path)
    except (OSError, wave.Error, EOFError):
        return fallback_sec
    return measured if measured > 0 else fallback_sec


async def _recognize_async(
    payload: Mapping[str, Any],
    *,
    adapter_factory=create_asr,
    chunk_extractor=extract_chunk,
) -> dict[str, Any]:
    audio_path = str(payload.get("audio_path") or payload.get("audioPath") or "").strip()
    if not audio_path or not os.path.isfile(audio_path):
        raise ValueError("原声音频文件不存在")

    raw_start = payload.get("start_ms") if payload.get("start_ms") is not None else payload.get("startMs")
    raw_end = payload.get("end_ms") if payload.get("end_ms") is not None else payload.get("endMs")
    start_ms = _parse_positive_ms(raw_start, "语音识别区间无效")
    end_ms = _parse_positive_ms(raw_end, "语音识别区间无效")
    if start_ms < 0 or end_ms <= start_ms:
        raise ValueError("语音识别区间无效")

    backend = str(payload.get("asr_backend") or payload.get("asrBackend") or "fish-asr").strip() or "fish-asr"
    asr_kwargs = payload.get("asr_kwargs") if payload.get("asr_kwargs") is not None else payload.get("asrKwargs")
    if asr_kwargs is not None and not isinstance(asr_kwargs, Mapping):
        raise ValueError("asr_kwargs 必须是 JSON 对象")
    kwargs = dict(asr_kwargs or {})

    adapter = adapter_factory(backend, **kwargs)
    if not adapter.is_configured():
        raise ASRError(f"未配置 {adapter.name} 所需凭据或服务地址")

    start_sec = start_ms / 1000.0
    end_sec = end_ms / 1000.0
    fallback_sec = max(0.001, end_sec - start_sec)

    with tempfile.TemporaryDirectory(prefix="asmr_recognize_") as tmpdir:
        clip_path = str(Path(tmpdir) / "segment.wav")
        chunk_extractor(audio_path, start_sec, end_sec, clip_path, sample_rate=24000, channels=2)
        actual_sec = _measure_clip_duration(clip_path, fallback_sec)

        if isinstance(adapter, DocumentASRAdapter):
            single_slice = SpeechRegion(
                start=0.0,
                end=actual_sec,
                speech_start_ms=0,
                speech_end_ms=max(1, round(actual_sec * 1000)),
            )
            try:
                result = await adapter.transcribe_document(clip_path, slices=[single_slice])
                text = "".join(
                    block.text.strip()
                    for block in getattr(result, "blocks", [])
                    if getattr(block, "text", "").strip()
                )
                raw_lang = str(
                    getattr(result, "language", None)
                    or kwargs.get("output_language")
                    or kwargs.get("language")
                    or "ja"
                )
            except ASRNoSpeechError:
                text = ""
                raw_lang = str(kwargs.get("output_language") or kwargs.get("language") or "ja")
        else:
            call_lang = str(kwargs.get("language") or "ja")
            try:
                result = await adapter.transcribe(clip_path, language=call_lang, timestamps=True)
                text = (getattr(result, "text", None) or "").strip()
                if not text:
                    segments = getattr(result, "segments", None) or []
                    text = "".join(
                        seg.text.strip()
                        for seg in segments
                        if getattr(seg, "text", "").strip()
                    )
                raw_lang = str(getattr(result, "language_code", None) or call_lang)
            except ASRNoSpeechError:
                text = ""
                raw_lang = call_lang

    language = "zh" if raw_lang.strip().lower().startswith("zh") else "ja"
    return {
        "success": True,
        "text": text,
        "language": language,
        "backend": adapter.name,
    }


def recognize_segment_payload(
    payload: Mapping[str, Any],
    *,
    adapter_factory=create_asr,
    chunk_extractor=extract_chunk,
) -> dict[str, Any]:
    """Recognize speech in one original audio interval synchronously."""
    if not isinstance(payload, Mapping):
        raise ValueError("语音识别请求必须是 JSON 对象")
    return asyncio.run(
        _recognize_async(
            payload,
            adapter_factory=adapter_factory,
            chunk_extractor=chunk_extractor,
        )
    )
