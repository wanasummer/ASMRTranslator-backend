"""Transcribe the primary timeline with additional engines, without re-segmenting."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Protocol

from ..error import ASRError, descriptor
from ..task_cache import ResultCache, SqliteResultCache, cache_key, file_digest, public_settings
from ..vtt_parser import VTTBlock
from .atomic import recognize_segment_payload
from .factory import get_available_asr_backends


@dataclass(frozen=True)
class ReferenceEngine:
    backend: str
    kwargs: dict


@dataclass(frozen=True)
class ReferenceInput:
    audio_path: str
    primary: str
    blocks: tuple[VTTBlock, ...]


class ReferenceStage(Protocol):
    def run(self, value: ReferenceInput) -> dict[int, dict[str, str]]: ...


def parse_references(items: list, primary: str) -> tuple[ReferenceEngine, ...]:
    if not isinstance(items, list):
        raise ValueError("校对 ASR 配置必须是数组")
    seen = {primary}
    engines = []
    for item in items:
        if not isinstance(item, dict) or item.get("backend") not in get_available_asr_backends():
            raise ValueError("未知的校对 ASR 引擎")
        backend = item["backend"]
        kwargs = item.get("kwargs", {})
        if backend in seen or not isinstance(kwargs, dict):
            raise ValueError("校对 ASR 引擎重复或参数无效")
        if kwargs.get("output_language", kwargs.get("language", "ja")) != "ja":
            raise ValueError("校对 ASR 需要日语输出")
        engines.append(ReferenceEngine(backend, dict(kwargs)))
        seen.add(backend)
    return tuple(engines)


class IntervalReferences:
    def __init__(self, engines: tuple[ReferenceEngine, ...], cache: ResultCache,
                 workers: int, recognize: Callable | None = None):
        self.engines = engines
        self.cache = cache
        self.workers = workers
        self.recognize = recognize or recognize_segment_payload

    def run(self, value: ReferenceInput) -> dict[int, dict[str, str]]:
        rows = [b for b in value.blocks if not b.skip_tts and b.text.strip()]
        result = {b.index: {value.primary: b.text} for b in rows}
        if not self.engines or not rows:
            return result
        digest = file_digest(value.audio_path)

        def recognize(block: VTTBlock) -> str:
            key = cache_key([1, digest, engine.backend, settings, block.start_ms, block.end_ms])
            cached = self.cache.load(key)
            if isinstance(cached, str):
                return cached
            try:
                response = self.recognize({"audio_path": value.audio_path, "start_ms": block.start_ms,
                    "end_ms": block.end_ms, "asr_backend": engine.backend, "asr_kwargs": engine.kwargs})
                if response["language"] != "ja":
                    raise ASRError(descriptor("ASR_RESPONSE_INVALID"), detail="校对引擎未返回日语")
                text = response["text"]
            except ASRError as exc:
                exc.context.update(backend=engine.backend, segment=block.index)
                self.cache.fail(key, exc)
                raise
            self.cache.save(key, text)
            return text

        for engine in self.engines:
            settings = public_settings(engine.kwargs)
            print(f"       [asr] {engine.backend} 校对 {len(rows)} 个片段")
            workers = 1 if engine.backend == "moss-transcribe-diarize" else self.workers
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for block, text in zip(rows, pool.map(recognize, rows)):
                    result[block.index][engine.backend] = text
        return result


def create_reference_stage(engines: tuple[ReferenceEngine, ...], output_dir: str,
                           workers: int) -> ReferenceStage:
    return IntervalReferences(engines, SqliteResultCache(output_dir, "asr_references"), workers)
