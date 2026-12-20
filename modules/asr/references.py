"""Parallel fault-tolerant multi-ASR reference transcription on coarse VAD spans."""
from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field, replace
import inspect
import os
import tempfile
import threading
import time
import unicodedata
from typing import Any, Callable, Protocol, Sequence

import httpx

from ..error import ASRError, PipelineError
from ..network import async_client
from ..pipeline_logger import print_progress
from ..storage import initialize_project, save_json
from ..task_cache import ResultCache, cache_key, create_result_cache, file_digest, public_settings
from ..vad.contracts import AsrSlice
from ..vad.models import SpeechRegion
from ..vad.timeline import speech_bounds_ms
from ..vtt_parser import VTTBlock
from .base import DocumentASRAdapter
from .factory import create_asr, get_available_asr_backends
from .models import ASRResult, AudioChunk
from .no_speech import ASRNoSpeechError
from .qwen_asr_adapter import FunASRAdapter
from .segmentation.extraction import extract_ranges

LOCAL_GPU_BACKENDS = frozenset({"moss-transcribe-diarize", "common-asr", "chickenrice"})
DEFAULT_REFERENCE_SLICE_TIMEOUT_SEC = 25.0
_MAX_COARSE_GROUP_GAP_MS = 2000
_MAX_COARSE_GROUP_DURATION_MS = 20000


@dataclass(frozen=True)
class ReferenceEngine:
    backend: str
    kwargs: dict


@dataclass(frozen=True)
class CoarseSpan:
    id: str
    start_ms: int
    end_ms: int
    speech_start_ms: int
    speech_end_ms: int


@dataclass(frozen=True)
class ReferenceObservation:
    backend: str
    start_ms: int
    end_ms: int
    text: str
    is_fine: bool


@dataclass(frozen=True)
class ReferenceSpanText:
    backend: str
    start_ms: int
    end_ms: int
    text: str


@dataclass(frozen=True)
class ReferenceIssue:
    backend: str
    scope: str
    slice_id: str | None
    start_ms: int | None
    end_ms: int | None
    error: str


@dataclass(frozen=True)
class ReferenceInput:
    audio_path: str
    primary: str
    blocks: tuple[VTTBlock, ...]
    coarse_slices: tuple[SpeechRegion, ...] = ()


@dataclass(frozen=True)
class ReferenceStageResult:
    transcripts: dict[int, dict[str, str]]
    coarse_spans: tuple[ReferenceSpanText, ...] = ()
    issues: tuple[ReferenceIssue, ...] = ()
    elapsed_seconds: float = 0.0
    engine_stats: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass(frozen=True)
class RawReferenceRun:
    observations_by_backend: dict[str, list[ReferenceObservation]]
    issues: tuple[ReferenceIssue, ...]
    elapsed_seconds: float
    engine_stats: dict[str, dict[str, Any]]


class ReferenceStage(Protocol):
    def run(self, value: ReferenceInput) -> ReferenceStageResult: ...


def _format_reference_error(exc: BaseException, timeout_sec: float | None = None) -> str:
    """Format an exception message so empty-string errors (e.g. TimeoutError) remain diagnostic."""
    detail = str(exc).strip()
    if detail:
        return detail
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        if timeout_sec is not None:
            return f"请求超时（超过 {timeout_sec:g}s）"
        return "请求超时（TimeoutError）"
    return type(exc).__name__


def _reference_cache_version(backend: str) -> int:
    # Bump fun-asr cache schema after fixing DashScope oss:// -> https:// batch alignment.
    return 3 if backend == "fun-asr" else 2


def default_reference_concurrency(backend: str, user_max: int) -> int:
    """Return engine-appropriate concurrency without overwhelming rate-limited backends."""
    base = max(1, int(user_max) if user_max else 3)
    if backend in LOCAL_GPU_BACKENDS:
        return 1
    if backend == "fish-asr":
        return max(1, min(base, 3))
    if backend == "fun-asr":
        return max(1, min(max(base, 6), 8))
    if backend in {"qwen-audio-3.1-asr-flash", "mimo-asr", "deepseek-asr"}:
        return max(1, max(base, 6))
    return base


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


def resolve_coarse_spans(
    blocks: Sequence[VTTBlock],
    coarse_slices: Sequence[SpeechRegion] = (),
) -> list[CoarseSpan]:
    """Derive coarse audio spans from VAD slices, aligned parent metadata, or block gaps."""
    if coarse_slices:
        spans: list[CoarseSpan] = []
        for pos, region in enumerate(sorted(coarse_slices, key=lambda r: (r.start, r.end))):
            start_ms = max(0, round(region.start * 1000))
            end_ms = round(region.end * 1000)
            s_start, s_end = speech_bounds_ms(region)
            if end_ms <= start_ms or s_end <= s_start:
                continue
            span_id = region.asr_slice.id if region.asr_slice is not None else f"coarse:{pos}"
            spans.append(CoarseSpan(span_id, start_ms, end_ms, s_start, s_end))
        if spans:
            return spans

    active = [b for b in blocks if not getattr(b, "skip_tts", False) and (getattr(b, "text", "") or "").strip()]
    if not active:
        return []

    # Group by detect-stage parent metadata when present.
    grouped_parent: dict[str, list[VTTBlock]] = {}
    ordered_keys: list[str] = []
    has_parent = True
    for block in active:
        aligned = getattr(block, "aligned_sentence", None)
        parent_id = getattr(aligned, "source_block_id", None)
        if not parent_id:
            has_parent = False
            break
        if parent_id not in grouped_parent:
            grouped_parent[parent_id] = []
            ordered_keys.append(parent_id)
        grouped_parent[parent_id].append(block)

    if has_parent and ordered_keys:
        spans = []
        for parent_id in ordered_keys:
            group = grouped_parent[parent_id]
            aligned = getattr(group[0], "aligned_sentence", None)
            p_start = getattr(aligned, "source_start_ms", None)
            p_end = getattr(aligned, "source_end_ms", None)
            s_start = int(p_start) if p_start is not None else min(b.start_ms for b in group)
            s_end = int(p_end) if p_end is not None else max(b.end_ms for b in group)
            if s_end > s_start:
                spans.append(CoarseSpan(str(parent_id), s_start, s_end, s_start, s_end))
        if spans:
            return spans

    # Fallback: merge adjacent active blocks into coarse windows up to 20s.
    ordered = sorted(active, key=lambda b: (b.start_ms, b.end_ms))
    spans = []
    cur_start = ordered[0].start_ms
    cur_end = ordered[0].end_ms
    for block in ordered[1:]:
        gap_ms = max(0, block.start_ms - cur_end)
        merged_end = max(cur_end, block.end_ms)
        if (
            gap_ms <= _MAX_COARSE_GROUP_GAP_MS
            and (merged_end - cur_start) <= _MAX_COARSE_GROUP_DURATION_MS
        ):
            cur_end = merged_end
        else:
            if cur_end > cur_start:
                spans.append(CoarseSpan(f"coarse-group:{len(spans)}", cur_start, cur_end, cur_start, cur_end))
            cur_start, cur_end = block.start_ms, block.end_ms
    if cur_end > cur_start:
        spans.append(CoarseSpan(f"coarse-group:{len(spans)}", cur_start, cur_end, cur_start, cur_end))
    return spans


def _create_reference_adapter(
    engine: ReferenceEngine,
    slice_timeout: float,
    *,
    is_document_hint: bool = False,
):
    """Instantiate an ASR adapter with retries disabled and a bounded timeout."""
    kwargs = dict(engine.kwargs)
    if not is_document_hint and engine.backend not in LOCAL_GPU_BACKENDS:
        kwargs["max_retries"] = 0
        existing_timeout = kwargs.get("timeout")
        kwargs["timeout"] = (
            min(float(existing_timeout), slice_timeout)
            if existing_timeout is not None
            else slice_timeout
        )
    try:
        return create_asr(engine.backend, **kwargs)
    except TypeError:
        from .factory import _ensure_registry, _registry

        _ensure_registry()
        adapter_cls = _registry.get(engine.backend)
        if adapter_cls is not None:
            sig = inspect.signature(adapter_cls.__init__)
            if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
                return create_asr(engine.backend, **accepted)
        return create_asr(engine.backend, **engine.kwargs)


def _observations_from_cache(backend: str, span: CoarseSpan, cached: object) -> list[ReferenceObservation] | None:
    if isinstance(cached, str):
        text = cached.strip()
        return [ReferenceObservation(backend, span.speech_start_ms, span.speech_end_ms, text, False)] if text else []
    if not isinstance(cached, dict):
        return None
    raw_segments = cached.get("segments")
    if isinstance(raw_segments, list) and len(raw_segments) > 1:
        obs: list[ReferenceObservation] = []
        for item in raw_segments:
            if not (isinstance(item, (list, tuple)) and len(item) >= 3):
                continue
            s_ms, e_ms, seg_text = int(item[0]), int(item[1]), str(item[2]).strip()
            if seg_text and e_ms > s_ms:
                obs.append(ReferenceObservation(backend, s_ms, e_ms, seg_text, True))
        if obs:
            return obs
    text = str(cached.get("text") or "").strip()
    return [ReferenceObservation(backend, span.speech_start_ms, span.speech_end_ms, text, False)] if text else []


def _cache_payload_from_observations(observations: Sequence[ReferenceObservation]) -> dict[str, Any]:
    fine_segs = [
        [obs.start_ms, obs.end_ms, obs.text]
        for obs in observations
        if obs.is_fine and obs.text.strip()
    ]
    joined = "".join(obs.text for obs in observations if obs.text.strip())
    return {"text": joined, "segments": fine_segs}


def _observations_from_asr_result(
    backend: str,
    span: CoarseSpan,
    result: ASRResult,
) -> list[ReferenceObservation]:
    lang = str(getattr(result, "language_code", None) or "ja").strip().lower()
    if lang and not lang.startswith("ja"):
        raise ASRError(f"校对引擎 {backend} 未返回日语 (got {lang})")
    segments = [seg for seg in (getattr(result, "segments", None) or []) if getattr(seg, "text", "").strip()]
    if len(segments) > 1:
        obs: list[ReferenceObservation] = []
        for seg in segments:
            s_ms = max(span.speech_start_ms, min(span.speech_end_ms - 1, span.start_ms + round(seg.start * 1000)))
            e_ms = max(s_ms + 1, min(span.speech_end_ms, span.start_ms + round(seg.end * 1000)))
            obs.append(ReferenceObservation(backend, s_ms, e_ms, seg.text.strip(), True))
        if obs:
            return obs
    text = (getattr(result, "text", None) or "").strip()
    if not text and segments:
        text = "".join(seg.text.strip() for seg in segments)
    return [ReferenceObservation(backend, span.speech_start_ms, span.speech_end_ms, text, False)] if text else []


def _overlap_ms(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    return max(0, min(a_end, b_end) - max(a_start, b_start))


def project_reference_results(
    raw: RawReferenceRun,
    blocks: Sequence[VTTBlock],
    primary: str,
) -> ReferenceStageResult:
    """Project coarse and fine reference observations onto final subtitle blocks."""
    active = [b for b in blocks if not getattr(b, "skip_tts", False)]
    transcripts: dict[int, dict[str, str]] = {}
    for b in active:
        primary_text = (getattr(b, "source_text", "") or getattr(b, "text", "") or "").strip()
        transcripts[b.index] = {primary: primary_text} if primary_text else {}

    coarse_spans: list[ReferenceSpanText] = []
    if not active:
        return ReferenceStageResult(transcripts, (), raw.issues, raw.elapsed_seconds, raw.engine_stats)

    for backend, observations in raw.observations_by_backend.items():
        if not observations:
            continue
        fine_buckets: dict[int, list[str]] = {b.index: [] for b in active}
        for obs in observations:
            text = obs.text.strip()
            if not text:
                continue
            overlapping = [
                b for b in active
                if _overlap_ms(obs.start_ms, obs.end_ms, b.start_ms, b.end_ms) > 0
            ]
            if not overlapping:
                continue
            if obs.is_fine or len(overlapping) == 1:
                mid = (obs.start_ms + obs.end_ms) / 2.0
                best = max(
                    overlapping,
                    key=lambda b: (
                        1 if b.start_ms <= mid <= b.end_ms else 0,
                        _overlap_ms(obs.start_ms, obs.end_ms, b.start_ms, b.end_ms),
                    ),
                )
                fine_buckets[best.index].append(text)
            else:
                coarse_spans.append(ReferenceSpanText(backend, obs.start_ms, obs.end_ms, text))
                for b in overlapping:
                    if not transcripts[b.index]:
                        transcripts[b.index][backend] = text

        for idx, parts in fine_buckets.items():
            if parts:
                transcripts[idx][backend] = "".join(parts)

    return ReferenceStageResult(
        transcripts=transcripts,
        coarse_spans=tuple(coarse_spans),
        issues=raw.issues,
        elapsed_seconds=raw.elapsed_seconds,
        engine_stats=raw.engine_stats,
    )


def _has_lexical_speech(text: str) -> bool:
    """Return True iff text contains at least one non-modifier letter or digit."""
    return any(
        (cat := unicodedata.category(ch))[0] in ("L", "N") and cat != "Lm"
        for ch in text
    )


def promote_fallback_blocks(
    primary_blocks: Sequence[VTTBlock],
    final_slices: Sequence[SpeechRegion],
    raw_refs: RawReferenceRun,
    primary_backend: str,
) -> tuple[list[VTTBlock], list[ReferenceIssue]]:
    """Fill missing/failed primary VAD slices using successful reference ASR observations."""
    kept = list(primary_blocks)
    issues: list[ReferenceIssue] = []
    if not final_slices:
        return kept, issues

    for pos, region in enumerate(final_slices):
        s_start, s_end = speech_bounds_ms(region)
        if s_end <= s_start:
            continue
        covered = any(
            _overlap_ms(s_start, s_end, b.start_ms, b.end_ms) > 0
            and not getattr(b, "skip_tts", False)
            and bool((getattr(b, "text", "") or "").strip())
            for b in kept
        )
        if covered:
            continue

        chosen_backend = None
        chosen_obs: list[ReferenceObservation] = []
        for backend, obs_list in raw_refs.observations_by_backend.items():
            hits = [
                obs for obs in obs_list
                if obs.text.strip() and _overlap_ms(s_start, s_end, obs.start_ms, obs.end_ms) > 0
            ]
            if not hits:
                continue
            ordered_hits = sorted(hits, key=lambda o: (o.start_ms, o.end_ms))
            if not _has_lexical_speech("".join(obs.text.strip() for obs in ordered_hits)):
                continue
            chosen_backend = backend
            chosen_obs = ordered_hits
            break

        if chosen_backend is None:
            continue

        joined_text = "".join(obs.text.strip() for obs in chosen_obs)
        slice_contract = region.asr_slice or AsrSlice(
            f"fallback-slice-{pos:06d}",
            round(region.start * 1000),
            round(region.end * 1000),
            s_start,
            s_end,
            (),
        )
        boost_spans = tuple(
            {"start_ms": obs.start_ms, "end_ms": obs.end_ms, "text": obs.text.strip()}
            for obs in chosen_obs
            if obs.is_fine
        )
        kept.append(VTTBlock(
            index=len(kept),
            start_ms=s_start,
            end_ms=s_end,
            text=joined_text,
            asr_slice=slice_contract,
            source_text=joined_text,
            asr_boost_spans=boost_spans if len(boost_spans) >= 2 else (),
        ))
        msg = f"主引擎 {primary_backend} 在切片 {slice_contract.id} ({s_start}-{s_end}ms) 未返回文本，已自动回退使用 {chosen_backend}"
        print(f"       [asr-fallback] {msg}")
        issues.append(ReferenceIssue(
            backend=chosen_backend,
            scope="primary_fallback",
            slice_id=slice_contract.id,
            start_ms=s_start,
            end_ms=s_end,
            error=msg,
        ))

    kept.sort(key=lambda b: (b.start_ms, b.end_ms))
    reindexed = [replace(b, index=i) for i, b in enumerate(kept)]
    return reindexed, issues


def write_reference_audit(
    output_dir: str,
    result: ReferenceStageResult,
    engine_stats: dict[str, dict[str, Any]] | None = None,
    *,
    extra_warnings: Sequence[str] = (),
) -> str:
    """Persist reference ASR coverage, coarse fallback spans, and non-fatal issues."""
    initialize_project(output_dir)
    path = os.path.join(output_dir, "asr_subtitles", "reference_audit.json")
    return save_json(path, {
        "schemaVersion": 1,
        "elapsedSeconds": round(result.elapsed_seconds, 3),
        "engines": engine_stats or {},
        "coarseSpanCount": len(result.coarse_spans),
        "coarseSpans": [asdict(span) for span in result.coarse_spans],
        "issueCount": len(result.issues) + len(extra_warnings),
        "issues": [asdict(issue) for issue in result.issues],
        "warnings": list(extra_warnings),
    })


class ParallelReferenceStage:
    """Run all reference ASR engines in parallel on coarse spans with fail-open degradation."""

    def __init__(
        self,
        engines: tuple[ReferenceEngine, ...],
        cache: ResultCache,
        workers: int,
        recognize: Callable | None = None,
        *,
        slice_timeout: float = DEFAULT_REFERENCE_SLICE_TIMEOUT_SEC,
    ):
        self.engines = engines
        self.cache = cache
        self.workers = workers
        self.recognize = recognize
        self.slice_timeout = float(slice_timeout)

    def run(self, value: ReferenceInput) -> ReferenceStageResult:
        rows = [b for b in value.blocks if not b.skip_tts and b.text.strip()]
        base = {b.index: {value.primary: b.text} for b in rows}
        if not self.engines or not rows:
            return ReferenceStageResult(base)
        spans = resolve_coarse_spans(value.blocks, value.coarse_slices)
        if not spans:
            return ReferenceStageResult(base)
        raw = self._execute_spans(value.audio_path, spans)
        return project_reference_results(raw, value.blocks, value.primary)

    def run_coarse(
        self,
        audio_path: str,
        coarse_slices: Sequence[SpeechRegion],
        *,
        pre_extracted_chunks: Sequence[AudioChunk] | None = None,
        local_gpu_lock: threading.Lock | None = None,
        progress_gate: threading.Event | None = None,
    ) -> RawReferenceRun:
        spans = resolve_coarse_spans((), coarse_slices)
        return self._execute_spans(
            audio_path,
            spans,
            pre_extracted_chunks=pre_extracted_chunks,
            local_gpu_lock=local_gpu_lock,
            progress_gate=progress_gate,
        )

    def _execute_spans(
        self,
        audio_path: str,
        spans: list[CoarseSpan],
        *,
        pre_extracted_chunks: Sequence[AudioChunk] | None = None,
        local_gpu_lock: threading.Lock | None = None,
        progress_gate: threading.Event | None = None,
    ) -> RawReferenceRun:
        t0 = time.perf_counter()
        if not self.engines or not spans:
            return RawReferenceRun({}, (), 0.0, {})

        digest = file_digest(audio_path) if os.path.isfile(audio_path) else "missing"
        observations_by_backend: dict[str, list[ReferenceObservation]] = {e.backend: [] for e in self.engines}
        issues: list[ReferenceIssue] = []
        engine_stats: dict[str, dict[str, Any]] = {}

        # Legacy/test hook: allow injected synchronous recognize callback.
        if self.recognize is not None:
            return self._execute_injected_recognize(audio_path, spans, digest, t0)

        # 1. Instantiate adapters & inspect cache up front.
        adapters: dict[str, Any] = {}
        doc_adapters: set[str] = set()
        uncached_by_engine: dict[str, list[tuple[CoarseSpan, str]]] = {}
        cached_count = 0
        total_units = len(self.engines) * len(spans)

        for engine in self.engines:
            settings = public_settings(engine.kwargs)
            try:
                adapter = _create_reference_adapter(
                    engine,
                    self.slice_timeout,
                    is_document_hint=(engine.backend in LOCAL_GPU_BACKENDS),
                )
                if not adapter.is_configured():
                    raise ASRError(f"未配置 {adapter.name} 所需凭据或服务地址")
            except Exception as exc:  # noqa: BLE001
                msg = f"校对引擎 {engine.backend} 初始化失败，已跳过: {_format_reference_error(exc)}"
                print(f"       [asr-ref-warn] {msg}")
                issues.append(ReferenceIssue(engine.backend, "engine_init", None, None, None, msg))
                engine_stats[engine.backend] = {"ok": 0, "failed": len(spans), "cached": 0, "elapsedSeconds": 0.0}
                continue

            adapters[engine.backend] = adapter
            if isinstance(adapter, DocumentASRAdapter):
                doc_adapters.add(engine.backend)

            pending: list[tuple[CoarseSpan, str]] = []
            engine_cached = 0
            cache_ver = _reference_cache_version(engine.backend)
            for span in spans:
                key = cache_key([cache_ver, digest, engine.backend, settings, span.start_ms, span.end_ms])
                loaded = _observations_from_cache(engine.backend, span, self.cache.load(key))
                if loaded is not None:
                    observations_by_backend[engine.backend].extend(loaded)
                    engine_cached += 1
                    cached_count += 1
                else:
                    pending.append((span, key))
            uncached_by_engine[engine.backend] = pending
            engine_stats[engine.backend] = {
                "ok": engine_cached,
                "failed": 0,
                "cached": engine_cached,
                "elapsedSeconds": 0.0,
            }

        # 2. Extract shared 16kHz mono WAV clips ONCE for all uncached slice-adapter spans.
        needed_clip_spans: dict[tuple[int, int], CoarseSpan] = {}
        for backend, pending in uncached_by_engine.items():
            if backend in doc_adapters:
                continue
            for span, _ in pending:
                needed_clip_spans[(span.start_ms, span.end_ms)] = span

        clip_paths: dict[tuple[int, int], str] = {}
        if pre_extracted_chunks:
            for chunk in pre_extracted_chunks:
                key_ms = (round(chunk.start * 1000), round(chunk.end * 1000))
                if os.path.isfile(chunk.path):
                    clip_paths[key_ms] = chunk.path

        missing_clip_spans = [
            span for pair, span in needed_clip_spans.items() if pair not in clip_paths
        ]

        print(
            f"       [asr-ref] 并行校对 {len(adapters)} 个引擎 × {len(spans)} 个粗切片"
            f"（命中缓存 {cached_count}/{total_units}）"
        )

        progress_done = cached_count

        def _emit_ref_progress() -> None:
            if total_units > 0 and (progress_gate is None or progress_gate.is_set()):
                print_progress(
                    "asr.reference",
                    f"正在校对语音 ({progress_done}/{total_units})",
                    progress_done,
                    total_units,
                )

        _emit_ref_progress()

        def _advance(delta: int = 1) -> None:
            nonlocal progress_done
            progress_done = min(total_units, progress_done + delta)
            _emit_ref_progress()

        with tempfile.TemporaryDirectory(prefix="asmr_ref_slices_") as tmpdir:
            if missing_clip_spans:
                try:
                    extracted = extract_ranges(
                        audio_path,
                        [(s.start_ms / 1000.0, s.end_ms / 1000.0) for s in missing_clip_spans],
                        tmpdir,
                        sample_rate=16000,
                        channels=1,
                        max_workers=8,
                    )
                    for span, chunk in zip(missing_clip_spans, extracted):
                        clip_paths[(span.start_ms, span.end_ms)] = chunk.path
                except Exception as exc:  # noqa: BLE001
                    msg = f"校对音频切片提取失败: {_format_reference_error(exc)}"
                    print(f"       [asr-ref-warn] {msg}")
                    issues.append(ReferenceIssue("extract", "audio_extract", None, None, None, msg))

            async def _run_all() -> None:
                tasks = [
                    asyncio.create_task(
                        self._run_one_engine(
                            engine,
                            adapters[engine.backend],
                            uncached_by_engine[engine.backend],
                            audio_path,
                            clip_paths,
                            observations_by_backend[engine.backend],
                            issues,
                            engine_stats[engine.backend],
                            local_gpu_lock,
                            _advance,
                        )
                    )
                    for engine in self.engines
                    if engine.backend in adapters and uncached_by_engine.get(engine.backend)
                ]
                if tasks:
                    await asyncio.gather(*tasks, return_exceptions=True)

            asyncio.run(_run_all())

        elapsed = time.perf_counter() - t0
        for engine in self.engines:
            st = engine_stats.get(engine.backend, {})
            print(
                f"       [asr-ref] {engine.backend}: 成功 {st.get('ok', 0)}/{len(spans)}"
                f"（缓存 {st.get('cached', 0)}），失败 {st.get('failed', 0)}，耗时 {st.get('elapsedSeconds', 0.0):.1f}s"
            )
        return RawReferenceRun(
            observations_by_backend=observations_by_backend,
            issues=tuple(issues),
            elapsed_seconds=elapsed,
            engine_stats=engine_stats,
        )

    async def _run_one_engine(
        self,
        engine: ReferenceEngine,
        adapter: Any,
        pending: list[tuple[CoarseSpan, str]],
        audio_path: str,
        clip_paths: dict[tuple[int, int], str],
        obs_out: list[ReferenceObservation],
        issues_out: list[ReferenceIssue],
        stat: dict[str, Any],
        local_gpu_lock: threading.Lock | None,
        advance_progress: Callable[[int], None],
    ) -> None:
        et0 = time.perf_counter()
        backend = engine.backend
        try:
            if isinstance(adapter, DocumentASRAdapter):
                await self._run_document_engine(
                    backend, adapter, pending, audio_path, obs_out, issues_out, stat, local_gpu_lock, advance_progress
                )
            elif isinstance(adapter, FunASRAdapter):
                await self._run_fun_asr_engine(
                    backend, adapter, pending, clip_paths, obs_out, issues_out, stat, advance_progress
                )
            else:
                await self._run_slice_engine(
                    backend, adapter, pending, clip_paths, obs_out, issues_out, stat, local_gpu_lock, advance_progress
                )
        except Exception as exc:  # noqa: BLE001
            msg = f"校对引擎 {backend} 执行异常，已跳过剩余切片: {_format_reference_error(exc)}"
            print(f"       [asr-ref-warn] {msg}")
            issues_out.append(ReferenceIssue(backend, "engine_fatal", None, None, None, msg))
            remaining = len(pending) - (stat["ok"] - stat["cached"] + stat["failed"])
            if remaining > 0:
                stat["failed"] += remaining
                advance_progress(remaining)
        finally:
            stat["elapsedSeconds"] = round(time.perf_counter() - et0, 3)

    async def _acquire_gpu_lock(self, lock: threading.Lock | None) -> bool:
        if lock is None:
            return False
        await asyncio.to_thread(lock.acquire)
        return True

    async def _run_document_engine(
        self,
        backend: str,
        adapter: DocumentASRAdapter,
        pending: list[tuple[CoarseSpan, str]],
        audio_path: str,
        obs_out: list[ReferenceObservation],
        issues_out: list[ReferenceIssue],
        stat: dict[str, Any],
        local_gpu_lock: threading.Lock | None,
        advance_progress: Callable[[int], None],
    ) -> None:
        regions = [
            SpeechRegion(
                start=span.start_ms / 1000.0,
                end=span.end_ms / 1000.0,
                speech_start_ms=span.speech_start_ms,
                speech_end_ms=span.speech_end_ms,
            )
            for span, _ in pending
        ]
        doc_timeout = max(120.0, self.slice_timeout * max(1, len(pending)))
        acquired = False
        try:
            if backend in LOCAL_GPU_BACKENDS:
                acquired = await self._acquire_gpu_lock(local_gpu_lock)
            result = await asyncio.wait_for(
                adapter.transcribe_document(audio_path, slices=regions),
                timeout=doc_timeout,
            )
        except ASRNoSpeechError:
            for _, key in pending:
                self.cache.save(key, {"text": "", "segments": []})
                stat["ok"] += 1
            advance_progress(len(pending))
            return
        except Exception as exc:  # noqa: BLE001
            msg = f"校对引擎 {backend} 整段识别失败，已跳过: {_format_reference_error(exc)}"
            print(f"       [asr-ref-warn] {msg}")
            issues_out.append(ReferenceIssue(backend, "document", None, None, None, msg))
            for _, key in pending:
                if isinstance(exc, PipelineError):
                    self.cache.fail(key, exc)
                stat["failed"] += 1
            advance_progress(len(pending))
            return
        finally:
            if acquired and local_gpu_lock is not None:
                local_gpu_lock.release()

        lang = str(getattr(result, "language", "ja") or "ja").strip().lower()
        if not lang.startswith("ja"):
            msg = f"校对引擎 {backend} 未返回日语 (got {lang})"
            print(f"       [asr-ref-warn] {msg}")
            issues_out.append(ReferenceIssue(backend, "document", None, None, None, msg))
            stat["failed"] += len(pending)
            advance_progress(len(pending))
            return

        doc_blocks = list(getattr(result, "blocks", []) or [])
        is_fine = backend == "moss-transcribe-diarize"
        for span, key in pending:
            hits = [
                b for b in doc_blocks
                if getattr(b, "text", "").strip()
                and _overlap_ms(span.speech_start_ms, span.speech_end_ms, b.start_ms, b.end_ms) > 0
            ]
            span_obs = [
                ReferenceObservation(
                    backend,
                    max(span.speech_start_ms, b.start_ms),
                    min(span.speech_end_ms, b.end_ms),
                    b.text.strip(),
                    is_fine,
                )
                for b in hits
                if min(span.speech_end_ms, b.end_ms) > max(span.speech_start_ms, b.start_ms)
            ]
            obs_out.extend(span_obs)
            self.cache.save(key, _cache_payload_from_observations(span_obs))
            stat["ok"] += 1
        advance_progress(len(pending))

    async def _run_fun_asr_engine(
        self,
        backend: str,
        adapter: FunASRAdapter,
        pending: list[tuple[CoarseSpan, str]],
        clip_paths: dict[tuple[int, int], str],
        obs_out: list[ReferenceObservation],
        issues_out: list[ReferenceIssue],
        stat: dict[str, Any],
        advance_progress: Callable[[int], None],
    ) -> None:
        valid_items: list[tuple[CoarseSpan, str, str]] = []
        for span, key in pending:
            path = clip_paths.get((span.start_ms, span.end_ms))
            if not path:
                msg = f"校对引擎 {backend} 切片 {span.id} 缺少音频文件"
                issues_out.append(ReferenceIssue(backend, "slice", span.id, span.start_ms, span.end_ms, msg))
                stat["failed"] += 1
                advance_progress(1)
            else:
                valid_items.append((span, key, path))
        if not valid_items:
            return

        batch_timeout = max(60.0, self.slice_timeout * 2.0)
        upload_conc = default_reference_concurrency(backend, self.workers)
        async with async_client(
            client_factory=httpx.AsyncClient,
            network_policy=getattr(adapter, "_network_policy", None),
            timeout=batch_timeout,
        ) as shared_client:
            outcomes = await adapter.transcribe_batch(
                [path for _, _, path in valid_items],
                language="ja",
                timestamps=True,
                client=shared_client,
                batch_size=20,
                per_batch_timeout=batch_timeout,
                upload_concurrency=upload_conc,
            )

        for (span, key, _), outcome in zip(valid_items, outcomes):
            if isinstance(outcome, Exception):
                msg = f"校对引擎 {backend} 切片 {span.id} 失败: {_format_reference_error(outcome)}"
                print(f"       [asr-ref-warn] {msg}")
                issues_out.append(ReferenceIssue(backend, "slice", span.id, span.start_ms, span.end_ms, msg))
                if isinstance(outcome, PipelineError):
                    self.cache.fail(key, outcome)
                stat["failed"] += 1
            else:
                try:
                    span_obs = _observations_from_asr_result(backend, span, outcome)
                    obs_out.extend(span_obs)
                    self.cache.save(key, _cache_payload_from_observations(span_obs))
                    stat["ok"] += 1
                except Exception as exc:  # noqa: BLE001
                    msg = f"校对引擎 {backend} 切片 {span.id} 结果无效: {_format_reference_error(exc)}"
                    print(f"       [asr-ref-warn] {msg}")
                    issues_out.append(ReferenceIssue(backend, "slice", span.id, span.start_ms, span.end_ms, msg))
                    stat["failed"] += 1
            advance_progress(1)

    async def _run_slice_engine(
        self,
        backend: str,
        adapter: Any,
        pending: list[tuple[CoarseSpan, str]],
        clip_paths: dict[tuple[int, int], str],
        obs_out: list[ReferenceObservation],
        issues_out: list[ReferenceIssue],
        stat: dict[str, Any],
        local_gpu_lock: threading.Lock | None,
        advance_progress: Callable[[int], None],
    ) -> None:
        concurrency = default_reference_concurrency(backend, self.workers)
        sem = asyncio.Semaphore(concurrency)
        supports_client = "client" in inspect.signature(adapter.transcribe).parameters

        async def _one(span: CoarseSpan, key: str, client: httpx.AsyncClient | None) -> None:
            path = clip_paths.get((span.start_ms, span.end_ms))
            if not path:
                msg = f"校对引擎 {backend} 切片 {span.id} 缺少音频文件"
                issues_out.append(ReferenceIssue(backend, "slice", span.id, span.start_ms, span.end_ms, msg))
                stat["failed"] += 1
                advance_progress(1)
                return
            acquired = False
            try:
                async with sem:
                    if backend in LOCAL_GPU_BACKENDS:
                        acquired = await self._acquire_gpu_lock(local_gpu_lock)
                    coro = (
                        adapter.transcribe(path, language="ja", timestamps=True, client=client)
                        if supports_client and client is not None
                        else adapter.transcribe(path, language="ja", timestamps=True)
                    )
                    res = await asyncio.wait_for(coro, timeout=self.slice_timeout)
                span_obs = _observations_from_asr_result(backend, span, res)
                obs_out.extend(span_obs)
                self.cache.save(key, _cache_payload_from_observations(span_obs))
                stat["ok"] += 1
            except ASRNoSpeechError:
                self.cache.save(key, {"text": "", "segments": []})
                stat["ok"] += 1
            except Exception as exc:  # noqa: BLE001
                msg = (
                    f"校对引擎 {backend} 切片 {span.id} ({span.start_ms}-{span.end_ms}ms) 失败: "
                    f"{_format_reference_error(exc, timeout_sec=self.slice_timeout)}"
                )
                print(f"       [asr-ref-warn] {msg}")
                issues_out.append(ReferenceIssue(backend, "slice", span.id, span.start_ms, span.end_ms, msg))
                if isinstance(exc, PipelineError):
                    self.cache.fail(key, exc)
                stat["failed"] += 1
            finally:
                if acquired and local_gpu_lock is not None:
                    local_gpu_lock.release()
                advance_progress(1)

        if supports_client:
            async with async_client(
                client_factory=httpx.AsyncClient,
                network_policy=getattr(adapter, "_network_policy", None),
                timeout=self.slice_timeout,
            ) as shared_client:
                await asyncio.gather(*(_one(span, key, shared_client) for span, key in pending))
        else:
            await asyncio.gather(*(_one(span, key, None) for span, key in pending))

    def _execute_injected_recognize(
        self,
        audio_path: str,
        spans: list[CoarseSpan],
        digest: str,
        t0: float,
    ) -> RawReferenceRun:
        """Backward-compatible path for unit tests injecting a custom `recognize` callable."""
        from concurrent.futures import ThreadPoolExecutor

        observations_by_backend: dict[str, list[ReferenceObservation]] = {e.backend: [] for e in self.engines}
        issues: list[ReferenceIssue] = []
        engine_stats: dict[str, dict[str, Any]] = {}
        assert self.recognize is not None

        for engine in self.engines:
            et0 = time.perf_counter()
            settings = public_settings(engine.kwargs)
            stat = {"ok": 0, "failed": 0, "cached": 0, "elapsedSeconds": 0.0}

            cache_ver = _reference_cache_version(engine.backend)

            def _call(span: CoarseSpan) -> tuple[CoarseSpan, list[ReferenceObservation] | None, Exception | None]:
                key = cache_key([cache_ver, digest, engine.backend, settings, span.start_ms, span.end_ms])
                loaded = _observations_from_cache(engine.backend, span, self.cache.load(key))
                if loaded is not None:
                    stat["cached"] += 1
                    return span, loaded, None
                try:
                    response = self.recognize({
                        "audio_path": audio_path,
                        "start_ms": span.start_ms,
                        "end_ms": span.end_ms,
                        "asr_backend": engine.backend,
                        "asr_kwargs": engine.kwargs,
                    })
                    if response.get("language") != "ja":
                        raise ASRError(f"校对引擎 {engine.backend} 未返回日语")
                    text = str(response.get("text") or "").strip()
                    obs = [ReferenceObservation(engine.backend, span.speech_start_ms, span.speech_end_ms, text, False)] if text else []
                    self.cache.save(key, _cache_payload_from_observations(obs))
                    return span, obs, None
                except Exception as exc:  # noqa: BLE001
                    if isinstance(exc, PipelineError):
                        self.cache.fail(key, exc)
                    return span, None, exc

            workers = default_reference_concurrency(engine.backend, self.workers)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                for span, obs, err in pool.map(_call, spans):
                    if err is not None:
                        msg = f"校对引擎 {engine.backend} 切片 {span.id} 失败: {_format_reference_error(err)}"
                        print(f"       [asr-ref-warn] {msg}")
                        issues.append(ReferenceIssue(engine.backend, "slice", span.id, span.start_ms, span.end_ms, msg))
                        stat["failed"] += 1
                    elif obs is not None:
                        observations_by_backend[engine.backend].extend(obs)
                        stat["ok"] += 1
            stat["elapsedSeconds"] = round(time.perf_counter() - et0, 3)
            engine_stats[engine.backend] = stat

        return RawReferenceRun(
            observations_by_backend=observations_by_backend,
            issues=tuple(issues),
            elapsed_seconds=time.perf_counter() - t0,
            engine_stats=engine_stats,
        )


IntervalReferences = ParallelReferenceStage


def create_reference_stage(
    engines: tuple[ReferenceEngine, ...],
    output_dir: str,
    workers: int,
    *,
    cache_dir: str | None = None,
) -> ParallelReferenceStage:
    del output_dir
    return ParallelReferenceStage(engines, create_result_cache(cache_dir, "asr_references"), workers)
