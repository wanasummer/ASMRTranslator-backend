"""ASR orchestration — slice transcription → sentences.

``modules.pipeline`` runs the VAD stage itself (FSMN-VAD detect → optimize →
``vad_output/`` artifacts; see ``_run_vad_stage``) and hands the resulting
speech slices to ``transcribe_slices``. That entry point wraps ``process_audio``
and converts the sentence-level segments into ``VTTBlock``. ``process_audio``:

    load config → build+check the Fish ASR adapter → extract the given slices
    into WAV chunks → parallel transcription with a shared httpx client →
    absolute-time + dedupe → Japanese sentence merge → optional debug JSON.

Every final block is one complete VAD speech slice: ASR reads the padded
extraction range, while its times come from the saved unpadded speech timeline
(NOT the Fish ASR timestamps or decode padding) and its text is the
concatenated recognized sentences of that slice. This module owns
the ASR config (``asr_kwargs``); the pipeline's VAD stage is configured by
``run_pipeline``'s ``vad_*`` parameters instead.
"""

import asyncio
import copy
import inspect
import os
import random
import time
from dataclasses import asdict
from typing import Optional

import httpx

from ..network import async_client

from . import create_asr
from .models import ASRSegment, ASRResult, AudioChunk, SentenceSegment
from .no_speech import ASRNoSpeechError
from .segmentation import (
    dedupe_overlaps,
    extract_ranges,
    merge_into_sentences,
    to_absolute,
)
from ..error import ASRError
from ..storage import save_json
from ..pipeline_logger import print_progress
from ..vtt_parser import VTTBlock
import tempfile
from ..task_cache import cache_key, create_result_cache, file_digest, public_settings

# Default backend when none is specified explicitly.
_DEFAULT_BACKEND = "fish-asr"
# Top-level asr_kwargs keys forwarded to the adapter constructor.
_ADAPTER_KEYS = ("api_key", "base_url", "workspace_id", "timeout", "max_retries")
# Epsilon (seconds) for deciding which fragments a slice spans.
_FRAG_EPS = 0.001
# Extra external attempts after the adapter exhausts its internal retries when
# the API is rate-limiting or the network fails — semaphore released while waiting.
_EXTRA_429_TRIES = 2

# Default ASR pipeline configuration. The ``--asr-kwargs`` JSON flag deep-merges
# on top; only recognized section keys are kept so a stray field does not leak
# into adapter constructors (adapter-specific keys like api_key / timeout are
# forwarded separately by the orchestrator).
_DEFAULT_CONFIG: dict = {
    "fish_asr": {
        "language": "ja",
        # false = 让 API 返回逐片段时间戳（ignore_timestamps 默认 true 会返回空 segments）。
        "ignore_timestamps": False,
    },
    "boundary": {
        "merge_gap_ms": 500,
        "candidate_gap_ms": 700,
        "strong_cut_gap_ms": 1200,
    },
    "sentence": {
        "min_sec": 0.4,
        "soft_max_sec": 12,
        "hard_max_sec": 15,
    },
    "debug": False,
}


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def _load_config(asr_kwargs: Optional[dict]) -> dict:
    """Return the effective ASR config, ``asr_kwargs`` overriding the defaults.

    Unknown top-level keys in ``asr_kwargs`` are dropped; recognized section keys
    (e.g. ``vad.target_min_sec``) deep-merge onto the defaults.
    """
    cfg = copy.deepcopy(_DEFAULT_CONFIG)
    if not asr_kwargs:
        return cfg
    for key, value in asr_kwargs.items():
        if key in cfg and isinstance(cfg[key], dict) and isinstance(value, dict):
            cfg[key] = _deep_merge(cfg[key], value)
        elif key in cfg:
            cfg[key] = value
    return cfg


def _build_adapter_kwargs(asr_kwargs: dict, cfg: dict, language: str) -> dict:
    """Collect adapter constructor args from top-level kwargs + config sections."""
    kwargs = {k: asr_kwargs[k] for k in _ADAPTER_KEYS if k in asr_kwargs}
    fish_cfg = cfg.get("fish_asr", {})
    kwargs["language"] = (
        asr_kwargs.get("language") or fish_cfg.get("language") or language or "ja"
    )
    kwargs["ignore_timestamps"] = fish_cfg.get("ignore_timestamps", False)
    return kwargs


async def _transcribe_chunks(chunks, adapter, max_workers, progress_cb,
                             result_cache=None, cache_settings=None,
                             *,
                             allow_partial_failure: bool = False,
                             extra_429_tries: int = _EXTRA_429_TRIES,
                             per_slice_timeout: Optional[float] = None,
                             issues_out: Optional[list[dict]] = None) -> list:
    """Transcribe all chunks on one event loop, capped at ``max_workers``.

    Adapters that accept a ``client=`` kwarg share a single ``httpx.AsyncClient``
    across every request — one TLS handshake instead of one per chunk. A chunk
    that fails is recorded while all other chunks are attempted. Once drained,
    any failures raise a stage error unless ``allow_partial_failure`` is True.
    Returns ``(chunk, ASRResult)`` pairs in completion order;
    ``progress_cb(done, total)`` fires once per chunk.
    """
    sem = asyncio.Semaphore(max_workers)
    total = len(chunks)
    supports_client = "client" in inspect.signature(adapter.transcribe).parameters

    async def _one(chunk: AudioChunk, client) -> tuple:
        # Fish 的并发限制(429)除适配器内部重试外，这里在信号量外再补几次：
        # 等待期间释放并发槽，其它 chunk 可以继续转写。重试耗尽即停止。
        for attempt in range(extra_429_tries + 1):
            retry_429 = False
            async with sem:
                try:
                    coro = (
                        adapter.transcribe(chunk.path, client=client)
                        if client is not None
                        else adapter.transcribe(chunk.path)
                    )
                    if per_slice_timeout is not None:
                        result = await asyncio.wait_for(coro, timeout=per_slice_timeout)
                    else:
                        result = await coro
                except ASRNoSpeechError:
                    result = ASRResult(
                        text="",
                        duration=max(0.0, chunk.end - chunk.start),
                        segments=[],
                    )
                    print(f"       [asr] chunk {chunk.id} 未识别到文字，按空片段继续")
                    return chunk, result
                except asyncio.TimeoutError as e:
                    if attempt < extra_429_tries:
                        retry_429 = True
                    else:
                        from ..error import AsrError, descriptor
                        segment = chunks.index(chunk) + 1
                        raise AsrError(
                            descriptor("ASR_TIMEOUT"),
                            detail=f"chunk {chunk.id} timed out after {per_slice_timeout}s",
                            cause=e,
                            context={"segment": segment, "backend": adapter.name},
                        ) from e
                except ASRError as e:
                    if (("429" in str(e) or e.descriptor.code in
                         ("ASR_UNREACHABLE", "ASR_TIMEOUT", "ASR_RATE_LIMITED"))
                            and attempt < extra_429_tries):
                        retry_429 = True
                    else:
                        from ..error import AsrError, descriptor
                        segment = chunks.index(chunk) + 1
                        mapped = (e.descriptor if e.descriptor.code != "ASR_SEGMENT_FAILED"
                                  else descriptor("ASR_SEGMENT_FAILED", segment=segment))
                        raise AsrError(
                            mapped,
                            detail=str(e), cause=e,
                            context={"segment": segment, "backend": adapter.name},
                        ) from e
                except Exception as e:
                    if isinstance(e, httpx.TransportError) and attempt < extra_429_tries:
                        retry_429 = True
                    else:
                        from ..error import AsrError, descriptor
                        segment = chunks.index(chunk) + 1
                        raise AsrError(
                            descriptor("ASR_SEGMENT_FAILED", segment=segment),
                            detail=str(e), cause=e,
                            context={"segment": segment, "backend": adapter.name},
                        ) from e
                else:
                    if (result.text or "").strip() and not result.segments:
                        from ..error import AsrError, descriptor
                        segment = chunks.index(chunk) + 1
                        raise AsrError(
                            descriptor("ASR_TIMESTAMPS_MISSING"),
                            detail=f"chunk {chunk.id} returned text without timestamps",
                            context={"segment": segment, "backend": adapter.name},
                        )
                    return chunk, result
            if retry_429:
                print(f"       [asr] chunk {chunk.id} 触发限流或网络错误，"
                      f"释放并发槽等待 {2 ** attempt:.0f}s 后重试"
                      f"（{attempt + 1}/{extra_429_tries}）")
                await asyncio.sleep(2 ** attempt + random.uniform(0, 0.5))
        from ..error import AsrError, descriptor
        segment = chunks.index(chunk) + 1
        raise AsrError(descriptor("ASR_SEGMENT_FAILED", segment=segment),
                       detail="rate-limit retries exhausted",
                       context={"segment": segment, "backend": adapter.name})

    async def _cached_one(chunk, client):
        key = cache_key({"audio": file_digest(chunk.path), "backend": adapter.name,
                         "settings": public_settings(cache_settings or {})}) if result_cache and os.path.isfile(chunk.path) else None
        cached = result_cache.load(key) if key else None
        if cached is not None:
            try:
                result = ASRResult(**{**cached, "segments": [ASRSegment(**s) for s in cached["segments"]]})
                if result.text.strip() and not result.segments:
                    raise ValueError("cached timestamps missing")
                print(f"       [cached-asr] chunk {chunk.id}")
                return chunk, result
            except (TypeError, KeyError, ValueError, AttributeError):
                pass
        try:
            pair = await _one(chunk, client)
            if key:
                result_cache.save(key, asdict(pair[1]))
            return pair
        except Exception as error:
            if key:
                result_cache.fail(key, error)
            raise

    async def _run(client) -> list:
        coros = [_cached_one(c, client) for c in chunks]
        results: list = []
        done = 0
        tasks = [asyncio.create_task(coro) for coro in coros]
        failures = []
        try:
            for coro in asyncio.as_completed(tasks):
                try:
                    chunk, result = await coro
                except Exception as error:
                    failures.append(error)
                    print(f"       [asr-failed] {getattr(getattr(error, 'descriptor', None), 'code', type(error).__name__)}; 继续其他切片")
                else:
                    results.append((chunk, result))
                done += 1
                progress_cb(done, total)
        except BaseException:
            for task in tasks:
                if not task.done(): task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        if failures:
            if allow_partial_failure:
                for error in failures:
                    ctx = getattr(error, "context", {}) or {}
                    print(f"       [asr-warn] {adapter.name} 切片 {ctx.get('segment', '?')} 失败已跳过: {error}")
                    if issues_out is not None:
                        issues_out.append({
                            "backend": adapter.name,
                            "segment": ctx.get("segment"),
                            "error": str(error),
                        })
                return results
            error = failures[0]
            from ..error import AsrError, PipelineError, descriptor
            raise AsrError(
                error.descriptor if isinstance(error, PipelineError)
                else descriptor("ASR_SEGMENT_FAILED", segment=1),
                detail=str(error), cause=error,
                context={**getattr(error, "context", {}),
                         "failed_count": len(failures), "total": total,
                         "failed_segments": [getattr(e, "context", {}).get("segment") for e in failures]},
            ) from error
        return results

    if supports_client:
        client_timeout = getattr(adapter, "timeout", 120.0)
        if per_slice_timeout is not None:
            client_timeout = min(float(client_timeout), float(per_slice_timeout))
        async with async_client(
            client_factory=httpx.AsyncClient,
            network_policy=getattr(adapter, "_network_policy", None),
            timeout=client_timeout,
        ) as client:
            return await _run(client)
    return await _run(None)


def _write_debug_json(output_dir: str, chunks, pairs, abs_segs, sentences) -> None:
    debug = {
        "chunks": [
            {"id": c.id, "start": c.start, "end": c.end, "path": c.path}
            for c, _ in pairs
        ],
        "asr_segments": [
            {"text": s.text, "start": s.start, "end": s.end} for s in abs_segs
        ],
        "final_segments": [
            {"id": s.id, "start": s.start, "end": s.end, "text": s.text}
            for s in sentences
        ],
    }
    save_json(
        os.path.join(os.path.join(output_dir, "asr_subtitles"),
                     "asr_debug.json"),
        debug,
    )


def process_audio(
    audio_path: str,
    slices,
    language: str = "ja",
    asr_kwargs: Optional[dict] = None,
    output_dir: str = ".",
    max_workers: int = 3,
    backend: str = _DEFAULT_BACKEND,
    *,
    allow_partial_failure: bool = False,
    extra_429_tries: Optional[int] = None,
    max_retries_override: Optional[int] = None,
    per_slice_timeout: Optional[float] = None,
    sample_rate: int = 24000,
    channels: int = 2,
    pre_extracted_chunks: Optional[list[AudioChunk]] = None,
    issues_out: Optional[list[dict]] = None,
    cache_dir: Optional[str] = None,
    artifacts_dir: Optional[str] = None,
) -> list[SentenceSegment]:
    """Transcribe the given speech slices and return sentence-level segments.

    Synchronous entry point (drives the async transcription internally). Raises
    ``ASRError`` when the adapter is not configured. ``slices`` are the optimized
    speech regions produced by the pipeline's VAD stage; their spans are extracted
    into WAV chunks under ``output_dir/asr_slices/``. Debug JSON lands under
    ``output_dir/asr_subtitles/asr_debug.json`` when ``debug`` is enabled.
    """
    asr_kwargs = dict(asr_kwargs or {})
    cfg = _load_config(asr_kwargs)
    adapter_kwargs = _build_adapter_kwargs(asr_kwargs, cfg, language)
    extra_overrides: dict[str, object] = {}
    if max_retries_override is not None:
        extra_overrides["max_retries"] = max_retries_override
    if per_slice_timeout is not None:
        existing_timeout = adapter_kwargs.get("timeout")
        extra_overrides["timeout"] = (
            min(float(existing_timeout), float(per_slice_timeout))
            if existing_timeout is not None
            else float(per_slice_timeout)
        )
    if extra_overrides:
        try:
            adapter = create_asr(backend, **{**adapter_kwargs, **extra_overrides})
        except TypeError:
            adapter = create_asr(backend, **adapter_kwargs)
    else:
        adapter = create_asr(backend, **adapter_kwargs)
    if not adapter.is_configured():
        raise ASRError(f"未配置 {adapter.name} API Key")

    t0 = time.perf_counter()

    # 1. Extract the given speech slices into temporary WAV chunks (auto-cleaned).
    if not slices:
        print("       [warn] 无任何 ASR 切片（VAD 未检出人声），字幕将为空。")
        return []
    temp_slice_dir: Optional[tempfile.TemporaryDirectory] = None
    try:
        if pre_extracted_chunks is not None:
            chunks = list(pre_extracted_chunks)
        else:
            temp_slice_dir = tempfile.TemporaryDirectory(prefix="asmr_asr_slices_")
            print_progress("asr.extract", "正在提取音频切片", 0, 1)
            extract_kwargs = {}
            if sample_rate != 24000 or channels != 2:
                extract_kwargs = {"sample_rate": sample_rate, "channels": channels}
            chunks = extract_ranges(
                audio_path,
                [(r.start, r.end) for r in slices],
                temp_slice_dir.name,
                **extract_kwargs,
            )
            print_progress("asr.extract", "正在提取音频切片", 1, 1)
            print(f"       [asr] 切片提取完成：{len(chunks)} 个 WAV，"
                  f"耗时 {time.perf_counter() - t0:.1f}s")

        # 2. Parallel transcription.
        def _progress(done: int, total: int) -> None:
            print(f"       [asr] 语音识别：{done}/{total}")
            print_progress("asr.transcribe", "正在识别语音", done, total)

        t1 = time.perf_counter()
        effective_extra_429 = (
            (0 if allow_partial_failure else _EXTRA_429_TRIES)
            if extra_429_tries is None
            else extra_429_tries
        )
        pairs = asyncio.run(_transcribe_chunks(
            chunks, adapter, max_workers, _progress,
            create_result_cache(cache_dir, "asr_results"),
            _build_adapter_kwargs(asr_kwargs, cfg, language),
            allow_partial_failure=allow_partial_failure,
            extra_429_tries=effective_extra_429,
            per_slice_timeout=per_slice_timeout,
            issues_out=issues_out,
        ))
        print(f"       [asr] 语音识别完成：{len(pairs)}/{len(chunks)}，"
              f"耗时 {time.perf_counter() - t1:.1f}s")
    finally:
        if temp_slice_dir is not None:
            temp_slice_dir.cleanup()

    # 3. Absolute timestamps + normalize + cross-chunk overlap dedup.
    _, collapsed_by_orig = _collapse_overlapping_slices_with_index(slices)
    chunk_to_orig_idx = (
        {id(c): idx for idx, c in enumerate(chunks)}
        if len(chunks) == len(slices)
        else {}
    )
    abs_segs: list[ASRSegment] = []
    for chunk, result in pairs:
        orig_idx = chunk_to_orig_idx.get(id(chunk))
        speech_region = collapsed_by_orig.get(orig_idx) if orig_idx is not None else None
        if speech_region is not None and _is_whole_chunk_result(chunk, result):
            abs_segs.append(ASRSegment(
                text=result.segments[0].text,
                start=speech_region.start,
                end=speech_region.end,
            ))
        else:
            abs_segs.extend(to_absolute(chunk, result))
    abs_segs = dedupe_overlaps(abs_segs)
    if not abs_segs and any(result.text for _, result in pairs):
        print("       [warn] ASR 返回了文本但没有时间戳切片（segments 为空）。"
              "请确认 ignore_timestamps=false 已生效，否则无法切句、字幕为空。")

    # 4. Japanese sentence merge — partition the deduped fragments onto the
    # non-overlapping slice timeline first.  Raw VAD/long-window slices overlap
    # by design; independently filtering abs_segs for every raw slice would let
    # one already-deduped fragment be consumed twice and recreate duplicate
    # sentences downstream.
    t2 = time.perf_counter()
    print_progress("asr.sentence", "正在切分句子", 0, 1)
    sentences: list[SentenceSegment] = []
    _, fragment_buckets = _partition_fragments_by_slice(abs_segs, slices)
    for parts in fragment_buckets:
        sentences.extend(merge_into_sentences(
            parts,
            boundary_cfg=cfg["boundary"],
            sentence_cfg=cfg["sentence"],
        ))
    print_progress("asr.sentence", "正在切分句子", 1, 1)
    print(f"       [asr] 句段合并完成：{len(sentences)} 句，"
          f"耗时 {time.perf_counter() - t2:.1f}s")

    if cfg.get("debug") and artifacts_dir:
        _write_debug_json(artifacts_dir, chunks, pairs, abs_segs, sentences)

    print(f"       [asr] ASR 阶段总耗时 {time.perf_counter() - t0:.1f}s")
    return sentences


def _is_whole_chunk_result(chunk: AudioChunk, result: ASRResult) -> bool:
    """Return True when an untimestamped engine emitted one full-chunk segment."""
    if len(result.segments) != 1:
        return False
    chunk_dur = max(0.0, chunk.end - chunk.start)
    if chunk_dur <= 0.0:
        return False
    seg = result.segments[0]
    if seg.start > 0.05:
        return False
    return abs(seg.end - chunk_dur) <= max(0.15, 0.05 * chunk_dur)


def _collapse_overlapping_slices_with_index(slices):
    """Collapse overlapping slices and map each original index to its trimmed span."""
    from dataclasses import replace
    from ..vad.timeline import speech_bounds_ms
    ordered = []
    by_orig_index = {}
    for orig_idx, r in sorted(enumerate(slices), key=lambda item: item[1].start):
        speech_start, speech_end = speech_bounds_ms(r)
        r = replace(r, start=speech_start / 1000, end=speech_end / 1000)
        if not ordered:
            ordered.append(r)
            by_orig_index[orig_idx] = r
            continue
        start = max(r.start, ordered[-1].end)
        if start < r.end:
            trimmed = replace(r, start=start)
            ordered.append(trimmed)
            by_orig_index[orig_idx] = trimmed
    return ordered, by_orig_index


def _collapse_overlapping_slices(slices):
    """Order slices and trim overlaps so the subtitle timeline never double-covers.

    Decode padding is removed using the saved speech contract first; input
    extraction ranges are never mutated. ``optimize_asmr_segments`` may emit overlapping windows (long spans split by
    :func:`split_long_segment`, or ±padding widening adjacent slices). Each
    slice keeps only the span not already covered by the previous one, so the
    resulting blocks tile the timeline without overlap.
    """
    ordered, _ = _collapse_overlapping_slices_with_index(slices)
    return ordered


def _assign_to_slice(start: float, end: float, ordered) -> Optional[int]:
    """Assign a span to the collapsed slice with maximum temporal overlap.

    Falls back to half-open start containment and then a ``_FRAG_EPS`` edge
    tolerance for timestamp-drift edge cases with no positive overlap.
    """
    best_idx: Optional[int] = None
    best_overlap = 0.0
    for i, region in enumerate(ordered):
        overlap = min(end, region.end) - max(start, region.start)
        if overlap > best_overlap:
            best_idx, best_overlap = i, overlap
    if best_idx is not None:
        return best_idx

    for i, region in enumerate(ordered):
        lower = region.start - (_FRAG_EPS if i == 0 else 0.0)
        if lower <= start < region.end:
            return i

    nearest_idx: Optional[int] = None
    nearest_dist = float("inf")
    for i, region in enumerate(ordered):
        if start < region.start:
            dist = region.start - start
        elif start >= region.end:
            dist = start - region.end
        else:
            dist = 0.0
        if dist < nearest_dist:
            nearest_idx, nearest_dist = i, dist
    if nearest_idx is not None and nearest_dist <= _FRAG_EPS:
        return nearest_idx
    return None


def _partition_fragments_by_slice(fragments, slices):
    """Assign every absolute ASR fragment to at most one slice.

    ASR extraction keeps overlapping source windows so boundary speech is seen
    by both requests.  After :func:`dedupe_overlaps` has reduced those duplicate
    observations to one fragment, sentence merging must consume that fragment
    only once.  We assign by maximum temporal overlap on the collapsed,
    non-overlapping slice timeline (falling back to start containment and edge
    epsilon for drift cases) so padding bleed never steals a neighboring clip.
    """
    ordered = _collapse_overlapping_slices(slices)
    buckets = [[] for _ in ordered]

    for fragment in sorted(fragments, key=lambda s: (s.start, s.end)):
        owner = _assign_to_slice(fragment.start, fragment.end, ordered)
        if owner is not None:
            buckets[owner].append(fragment)

    return ordered, buckets


def _group_sentences_into_slices(sentences, slices) -> list[VTTBlock]:
    """Collapse ASR sentences onto the VAD slice timeline, one block per slice.

    Each ``optimize_asmr_segments`` slice becomes exactly one subtitle block:
    ``start_ms``/``end_ms`` come from the slice span (the slice timeline — ASR
    per-fragment timestamps are deliberately NOT used), and ``text`` is the
    concatenation of every sentence assigned to that slice.
    Sentences are assigned by maximum temporal overlap so a fragment is never
    counted twice; slices with no recognized text are dropped.
    """
    ordered = _collapse_overlapping_slices(slices)
    text_by_slice: list[list[str]] = [[] for _ in ordered]
    spans_by_slice: list[list[dict]] = [[] for _ in ordered]

    for s in sentences:
        idx = _assign_to_slice(s.start, s.end, ordered)
        if idx is not None:
            text_by_slice[idx].append(s.text)
            spans_by_slice[idx].append({
                "start_ms": round(s.start * 1000),
                "end_ms": round(s.end * 1000),
                "text": s.text,
            })

    out: list[VTTBlock] = []
    for i, (r, parts, spans) in enumerate(zip(ordered, text_by_slice, spans_by_slice)):
        if not parts:
            continue
        out.append(VTTBlock(
            index=len(out),
            start_ms=round(r.start * 1000),
            end_ms=round(r.end * 1000),
            text="".join(parts),
            asr_slice=getattr(r, "asr_slice", None),
            source_text="".join(parts),
            asr_boost_spans=tuple(spans),
        ))
    return out


def transcribe_slices(
    audio_path: str,
    backend: str = _DEFAULT_BACKEND,
    asr_kwargs: Optional[dict] = None,
    output_dir: str = ".",
    slices=None,
    max_workers: int = 3,
    *,
    allow_partial_failure: bool = False,
    extra_429_tries: Optional[int] = None,
    max_retries_override: Optional[int] = None,
    per_slice_timeout: Optional[float] = None,
    sample_rate: int = 24000,
    channels: int = 2,
    pre_extracted_chunks: Optional[list[AudioChunk]] = None,
    issues_out: Optional[list[dict]] = None,
    cache_dir: Optional[str] = None,
    artifacts_dir: Optional[str] = None,
) -> list[VTTBlock]:
    """Transcribe the VAD-produced speech slices into ``VTTBlock`` subtitles.

    Each block is one complete slice on the VAD slice timeline: ``start_ms`` /
    ``end_ms`` come from the slice's ``(start, end)`` — NOT from the ASR
    timestamps — and ``text`` is the concatenated recognized text of that slice.
    ``slices`` are the optimized speech regions from the pipeline's VAD stage
    (an empty list yields empty subtitles).

    Raises:
        ASRError: If the adapter is not configured or transcription fails.
    """
    asr_kwargs = dict(asr_kwargs or {})
    extra = {}
    if allow_partial_failure:
        extra["allow_partial_failure"] = True
    if extra_429_tries is not None:
        extra["extra_429_tries"] = extra_429_tries
    if max_retries_override is not None:
        extra["max_retries_override"] = max_retries_override
    if per_slice_timeout is not None:
        extra["per_slice_timeout"] = per_slice_timeout
    if sample_rate != 24000:
        extra["sample_rate"] = sample_rate
    if channels != 2:
        extra["channels"] = channels
    if pre_extracted_chunks is not None:
        extra["pre_extracted_chunks"] = pre_extracted_chunks
    if issues_out is not None:
        extra["issues_out"] = issues_out
    if cache_dir is not None:
        extra["cache_dir"] = cache_dir
    if artifacts_dir is not None:
        extra["artifacts_dir"] = artifacts_dir
    sentences = process_audio(
        audio_path,
        slices or [],
        language=asr_kwargs.get("language", "ja"),
        asr_kwargs=asr_kwargs,
        output_dir=output_dir,
        max_workers=max_workers,
        backend=backend,
        **extra,
    )
    return _group_sentences_into_slices(sentences, slices or [])
