"""Post-ASR Japanese Chinese-hallucination calibration stage (runs before detect)."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
import os
from pathlib import Path
import tempfile
from typing import Any, Callable, Protocol, Sequence
import wave

from ..ffmpeg import get_audio_duration
from ..pipeline_logger import print_progress
from ..storage import initialize_project, save_json
from ..vad.models import SpeechRegion
from ..vtt_parser import VTTBlock
from .base import DocumentASRAdapter
from .cloud_audio import wav_duration
from .factory import create_asr
from .language_guard import AsrLanguageGuard, NonJisSimplifiedAsrGuard, has_cjk_hanzi
from .no_speech import ASRNoSpeechError
from .segmentation.extraction import extract_chunk

DEFAULT_EXPAND_MS = 500


@dataclass(frozen=True)
class _RowRef:
    index: int
    text: str
    speaker: str | None


class AsrDetectPort(Protocol):
    async def detect_chinese(self, rows: Sequence[Any]) -> set[int]: ...


class AsrBoundaryPort(Protocol):
    async def diagnose(
        self,
        current_attempts: Sequence[str],
        prev_texts: Sequence[str],
        next_texts: Sequence[str],
        *,
        start_ms: int,
        end_ms: int,
    ) -> Any: ...


class AsrResolvePort(Protocol):
    async def resolve(
        self,
        attempts: Sequence[str],
        summary: str,
        prev_texts: Sequence[str],
        next_texts: Sequence[str],
    ) -> Any: ...


class AsrSummaryPort(Protocol):
    async def summarize(self, blocks: Sequence[Any]) -> str: ...


@dataclass(frozen=True)
class AsrCalibrationInput:
    audio_path: str
    blocks: tuple[VTTBlock, ...]
    asr_backend: str
    asr_kwargs: dict[str, Any]
    language: str = "ja"
    expand_ms: int = DEFAULT_EXPAND_MS


@dataclass(frozen=True)
class AsrCalibrationStats:
    scanned: int = 0
    flagged: int = 0
    recovered_retry2: int = 0
    recovered_retry3: int = 0
    resolved_keep: int = 0
    removed_noise: int = 0
    unresolved: int = 0


@dataclass(frozen=True)
class AsrCalibrationResult:
    blocks: tuple[VTTBlock, ...]
    stats: AsrCalibrationStats
    warnings: tuple[str, ...] = ()
    audit_records: tuple[dict[str, Any], ...] = ()


def _measure_clip_duration(clip_path: str, fallback_sec: float) -> float:
    try:
        measured = wav_duration(clip_path)
    except (OSError, wave.Error, EOFError):
        return fallback_sec
    return measured if measured > 0 else fallback_sec


def _make_interval_recognizer(
    audio_path: str,
    asr_backend: str,
    asr_kwargs: dict[str, Any],
    *,
    adapter_factory: Callable[..., Any] = create_asr,
    chunk_extractor: Callable[..., Any] = extract_chunk,
):
    """Build a lazy single-adapter async recognizer for ``(start_ms, end_ms)`` clips."""
    adapter_holder: list[Any] = []

    def _get_adapter() -> Any:
        if not adapter_holder:
            adapter = adapter_factory(asr_backend, **dict(asr_kwargs))
            if not adapter.is_configured():
                raise RuntimeError(f"未配置 {adapter.name} 所需凭据或服务地址")
            adapter_holder.append(adapter)
        return adapter_holder[0]

    async def _recognize(start_ms: int, end_ms: int) -> str:
        adapter = _get_adapter()
        start_sec = max(0.0, start_ms / 1000.0)
        end_sec = max(start_sec + 0.001, end_ms / 1000.0)
        fallback_sec = end_sec - start_sec

        with tempfile.TemporaryDirectory(prefix="asmr_calibrate_") as tmpdir:
            clip_path = str(Path(tmpdir) / "segment.wav")
            chunk_extractor(
                audio_path,
                start_sec,
                end_sec,
                clip_path,
                sample_rate=24000,
                channels=2,
            )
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
                except ASRNoSpeechError:
                    return ""
                return "".join(
                    block.text.strip()
                    for block in getattr(result, "blocks", ())
                    if getattr(block, "text", "").strip()
                )

            try:
                result = await adapter.transcribe(clip_path, language="ja", timestamps=True)
            except ASRNoSpeechError:
                return ""
            text = (getattr(result, "text", None) or "").strip()
            if not text:
                segments = getattr(result, "segments", None) or ()
                text = "".join(
                    seg.text.strip()
                    for seg in segments
                    if getattr(seg, "text", "").strip()
                )
            return text

    return _recognize


class AsrCalibrationStage:
    """Detect and recalibrate Japanese ASR blocks contaminated by Chinese hallucinations."""

    def __init__(
        self,
        *,
        language_guard: AsrLanguageGuard | None = None,
        llm_detect: AsrDetectPort | None = None,
        boundary_analyzer: AsrBoundaryPort | None = None,
        resolver: AsrResolvePort | None = None,
        summarizer: AsrSummaryPort | None = None,
        recognizer: Callable[[int, int], Any] | None = None,
        adapter_factory: Callable[..., Any] | None = None,
        chunk_extractor: Callable[..., Any] | None = None,
        duration_probe: Callable[[str], float] | None = None,
    ) -> None:
        self.language_guard = language_guard or NonJisSimplifiedAsrGuard()
        self.llm_detect = llm_detect
        self.boundary_analyzer = boundary_analyzer
        self.resolver = resolver
        self.summarizer = summarizer
        self._injected_recognizer = recognizer
        self._adapter_factory = adapter_factory or create_asr
        self._chunk_extractor = chunk_extractor or extract_chunk
        self._duration_probe = duration_probe or get_audio_duration

    def run(self, stage_input: AsrCalibrationInput) -> AsrCalibrationResult:
        return asyncio.run(self.run_async(stage_input))

    async def run_async(self, stage_input: AsrCalibrationInput) -> AsrCalibrationResult:
        if stage_input.language != "ja" or not stage_input.blocks:
            return AsrCalibrationResult(stage_input.blocks, AsrCalibrationStats())

        candidates = [
            block
            for block in stage_input.blocks
            if not getattr(block, "skip_tts", False) and has_cjk_hanzi(block.text or "")
        ]
        if not candidates:
            return AsrCalibrationResult(stage_input.blocks, AsrCalibrationStats())

        warnings: list[str] = []
        audit_records: list[dict[str, Any]] = []

        deterministic_flags = {
            block.index
            for block in candidates
            if self.language_guard.check(block.text).flagged
        }
        llm_flags: set[int] = set()
        if self.llm_detect is not None:
            try:
                raw_llm_flags = await self.llm_detect.detect_chinese(candidates)
                candidate_indices = {block.index for block in candidates}
                llm_flags = {idx for idx in raw_llm_flags if idx in candidate_indices}
            except Exception as exc:  # noqa: BLE001
                msg = f"ASR 中文幻觉语义初筛异常，已仅保留编码底线检测: {exc}"
                print(f"       [asr-calibrate-warn] {msg}")
                warnings.append(msg)

        flagged_set = deterministic_flags | llm_flags
        if not flagged_set:
            return AsrCalibrationResult(
                stage_input.blocks,
                AsrCalibrationStats(scanned=len(candidates), flagged=0),
                tuple(warnings),
            )

        recognizer = self._injected_recognizer or _make_interval_recognizer(
            stage_input.audio_path,
            stage_input.asr_backend,
            stage_input.asr_kwargs,
            adapter_factory=self._adapter_factory,
            chunk_extractor=self._chunk_extractor,
        )

        async def _is_flagged(index: int, text: str, speaker: str | None) -> bool:
            stripped = (text or "").strip()
            if not stripped:
                return False
            if self.language_guard.check(stripped).flagged:
                return True
            if not has_cjk_hanzi(stripped):
                return False
            if self.llm_detect is not None:
                try:
                    hits = await self.llm_detect.detect_chinese([_RowRef(index, stripped, speaker)])
                    return index in hits
                except Exception as exc:  # noqa: BLE001
                    print(f"       [asr-calibrate-warn] 复检片段 {index} 语义检测异常: {exc}")
                    return False
            return False

        working: list[VTTBlock | None] = list(stage_input.blocks)
        audio_dur_ms: int | None = None
        dur_probed = False
        summary_cache: str | None = None
        summary_loaded = False

        def _get_audio_dur_ms() -> int | None:
            nonlocal audio_dur_ms, dur_probed
            if not dur_probed:
                dur_probed = True
                try:
                    sec = float(self._duration_probe(stage_input.audio_path))
                    if sec > 0:
                        audio_dur_ms = round(sec * 1000)
                except Exception:  # noqa: BLE001
                    audio_dur_ms = None
            return audio_dur_ms

        def _adjacent_texts(pos: int, radius: int = 2) -> tuple[list[str], list[str]]:
            prev_texts: list[str] = []
            for idx in range(pos - 1, -1, -1):
                item = working[idx]
                if item is not None and not getattr(item, "skip_tts", False) and (item.text or "").strip():
                    prev_texts.append(item.text.strip())
                    if len(prev_texts) >= radius:
                        break
            prev_texts.reverse()

            next_texts: list[str] = []
            for idx in range(pos + 1, len(working)):
                item = working[idx]
                if item is not None and not getattr(item, "skip_tts", False) and (item.text or "").strip():
                    next_texts.append(item.text.strip())
                    if len(next_texts) >= radius:
                        break
            return prev_texts, next_texts

        recovered_retry2 = 0
        recovered_retry3 = 0
        resolved_keep = 0
        removed_noise = 0
        unresolved = 0

        flagged_positions = [
            pos for pos, block in enumerate(stage_input.blocks)
            if block.index in flagged_set
        ]
        print_progress("asr.calibrate", "正在校准异常识别片段", 0, len(flagged_positions))

        for done_idx, pos in enumerate(flagged_positions, start=1):
            block = stage_input.blocks[pos]
            attempt1 = (block.text or "").strip()
            attempts: list[str] = [attempt1]
            boundary_info: dict[str, Any] | None = None

            # Attempt #2: re-recognize the original interval verbatim.
            try:
                raw2 = await recognizer(block.start_ms, block.end_ms)
                attempt2 = (raw2 or "").strip()
            except Exception as exc:  # noqa: BLE001
                msg = f"片段 {block.index} 第 2 次重识别失败，保留原结果继续: {exc}"
                print(f"       [asr-calibrate-warn] {msg}")
                warnings.append(msg)
                unresolved += 1
                audit_records.append({
                    "index": block.index,
                    "start_ms": block.start_ms,
                    "end_ms": block.end_ms,
                    "attempts": attempts,
                    "boundary": None,
                    "outcome": "unresolved_retry2_error",
                    "final_text": attempt1,
                })
                print_progress("asr.calibrate", "正在校准异常识别片段", done_idx, len(flagged_positions))
                continue

            attempts.append(attempt2)
            if not attempt2:
                working[pos] = None
                removed_noise += 1
                audit_records.append({
                    "index": block.index,
                    "start_ms": block.start_ms,
                    "end_ms": block.end_ms,
                    "attempts": attempts,
                    "boundary": None,
                    "outcome": "removed_no_speech_retry2",
                    "final_text": "",
                })
                print_progress("asr.calibrate", "正在校准异常识别片段", done_idx, len(flagged_positions))
                continue

            if not await _is_flagged(block.index, attempt2, block.speaker):
                working[pos] = replace(
                    block,
                    text=attempt2,
                    source_text=attempt2,
                    asr_boost_spans=(),
                )
                recovered_retry2 += 1
                audit_records.append({
                    "index": block.index,
                    "start_ms": block.start_ms,
                    "end_ms": block.end_ms,
                    "attempts": attempts,
                    "boundary": None,
                    "outcome": "recovered_retry2",
                    "final_text": attempt2,
                })
                print_progress("asr.calibrate", "正在校准异常识别片段", done_idx, len(flagged_positions))
                continue

            if self.boundary_analyzer is None or self.resolver is None:
                msg = f"片段 {block.index} 重识别后仍含中文，未配置 LLM 无法进一步校准"
                print(f"       [asr-calibrate-warn] {msg}")
                warnings.append(msg)
                unresolved += 1
                audit_records.append({
                    "index": block.index,
                    "start_ms": block.start_ms,
                    "end_ms": block.end_ms,
                    "attempts": attempts,
                    "boundary": None,
                    "outcome": "unresolved_no_llm",
                    "final_text": attempt1,
                })
                print_progress("asr.calibrate", "正在校准异常识别片段", done_idx, len(flagged_positions))
                continue

            # LLM boundary diagnosis + Attempt #3 (expanded audio clip ONLY; block bounds unchanged).
            prev_texts, next_texts = _adjacent_texts(pos, radius=2)
            try:
                boundary = await self.boundary_analyzer.diagnose(
                    attempts,
                    prev_texts,
                    next_texts,
                    start_ms=block.start_ms,
                    end_ms=block.end_ms,
                )
                expand_left = bool(getattr(boundary, "expand_left", False))
                expand_right = bool(getattr(boundary, "expand_right", False))
                boundary_reason = str(getattr(boundary, "reason", "") or "")
            except Exception as exc:  # noqa: BLE001
                print(f"       [asr-calibrate-warn] 片段 {block.index} 边界诊断异常，按原区间尝试: {exc}")
                expand_left = False
                expand_right = False
                boundary_reason = "error_fallback"

            rec_start = max(0, block.start_ms - stage_input.expand_ms) if expand_left else block.start_ms
            if expand_right:
                max_end = _get_audio_dur_ms()
                raw_end = block.end_ms + stage_input.expand_ms
                rec_end = min(max_end, raw_end) if max_end is not None else raw_end
            else:
                rec_end = block.end_ms
            boundary_info = {
                "expand_left": expand_left,
                "expand_right": expand_right,
                "reason": boundary_reason,
                "rec_start_ms": rec_start,
                "rec_end_ms": rec_end,
            }

            retry3_failed = False
            try:
                raw3 = await recognizer(rec_start, rec_end)
                attempt3 = (raw3 or "").strip()
            except Exception as exc:  # noqa: BLE001
                retry3_failed = True
                msg = f"片段 {block.index} 第 3 次重识别失败，转入 LLM 最终仲裁: {exc}"
                print(f"       [asr-calibrate-warn] {msg}")
                warnings.append(msg)
                attempt3 = attempt2

            attempts.append(attempt3)
            if not retry3_failed and not attempt3:
                working[pos] = None
                removed_noise += 1
                audit_records.append({
                    "index": block.index,
                    "start_ms": block.start_ms,
                    "end_ms": block.end_ms,
                    "attempts": attempts,
                    "boundary": boundary_info,
                    "outcome": "removed_no_speech_retry3",
                    "final_text": "",
                })
                print_progress("asr.calibrate", "正在校准异常识别片段", done_idx, len(flagged_positions))
                continue

            if not retry3_failed and not await _is_flagged(block.index, attempt3, block.speaker):
                working[pos] = replace(
                    block,
                    text=attempt3,
                    source_text=attempt3,
                    asr_boost_spans=(),
                )
                recovered_retry3 += 1
                audit_records.append({
                    "index": block.index,
                    "start_ms": block.start_ms,
                    "end_ms": block.end_ms,
                    "attempts": attempts,
                    "boundary": boundary_info,
                    "outcome": "recovered_retry3",
                    "final_text": attempt3,
                })
                print_progress("asr.calibrate", "正在校准异常识别片段", done_idx, len(flagged_positions))
                continue

            # All 3 attempts still flagged -> lazy capSummary (once) + capAsrResolve.
            if not summary_loaded:
                summary_loaded = True
                if self.summarizer is not None:
                    summary_rows = [
                        item for item in working
                        if item is not None and not getattr(item, "skip_tts", False) and (item.text or "").strip()
                    ]
                    try:
                        summary_cache = await self.summarizer.summarize(summary_rows)
                    except Exception as exc:  # noqa: BLE001
                        print(f"       [asr-calibrate-warn] 剧情摘要生成失败，直接仲裁: {exc}")
                        summary_cache = ""
                else:
                    summary_cache = ""

            prev_texts, next_texts = _adjacent_texts(pos, radius=2)
            try:
                resolved = await self.resolver.resolve(
                    attempts,
                    summary_cache or "",
                    prev_texts,
                    next_texts,
                )
                resolved_action = str(getattr(resolved, "action", "delete") or "delete")
                resolved_text = str(getattr(resolved, "text", "") or "").strip()
                resolved_reason = str(getattr(resolved, "reason", "") or "")
            except Exception as exc:  # noqa: BLE001
                msg = f"片段 {block.index} 最终仲裁异常，按纯噪移除: {exc}"
                print(f"       [asr-calibrate-warn] {msg}")
                warnings.append(msg)
                resolved_action = "delete"
                resolved_text = ""
                resolved_reason = "error_fallback"

            if (
                resolved_action == "keep"
                and resolved_text
                and not self.language_guard.check(resolved_text).flagged
            ):
                working[pos] = replace(
                    block,
                    text=resolved_text,
                    source_text=resolved_text,
                    asr_boost_spans=(),
                )
                resolved_keep += 1
                outcome = "resolved_keep"
                final_text = resolved_text
            else:
                working[pos] = None
                removed_noise += 1
                outcome = "removed_noise"
                final_text = ""

            audit_records.append({
                "index": block.index,
                "start_ms": block.start_ms,
                "end_ms": block.end_ms,
                "attempts": attempts,
                "boundary": boundary_info,
                "outcome": outcome,
                "reason": resolved_reason,
                "final_text": final_text,
            })
            print_progress("asr.calibrate", "正在校准异常识别片段", done_idx, len(flagged_positions))

        reindexed = tuple(
            replace(item, index=new_idx)
            for new_idx, item in enumerate(item for item in working if item is not None)
        )
        stats = AsrCalibrationStats(
            scanned=len(candidates),
            flagged=len(flagged_positions),
            recovered_retry2=recovered_retry2,
            recovered_retry3=recovered_retry3,
            resolved_keep=resolved_keep,
            removed_noise=removed_noise,
            unresolved=unresolved,
        )
        return AsrCalibrationResult(
            blocks=reindexed,
            stats=stats,
            warnings=tuple(warnings),
            audit_records=tuple(audit_records),
        )


def write_calibration_audit(artifacts_dir: str, result: AsrCalibrationResult) -> str:
    """Persist ASR calibration decisions into ``asr_subtitles/calibration_audit.json``."""
    initialize_project(artifacts_dir)
    path = os.path.join(artifacts_dir, "asr_subtitles", "calibration_audit.json")
    payload = {
        "scanned": result.stats.scanned,
        "flagged": result.stats.flagged,
        "recoveredRetry2": result.stats.recovered_retry2,
        "recoveredRetry3": result.stats.recovered_retry3,
        "resolvedKeep": result.stats.resolved_keep,
        "removedNoise": result.stats.removed_noise,
        "unresolved": result.stats.unresolved,
        "warnings": list(result.warnings),
        "records": list(result.audit_records),
    }
    save_json(path, payload)
    return path
