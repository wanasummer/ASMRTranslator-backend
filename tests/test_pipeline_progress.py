"""Tests for monotonic sub-stage progress emissions across ASR and LLM stages."""
from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, MagicMock, patch
import wave

from modules.asr.base import ASRAdapter
from modules.asr.models import ASRResult, ASRSegment, AudioChunk
from modules.asr.references import ParallelReferenceStage, ReferenceEngine
from modules.asr.slice_engine import process_audio
from modules.asr.stage import AsrStage, AsrStageInput
from modules.llm import LLMConfig
from modules.llm.capabilities.capSegmentOptimize.service import SegmentOptimizeCapability
from modules.task_cache import SqliteResultCache
from modules.vad.models import SpeechRegion
from modules.vtt_parser import VTTBlock


def _write_wav(path: Path, seconds: float = 2.0) -> None:
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\0\0" * int(16000 * seconds))


class _FakeAdapter(ASRAdapter):
    def __init__(self, delay: float = 0.0) -> None:
        self._delay = delay

    @property
    def name(self) -> str:
        return "fake"

    @property
    def timeout(self) -> float:
        return 30.0

    def is_configured(self) -> bool:
        return True

    async def transcribe(self, audio_path: str, **kwargs) -> ASRResult:
        if self._delay:
            await asyncio.sleep(self._delay)
        return ASRResult("こんにちは", 1.0, "ja", [ASRSegment("こんにちは", 0.0, 1.0)])


def _parse_progress_events(output: str) -> list[dict]:
    events = []
    for line in output.splitlines():
        if line.startswith("[PROGRESS]"):
            events.append(json.loads(line[len("[PROGRESS]"):]))
    return events


class PipelineProgressTests(unittest.TestCase):
    def test_slice_engine_emits_distinct_asr_substages(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "audio.wav"
            _write_wav(audio, 2.0)
            chunk_wav = Path(tmp) / "c0.wav"
            _write_wav(chunk_wav, 1.0)
            chunks = [AudioChunk(0, 0.0, 1.0, str(chunk_wav))]
            buf = io.StringIO()
            with patch("modules.asr.slice_engine.create_asr", return_value=_FakeAdapter()), \
                 patch("modules.asr.slice_engine.extract_ranges", return_value=chunks), \
                 patch("sys.stdout", buf):
                process_audio(
                    str(audio),
                    [SpeechRegion(0.0, 1.0)],
                    asr_kwargs={"api_key": "test"},
                    output_dir=tmp,
                )
            stages = [ev["stage"] for ev in _parse_progress_events(buf.getvalue())]
            self.assertEqual(
                stages,
                ["asr.extract", "asr.extract", "asr.transcribe", "asr.sentence", "asr.sentence"],
            )

    def test_parallel_reference_progress_respects_progress_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "audio.wav"
            _write_wav(audio, 2.0)
            stage = ParallelReferenceStage(
                (ReferenceEngine("mimo-asr", {}),),
                SqliteResultCache(tmp, "asr_references"),
                workers=1,
            )
            gate = threading.Event()
            buf = io.StringIO()
            with patch("modules.asr.references.create_asr", return_value=_FakeAdapter()), \
                 patch("sys.stdout", buf):
                stage.run_coarse(
                    str(audio),
                    [SpeechRegion(0.0, 1.0)],
                    progress_gate=gate,
                )
            self.assertEqual(_parse_progress_events(buf.getvalue()), [])

            gate.set()
            buf2 = io.StringIO()
            with patch("modules.asr.references.create_asr", return_value=_FakeAdapter()), \
                 patch("sys.stdout", buf2):
                stage.run_coarse(
                    str(audio),
                    [SpeechRegion(0.0, 1.0)],
                    progress_gate=gate,
                )
            events = _parse_progress_events(buf2.getvalue())
            self.assertTrue(events)
            self.assertTrue(all(ev["stage"] == "asr.reference" for ev in events))

    def test_asr_stage_orders_primary_before_reference_progress(self):
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "audio.wav"
            _write_wav(audio, 2.0)
            chunk_wav = Path(tmp) / "c0.wav"
            _write_wav(chunk_wav, 1.0)
            chunks = [AudioChunk(0, 0.0, 1.0, str(chunk_wav))]

            class _FakeVad:
                available = True

                async def detect(self, audio_path: str):
                    return [SpeechRegion(0.0, 1.0)]

            buf = io.StringIO()
            with patch("modules.vad.stage.create_vad", return_value=_FakeVad()), \
                 patch("modules.vad.stage.optimize_asmr_segments", return_value=[SpeechRegion(0.0, 1.0)]), \
                 patch("modules.vad.stage.get_audio_duration", return_value=2.0), \
                 patch("modules.asr.stage.extraction.extract_ranges", return_value=chunks), \
                 patch("modules.asr.slice_engine.create_asr", return_value=_FakeAdapter(delay=0.05)), \
                 patch("modules.asr.references.create_asr", return_value=_FakeAdapter()), \
                 patch("sys.stdout", buf):
                AsrStage().run(AsrStageInput(
                    audio_path=str(audio),
                    output_dir=tmp,
                    asr_backend="fish-asr",
                    asr_kwargs={"api_key": "test"},
                    vad_cfg={},
                    proofreading_enabled=True,
                    proofreading_engines=(ReferenceEngine("mimo-asr", {}),),
                ))

            stages = [ev["stage"] for ev in _parse_progress_events(buf.getvalue())]
            self.assertIn("asr.vad", stages)
            self.assertIn("asr.extract", stages)
            self.assertIn("asr.transcribe", stages)
            self.assertIn("asr.sentence", stages)
            self.assertIn("asr.reference", stages)
            last_primary = max(stages.index("asr"), stages.index("asr.sentence"))
            first_ref = stages.index("asr.reference")
            self.assertLess(last_primary, first_ref)

    def test_segment_optimize_non_proofreading_reports_monotonic_progress(self):
        runtime = MagicMock()
        runtime.cache = None
        runtime.complete = AsyncMock(side_effect=[
            '{"action": "keep", "sentences": ["你好"], "reason": "ok"}',
            '{"action": "keep", "sentences": ["世界"], "reason": "ok"}',
            '{"action": "keep", "sentences": ["测试"], "reason": "ok"}',
        ])
        cap = SegmentOptimizeCapability(
            runtime,
            LLMConfig(provider="openai", api_key="k", model="gpt-4o-mini"),
        )
        rows = [
            VTTBlock(index=0, start_ms=0, end_ms=1000, text="a"),
            VTTBlock(index=1, start_ms=1000, end_ms=2000, text="b"),
            VTTBlock(index=2, start_ms=2000, end_ms=3000, text="c"),
        ]
        recorded: list[tuple[int, int]] = []
        asyncio.run(cap.process(rows, "", on_progress=lambda done, total: recorded.append((done, total))))
        self.assertEqual(recorded, [(0, 3), (1, 3), (2, 3), (3, 3)])


if __name__ == "__main__":
    unittest.main()
