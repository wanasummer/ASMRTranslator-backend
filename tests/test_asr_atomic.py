"""Unit tests for stateless single-segment ASR recognition."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stdout
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from modules.asr.atomic import recognize_segment_payload
from modules.asr.models import ASRResult, ASRSegment
from modules.asr.no_speech import ASRNoSpeechError
from modules.error import ASRError


def _write_wav(path: str, duration_sec: float, sample_rate: int = 24000, channels: int = 2) -> None:
    frames = max(1, round(duration_sec * sample_rate))
    with wave.open(path, "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * frames * channels)


class _FakeChunkAdapter:
    name = "fish-asr"

    def __init__(self, *, text: str = "おはよう", segments=None, language_code: str = "ja",
                 configured: bool = True, no_speech: bool = False):
        self._text = text
        self._segments = segments or []
        self._language_code = language_code
        self._configured = configured
        self._no_speech = no_speech
        self.calls = []

    def is_configured(self) -> bool:
        return self._configured

    async def transcribe(self, audio_path: str, language=None, timestamps: bool = True, client=None) -> ASRResult:
        self.calls.append((audio_path, language, timestamps))
        if self._no_speech:
            raise ASRNoSpeechError("no speech")
        return ASRResult(
            text=self._text,
            duration=1.5,
            language_code=self._language_code,
            segments=self._segments,
        )


@dataclass
class _FakeBlock:
    text: str


@dataclass
class _FakeDocumentResult:
    language: str
    blocks: list[_FakeBlock]


class _FakeDocumentAdapter:
    name = "moss-transcribe-diarize"

    def __init__(self, *, blocks=None, language: str = "ja", configured: bool = True, no_speech: bool = False):
        self._blocks = blocks if blocks is not None else [_FakeBlock("おやすみ")]
        self._language = language
        self._configured = configured
        self._no_speech = no_speech
        self.calls = []

    def is_configured(self) -> bool:
        return self._configured

    def uses_project_vad(self) -> bool:
        return True

    async def transcribe_document(self, audio_path: str, slices=None):
        self.calls.append((audio_path, slices))
        if self._no_speech:
            raise ASRNoSpeechError("no speech")
        return _FakeDocumentResult(language=self._language, blocks=self._blocks)


class AtomicAsrTests(unittest.TestCase):
    def test_chunk_adapter_success_segment_fallback_and_no_speech(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.wav"
            source.write_bytes(b"RIFF")

            extracted = []

            def fake_extract(audio_path, start_sec, end_sec, out_path, sample_rate=24000, channels=2):
                extracted.append((audio_path, start_sec, end_sec, sample_rate, channels))
                _write_wav(out_path, end_sec - start_sec, sample_rate, channels)

            adapter = _FakeChunkAdapter(text="  こんにちは  ", language_code="ja-JP")
            res = recognize_segment_payload(
                {
                    "audioPath": str(source),
                    "startMs": 1200,
                    "endMs": 2700,
                    "asrBackend": "fish-asr",
                    "asrKwargs": {"api_key": "k", "language": "ja"},
                },
                adapter_factory=lambda backend, **kwargs: adapter,
                chunk_extractor=fake_extract,
            )
            self.assertEqual(res, {"success": True, "text": "こんにちは", "language": "ja", "backend": "fish-asr"})
            self.assertEqual(extracted, [(str(source), 1.2, 2.7, 24000, 2)])
            self.assertEqual(adapter.calls[0][1:], ("ja", True))

            fallback_adapter = _FakeChunkAdapter(
                text="   ",
                segments=[ASRSegment(text="第一句", start=0.0, end=0.5), ASRSegment(text="第二句", start=0.5, end=1.0)],
            )
            res_fallback = recognize_segment_payload(
                {"audioPath": str(source), "startMs": 0, "endMs": 1000},
                adapter_factory=lambda backend, **kwargs: fallback_adapter,
                chunk_extractor=fake_extract,
            )
            self.assertEqual(res_fallback["text"], "第一句第二句")

            silent_adapter = _FakeChunkAdapter(no_speech=True)
            res_silent = recognize_segment_payload(
                {"audioPath": str(source), "startMs": 0, "endMs": 1000},
                adapter_factory=lambda backend, **kwargs: silent_adapter,
                chunk_extractor=fake_extract,
            )
            self.assertEqual(res_silent, {"success": True, "text": "", "language": "ja", "backend": "fish-asr"})

    def test_document_adapter_joins_blocks_uses_measured_duration_and_preserves_zh(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.wav"
            source.write_bytes(b"RIFF")

            def fake_extract(audio_path, start_sec, end_sec, out_path, sample_rate=24000, channels=2):
                _write_wav(out_path, 1.85, sample_rate, channels)

            doc_adapter = _FakeDocumentAdapter(
                blocks=[_FakeBlock("  你好 "), _FakeBlock(""), _FakeBlock(" 晚安 ")],
                language="zh-CN",
            )
            res = recognize_segment_payload(
                {
                    "audio_path": str(source),
                    "start_ms": 500,
                    "end_ms": 2300,
                    "asr_backend": "chickenrice",
                    "asr_kwargs": {"output_language": "zh"},
                },
                adapter_factory=lambda backend, **kwargs: doc_adapter,
                chunk_extractor=fake_extract,
            )
            self.assertEqual(res, {"success": True, "text": "你好晚安", "language": "zh", "backend": "moss-transcribe-diarize"})
            _, slices = doc_adapter.calls[0]
            self.assertEqual(len(slices), 1)
            self.assertAlmostEqual(slices[0].end, 1.85, places=3)
            self.assertEqual(slices[0].speech_start_ms, 0)
            self.assertEqual(slices[0].speech_end_ms, 1850)

    def test_validation_rejects_missing_audio_invalid_interval_kwargs_and_unconfigured_adapter(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.wav"
            source.write_bytes(b"RIFF")

            with self.assertRaisesRegex(ValueError, "原声音频文件不存在"):
                recognize_segment_payload({"audioPath": str(Path(directory) / "missing.wav"), "startMs": 0, "endMs": 100})

            for bad in (
                {"audioPath": str(source), "startMs": -1, "endMs": 100},
                {"audioPath": str(source), "startMs": 500, "endMs": 500},
                {"audioPath": str(source), "startMs": True, "endMs": 500},
                {"audioPath": str(source), "startMs": 0, "endMs": float("nan")},
            ):
                with self.assertRaisesRegex(ValueError, "语音识别区间无效"):
                    recognize_segment_payload(bad)

            with self.assertRaisesRegex(ValueError, "asr_kwargs 必须是 JSON 对象"):
                recognize_segment_payload({"audioPath": str(source), "startMs": 0, "endMs": 100, "asrKwargs": "bad"})

            unconfigured = _FakeChunkAdapter(configured=False)
            with self.assertRaisesRegex(ASRError, "未配置 fish-asr"):
                recognize_segment_payload(
                    {"audioPath": str(source), "startMs": 0, "endMs": 100},
                    adapter_factory=lambda backend, **kwargs: unconfigured,
                )

    def test_cli_recognize_segment_reads_stdin_and_emits_pipeline_errors(self):
        import main

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.wav"
            source.write_bytes(b"RIFF")

            stdout = StringIO()
            stdin = StringIO(json.dumps({"audioPath": str(source), "startMs": 0, "endMs": 500}))
            with (
                patch.dict(os.environ),
                patch.object(sys, "argv", ["main.py", "--recognize-segment"]),
                patch.object(sys, "stdin", stdin),
                patch("modules.asr.atomic.recognize_segment_payload",
                      return_value={"success": True, "text": "テスト", "language": "ja", "backend": "fish-asr"}),
                redirect_stdout(stdout),
            ):
                main.main()
            self.assertEqual(
                json.loads(stdout.getvalue().strip()),
                {"success": True, "text": "テスト", "language": "ja", "backend": "fish-asr"},
            )

            err_stdout = StringIO()
            err_stdin = StringIO(json.dumps({"audioPath": str(source), "startMs": 0, "endMs": 500}))
            with (
                patch.dict(os.environ),
                patch.object(sys, "argv", ["main.py", "--recognize-segment"]),
                patch.object(sys, "stdin", err_stdin),
                patch("modules.asr.atomic.recognize_segment_payload", side_effect=ASRError("ASR 失败")),
                redirect_stdout(err_stdout),
            ):
                main.main()
            err_payload = json.loads(err_stdout.getvalue().strip())
            self.assertFalse(err_payload["success"])
            self.assertEqual(err_payload["message"], "ASR 失败")
            self.assertEqual(err_payload["error"]["code"], "ASR_SEGMENT_FAILED")


if __name__ == "__main__":
    unittest.main()
