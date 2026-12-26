"""Unit tests for stateless single-segment TTS synthesis."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from modules.error import TTSError
from modules.tts.atomic import synthesize_segment_payload


class _FakeAdapter:
    name = "edge-tts"
    output_extension = ".wav"

    def __init__(self):
        self.bound_segment = None
        self.segment_ctx = None
        self.closed = False
        self.calls = []

    def bind_segment(self, segment):
        self.bound_segment = dict(segment)
        return self

    def for_segment(self, context):
        self.segment_ctx = context
        return self

    def prepare_text(self, text: str) -> str:
        return f"normalized:{text}"

    def get_voice_for_speaker(self, speaker: str | None) -> str:
        return f"voice-{speaker or 'default'}"

    async def synthesize(self, text: str, voice: str, output_path: str, rate: str = "+0%", pitch: str = "+0Hz"):
        self.calls.append((text, voice, output_path, rate, pitch))
        Path(output_path).write_bytes(b"RIFFdemo")
        return output_path

    async def aclose(self):
        self.closed = True


class AtomicTtsTests(unittest.TestCase):
    def test_synthesizes_segment_with_reference_context_and_closes_adapter(self):
        adapter = _FakeAdapter()
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            seg_dir = work / "chunk_0/01_segments"
            seg_dir.mkdir(parents=True)
            (seg_dir / "seg_0003.wav").write_bytes(b"seg3")
            out_dir = work / "arrangement/audio"

            result = synthesize_segment_payload(
                {
                    "text": "你好，前辈",
                    "speaker": "遥",
                    "ttsBackend": "edge-tts",
                    "rate": "+5%",
                    "pitch": "-10Hz",
                    "ttsKwargs": {"custom": 1},
                    "outputDir": str(out_dir),
                    "referenceContext": {"workDir": str(work), "index": 3},
                },
                adapter_factory=lambda backend, kwargs: adapter,
            )

            self.assertTrue(result["success"])
            out_path = Path(result["path"])
            self.assertTrue(out_path.is_file())
            self.assertEqual(out_path.parent, out_dir)
            self.assertEqual(out_path.suffix, ".wav")
            self.assertTrue(adapter.closed)
            self.assertEqual(adapter.bound_segment["segment_file"], str(seg_dir / "seg_0003.wav"))
            self.assertEqual(adapter.calls[0][0], "normalized:你好，前辈")
            self.assertEqual(adapter.calls[0][1], "voice-遥")
            self.assertEqual(adapter.calls[0][3:], ("+5%", "-10Hz"))

    def test_rejects_empty_text_or_subtitles_only_backend(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "中文字幕为空"):
                synthesize_segment_payload({"text": "   ", "outputDir": directory})
            with self.assertRaisesRegex(TTSError, "只生成字幕"):
                synthesize_segment_payload({"text": "有效", "ttsBackend": "subtitles-only", "outputDir": directory})

    def test_cli_synthesize_segment_reads_stdin_and_outputs_single_line_json(self):
        import main

        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "single.wav"

            def fake_synth(payload):
                target.write_bytes(b"wav-bytes")
                return {"success": True, "path": str(target)}

            stdout = StringIO()
            stdin = StringIO(json.dumps({"text": "测试", "outputPath": str(target)}))
            with (
                patch.dict(os.environ),
                patch.object(sys, "argv", ["main.py", "--synthesize-segment"]),
                patch.object(sys, "stdin", stdin),
                patch("modules.tts.atomic.synthesize_segment_payload", side_effect=fake_synth),
                redirect_stdout(stdout),
            ):
                main.main()

            parsed = json.loads(stdout.getvalue().strip())
            self.assertEqual(parsed, {"success": True, "path": str(target)})


if __name__ == "__main__":
    unittest.main()
