"""Subtitle-only runs preserve cues, return inline WebVTT text, and stop before every audio/TTS stage."""
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from modules.pipeline import run_pipeline
from modules.storage import contains, initialize_project, read_text, save_text


class SubtitlesOnlyPipelineTest(unittest.TestCase):
    def test_failed_subtitle_run_cannot_leave_a_previous_exportable_subtitle(self):
        from modules.error import PipelineError

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, vtt = root / "source.wav", root / "source.vtt"
            source.write_bytes(b"audio")
            vtt.write_text("WEBVTT\n", encoding="utf-8")
            output = root / "work"
            final = output / "llm_subtitles" / "final.vtt"
            initialize_project(output)
            save_text(final, "WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\n旧字幕\n", encoding="utf-8")
            with redirect_stdout(StringIO()), self.assertRaises(PipelineError) as error:
                run_pipeline(str(source), str(vtt), str(output), tts_backend="subtitles-only")
            self.assertEqual(error.exception.descriptor.code, "SUBTITLE_FINAL_EMPTY")
            self.assertFalse(contains(final))
            self.assertFalse((output / "inputs").exists())

    def test_only_subtitle_media_is_produced_and_no_sqlite_is_created(self):
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root = Path(directory)
            source = root / "source.wav"
            source.write_bytes(b"source audio")
            vtt = root / "source.vtt"
            vtt.write_text(
                "WEBVTT\n\n1\n00:00:00.010 --> 00:00:00.500\n嗯\n\n"
                "2\n00:00:00.800 --> 00:00:01.200\n好\n",
                encoding="utf-8",
            )
            output = root / "work"
            output.mkdir()
            forbidden = [
                "modules.tts.references.extract_tts_references",
                "modules.tts.batch_engine.generate_tts",
                "modules.tts.artifact_check.run_tts_artifact_check",
            ]
            mocked = [stack.enter_context(patch(target)) for target in forbidden]
            with redirect_stdout(StringIO()):
                result = run_pipeline(str(source), str(vtt), str(output), tts_backend="subtitles-only")
            for function in mocked:
                function.assert_not_called()
            self.assertEqual(result["output_mode"], "subtitles-only")
            self.assertNotIn("output_mp3", result)
            self.assertNotIn("output_wav", result)
            content = read_text(result["final_vtt"])
            self.assertEqual(content, result["final_vtt_text"])
            self.assertIn("嗯", content)
            self.assertIn("好", content)
            self.assertIn("00:00:00.010 --> 00:00:00.500", content)
            self.assertFalse(any(p.suffix == ".sqlite3" for p in output.rglob("*")))

    def test_cli_accepts_subtitles_only_and_emits_inline_vtt_text(self):
        import main

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.wav"
            source.write_bytes(b"audio")
            subtitle = Path(directory) / "source.vtt"
            subtitle.write_text("WEBVTT\n", encoding="utf-8")
            output = StringIO()
            result = {
                "output_mode": "subtitles-only",
                "final_vtt": "final.vtt",
                "final_vtt_text": "WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\n你好\n",
                "blocks": [{"index": 0, "start_ms": 0, "end_ms": 1000, "text": "你好"}],
            }
            with patch.dict(os.environ), \
                    patch("sys.argv", ["main.py", str(source), str(subtitle), "--tts-backend", "subtitles-only",
                                     "--tts-backend-kwargs", "invalid-unused-json"]), \
                    patch("main.run_pipeline", return_value=result) as pipeline, redirect_stdout(output):
                main.main()
            self.assertEqual(pipeline.call_args.kwargs["tts_backend"], "subtitles-only")
            frame = next(line for line in output.getvalue().splitlines() if line.startswith("[PIPELINE_RESULT]"))
            payload = json.loads(frame[len("[PIPELINE_RESULT]"):])
            self.assertEqual(payload["contractVersion"], 2)
            self.assertEqual(payload["files"], {"finalVtt": "final.vtt"})
            self.assertEqual(payload["finalVttText"], result["final_vtt_text"])
            self.assertEqual(payload["blocks"], result["blocks"])

    def test_japanese_asr_subtitles_only_exports_japanese_without_translation(self):
        from modules.llm import runtime as llm_runtime
        from modules.vad.models import SpeechRegion
        from modules.vtt_parser import VTTBlock
        from tests.llm_support import FakeHttpx

        asr_blocks = [
            VTTBlock(index=0, start_ms=0, end_ms=2000, text="おはようございます。"),
            VTTBlock(index=1, start_ms=2200, end_ms=4200, text="ゆっくり休んでね。"),
        ]
        for label, llm_kwargs in [
            ("none", None),
            ("disabled", {
                "provider": "openai",
                "base_url": "https://api.openai.com/v1",
                "api_key": "sk-test",
                "model": "gpt-test",
                "translate_enabled": False,
                "optimize_enabled": True,
            }),
        ]:
            with self.subTest(label=label), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                source = root / "source.wav"
                source.write_bytes(b"source audio")
                output = root / "work"
                fake_http = FakeHttpx([])
                with patch("modules.vad.stage.run_vad_stage", return_value=[SpeechRegion(0.0, 4.5)]), \
                        patch("modules.asr.slice_engine.transcribe_slices", return_value=[VTTBlock(**vars(b)) for b in asr_blocks]), \
                        patch.object(llm_runtime, "httpx", fake_http), \
                        redirect_stdout(StringIO()):
                    result = run_pipeline(
                        str(source),
                        "",
                        str(output),
                        tts_backend="subtitles-only",
                        asr_backend="fish-asr",
                        asr_kwargs={"api_key": "asr-key", "language": "ja"},
                        llm_kwargs=llm_kwargs,
                    )
                self.assertEqual(fake_http.calls, [])
                content = read_text(result["final_vtt"])
                self.assertIn("おはようございます。", content)
                self.assertIn("ゆっくり休んでね。", content)


if __name__ == "__main__":
    unittest.main()
