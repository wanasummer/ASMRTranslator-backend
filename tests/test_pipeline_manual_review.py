"""Tests for two-phase manual subtitle review checkpoints in the pipeline."""
from __future__ import annotations

import json
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import main as cli_main
from modules.asr.artifacts import deserialize_subtitle_blocks, serialize_subtitle_block
from modules.pipeline import run_pipeline
from modules.vad.contracts import AsrSlice
from modules.vtt_parser import VTTBlock


def _prepared_audio(path: str):
    return SimpleNamespace(path=path, identity="orig")


class ManualReviewArtifactsTests(unittest.TestCase):
    def test_round_trip_preserves_metadata_and_lineage(self) -> None:
        block = VTTBlock(
            index=2,
            start_ms=1200,
            end_ms=3400,
            text="你好世界",
            speaker="小美",
            skip_tts=True,
            source_text="こんにちは世界",
            asr_slice=AsrSlice(
                id="slice-1",
                extraction_start_ms=1000,
                extraction_end_ms=4000,
                speech_start_ms=1200,
                speech_end_ms=3400,
                region_ids=("r1", "r2"),
            ),
            aligned_sentence=SimpleNamespace(
                id="0-sentence-2",
                source_block_id="parent-0",
                source_start_ms=1000,
                source_end_ms=4000,
            ),
        )
        serialized = serialize_subtitle_block(block)
        restored = deserialize_subtitle_blocks([serialized])
        self.assertEqual(len(restored), 1)
        out = restored[0]
        self.assertEqual(out.index, 2)
        self.assertEqual(out.start_ms, 1200)
        self.assertEqual(out.end_ms, 3400)
        self.assertEqual(out.text, "你好世界")
        self.assertEqual(out.speaker, "小美")
        self.assertTrue(out.skip_tts)
        self.assertEqual(out.source_text, "こんにちは世界")
        self.assertIsNotNone(out.asr_slice)
        self.assertEqual(out.asr_slice.region_ids, ("r1", "r2"))
        self.assertIsNotNone(out.aligned_sentence)
        self.assertEqual(out.aligned_sentence.source_block_id, "parent-0")
        self.assertEqual(out.aligned_sentence.source_start_ms, 1000)
        self.assertEqual(out.aligned_sentence.source_end_ms, 4000)

    def test_deserialize_clamps_source_span_after_merge(self) -> None:
        restored = deserialize_subtitle_blocks([
            {
                "index": 0,
                "start_ms": 500,
                "end_ms": 6000,
                "text": "合并后的句子",
                "source_block_id": "parent-0",
                "source_start_ms": 800,
                "source_end_ms": 3000,
            }
        ])
        self.assertEqual(restored[0].aligned_sentence.source_start_ms, 500)
        self.assertEqual(restored[0].aligned_sentence.source_end_ms, 6000)


class ManualReviewPipelineTests(unittest.TestCase):
    def test_stop_after_subtitles_skips_tts_and_emits_awaiting_review(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = os.path.join(tmp, "sample.mp3")
            vtt = os.path.join(tmp, "sample.vtt")
            out = os.path.join(tmp, "out")
            with open(audio, "wb") as f:
                f.write(b"audio")
            with open(vtt, "w", encoding="utf-8") as f:
                f.write("WEBVTT\n\n1\n00:00:00.000 --> 00:00:02.000\nこんにちは\n")

            fake_prep = SimpleNamespace(
                prepare=lambda path, _dir: _prepared_audio(path)
            )
            fake_stage = SimpleNamespace(
                run=lambda _inp: SimpleNamespace(
                    blocks=(VTTBlock(0, 0, 2000, "你好", source_text="こんにちは"),),
                    stats={"enabled": True, "translated": 1},
                    warnings=(),
                )
            )
            with (
                patch("modules.pipeline.create_audio_preprocessor", return_value=fake_prep),
                patch("modules.pipeline.subtitle_processing.create_subtitle_stage", return_value=fake_stage),
                patch("modules.pipeline.extract_tts_references") as mock_refs,
                patch("modules.pipeline.generate_tts") as mock_tts,
            ):
                result = run_pipeline(
                    audio_path=audio,
                    vtt_path=vtt,
                    output_dir=out,
                    llm_kwargs={"provider": "openai", "api_key": "k", "model": "m"},
                    stop_after_subtitles=True,
                )

            self.assertEqual(result["output_mode"], "awaiting-review")
            self.assertEqual(len(result["blocks"]), 1)
            self.assertEqual(result["blocks"][0]["text"], "你好")
            self.assertEqual(result["blocks"][0]["source_text"], "こんにちは")
            self.assertEqual(result["segments"], [])
            mock_refs.assert_not_called()
            mock_tts.assert_not_called()

    def test_resume_blocks_skips_asr_and_llm_and_runs_tts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = os.path.join(tmp, "sample.mp3")
            out = os.path.join(tmp, "out")
            with open(audio, "wb") as f:
                f.write(b"audio")

            reviewed = [
                {
                    "index": 0,
                    "start_ms": 0,
                    "end_ms": 1500,
                    "text": "核对后的译文",
                    "source_text": "元の文",
                    "speaker": "A",
                    "skip_tts": False,
                }
            ]
            fake_prep = SimpleNamespace(
                prepare=lambda path, _dir: _prepared_audio(path)
            )
            captured_blocks: list[VTTBlock] = []

            def fake_refs(_audio, blocks, _dir, **_kwargs):
                captured_blocks.extend(blocks)
                return [
                    {
                        "index": 0,
                        "segment_id": "0",
                        "start_ms": 0,
                        "end_ms": 1500,
                        "speaker": "A",
                        "text": blocks[0].text,
                        "source_text": blocks[0].source_text,
                        "skip_tts": False,
                        "speech_file": os.path.join(out, "speech_0000.wav"),
                    }
                ]

            def fake_tts(segments, _dir, **_kwargs):
                return [{**seg, "tts_file": os.path.join(out, "voice_0000.wav")} for seg in segments]

            with (
                patch("modules.pipeline.create_audio_preprocessor", return_value=fake_prep),
                patch("modules.pipeline.AsrStage") as mock_asr,
                patch("modules.pipeline.subtitle_processing.create_subtitle_stage") as mock_llm,
                patch("modules.pipeline.extract_tts_references", side_effect=fake_refs),
                patch("modules.pipeline.generate_tts", side_effect=fake_tts),
                patch("modules.pipeline.run_tts_artifact_check", side_effect=lambda segs, *_a, **_k: segs),
            ):
                result = run_pipeline(
                    audio_path=audio,
                    vtt_path=None,
                    output_dir=out,
                    tts_backend="edge-tts",
                    tts_check_artifact=False,
                    resume_blocks=reviewed,
                )

            mock_asr.assert_not_called()
            mock_llm.assert_not_called()
            self.assertEqual(len(captured_blocks), 1)
            self.assertEqual(captured_blocks[0].text, "核对后的译文")
            self.assertEqual(result["output_mode"], "tts-segments")
            self.assertEqual(result["num_segments"], 1)
            self.assertEqual(result["segments"][0]["text"], "核对后的译文")

    def test_resume_blocks_subtitles_only_exports_final_vtt(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = os.path.join(tmp, "sample.mp3")
            out = os.path.join(tmp, "out")
            with open(audio, "wb") as f:
                f.write(b"audio")
            fake_prep = SimpleNamespace(
                prepare=lambda path, _dir: _prepared_audio(path)
            )
            with patch("modules.pipeline.create_audio_preprocessor", return_value=fake_prep):
                result = run_pipeline(
                    audio_path=audio,
                    vtt_path=None,
                    output_dir=out,
                    tts_backend="subtitles-only",
                    resume_blocks=[
                        {"index": 0, "start_ms": 0, "end_ms": 1000, "text": "已核对字幕"}
                    ],
                )
            self.assertEqual(result["output_mode"], "subtitles-only")
            self.assertIn("已核对字幕", result["final_vtt_text"])


class ManualReviewCliTests(unittest.TestCase):
    def test_cli_accepts_resume_blocks_without_asr_kwargs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = os.path.join(tmp, "sample.mp3")
            resume = os.path.join(tmp, "blocks.json")
            with open(audio, "wb") as f:
                f.write(b"audio")
            with open(resume, "w", encoding="utf-8") as f:
                json.dump([{"index": 0, "start_ms": 0, "end_ms": 1000, "text": "测试"}], f, ensure_ascii=False)

            with (
                patch("sys.argv", ["main.py", audio, "--resume-blocks-file", resume, "--tts-backend", "subtitles-only"]),
                patch("main.run_pipeline", return_value={"output_mode": "subtitles-only", "blocks": [], "segments": []}) as mock_run,
            ):
                cli_main.main()

            self.assertEqual(mock_run.call_args.kwargs["resume_blocks"][0]["text"], "测试")
            self.assertFalse(mock_run.call_args.kwargs["stop_after_subtitles"])

    def test_cli_forwards_stop_after_subtitles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = os.path.join(tmp, "sample.mp3")
            vtt = os.path.join(tmp, "sample.vtt")
            with open(audio, "wb") as f:
                f.write(b"audio")
            with open(vtt, "w", encoding="utf-8") as f:
                f.write("WEBVTT\n")

            with (
                patch("sys.argv", ["main.py", audio, vtt, "--stop-after-subtitles"]),
                patch("main.run_pipeline", return_value={"output_mode": "awaiting-review", "blocks": [], "segments": []}) as mock_run,
            ):
                cli_main.main()

            self.assertTrue(mock_run.call_args.kwargs["stop_after_subtitles"])
            self.assertIsNone(mock_run.call_args.kwargs["resume_blocks"])


if __name__ == "__main__":
    unittest.main()
