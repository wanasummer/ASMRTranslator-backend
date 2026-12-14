"""Unit tests for typed immutable audio contracts, loudness parity, and AudioDubbingStage."""
from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from pydub import AudioSegment

from modules.audio.contracts import (
    AudioRenderConfig,
    AudioSegmentRecord,
    AudioStageInput,
    build_cue_specs,
)
from modules.audio.loudness import gated_rms_db, loudness_db
from modules.audio.stage import AudioDubbingStage, SegmentedMixStrategy, TimelineMixStrategy, create_mix_render_strategy
from modules.audio.timeline_render import TimelineRender, perceived_db
from modules.subtitle_timeline import SegmentPlacement
from modules.vtt_parser import VTTBlock


class AudioContractsAndStageTests(unittest.TestCase):
    def test_build_cue_specs_does_not_mutate_caller_blocks(self):
        original = VTTBlock(7, 500, 1500, "你好", speaker="A", source_text="こんにちは")
        cues = build_cue_specs([original], 3000)
        self.assertIsNone(original.pink_start_ms)
        self.assertIsNone(original.pink_end_ms)
        self.assertEqual(len(cues), 1)
        self.assertEqual((cues[0].pink_start_ms, cues[0].pink_end_ms, cues[0].tts_delay_ms), (0, 3000, 500))
        self.assertEqual((cues[0].index, cues[0].speaker, cues[0].source_text), (7, "A", "こんにちは"))

    def test_audio_segment_record_is_immutable_mapping(self):
        rec = AudioSegmentRecord.from_mapping({
            "index": 1,
            "start_ms": 0,
            "end_ms": 1000,
            "text": "测试",
            "tts_file": "a.wav",
            "custom_flag": True,
        })
        self.assertEqual(rec["index"], 1)
        self.assertEqual(rec["tts_file"], "a.wav")
        self.assertTrue(rec["custom_flag"])
        updated = rec.with_updates(vc_file="b.wav", custom_flag=False)
        self.assertNotIn("vc_file", rec)
        self.assertEqual(updated["vc_file"], "b.wav")
        self.assertFalse(updated["custom_flag"])

    def test_gated_rms_db_matches_loudness_and_perceived_db(self):
        tone = AudioSegment.silent(duration=200, frame_rate=24000).set_channels(2)
        self.assertIsNone(loudness_db(tone))
        self.assertIsNone(perceived_db(tone))
        self.assertIsNone(gated_rms_db(tone, mono=False))

    def test_mix_strategy_selection_and_dubbing_stage_returns_immutable_records(self):
        from modules.audio.mode_builders import DualBuilder, ReplaceBuilder

        cfg = AudioRenderConfig()
        self.assertIsInstance(create_mix_render_strategy(DualBuilder(), cfg), TimelineMixStrategy)
        self.assertIsInstance(create_mix_render_strategy(ReplaceBuilder(), cfg), SegmentedMixStrategy)

        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / "work"
            out.mkdir()
            src = Path(directory) / "src.wav"
            src.write_bytes(b"src")
            blocks = [VTTBlock(3, 0, 1000, "你好")]
            raw_segs = [{"index": 0, "segment_id": "3", "tts_file": str(out / "tts.wav"),
                         "start_ms": 0, "end_ms": 1000, "original_start_ms": 0, "original_end_ms": 1000}]
            chain = Mock()
            chain.run.return_value = raw_segs

            def fake_render(items, output_dir, audio_path, render_cfg):
                (Path(output_dir) / "output.wav").write_bytes(b"wav")
                (Path(output_dir) / "output.mp3").write_bytes(b"mp3")
                return TimelineRender(str(Path(output_dir) / "output.wav"),
                                      (SegmentPlacement("3", 0, 1000, 0, 1000),), Mock())

            with patch("modules.audio.stage.get_audio_duration", return_value=1.0), \
                    patch("modules.audio.stage.split_audio", return_value=raw_segs), \
                    patch("modules.audio.stage.generate_tts", return_value=raw_segs), \
                    patch("modules.audio.stage.build_tts_handler_chain", return_value=chain), \
                    patch("modules.audio.timeline_render.render_initial_timeline", side_effect=fake_render), \
                    patch("modules.audio.high_quality_export.write_timeline_recipe", return_value="recipe.json"), \
                    patch("modules.audio.metadata.create_metadata_reader", return_value=Mock()), \
                    patch("modules.audio.metadata.write_audio_metadata", return_value="meta.json"):
                res = AudioDubbingStage().run(
                    AudioStageInput(
                        audio_path=str(src),
                        reference_audio_path=str(src),
                        reference_identity="original",
                        output_dir=str(out),
                        blocks=blocks,
                        config=AudioRenderConfig(retain_original=True, sync_mode="follow_original"),
                    )
                )
            self.assertIsNone(blocks[0].pink_start_ms)
            self.assertEqual(len(res.segments), 1)
            self.assertIsInstance(res.segments[0], AudioSegmentRecord)
            self.assertEqual(res.high_quality_recipe, "recipe.json")
            self.assertEqual(res.metadata_report, "meta.json")


if __name__ == "__main__":
    unittest.main()
