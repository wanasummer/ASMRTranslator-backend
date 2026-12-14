import json
import os
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import Mock, patch

from pydub import AudioSegment

from modules.audio.mode_builders import create_segment_builder
from modules.storage import initialize_project, read_text, save_text
from modules.audio.timeline_render import (
    ArrangedClip,
    ArrangementAudioResult,
    ArrangementPlan,
    DualArrangementAdapter,
    PydubArrangementAdapter,
    TimelineRenderConfig,
    TimelineRenderError,
    cached_tts,
    fit_default_placement,
    perceived_db,
    publish_voice_assets,
    render_initial_timeline,
)
from modules.vtt_parser import VTTBlock


class TimelineRenderTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.work = Path(temporary.name)
        initialize_project(self.work)
        rows = [{"index": 7, "start_ms": 0, "end_ms": 2000, "text": "一二三四五六七八九十"},
                {"index": 13, "start_ms": 6000, "end_ms": 7000, "text": "嗯", "skip_tts": True}]
        save_text(self.work / "debug/_parsed_vtt.json", json.dumps(rows, ensure_ascii=False))
        processed = self.work / "chunk_0/02_tts/phantom_dsp_0000.wav"
        processed.parent.mkdir(parents=True)
        AudioSegment.silent(duration=10000, frame_rate=24000).export(processed, format="wav")
        (self.work / "chunk_0/02_tts/voice_0001.wav").write_bytes(b"stale")
        self.segments = [
            {"index": 0, "segment_id": "7", "tts_file": str(processed), "start_ms": 0, "end_ms": 4000,
             "original_start_ms": 0, "original_end_ms": 2000},
            {"index": 1, "segment_id": "13", "skip_tts": True, "start_ms": 4000, "end_ms": 9000,
             "original_start_ms": 6000, "original_end_ms": 7000},
        ]

    def test_only_overlay_follow_original_and_dual_modes_resolve_timeline_listen_mode(self):
        self.assertEqual(create_segment_builder(phantom_mode=True, sync_mode="follow_original").listen_mode, "overlay")
        self.assertEqual(create_segment_builder(retain_original=True, sync_mode="follow_original").listen_mode, "overlay")
        self.assertEqual(create_segment_builder(retain_original=True).listen_mode, "dual")
        self.assertIsNone(create_segment_builder(phantom_mode=True, sync_mode="follow_translation").listen_mode)
        self.assertIsNone(create_segment_builder().listen_mode)

    def test_processed_voice_is_what_studio_and_arrangement_read(self):
        (self.work / "chunk_0/02_tts/tts_0000.mp3").write_bytes(b"raw")
        artifact = self.work / "chunk_0/02_tts/artifact_tts_0000.mp3"
        artifact.write_bytes(b"artifact-clean")
        self.assertEqual(cached_tts(self.work, 0), self.work / "chunk_0/02_tts/phantom_dsp_0000.wav")
        (self.work / "chunk_0/02_tts/phantom_dsp_0000.wav").unlink()
        self.assertEqual(cached_tts(self.work, 0), artifact)
        AudioSegment.silent(duration=10000, frame_rate=24000).export(
            self.work / "chunk_0/02_tts/phantom_dsp_0000.wav", format="wav"
        )
        published = publish_voice_assets(self.segments, self.work)
        self.assertEqual(published, {0: self.work / "chunk_0/02_tts/voice_0000.wav"})
        self.assertFalse((self.work / "chunk_0/02_tts/voice_0001.wav").exists())
        self.assertEqual(cached_tts(self.work, 0), published[0])
        self.assertEqual(len(AudioSegment.from_file(published[0])), 10000)

    def test_renders_the_untouched_draft_with_the_arrangement_policy(self):
        adapter, audio = Mock(), Mock()
        adapter.render.side_effect = lambda plan: ArrangementAudioResult(audio, plan.clips, 0)
        result = render_initial_timeline(self.segments, str(self.work), "source.wav",
                                         TimelineRenderConfig(1.2, .85), adapter)
        plan = adapter.render.call_args.args[0]
        self.assertIs(result.plan, plan)
        self.assertEqual(len(plan.clips), 1)
        clip = plan.clips[0]
        self.assertEqual(clip.path, self.work / "chunk_0/02_tts/voice_0000.wav")
        self.assertEqual((clip.start_ms, clip.end_ms, clip.sample_end_ms), (0, 3125, 3750))
        self.assertAlmostEqual(clip.volume, .85)
        self.assertEqual([call.args[0] for call in audio.export.call_args_list],
                         [self.work / "output.wav", self.work / "output.mp3"])
        self.assertEqual([(p.block_id, p.subtitle_start_ms, p.subtitle_end_ms) for p in result.placements],
                         [("7", 0, 2000), ("13", 6000, 7000)])

    def test_renders_dual_draft_with_the_dual_arrangement_policy(self):
        from dataclasses import replace as dc_replace
        orig_seg = self.work / "chunk_0/01_segments/seg_0000.wav"
        orig_seg.parent.mkdir(parents=True, exist_ok=True)
        AudioSegment.silent(duration=2000, frame_rate=24000).export(orig_seg, format="wav")
        adapter, audio = Mock(), Mock()

        def fake_render(plan):
            rendered = tuple(
                dc_replace(clip, start_ms=100 * idx, end_ms=100 * idx + 12200)
                for idx, clip in enumerate(plan.clips)
            )
            return ArrangementAudioResult(audio, rendered, 0)

        adapter.render.side_effect = fake_render
        result = render_initial_timeline(
            self.segments, str(self.work), "source.wav",
            TimelineRenderConfig(1.2, .85, listen_mode="dual", gap_ms=200), adapter,
        )
        plan = adapter.render.call_args.args[0]
        self.assertEqual(plan.listen_mode, "dual")
        self.assertEqual(plan.gap_ms, 200)
        self.assertEqual(len(result.plan.clips), 2)
        first, second = result.plan.clips
        self.assertEqual((first.dual_original_start_ms, first.dual_original_end_ms), (0, 2000))
        self.assertEqual((first.dual_tts_start_ms, first.dual_tts_end_ms), (2200, 12200))
        self.assertEqual(first.original_path, orig_seg)
        self.assertTrue(second.tts_deleted)
        self.assertEqual([(p.block_id, p.start_ms, p.end_ms) for p in result.placements],
                         [("7", 0, 12200), ("13", 100, 12300)])

    def test_pipeline_routes_timeline_modes_through_the_renderer_only(self):
        from modules.pipeline import run_pipeline
        from modules.audio.joiner import SegmentPlacement
        from modules.audio.timeline_render import TimelineRender
        with patch.dict(os.environ):
            import main  # noqa: F401 - CLI import loads the user dotenv; keep it out of other tests.
        with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
            root = Path(d)
            source = root / "source.wav"
            source.write_bytes(b"source")
            output = root / "work"
            blocks = [VTTBlock(10, 5000, 6000, "这是第一条测试字幕")]
            segments = [{"index": 0, "tts_file": "voice.wav"}]
            chain = Mock()
            chain.run.return_value = segments
            builder = Mock(subdir="built", listen_mode="dual", gap_ms=250)

            def render(items, output_dir, audio_path, config):
                self.assertIs(items, segments)
                self.assertEqual(config, TimelineRenderConfig(1.15, .5, listen_mode="dual", gap_ms=250))
                Path(output_dir, "output.wav").write_bytes(b"wav")
                Path(output_dir, "output.mp3").write_bytes(b"mp3")
                return TimelineRender(str(Path(output_dir, "output.wav")),
                                      (SegmentPlacement("10", 0, 9000, 5000, 6000),), Mock())
            mocks = {}
            for target, value in {
                "modules.pipeline.parse_vtt": blocks,
                "modules.audio.stage.get_audio_duration": 10,
                "modules.audio.stage.split_audio": segments,
                "modules.audio.stage.generate_tts": segments,
                "modules.audio.stage.build_tts_handler_chain": chain,
                "modules.audio.stage.align_tts_to_original": segments,
                "modules.audio.stage.enforce_tts_budget": segments,
                "modules.audio.stage.join_audio": None,
                "modules.audio.stage.create_segment_builder": builder,
                "modules.audio.metadata.create_metadata_reader": Mock(),
                "modules.audio.metadata.write_audio_metadata": "metadata.json",
                "modules.audio.high_quality_export.write_timeline_recipe": "recipe.json",
            }.items():
                mocks[target] = stack.enter_context(patch(target, return_value=value))
            stack.enter_context(patch("modules.audio.timeline_render.render_initial_timeline", side_effect=render))
            with redirect_stdout(StringIO()):
                result = run_pipeline(str(source), "source.vtt", str(output), tts_volume=.5)
            for skipped in ("align_tts_to_original", "enforce_tts_budget", "join_audio"):
                mocks[f"modules.audio.stage.{skipped}"].assert_not_called()
            builder.build.assert_not_called()
            self.assertEqual(result["high_quality_recipe"], "recipe.json")
            self.assertIn("00:00:05.000 --> 00:00:06.000", read_text(result["final_vtt"]))

    def test_fit_placement_and_pydub_adapter_bounds(self):
        self.assertEqual(fit_default_placement(0, 4000, None, 1.0, 1.25), (4000, 4000))
        self.assertEqual(fit_default_placement(0, 4000, 3200, 1.0, 1.25), (3200, 4000))
        self.assertEqual(fit_default_placement(0, 10000, 5000, 1.0, 1.2, 3125), (3125, 3750))
        self.assertIsNone(perceived_db(AudioSegment.silent(duration=100, frame_rate=24000)))

        source = self.work / "source.wav"
        AudioSegment.silent(duration=2000, frame_rate=24000).export(source, format="wav")
        voice = self.work / "chunk_0/02_tts/phantom_dsp_0000.wav"
        too_early = ArrangedClip(0, -6000, -5100, "早", voice, 1.0, 0, 500)
        with self.assertRaisesRegex(TimelineRenderError, "5 秒"):
            PydubArrangementAdapter().render(ArrangementPlan(source, (too_early,), False))
        overlap_a = ArrangedClip(0, 0, 1000, "甲", voice, 1.0, 0, 1000)
        overlap_b = ArrangedClip(1, 500, 1500, "乙", voice, 1.0, 1000, 2000)
        with self.assertRaisesRegex(TimelineRenderError, "重叠"):
            PydubArrangementAdapter().render(ArrangementPlan(source, (overlap_a, overlap_b), False))


if __name__ == "__main__":
    unittest.main()
