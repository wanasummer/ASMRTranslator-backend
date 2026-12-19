from io import StringIO
from modules.storage import read_text, read_json, contains, address
from modules.storage import initialize_project, read_text, read_bytes, read_json, save_text, save_json, contains, address
from contextlib import ExitStack, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import os
import tempfile
import unittest

from modules.subtitles.final_export import (
    FinalSubtitleError,
    build_aligned_subtitles,
    build_final_subtitles,
    write_final_vtt,
)
from modules.vtt_parser import VTTBlock


class FinalSubtitleExportTest(unittest.TestCase):
    def test_subtitles_only_keeps_skipped_short_cues_and_filters_invalid_text(self):
        blocks = [self.block(0, 10, 500, "嗯", True), self.block(1, 800, 1200, "", True)]
        cues = build_final_subtitles(blocks, include_skipped=True)
        self.assertEqual([(cue.start_ms, cue.end_ms, cue.text) for cue in cues], [(10, 500, "嗯")])
        self.assertTrue(blocks[0].skip_tts)

    def block(self, index, start, end, text, skipped=False, speaker=None):
        block = VTTBlock(index, start, end, text, speaker=speaker)
        block.skip_tts = skipped
        return block

    def test_filters_skips_and_invalid_cues_without_changing_timestamps(self):
        blocks = [
            self.block(0, 0, 300, "嗯", True),
            self.block(1, 1000, 1800, "第一句", speaker="遥"),
            self.block(2, 2000, 2400, ""),
            self.block(3, 3000, 3800, "第二句"),
            self.block(4, 4000, 3900, "坏区间"),
        ]
        cues = build_final_subtitles(blocks)
        self.assertEqual([cue.index for cue in cues], [1, 2])
        self.assertEqual([(cue.start_ms, cue.end_ms) for cue in cues], [(1000, 1800), (3000, 3800)])

        with tempfile.TemporaryDirectory() as output_dir:
            path = write_final_vtt(cues, output_dir)
            with StringIO(read_text(path)) as file:
                content = file.read()
        self.assertIn("遥：第一句", content)
        self.assertNotIn("嗯", content)
        self.assertNotIn("\r", content)

    def test_all_skipped_raises_domain_error(self):
        with self.assertRaises(FinalSubtitleError) as caught:
            build_final_subtitles([self.block(0, 0, 500, "嗯", True)])
        self.assertEqual(caught.exception.code, "SUBTITLE_FINAL_EMPTY")


class AlignedSubtitleTest(unittest.TestCase):
    def test_actual_overlaps_stable_ids_and_omissions_are_preserved(self):
        blocks = [VTTBlock(10, 5000, 6000, "第一句", speaker="角色"),
                  VTTBlock(20, 6000, 7000, "丢弃"),
                  VTTBlock(30, 7000, 8000, "第三句")]
        placements = (
            SimpleNamespace(block_id="10", subtitle_start_ms=0, subtitle_end_ms=1000),
            SimpleNamespace(block_id="30", subtitle_start_ms=900, subtitle_end_ms=1900),
        )
        cues = build_aligned_subtitles(blocks, placements)
        self.assertEqual([(c.index, c.start_ms, c.end_ms) for c in cues],
                         [(1, 0, 1000), (2, 900, 1900)])
        self.assertEqual(cues[0].speaker, "角色")
        self.assertEqual(blocks[0].start_ms, 5000)

    def test_failed_subtitle_commit_preserves_previous_document(self):
        from modules.storage import StorageError
        cues = build_final_subtitles([VTTBlock(0, 0, 100, "字幕")])
        with tempfile.TemporaryDirectory() as directory:
            initialize_project(directory)
            reference = write_final_vtt(cues, directory)
            original = read_text(reference)
            with address(reference).store.connect() as connection:
                connection.execute("CREATE TRIGGER reject_update BEFORE UPDATE ON documents BEGIN SELECT RAISE(ABORT,'full'); END")
            with self.assertRaises(StorageError):
                write_final_vtt(cues, directory)
            self.assertEqual(read_text(reference), original)
            self.assertFalse((Path(directory) / "llm_subtitles/final.vtt").exists())

    def test_pipeline_emits_v2_tts_segments_contract_and_parsed_blocks(self):
        from modules.pipeline import run_pipeline
        # CLI import loads the user dotenv; keep it out of other tests.
        with patch.dict(os.environ):
            import main
        with tempfile.TemporaryDirectory() as d, ExitStack() as stack:
            root = Path(d)
            source = root / "source.wav"
            source.write_bytes(b"source")
            output = root / "work"
            blocks = [VTTBlock(10, 5000, 6000, "这是第一条测试字幕"),
                      VTTBlock(20, 7000, 8000, "这是第二条测试字幕")]
            segments = [
                {
                    "index": i,
                    "segment_id": str(block.index),
                    "start_ms": block.start_ms,
                    "end_ms": block.end_ms,
                    "text": block.text,
                    "source_text": "",
                    "speaker": None,
                    "skip_tts": False,
                    "tts_file": f"tts_{i:04d}.wav",
                    "speech_file": f"speech_{i:04d}.wav",
                }
                for i, block in enumerate(blocks)
            ]
            for target, value in {
                "modules.pipeline.parse_vtt": blocks,
                "modules.pipeline.extract_tts_references": segments,
                "modules.pipeline.generate_tts": segments,
                "modules.pipeline.run_tts_artifact_check": segments,
            }.items():
                stack.enter_context(patch(target, return_value=value))
            with redirect_stdout(StringIO()):
                result = run_pipeline(str(source), "source.vtt", str(output))
            self.assertEqual(result["output_mode"], "tts-segments")
            self.assertEqual(len(result["segments"]), 2)
            self.assertEqual(result["segments"][0]["segmentId"], "10")
            self.assertEqual(result["segments"][0]["ttsFile"], "tts_0000.wav")
            self.assertTrue(contains(output / "debug/_parsed_vtt.json"))
            self.assertFalse((output / "llm_subtitles/final.vtt").exists())
            target = address(output / "run")
            with target.store.connect() as connection:
                run_row = json.loads(connection.execute(
                    "SELECT payload FROM runs WHERE scope=? ORDER BY updated_at DESC,rowid DESC LIMIT 1",
                    (target.scope,),
                ).fetchone()[0])
            self.assertEqual(run_row["contractVersion"], 2)
            self.assertEqual(run_row["outputMode"], "tts-segments")
            self.assertEqual(run_row["files"]["blocks"], "debug/_parsed_vtt.json")
            frame = StringIO()
            with redirect_stdout(frame):
                main._emit_result(result)
            payload = json.loads(frame.getvalue().removeprefix("[PIPELINE_RESULT]"))
            self.assertEqual(payload["contractVersion"], 2)
            self.assertEqual(payload["outputMode"], "tts-segments")
            self.assertEqual(payload["files"]["blocks"], "debug/_parsed_vtt.json")
            self.assertEqual(len(payload["segments"]), 2)



if __name__ == "__main__":
    unittest.main()
