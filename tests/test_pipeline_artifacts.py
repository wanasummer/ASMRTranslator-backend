from pathlib import Path
import tempfile
import unittest

from modules.asr.artifacts import load_cached_asr, save_cached_asr
from modules.storage import initialize_project, save_text
from modules.task_cache import FileResultCache


class PipelineArtifactCacheTest(unittest.TestCase):
    def test_whole_asr_cache_works_with_file_cache_and_verifies_digest(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as cache_dir:
            initialize_project(directory)
            path = Path(directory) / "asr_subtitles/raw.vtt"
            vtt = "WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\nテスト\n"
            save_text(path, vtt)
            save_cached_asr(
                directory,
                "matching",
                filename="raw.vtt",
                preserve_source_timeline=False,
                detect_summary=None,
                coarse_slices=[],
                blocks=[],
                cache_dir=cache_dir,
            )
            loaded = load_cached_asr(directory, {}, "matching", cache_dir=cache_dir)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded[0][0].text, "テスト")
            self.assertIsNone(load_cached_asr(directory, {}, "changed-settings", cache_dir=cache_dir))

            # Tampering cached VTT text invalidates the digest check.
            cache = FileResultCache(cache_dir, "asr_stage_results")
            record = cache.load("matching")
            record["vtt_text"] = "modified"
            cache.save("matching", record)
            self.assertIsNone(load_cached_asr(directory, {}, "matching", cache_dir=cache_dir))

    def test_asr_cache_works_without_on_disk_asr_subtitles_dir(self):
        from modules.vtt_parser import VTTBlock

        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as cache_dir:
            save_cached_asr(
                directory,
                "key-1",
                filename="raw.vtt",
                preserve_source_timeline=True,
                detect_summary=None,
                coarse_slices=[],
                blocks=[VTTBlock(0, 0, 1000, "こんにちは")],
                cache_dir=cache_dir,
            )
            self.assertFalse((Path(directory) / "asr_subtitles").exists())
            loaded = load_cached_asr(directory, {}, "key-1", cache_dir=cache_dir)
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded[0][0].text, "こんにちは")

    def test_language_specific_stage_boundaries_are_loaded_from_disk_when_no_key(self):
        for language, name, text in [("ja", "raw.vtt", "テスト"), ("zh", "raw.vtt", "测试")]:
            with self.subTest(language=language), tempfile.TemporaryDirectory() as directory:
                initialize_project(directory)
                path = Path(directory) / "asr_subtitles" / name
                save_text(path, f"WEBVTT\n\n1\n00:00:00.000 --> 00:00:01.000\n{text}\n")
                blocks, detected, _ = load_cached_asr(directory, {"output_language": language})
                self.assertEqual((detected, blocks[0].text), (language, text))
