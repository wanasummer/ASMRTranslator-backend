import json
import tempfile
import unittest
from pathlib import Path

from modules.task_cache import FileResultCache, NullResultCache, cache_key, create_result_cache, public_settings


class TaskCacheTest(unittest.TestCase):
    def test_file_cache_persists_succeeded_entries_and_creates_no_sqlite(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = FileResultCache(directory, "llm_results")
            key = cache_key({"text": "你好"})
            cache.save(key, {"text": "你好"})
            self.assertEqual(cache.load(key), {"text": "你好"})
            self.assertFalse(any(p.suffix == ".sqlite3" for p in Path(directory).rglob("*")))

    def test_failure_is_audited_but_never_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            cache = FileResultCache(directory)
            cache.fail("unit", RuntimeError("token=secret"))
            self.assertIsNone(cache.load("unit"))
            entry = json.loads((Path(directory) / "default" / "unit.json").read_text(encoding="utf-8"))
            self.assertEqual(entry["status"], "failed")
            self.assertNotIn("secret", entry["payload"]["detail"])
            cache.save("unit", "recovered")
            self.assertEqual(cache.load("unit"), "recovered")

    def test_null_cache_and_factory(self):
        with tempfile.TemporaryDirectory() as directory:
            noop = create_result_cache(None, "asr")
            self.assertIsInstance(noop, NullResultCache)
            noop.save("k", {"v": 1})
            self.assertIsNone(noop.load("k"))

            real = create_result_cache(directory, "asr")
            self.assertIsInstance(real, FileResultCache)
            real.save("k", {"v": 1})
            self.assertEqual(real.load("k"), {"v": 1})

    def test_reference_content_invalidates_key_and_credentials_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = Path(directory) / "voice.wav"
            reference.write_bytes(b"old")
            settings = {"reference_audio": str(reference), "api_key": "secret"}
            first = cache_key(public_settings(settings))
            reference.write_bytes(b"new")
            self.assertNotEqual(first, cache_key(public_settings(settings)))
            self.assertNotIn("api_key", public_settings(settings))
