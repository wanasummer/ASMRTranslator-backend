"""Pure filesystem storage contracts: atomic UTF-8 writes, symlink rejection, zero SQLite."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import tempfile
import unittest

from modules.storage import (
    StorageError,
    contains,
    delete_document,
    document_digest,
    initialize_project,
    move_document,
    read_bytes,
    read_json,
    read_text,
    save_bytes,
    save_json,
    save_text,
)


class StorageTests(unittest.TestCase):
    def test_atomic_roundtrip_unicode_and_zero_sqlite(self):
        with tempfile.TemporaryDirectory(prefix="storage + 中文 ") as directory:
            root = Path(directory) / "work"
            resolved = initialize_project(root)
            self.assertTrue(resolved.is_dir())

            json_path = save_json(root / "detect_output/alignment.json", {"text": "声優：こんにちは😀", "id": 1})
            txt_path = save_text(root / "字幕 + 最终.vtt", "WEBVTT\n你好")
            bin_path = save_bytes(root / "blob.bin", b"\x00\x01\x02")

            self.assertEqual(read_json(json_path), {"text": "声優：こんにちは😀", "id": 1})
            self.assertEqual(read_text(txt_path), "WEBVTT\n你好")
            self.assertEqual(read_bytes(bin_path), b"\x00\x01\x02")
            self.assertTrue(contains(json_path))
            self.assertEqual(len(document_digest(bin_path)), 64)
            self.assertFalse(any(p.name.endswith(".sqlite3") for p in root.rglob("*")))

    def test_parallel_writes_and_move_and_delete(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            initialize_project(root)

            def write(index: int) -> str:
                return save_json(root / f"unit-{index}.json", {"index": index})

            with ThreadPoolExecutor(max_workers=8) as pool:
                paths = list(pool.map(write, range(32)))

            self.assertEqual([read_json(p)["index"] for p in paths], list(range(32)))
            dest = root / "moved/unit-0.json"
            move_document(paths[0], dest)
            self.assertFalse(contains(paths[0]))
            self.assertEqual(read_json(dest), {"index": 0})
            delete_document(dest)
            self.assertFalse(contains(dest))

    def test_moved_directory_retains_content(self):
        with tempfile.TemporaryDirectory() as directory:
            before = Path(directory) / "before"
            initialize_project(before)
            save_json(before / "draft.json", {"text": "保留编辑"})
            shutil.move(str(before), str(Path(directory) / "after"))
            self.assertEqual(read_json(Path(directory) / "after/draft.json"), {"text": "保留编辑"})

    def test_missing_file_raises_and_move_clears_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target = root / "dest.json"
            save_json(target, {"ok": True})
            move_document(root / "nonexistent.json", target)
            self.assertFalse(contains(target))
            with self.assertRaises(FileNotFoundError):
                read_bytes(target)
