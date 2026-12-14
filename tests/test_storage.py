"""Project persistence contracts: one database, scoped data, short atomic writes."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import shutil
import sqlite3
import tempfile
import unittest
from unittest import mock

from modules.storage import (address, initialize_project, save_json, read_json,
                             save_text, read_text, DatabaseLog, read_log,
                             SqliteProjectStore, StorageError)
from modules.task_cache import SqliteResultCache


class ProjectStorageTests(unittest.TestCase):
    def test_assets_stages_and_unicode_share_one_database_without_sidecars(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / 'generated'
            for asset in ('first', 'second'):
                work = root / 'assets' / asset
                initialize_project(work)
                reference = save_json(work / 'detect_output/alignment.json', {'text': '声優：こんにちは😀', 'id': asset})
                self.assertEqual(read_json(reference)['id'], asset)
                cache = SqliteResultCache(str(work), 'asr')
                cache.save('same-key', asset)
                with DatabaseLog(work / 'attempt.log') as stream:
                    stream.write(asset + '\n')
                    self.assertEqual(read_log(stream.name), asset + '\n')
            self.assertEqual(SqliteResultCache(str(root/'assets/first'), 'asr').load('same-key'), 'first')
            self.assertEqual(SqliteResultCache(str(root/'assets/second'), 'asr').load('same-key'), 'second')
            self.assertEqual([path.relative_to(root).as_posix() for path in root.rglob('*') if path.is_file()], ['project.sqlite3'])

    def test_parallel_workers_commit_isolated_units_and_rollback_failed_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            initialize_project(directory)
            def write(index):
                return save_json(Path(directory) / f'unit-{index}', {'index': index})
            with ThreadPoolExecutor(max_workers=8) as pool:
                references = list(pool.map(write, range(32)))
            self.assertEqual([read_json(ref)['index'] for ref in references], list(range(32)))
            target = address(references[0])
            with target.store.connect() as connection:
                connection.execute("CREATE TRIGGER reject_update BEFORE UPDATE ON documents BEGIN SELECT RAISE(ABORT,'full'); END")
            with self.assertRaises(StorageError):
                save_json(references[0], {'index': -1})
            self.assertEqual(read_json(references[0]), {'index': 0})

    def test_scope_and_document_names_roundtrip_spaces_plus_and_unicode(self):
        with tempfile.TemporaryDirectory(prefix='storage + 中文 ') as directory:
            work = Path(directory) / 'generated/assets/音轨 + 一'
            initialize_project(work)
            reference = save_text(work/'字幕 + 最终.vtt', 'WEBVTT\n你好')
            self.assertEqual(read_text(reference), 'WEBVTT\n你好')

    def test_unsupported_schema_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            store = initialize_project(directory)
            with store.connect() as connection:
                connection.execute('UPDATE schema_info SET version=999')
            with self.assertRaises(StorageError):
                store.get('', 'anything')

    def test_moved_database_retains_scope_content_without_original_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            before = Path(directory)/'before/generated/assets/track'
            initialize_project(before)
            save_json(before/'arrangement/draft.json', {'text':'保留编辑'})
            shutil.move(str(Path(directory)/'before'), str(Path(directory)/'after'))
            self.assertEqual(read_json(Path(directory)/'after/generated/assets/track/arrangement/draft.json'), {'text':'保留编辑'})

    def test_connect_does_not_reexecute_journal_mode_wal_once_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            store = initialize_project(directory)
            executed: list[str] = []
            real_connect = sqlite3.connect

            class _ConnectionProxy:
                def __init__(self, inner):
                    self._inner = inner

                def execute(self, sql, *args, **kwargs):
                    executed.append(sql)
                    return self._inner.execute(sql, *args, **kwargs)

                def __getattr__(self, item):
                    return getattr(self._inner, item)

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self._inner.__exit__(exc_type, exc, tb)

            with mock.patch("modules.storage.sqlite3.connect", side_effect=lambda *a, **kw: _ConnectionProxy(real_connect(*a, **kw))):
                store.append_log("", "run.log", "line-1\n")
                store.append_log("", "run.log", "line-2\n")

            self.assertFalse(any("PRAGMA journal_mode=WAL" in sql for sql in executed))
            self.assertEqual(store.read_log("", "run.log"), "line-1\nline-2\n")

    def test_store_retries_transient_readonly_and_fails_fast_on_non_transient(self):
        with tempfile.TemporaryDirectory() as directory:
            initialize_project(directory)
            sleeps: list[float] = []
            store = SqliteProjectStore(Path(directory), retry_delays=(0.01, 0.02, 0.03), sleep=sleeps.append)
            real_connect = SqliteProjectStore.connect
            attempts = 0

            @contextmanager
            def flaky_connect(self_store):
                nonlocal attempts
                attempts += 1
                if attempts <= 2:
                    cause = sqlite3.OperationalError("attempt to write a readonly database")
                    raise StorageError("transient") from cause
                with real_connect(self_store) as conn:
                    yield conn

            with mock.patch.object(SqliteProjectStore, "connect", flaky_connect):
                store.append_log("", "run.log", "recovered\n")

            self.assertEqual(attempts, 3)
            self.assertEqual(sleeps, [0.01, 0.02])
            self.assertEqual(store.read_log("", "run.log"), "recovered\n")

            non_transient_sleeps: list[float] = []
            strict_store = SqliteProjectStore(Path(directory), retry_delays=(0.01, 0.02), sleep=non_transient_sleeps.append)
            bad_attempts = 0

            @contextmanager
            def fatal_connect(_self_store):
                nonlocal bad_attempts
                bad_attempts += 1
                cause = sqlite3.DatabaseError("database disk image is malformed")
                raise StorageError("fatal") from cause
                yield  # pragma: no cover

            with mock.patch.object(SqliteProjectStore, "connect", fatal_connect):
                with self.assertRaises(StorageError):
                    strict_store.append_log("", "run.log", "never\n")

            self.assertEqual(bad_attempts, 1)
            self.assertEqual(non_transient_sleeps, [])

    def test_database_log_batches_rapid_lines_and_retains_buffer_across_failed_flush(self):
        with tempfile.TemporaryDirectory() as directory:
            initialize_project(directory)
            now = [10.0]
            log_path = Path(directory) / "pipeline.log"

            stream = DatabaseLog(log_path, flush_interval=0.5, flush_bytes=4096, clock=lambda: now[0])
            with mock.patch.object(stream.target.store, "append_log", wraps=stream.target.store.append_log) as spy:
                # First line flushes immediately so callers observe initial entries right away.
                stream.write("start\n")
                self.assertEqual(spy.call_count, 1)

                # Rapid lines within flush_interval stay buffered.
                now[0] = 10.1
                stream.write("seg-1\n")
                now[0] = 10.2
                stream.write("seg-2\n")
                self.assertEqual(spy.call_count, 1)

                # Advancing past flush_interval batches buffered lines into one append_log call.
                now[0] = 10.6
                stream.write("seg-3\n")
                self.assertEqual(spy.call_count, 2)
                self.assertEqual(spy.call_args.args[2], "seg-1\nseg-2\nseg-3\n")

                # Large bursts exceeding flush_bytes flush immediately without newline.
                stream.write("x" * 4096)
                self.assertEqual(spy.call_count, 3)

            # Failed flush preserves buffered lines so a subsequent flush writes them in order.
            with mock.patch.object(stream.target.store, "append_log", side_effect=StorageError("readonly")):
                now[0] = 12.0
                with self.assertRaises(StorageError):
                    stream.write("during-lock-1\n")
                now[0] = 12.1
                stream.write("during-lock-2\n")

            stream.close()
            self.assertEqual(
                read_log(stream.name),
                "start\nseg-1\nseg-2\nseg-3\n" + ("x" * 4096) + "during-lock-1\nduring-lock-2\n",
            )

    def test_cached_validation_skips_redundant_schema_and_wal_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            store = initialize_project(directory)
            cache = SqliteResultCache(directory, "asr")
            executed: list[str] = []
            real_connect = sqlite3.connect

            class _ConnectionProxy:
                def __init__(self, inner):
                    self._inner = inner

                def execute(self, sql, *args, **kwargs):
                    executed.append(sql)
                    return self._inner.execute(sql, *args, **kwargs)

                def __getattr__(self, item):
                    return getattr(self._inner, item)

                def __enter__(self):
                    self._inner.__enter__()
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self._inner.__exit__(exc_type, exc, tb)

            with mock.patch("modules.storage.sqlite3.connect", side_effect=lambda *a, **kw: _ConnectionProxy(real_connect(*a, **kw))):
                store.put("", "doc.txt", b"hello", "text/plain")
                self.assertEqual(store.get("", "doc.txt"), b"hello")
                store.append_log("", "run.log", "entry\n")
                cache.save("k1", {"ok": True})
                self.assertEqual(cache.load("k1"), {"ok": True})

            self.assertFalse(any("PRAGMA journal_mode" in sql for sql in executed))
            self.assertFalse(any("sqlite_master" in sql for sql in executed))
            self.assertFalse(any("schema_info" in sql for sql in executed))

    def test_path_locks_are_weakly_referenced_and_reclaimed(self):
        import gc
        from modules.storage import _DATABASE_LOCKS, _database_key, _database_lock
        with tempfile.TemporaryDirectory() as directory:
            db_path = Path(directory) / "project.sqlite3"
            key = _database_key(db_path)
            lock = _database_lock(db_path)
            self.assertIn(key, _DATABASE_LOCKS)
            del lock
            gc.collect()
            self.assertNotIn(key, _DATABASE_LOCKS)
