"""Architecture invariants for layered module boundaries, side-effect-free imports,
thread-safe pipeline stdout capture, and unified voice administration."""
from __future__ import annotations

import ast
import importlib
import io
import os
from pathlib import Path
import sys
import tempfile
import threading
import types
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from modules.pipeline_logger import capture_pipeline_stdout
from modules.tts.voice_admin import run_voice_admin_payload


MODELS_DIR = Path(__file__).resolve().parents[1]
MODULES_DIR = MODELS_DIR / "modules"

EXPECTED_ROOT_FILES = frozenset({
    "__init__.py",
    "analysis_plugins.py",
    "app_version.py",
    "dict.py",
    "error.py",
    "ffmpeg.py",
    "io.py",
    "network.py",
    "pipeline.py",
    "pipeline_logger.py",
    "plugin_logs.py",
    "pool_manager.py",
    "preflight.py",
    "proofreading.py",
    "script_document.py",
    "service_discovery.py",
    "speech_pace.py",
    "storage.py",
    "subtitle_timeline.py",
    "task_cache.py",
    "text_decoder.py",
    "text_normalization.py",
    "vtt_parser.py",
})

LEAF_INFRA = frozenset({
    "__init__",
    "app_version",
    "dict",
    "error",
    "ffmpeg",
    "io",
    "network",
    "pipeline_logger",
    "plugin_logs",
    "script_document",
    "service_discovery",
    "speech_pace",
    "storage",
    "task_cache",
    "text_decoder",
    "text_normalization",
})

BASE_MEDIA = frozenset({
    "analysis_plugins",
    "subtitles",
    "subtitle_timeline",
    "vad",
    "vtt_parser",
})

ALLOWED_INTERNAL_DEPS: dict[str, frozenset[str]] = {
    **{name: LEAF_INFRA for name in LEAF_INFRA},
    **{name: LEAF_INFRA | BASE_MEDIA for name in BASE_MEDIA},
    "asr": LEAF_INFRA | BASE_MEDIA | frozenset({"asr"}),
    "detect": LEAF_INFRA | BASE_MEDIA | frozenset({"detect"}),
    "llm": LEAF_INFRA | frozenset({"llm"}),
    "subtitle_processing": LEAF_INFRA | BASE_MEDIA | frozenset({"llm", "subtitle_processing"}),
    "tts": LEAF_INFRA | frozenset({"tts"}),
    "pool_manager": LEAF_INFRA | frozenset({"tts", "pool_manager"}),
    "audio": LEAF_INFRA | BASE_MEDIA | frozenset({"tts", "pool_manager", "audio"}),
    "preflight": (
        LEAF_INFRA
        | BASE_MEDIA
        | frozenset({"asr", "detect", "llm", "subtitle_processing", "tts", "pool_manager", "audio", "preflight"})
    ),
    "proofreading": (
        LEAF_INFRA
        | BASE_MEDIA
        | frozenset({"asr", "detect", "llm", "subtitle_processing", "tts", "pool_manager", "audio", "preflight", "proofreading"})
    ),
    "pipeline": (
        LEAF_INFRA
        | BASE_MEDIA
        | frozenset({
            "asr",
            "detect",
            "llm",
            "subtitle_processing",
            "tts",
            "pool_manager",
            "audio",
            "preflight",
            "proofreading",
            "pipeline",
        })
    ),
}


def _resolve_module_top_level(path: Path) -> set[str]:
    """Return every top-level ``modules.<name>`` imported by ``path``."""
    rel = path.relative_to(MODULES_DIR).with_suffix("")
    parts = rel.parts
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "modules":
                    imported.add("__init__")
                elif alias.name.startswith("modules."):
                    imported.add(alias.name.split(".")[1])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:
                if node.module == "modules":
                    for alias in node.names:
                        imported.add(alias.name)
                elif node.module.startswith("modules."):
                    imported.add(node.module.split(".")[1])
            elif node.level > 0:
                package_parts = list(parts[:-1])
                up = node.level - 1
                if up > len(package_parts):
                    continue
                prefix = package_parts[: len(package_parts) - up]
                if node.module:
                    prefix.extend(node.module.split("."))
                if prefix:
                    imported.add(prefix[0])
                else:
                    for alias in node.names:
                        imported.add(alias.name)
    return imported


class _MemoryLog(io.StringIO):
    """In-memory text log that preserves written output after ``close()``."""

    def __init__(self) -> None:
        super().__init__()
        self.final_text = ""

    def close(self) -> None:
        if not self.closed:
            self.final_text = self.getvalue()
        super().close()


class PipelineArchitectureTests(unittest.TestCase):
    def test_modules_root_contains_only_whitelisted_modules(self):
        actual = {path.name for path in MODULES_DIR.glob("*.py")}
        self.assertEqual(actual, EXPECTED_ROOT_FILES)

    def test_backend_has_no_sqlite3_imports(self):
        targets = [*sorted(MODULES_DIR.rglob("*.py")), MODELS_DIR / "main.py"]
        for path in targets:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertFalse(
                        any(alias.name == "sqlite3" or alias.name.startswith("sqlite3.") for alias in node.names),
                        f"Unexpected sqlite3 import in {path}",
                    )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(
                        node.module == "sqlite3" or node.module.startswith("sqlite3."),
                        f"Unexpected sqlite3 import in {path}",
                    )

    def test_unidirectional_layer_and_sibling_isolation_via_ast(self):
        top_orchestration = {"pipeline", "preflight", "proofreading"}
        for path in sorted(MODULES_DIR.rglob("*.py")):
            rel = path.relative_to(MODULES_DIR).with_suffix("")
            owner = rel.parts[0]
            self.assertIn(owner, ALLOWED_INTERNAL_DEPS, f"Unclassified module: {path}")
            allowed = ALLOWED_INTERNAL_DEPS[owner]
            deps = _resolve_module_top_level(path)
            disallowed = deps - allowed
            self.assertFalse(
                disallowed,
                f"{path.relative_to(MODELS_DIR)} ({owner}) imports disallowed modules: {sorted(disallowed)}",
            )
            if owner not in top_orchestration:
                self.assertFalse(
                    deps & top_orchestration,
                    f"{path.relative_to(MODELS_DIR)} imports top orchestration: {sorted(deps & top_orchestration)}",
                )

    def test_importing_main_does_not_load_dotenv_or_mutate_environ(self):
        sentinel = "TEST_SENTINEL_ASMRTS_KEY"
        original_env_val = os.environ.pop(sentinel, None)
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                asmrts = Path(tmpdir) / ".asmrts"
                asmrts.write_text(f"{sentinel}=leak_value\n", encoding="utf-8")
                with patch.dict(os.environ, {"HOME": tmpdir, "USERPROFILE": tmpdir}, clear=False):
                    os.environ.pop(sentinel, None)
                    import main as main_module

                    reloaded = importlib.reload(main_module)
                    self.assertNotIn(sentinel, os.environ)
                    reloaded._load_dotenv(str(asmrts))
                    self.assertEqual(os.environ.get(sentinel), "leak_value")
        finally:
            os.environ.pop(sentinel, None)
            if original_env_val is not None:
                os.environ[sentinel] = original_env_val

    def test_capture_pipeline_stdout_isolates_concurrent_threads_and_restores_on_out_of_order_exit(self):
        sentinel_stream = io.StringIO()
        log_a = _MemoryLog()
        log_b = _MemoryLog()
        a_entered = threading.Event()
        b_entered = threading.Event()
        a_exited = threading.Event()
        errors: list[BaseException] = []

        def worker_a() -> None:
            try:
                with capture_pipeline_stdout(log_a):
                    a_entered.set()
                    assert b_entered.wait(timeout=5.0)
                    print("alpha-1")
                    print("alpha-2")
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)
            finally:
                a_exited.set()

        def worker_b() -> None:
            try:
                assert a_entered.wait(timeout=5.0)
                with capture_pipeline_stdout(log_b):
                    b_entered.set()
                    print("beta-1")
                    assert a_exited.wait(timeout=5.0)
                    print("beta-after-a-exit")
            except BaseException as exc:  # pragma: no cover - surfaced below
                errors.append(exc)

        with patch.object(sys, "stdout", sentinel_stream):
            t_a = threading.Thread(target=worker_a)
            t_b = threading.Thread(target=worker_b)
            t_a.start()
            t_b.start()
            t_a.join(timeout=10.0)
            t_b.join(timeout=10.0)
            self.assertFalse(errors, f"Worker thread raised: {errors}")
            self.assertIs(sys.stdout, sentinel_stream)

        self.assertEqual(log_a.final_text.splitlines(), ["alpha-1", "alpha-2"])
        self.assertEqual(log_b.final_text.splitlines(), ["beta-1", "beta-after-a-exit"])

    def test_run_voice_admin_payload_dispatches_all_actions(self):
        # 1. list_catalog
        catalog_adapter = MagicMock()
        catalog_adapter.get_available_voices.return_value = [
            types.SimpleNamespace(id="v-1", name="Voice One", gender="Female")
        ]
        res_catalog = run_voice_admin_payload(
            {"backend": "edge-tts", "action": "list_catalog"},
            adapter_factory=lambda backend, **kw: catalog_adapter,
        )
        self.assertEqual(res_catalog, {"success": True, "voices": [{"id": "v-1", "name": "Voice One", "gender": "Female"}]})

        # 2. list_owned & delete
        owned_adapter = MagicMock()
        owned_adapter.get_voices = AsyncMock(return_value=[{"voice_id": "owned-1"}])
        owned_adapter.delete_voice = AsyncMock(return_value=True)
        res_owned = run_voice_admin_payload(
            {"backend": "minimax", "action": "list_owned"},
            adapter_factory=lambda backend, **kw: owned_adapter,
        )
        self.assertEqual(res_owned, {"success": True, "voices": [{"voice_id": "owned-1"}]})

        res_delete = run_voice_admin_payload(
            {"backend": "minimax", "action": "delete", "params": {"voice_id": "owned-1", "voice_type": "voice_cloning"}},
            adapter_factory=lambda backend, **kw: owned_adapter,
        )
        self.assertEqual(res_delete, {"success": True, "ok": True})
        owned_adapter.delete_voice.assert_awaited_once_with("owned-1", "voice_cloning")

        # 3. design (minimax)
        minimax_design_adapter = MagicMock()
        minimax_design_adapter.design_voice = AsyncMock(return_value="designed-id-1")
        with tempfile.TemporaryDirectory() as tmpdir:
            trial_out = str(Path(tmpdir) / "trial.mp3")
            res_mm_design = run_voice_admin_payload(
                {
                    "backend": "minimax",
                    "action": "design",
                    "params": {"prompt": "gentle whisper", "preview_text": "你好", "output_path": trial_out},
                },
                adapter_factory=lambda backend, **kw: minimax_design_adapter,
            )
            self.assertEqual(res_mm_design["voice_id"], "designed-id-1")
            self.assertEqual(res_mm_design["trial_audio"], os.path.abspath(trial_out))

            # 4. design (fish-audio)
            fish_design_adapter = MagicMock()
            fish_design_adapter.design_voice = AsyncMock(return_value=None)
            fish_design_adapter.create_voice = AsyncMock(return_value={"id": "fish-1", "title": "Soft"})
            fish_trial = str(Path(tmpdir) / "fish_trial.wav")
            res_fish_design = run_voice_admin_payload(
                {
                    "backend": "fish-audio",
                    "action": "design",
                    "params": {
                        "title": "Soft",
                        "instruction": "soft breathy voice",
                        "preview_text": "早安",
                        "output_path": fish_trial,
                    },
                },
                adapter_factory=lambda backend, **kw: fish_design_adapter,
            )
            self.assertTrue(res_fish_design["success"])
            self.assertEqual(res_fish_design["id"], "fish-1")
            self.assertEqual(res_fish_design["trial_audio"], os.path.abspath(fish_trial))

            # 5. clone (minimax + fish-audio)
            ref_wav = Path(tmpdir) / "ref.wav"
            ref_wav.write_bytes(b"RIFF")

            mm_clone_adapter = MagicMock()
            mm_clone_adapter.upload_voice_file = AsyncMock(return_value="file-123")
            mm_clone_adapter.clone_voice = AsyncMock(return_value="cloned-mm-1")
            res_mm_clone = run_voice_admin_payload(
                {
                    "backend": "minimax",
                    "action": "clone",
                    "params": {"file_path": str(ref_wav), "voice_id": "custom-1"},
                },
                adapter_factory=lambda backend, **kw: mm_clone_adapter,
            )
            self.assertEqual(res_mm_clone, {"success": True, "voice_id": "cloned-mm-1", "demo_audio": ""})

            fish_clone_adapter = MagicMock()
            fish_clone_adapter.create_voice = AsyncMock(return_value={"id": "cloned-fish-1"})
            res_fish_clone = run_voice_admin_payload(
                {
                    "backend": "fish-audio",
                    "action": "clone",
                    "params": {"title": "CloneTitle", "file_path": str(ref_wav)},
                },
                adapter_factory=lambda backend, **kw: fish_clone_adapter,
            )
            self.assertEqual(res_fish_clone, {"success": True, "id": "cloned-fish-1"})


if __name__ == "__main__":
    unittest.main()
