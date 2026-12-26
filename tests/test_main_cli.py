"""Tests for main.py CLI argument contracts and frontend/factory parity."""

import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

MODELS_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = MODELS_ROOT.parent
MAIN_PY = MODELS_ROOT / "main.py"
sys.path.insert(0, str(MODELS_ROOT))

# Keep module import isolated from user environment state.
with mock.patch.dict(os.environ):
    import main as cli_main
from modules.asr.factory import get_available_asr_backends


def _parse_ts_union(ts_text: str, type_name: str) -> list[str]:
    match = re.search(rf"export\s+type\s+{re.escape(type_name)}\s*=\s*([^;]+);", ts_text)
    if not match:
        return []
    return re.findall(r'"([^"]+)"', match.group(1))


class MainCliTests(unittest.TestCase):
    def test_asr_backend_accepts_all_registered_backends_including_deepseek(self) -> None:
        parser = cli_main.build_parser()
        backends = get_available_asr_backends()
        self.assertIn("deepseek-asr", backends)

        for backend in backends:
            with self.subTest(backend=backend):
                args = parser.parse_args(["audio.wav", "--asr-backend", backend])
                self.assertEqual(args.asr_backend, backend)

    def test_asr_backend_rejects_unknown_backend(self) -> None:
        parser = cli_main.build_parser()
        with redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                parser.parse_args(["audio.wav", "--asr-backend", "nonexistent-asr"])
        self.assertEqual(ctx.exception.code, 2)

    def test_desktop_ts_cli_contracts_match_main_parser(self) -> None:
        desktop_ts = REPO_ROOT / "desktop-tauri" / "src" / "lib" / "types" / "desktop.ts"
        if not desktop_ts.is_file():
            self.skipTest("desktop-tauri/src/lib/types/desktop.ts not present")

        ts_text = desktop_ts.read_text(encoding="utf-8")
        parser = cli_main.build_parser()

        asr_engines = _parse_ts_union(ts_text, "AsrEngine")
        self.assertTrue(asr_engines)
        for engine in asr_engines:
            with self.subTest(asr_engine=engine):
                args = parser.parse_args(["audio.wav", "--asr-backend", engine])
                self.assertEqual(args.asr_backend, engine)

        tts_backends = _parse_ts_union(ts_text, "TtsBackend")
        self.assertTrue(tts_backends)
        for backend in tts_backends:
            with self.subTest(tts_backend=backend):
                args = parser.parse_args(["audio.wav", "--tts-backend", backend])
                self.assertEqual(args.tts_backend, backend)


class TestMainCliIndependence(unittest.TestCase):
    def _run_cli(self, home: Path, *args: str) -> subprocess.CompletedProcess[str]:
        env = os.environ.copy()
        env["HOME"] = str(home)
        env["USERPROFILE"] = str(home)
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        return subprocess.run(
            [sys.executable, str(MAIN_PY), *args],
            cwd=str(MODELS_ROOT),
            env=env,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )

    def test_cli_capabilities_and_help_ignore_non_utf8_asmrts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            (home / ".asmrts").write_bytes(b"\xff\xfe\x80\x81=corrupt\n")

            caps = self._run_cli(home, "--capabilities")
            self.assertEqual(caps.returncode, 0, caps.stderr + caps.stdout)
            payload = json.loads(caps.stdout)
            self.assertIsInstance(payload, dict)

            help_res = self._run_cli(home, "--help")
            self.assertEqual(help_res.returncode, 0, help_res.stderr + help_res.stdout)
            self.assertIn("usage:", help_res.stdout.lower())

    def test_cli_does_not_inject_env_vars_from_user_asmrts(self) -> None:
        sentinel = "ASMR_CLI_TEST_DOTENV_SENTINEL"
        with tempfile.TemporaryDirectory() as tmpdir:
            home = Path(tmpdir)
            (home / ".asmrts").write_text(f"{sentinel}=should_not_load\n", encoding="utf-8")
            env = os.environ.copy()
            env.pop(sentinel, None)
            env["HOME"] = str(home)
            env["USERPROFILE"] = str(home)
            probe = (
                "import os, sys, main; "
                "sys.argv = ['main.py', '--capabilities']; "
                "main.main(); "
                f"assert {sentinel!r} not in os.environ, 'leaked dotenv into CLI environ'"
            )
            res = subprocess.run(
                [sys.executable, "-c", probe],
                cwd=str(MODELS_ROOT),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
            )
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)


if __name__ == "__main__":
    unittest.main()
