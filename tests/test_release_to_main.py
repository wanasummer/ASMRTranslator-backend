"""Unit and real-git integration tests for scripts/release_to_main.py."""
from __future__ import annotations

from pathlib import Path
import subprocess
import tempfile
import unittest

from scripts.release_to_main import (
    ReleaseError,
    execute_release,
    parse_release_tag,
    read_fallback_app_version,
    read_pyproject_version,
)


def _git(repo: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return proc.stdout.strip()


class _TempGitFixture:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.remote = root / "remote.git"
        self.work = root / "work"

        _git(root, "init", "--bare", "--initial-branch=main", str(self.remote))
        _git(root, "clone", str(self.remote), str(self.work))
        _git(self.work, "config", "user.name", "Test User")
        _git(self.work, "config", "user.email", "test@example.com")
        _git(self.work, "checkout", "-B", "main")

        self.write_version("1.6.2")
        self.write_file("app.py", "def greet():\n    return 'v1.6.2'\n")
        self.write_file("obsolete.txt", "remove me in 1.7.0\n")
        self.commit_all("feat(backend): release 1.6.2")
        _git(self.work, "push", "-u", "origin", "main")

        _git(self.work, "checkout", "-b", "dev")
        _git(self.work, "push", "-u", "origin", "dev")

    def write_file(self, rel_path: str, content: str) -> None:
        target = self.work / rel_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8", newline="\n")

    def write_version(self, version: str) -> None:
        self.write_file(
            "pyproject.toml",
            f'[project]\nname = "asmr-translator"\nversion = "{version}"\n',
        )
        self.write_file(
            "modules/app_version.py",
            f'_FALLBACK_VERSION = "{version}"\n',
        )

    def delete_file(self, rel_path: str) -> None:
        (self.work / rel_path).unlink()

    def commit_all(self, message: str) -> str:
        _git(self.work, "add", "-A")
        _git(self.work, "commit", "-m", message)
        return _git(self.work, "rev-parse", "HEAD")

    def tag_and_push(self, tag: str) -> str:
        _git(self.work, "tag", "-a", tag, "-m", f"Release {tag}")
        _git(self.work, "push", "origin", "dev", "--tags")
        return _git(self.work, "rev-list", "-n", "1", f"refs/tags/{tag}")

    def fetch_origin(self) -> None:
        _git(self.work, "fetch", "origin", "main", "dev", "--tags", "--prune")


class ReleaseToMainTests(unittest.TestCase):
    def test_parse_release_tag(self) -> None:
        self.assertEqual(parse_release_tag("v1.7.0"), "1.7.0")
        self.assertEqual(parse_release_tag(" v12.34.56 "), "12.34.56")
        for invalid in ("1.7.0", "v1.7", "v1.7.0-rc.1", "v1.7.0+build.1", "release/v1.7.0", ""):
            with self.assertRaises(ReleaseError, msg=f"Should reject {invalid!r}"):
                parse_release_tag(invalid)

    def test_version_readers(self) -> None:
        self.assertEqual(
            read_pyproject_version('[project]\nname = "demo"\nversion = "1.7.0"\n'),
            "1.7.0",
        )
        self.assertEqual(
            read_fallback_app_version('_FALLBACK_VERSION = "1.7.0"\n'),
            "1.7.0",
        )
        self.assertEqual(
            read_fallback_app_version('_FALLBACK_VERSION: str = "1.8.2"\n'),
            "1.8.2",
        )
        with self.assertRaises(ReleaseError):
            read_pyproject_version('[project]\nname = "demo"\n')
        with self.assertRaises(ReleaseError):
            read_fallback_app_version('OTHER = "1.7.0"\n')

    def test_two_consecutive_releases_on_real_git_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _TempGitFixture(Path(tmp))
            initial_main = _git(fixture.work, "rev-parse", "origin/main")
            initial_count = int(_git(fixture.work, "rev-list", "--first-parent", "--count", "origin/main"))

            # Prepare 1.7.0 on dev (modify, add, delete, unicode commit message).
            fixture.write_file("app.py", "def greet():\n    return 'v1.7.0'\n")
            fixture.write_file("feature.py", "VALUE = 1\n")
            fixture.commit_all("feat(pipeline): 新增两阶段人工审校流程")
            fixture.delete_file("obsolete.txt")
            fixture.commit_all("refactor(cleanup): remove obsolete file")
            fixture.write_version("1.7.0")
            dev_170_sha = fixture.commit_all("chore(release): bump version to 1.7.0")
            tag_170_sha = fixture.tag_and_push("v1.7.0")
            self.assertEqual(dev_170_sha, tag_170_sha)

            res1 = execute_release(
                fixture.work,
                tag="v1.7.0",
                push=True,
                author_name="Release Bot",
                author_email="bot@example.com",
            )
            self.assertEqual(res1.status, "released")
            self.assertEqual(res1.commit_count, 3)
            self.assertIsNotNone(res1.squash_sha)
            self.assertIsNotNone(res1.merge_sha)

            fixture.fetch_origin()
            self.assertEqual(_git(fixture.work, "rev-parse", "origin/dev"), dev_170_sha)
            self.assertEqual(
                int(_git(fixture.work, "rev-list", "--first-parent", "--count", "origin/main")),
                initial_count + 2,
            )

            # Verify M1 (squash commit).
            assert res1.squash_sha and res1.merge_sha
            m1_parents = _git(fixture.work, "rev-list", "--parents", "-n", "1", res1.squash_sha).split()
            self.assertEqual(m1_parents, [res1.squash_sha, initial_main])
            m1_msg = _git(fixture.work, "show", "-s", "--format=%B", res1.squash_sha)
            self.assertIn("feat(backend): release 1.7.0", m1_msg)
            self.assertIn("feat(pipeline): 新增两阶段人工审校流程", m1_msg)
            self.assertIn("refactor(cleanup): remove obsolete file", m1_msg)
            self.assertIn("chore(release): bump version to 1.7.0", m1_msg)
            self.assertEqual(_git(fixture.work, "diff", res1.squash_sha, dev_170_sha), "")

            # Verify M2 (empty merge commit from dev tag).
            m2_parents = _git(fixture.work, "rev-list", "--parents", "-n", "1", res1.merge_sha).split()
            self.assertEqual(m2_parents, [res1.merge_sha, res1.squash_sha, dev_170_sha])
            self.assertEqual(_git(fixture.work, "diff", res1.squash_sha, res1.merge_sha), "")
            self.assertEqual(
                _git(fixture.work, "show", "-s", "--format=%s", res1.merge_sha),
                "chore(release): merge dev (v1.7.0) into main",
            )

            # Re-running v1.7.0 is idempotent.
            res1_again = execute_release(fixture.work, tag="v1.7.0", push=True)
            self.assertEqual(res1_again.status, "already_merged")
            self.assertEqual(
                _git(fixture.work, "rev-parse", "origin/main"),
                res1.merge_sha,
            )

            # Prepare 1.8.0 on dev touching the same file modified in 1.7.0.
            _git(fixture.work, "checkout", "dev")
            fixture.write_file("app.py", "def greet():\n    return 'v1.8.0'\n")
            fixture.commit_all("feat(app): update greeting to 1.8.0")
            fixture.write_version("1.8.0")
            dev_180_sha = fixture.commit_all("chore(release): bump version to 1.8.0")
            fixture.tag_and_push("v1.8.0")

            res2 = execute_release(
                fixture.work,
                tag="v1.8.0",
                push=True,
                author_name="Release Bot",
                author_email="bot@example.com",
            )
            self.assertEqual(res2.status, "released")
            self.assertEqual(res2.base_sha, dev_170_sha)
            self.assertEqual(res2.commit_count, 2)
            assert res2.squash_sha and res2.merge_sha

            fixture.fetch_origin()
            self.assertEqual(
                int(_git(fixture.work, "rev-list", "--first-parent", "--count", "origin/main")),
                initial_count + 4,
            )
            m3_msg = _git(fixture.work, "show", "-s", "--format=%B", res2.squash_sha)
            self.assertIn("feat(backend): release 1.8.0", m3_msg)
            self.assertIn("feat(app): update greeting to 1.8.0", m3_msg)
            self.assertNotIn("新增两阶段人工审校流程", m3_msg)
            m4_parents = _git(fixture.work, "rev-list", "--parents", "-n", "1", res2.merge_sha).split()
            self.assertEqual(m4_parents, [res2.merge_sha, res2.squash_sha, dev_180_sha])
            self.assertEqual(_git(fixture.work, "diff", res2.squash_sha, res2.merge_sha), "")
            self.assertEqual(_git(fixture.work, "diff", res2.merge_sha, dev_180_sha), "")

    def test_rejects_version_mismatch_pyproject_and_app_version(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _TempGitFixture(Path(tmp))
            fixture.write_file(
                "pyproject.toml",
                '[project]\nname = "asmr-translator"\nversion = "1.7.0"\n',
            )
            fixture.write_file("modules/app_version.py", '_FALLBACK_VERSION = "1.6.2"\n')
            fixture.commit_all("chore(release): partial bump")
            fixture.tag_and_push("v1.7.0")

            with self.assertRaisesRegex(ReleaseError, "modules/app_version.py"):
                execute_release(fixture.work, tag="v1.7.0", dry_run=True)

            fixture.write_file(
                "pyproject.toml",
                '[project]\nname = "asmr-translator"\nversion = "1.6.9"\n',
            )
            fixture.write_file("modules/app_version.py", '_FALLBACK_VERSION = "1.7.0"\n')
            fixture.commit_all("chore(release): wrong pyproject")
            _git(fixture.work, "tag", "-fa", "v1.7.0", "-m", "Move tag")
            _git(fixture.work, "push", "origin", "dev", "--tags", "--force")

            with self.assertRaisesRegex(ReleaseError, "pyproject.toml"):
                execute_release(fixture.work, tag="v1.7.0", dry_run=True)

    def test_rejects_tag_not_on_dev(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _TempGitFixture(Path(tmp))
            _git(fixture.work, "checkout", "-b", "feature/side")
            fixture.write_version("1.7.0")
            fixture.commit_all("feat: side branch commit")
            _git(fixture.work, "tag", "-a", "v1.7.0", "-m", "Side tag")
            _git(fixture.work, "push", "origin", "refs/tags/v1.7.0")

            with self.assertRaisesRegex(ReleaseError, "not an ancestor of origin/dev"):
                execute_release(fixture.work, tag="v1.7.0", dry_run=True)

    def test_rejects_direct_commit_on_main(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _TempGitFixture(Path(tmp))
            fixture.write_version("1.7.0")
            fixture.commit_all("chore(release): bump version to 1.7.0")
            fixture.tag_and_push("v1.7.0")

            _git(fixture.work, "checkout", "main")
            fixture.write_file("hotfix.txt", "direct commit on main\n")
            fixture.commit_all("fix: direct hotfix")
            _git(fixture.work, "push", "origin", "main")

            with self.assertRaisesRegex(ReleaseError, "unexpected direct changes"):
                execute_release(fixture.work, tag="v1.7.0", dry_run=True)

    def test_dry_run_does_not_modify_main_or_remote(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fixture = _TempGitFixture(Path(tmp))
            main_before = _git(fixture.work, "rev-parse", "origin/main")
            fixture.write_version("1.7.0")
            fixture.commit_all("chore(release): bump version to 1.7.0")
            fixture.tag_and_push("v1.7.0")

            result = execute_release(fixture.work, tag="v1.7.0", dry_run=True, push=True)
            self.assertEqual(result.status, "dry_run")
            self.assertIsNone(result.squash_sha)
            self.assertIsNone(result.merge_sha)
            self.assertEqual(result.commit_count, 1)
            fixture.fetch_origin()
            self.assertEqual(_git(fixture.work, "rev-parse", "origin/main"), main_before)
            self.assertEqual(_git(fixture.work, "rev-parse", "main"), main_before)


if __name__ == "__main__":
    unittest.main()
