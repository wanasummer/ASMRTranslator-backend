"""Automate releasing a tagged ``dev`` commit onto ``main`` with squash + empty merge.

For each release tag ``vX.Y.Z`` pointing to a commit on ``dev``, this script
creates exactly two commits on ``main`` while leaving ``dev`` untouched:

1. A squash commit containing all net changes from
   ``merge-base(origin/main, tag_sha)..tag_sha``.
2. An empty merge commit (``git merge --no-ff -s ours <tag_sha>``) recording an
   explicit merge edge from ``dev`` into ``main`` and advancing
   ``merge-base(main, dev)`` to ``tag_sha`` for subsequent releases.
"""
from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import subprocess
import sys
import tomllib
from typing import Literal, Sequence

_RELEASE_TAG_RE = re.compile(r"^v(\d+\.\d+\.\d+)$")
_APP_VERSION_PATH = "modules/app_version.py"
_PYPROJECT_PATH = "pyproject.toml"

ReleaseStatus = Literal["released", "already_merged", "dry_run"]


class ReleaseError(RuntimeError):
    """Domain error raised when release preconditions or invariants fail."""


@dataclass(frozen=True)
class ReleasePlan:
    tag: str
    version: str
    target_sha: str
    base_sha: str
    main_sha: str
    already_merged: bool
    commit_subjects: tuple[str, ...]
    squash_message: str
    merge_message: str
    release_notes: str


@dataclass(frozen=True)
class ReleaseResult:
    status: ReleaseStatus
    tag: str
    version: str
    target_sha: str
    base_sha: str
    squash_sha: str | None
    merge_sha: str | None
    commit_count: int
    release_notes: str


def parse_release_tag(tag: str) -> str:
    """Validate a strict ``vX.Y.Z`` release tag and return ``X.Y.Z``."""
    stripped = tag.strip()
    match = _RELEASE_TAG_RE.fullmatch(stripped)
    if not match:
        raise ReleaseError(
            f"Invalid release tag {tag!r}: expected strict semver tag 'vX.Y.Z'."
        )
    return match.group(1)


def read_pyproject_version(pyproject_text: str) -> str:
    """Extract ``[project].version`` from ``pyproject.toml`` content."""
    try:
        data = tomllib.loads(pyproject_text)
    except tomllib.TOMLDecodeError as exc:
        raise ReleaseError(f"Failed to parse {_PYPROJECT_PATH}: {exc}") from exc
    project = data.get("project")
    if not isinstance(project, dict):
        raise ReleaseError(f"{_PYPROJECT_PATH} is missing a [project] table.")
    version = project.get("version")
    if not isinstance(version, str) or not version.strip():
        raise ReleaseError(f"{_PYPROJECT_PATH} is missing a non-empty [project].version.")
    return version.strip()


def read_fallback_app_version(app_version_text: str) -> str:
    """Extract the ``_FALLBACK_VERSION`` string literal from ``modules/app_version.py``."""
    try:
        tree = ast.parse(app_version_text)
    except SyntaxError as exc:
        raise ReleaseError(f"Failed to parse {_APP_VERSION_PATH}: {exc}") from exc

    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == "_FALLBACK_VERSION":
                    if isinstance(node.value, ast.Constant) and isinstance(
                        node.value.value, str
                    ):
                        return node.value.value.strip()
                    raise ReleaseError(
                        f"{_APP_VERSION_PATH}: _FALLBACK_VERSION must be a string literal."
                    )
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id == "_FALLBACK_VERSION":
                if isinstance(node.value, ast.Constant) and isinstance(
                    node.value.value, str
                ):
                    return node.value.value.strip()
                raise ReleaseError(
                    f"{_APP_VERSION_PATH}: _FALLBACK_VERSION must be a string literal."
                )

    raise ReleaseError(f"{_APP_VERSION_PATH} does not define _FALLBACK_VERSION.")


def build_squash_commit_message(
    version: str,
    base_sha: str,
    target_sha: str,
    subjects: Sequence[str],
) -> str:
    """Build the squash commit message matching existing ``release X.Y.Z`` history."""
    lines = [
        f"feat(backend): release {version}",
        "",
        f"Squash dev ({base_sha[:7]}..{target_sha[:7]}) into main.",
    ]
    cleaned = [subject.strip() for subject in subjects if subject.strip()]
    if cleaned:
        lines.append("")
        lines.extend(f"- {subject}" for subject in cleaned)
    return "\n".join(lines) + "\n"


def build_merge_commit_message(tag: str) -> str:
    """Build the empty merge commit message linking ``dev`` tag into ``main``."""
    return f"chore(release): merge dev ({tag}) into main"


def build_release_notes(
    tag: str,
    version: str,
    base_sha: str,
    target_sha: str,
    subjects: Sequence[str],
    squash_sha: str | None = None,
    merge_sha: str | None = None,
) -> str:
    """Build concise Markdown release notes for GitHub Release and job summaries."""
    lines = [
        f"## ASMRTranslator Backend {tag}",
        "",
        f"- **Version**: `{version}`",
        f"- **Source range**: `{base_sha[:7]}..{target_sha[:7]}` (`dev`)",
    ]
    if squash_sha:
        lines.append(f"- **Main squash commit**: `{squash_sha}`")
    if merge_sha:
        lines.append(f"- **Main merge commit**: `{merge_sha}`")

    cleaned = [subject.strip() for subject in subjects if subject.strip()]
    lines.append("")
    lines.append("### Changes")
    lines.append("")
    if cleaned:
        lines.extend(f"- {subject}" for subject in cleaned)
    else:
        lines.append("- No non-merge commit subjects found in range.")
    return "\n".join(lines) + "\n"


def _run_git(
    repo_root: Path,
    args: Sequence[str],
    *,
    input_text: str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        input=input_text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if check and proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        raise ReleaseError(f"git {' '.join(args)} failed (exit {proc.returncode}): {detail}")
    return proc


def _resolve_commit(repo_root: Path, ref: str, *, label: str) -> str:
    proc = _run_git(repo_root, ["rev-parse", "--verify", f"{ref}^{{commit}}"], check=False)
    if proc.returncode != 0:
        raise ReleaseError(f"Cannot resolve {label} ({ref!r}) to a commit.")
    return proc.stdout.strip()


def _is_ancestor(repo_root: Path, ancestor: str, descendant: str) -> bool:
    proc = _run_git(
        repo_root, ["merge-base", "--is-ancestor", ancestor, descendant], check=False
    )
    if proc.returncode == 0:
        return True
    if proc.returncode == 1:
        return False
    detail = (proc.stderr or proc.stdout).strip()
    raise ReleaseError(f"git merge-base --is-ancestor failed: {detail}")


def _diffs_exist(repo_root: Path, left: str, right: str) -> bool:
    proc = _run_git(repo_root, ["diff", "--quiet", left, right], check=False)
    if proc.returncode == 0:
        return False
    if proc.returncode == 1:
        return True
    detail = (proc.stderr or proc.stdout).strip()
    raise ReleaseError(f"git diff --quiet {left} {right} failed: {detail}")


def _author_config_args(
    author_name: str | None,
    author_email: str | None,
) -> list[str]:
    args: list[str] = []
    if author_name:
        args.extend(["-c", f"user.name={author_name}"])
    if author_email:
        args.extend(["-c", f"user.email={author_email}"])
    return args


def plan_release(
    repo_root: Path,
    *,
    tag: str,
    main_ref: str = "origin/main",
    dev_ref: str = "origin/dev",
) -> ReleasePlan:
    """Validate preconditions and compute the release plan without mutating git state."""
    tag_name = tag.strip()
    version = parse_release_tag(tag_name)

    tag_proc = _run_git(repo_root, ["rev-list", "-n", "1", f"refs/tags/{tag_name}"], check=False)
    target_sha = tag_proc.stdout.strip()
    if tag_proc.returncode != 0 or not target_sha:
        raise ReleaseError(f"Release tag refs/tags/{tag_name} does not exist.")

    main_sha = _resolve_commit(repo_root, main_ref, label="main ref")
    dev_sha = _resolve_commit(repo_root, dev_ref, label="dev ref")

    if not _is_ancestor(repo_root, target_sha, dev_sha):
        raise ReleaseError(
            f"Tag {tag_name} ({target_sha[:7]}) is not an ancestor of {dev_ref} ({dev_sha[:7]})."
        )

    merge_message = build_merge_commit_message(tag_name)

    if _is_ancestor(repo_root, target_sha, main_sha):
        return ReleasePlan(
            tag=tag_name,
            version=version,
            target_sha=target_sha,
            base_sha=target_sha,
            main_sha=main_sha,
            already_merged=True,
            commit_subjects=(),
            squash_message="",
            merge_message=merge_message,
            release_notes=build_release_notes(
                tag_name,
                version,
                target_sha,
                target_sha,
                (),
            ),
        )

    base_proc = _run_git(repo_root, ["merge-base", main_sha, target_sha], check=False)
    base_sha = base_proc.stdout.strip()
    if base_proc.returncode != 0 or not base_sha:
        raise ReleaseError(
            f"No common merge base found between {main_ref} ({main_sha[:7]}) "
            f"and {tag_name} ({target_sha[:7]})."
        )

    if _diffs_exist(repo_root, base_sha, main_sha):
        raise ReleaseError(
            f"{main_ref} ({main_sha[:7]}) has unexpected direct changes not present in "
            f"merge-base ({base_sha[:7]}). Refusing to overwrite main."
        )

    if not _diffs_exist(repo_root, main_sha, target_sha):
        raise ReleaseError(
            f"No file changes between {main_ref} ({main_sha[:7]}) and "
            f"{tag_name} ({target_sha[:7]})."
        )

    pyproject_text = _run_git(repo_root, ["show", f"{target_sha}:{_PYPROJECT_PATH}"]).stdout
    pyproject_version = read_pyproject_version(pyproject_text)
    if pyproject_version != version:
        raise ReleaseError(
            f"Version mismatch in {_PYPROJECT_PATH} at {tag_name}: "
            f"expected {version}, found {pyproject_version}."
        )

    has_app_version = (
        _run_git(
            repo_root,
            ["cat-file", "-e", f"{target_sha}:{_APP_VERSION_PATH}"],
            check=False,
        ).returncode
        == 0
    )
    if has_app_version:
        app_version_text = _run_git(
            repo_root, ["show", f"{target_sha}:{_APP_VERSION_PATH}"]
        ).stdout
        fallback_version = read_fallback_app_version(app_version_text)
        if fallback_version != version:
            raise ReleaseError(
                f"Version mismatch in {_APP_VERSION_PATH} at {tag_name}: "
                f"expected {version}, found {fallback_version}."
            )

    log_out = _run_git(
        repo_root,
        ["log", "--no-merges", "--reverse", "--format=%s", f"{base_sha}..{target_sha}"],
    ).stdout
    subjects = tuple(line for line in log_out.splitlines() if line.strip())

    squash_message = build_squash_commit_message(version, base_sha, target_sha, subjects)
    release_notes = build_release_notes(tag_name, version, base_sha, target_sha, subjects)
    return ReleasePlan(
        tag=tag_name,
        version=version,
        target_sha=target_sha,
        base_sha=base_sha,
        main_sha=main_sha,
        already_merged=False,
        commit_subjects=subjects,
        squash_message=squash_message,
        merge_message=merge_message,
        release_notes=release_notes,
    )


def execute_release(
    repo_root: Path,
    *,
    tag: str,
    main_branch: str = "main",
    remote: str = "origin",
    dev_branch: str = "dev",
    push: bool = False,
    dry_run: bool = False,
    author_name: str | None = None,
    author_email: str | None = None,
) -> ReleaseResult:
    """Execute the squash commit + empty merge commit release onto ``main_branch``."""
    main_ref = f"{remote}/{main_branch}"
    dev_ref = f"{remote}/{dev_branch}"
    plan = plan_release(repo_root, tag=tag, main_ref=main_ref, dev_ref=dev_ref)

    if plan.already_merged:
        return ReleaseResult(
            status="already_merged",
            tag=plan.tag,
            version=plan.version,
            target_sha=plan.target_sha,
            base_sha=plan.base_sha,
            squash_sha=None,
            merge_sha=None,
            commit_count=0,
            release_notes=plan.release_notes,
        )

    if dry_run:
        return ReleaseResult(
            status="dry_run",
            tag=plan.tag,
            version=plan.version,
            target_sha=plan.target_sha,
            base_sha=plan.base_sha,
            squash_sha=None,
            merge_sha=None,
            commit_count=len(plan.commit_subjects),
            release_notes=plan.release_notes,
        )

    dirty = _run_git(repo_root, ["status", "--porcelain"]).stdout.strip()
    if dirty:
        raise ReleaseError(f"Working tree is not clean:\n{dirty}")

    git_author_args = _author_config_args(author_name, author_email)

    _run_git(repo_root, ["checkout", "-B", main_branch, main_ref])
    _run_git(repo_root, ["merge", "--squash", plan.target_sha])
    _run_git(
        repo_root,
        [*git_author_args, "commit", "-F", "-"],
        input_text=plan.squash_message,
    )
    squash_sha = _run_git(repo_root, ["rev-parse", "HEAD"]).stdout.strip()

    if _diffs_exist(repo_root, "HEAD", plan.target_sha):
        raise ReleaseError(
            f"Squash commit {squash_sha[:7]} tree does not match {plan.tag} "
            f"({plan.target_sha[:7]})."
        )

    _run_git(
        repo_root,
        [
            *git_author_args,
            "merge",
            "--no-ff",
            "-s",
            "ours",
            "--no-edit",
            "-m",
            plan.merge_message,
            plan.target_sha,
        ],
    )
    merge_sha = _run_git(repo_root, ["rev-parse", "HEAD"]).stdout.strip()

    if _diffs_exist(repo_root, "HEAD~1", "HEAD"):
        raise ReleaseError(
            f"Merge commit {merge_sha[:7]} is not empty relative to squash commit "
            f"{squash_sha[:7]}."
        )

    parents_line = _run_git(repo_root, ["rev-list", "--parents", "-n", "1", "HEAD"]).stdout.strip()
    parents = parents_line.split()
    expected_parents = [merge_sha, squash_sha, plan.target_sha]
    if parents != expected_parents:
        raise ReleaseError(
            f"Unexpected merge commit parents: got {parents}, expected {expected_parents}."
        )

    if push:
        _run_git(repo_root, ["push", remote, f"{main_branch}:{main_branch}"])

    notes = build_release_notes(
        plan.tag,
        plan.version,
        plan.base_sha,
        plan.target_sha,
        plan.commit_subjects,
        squash_sha=squash_sha,
        merge_sha=merge_sha,
    )
    return ReleaseResult(
        status="released",
        tag=plan.tag,
        version=plan.version,
        target_sha=plan.target_sha,
        base_sha=plan.base_sha,
        squash_sha=squash_sha,
        merge_sha=merge_sha,
        commit_count=len(plan.commit_subjects),
        release_notes=notes,
    )


def _write_utf8(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Squash a tagged dev release into main and record an empty merge commit."
    )
    parser.add_argument("--tag", required=True, help="Release tag in strict vX.Y.Z format.")
    parser.add_argument("--repo", default=".", help="Path to git repository root.")
    parser.add_argument("--remote", default="origin", help="Git remote name (default: origin).")
    parser.add_argument("--main-branch", default="main", help="Stable target branch name.")
    parser.add_argument("--dev-branch", default="dev", help="Development source branch name.")
    parser.add_argument("--push", action="store_true", help="Push updated main branch to remote.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate release plan without modifying git branches or remote.",
    )
    parser.add_argument("--author-name", default=None, help="Git commit user.name override.")
    parser.add_argument("--author-email", default=None, help="Git commit user.email override.")
    parser.add_argument("--json-out", default=None, help="Write ReleaseResult JSON to this path.")
    parser.add_argument("--notes-out", default=None, help="Write release notes Markdown to this path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        result = execute_release(
            Path(args.repo).resolve(),
            tag=args.tag,
            main_branch=args.main_branch,
            remote=args.remote,
            dev_branch=args.dev_branch,
            push=bool(args.push),
            dry_run=bool(args.dry_run),
            author_name=args.author_name,
            author_email=args.author_email,
        )
    except ReleaseError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json_out:
        _write_utf8(Path(args.json_out), json.dumps(asdict(result), ensure_ascii=False, indent=2) + "\n")
    if args.notes_out:
        _write_utf8(Path(args.notes_out), result.release_notes)

    summary = (
        f"status={result.status} tag={result.tag} version={result.version} "
        f"commits={result.commit_count} base={result.base_sha[:7]} target={result.target_sha[:7]}"
    )
    if result.squash_sha:
        summary += f" squash={result.squash_sha[:7]}"
    if result.merge_sha:
        summary += f" merge={result.merge_sha[:7]}"
    print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
