"""Atomic UTF-8 and binary filesystem helpers (zero SQLite dependency)."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


class StorageError(RuntimeError):
    """A document or working directory cannot be read or written safely."""


def encode_json(value) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise StorageError(f"Storage path cannot be a symlink: {path}")
    for parent in path.parents:
        if parent.is_symlink():
            raise StorageError(f"Storage path cannot traverse symlink: {parent}")


def initialize_project(work_dir: str | Path) -> Path:
    """Validate and ensure a working directory exists without creating any database."""
    target = Path(work_dir)
    _reject_symlink(target)
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise StorageError(f"Unable to initialize directory {target}: {error}") from error
    return target.resolve()


def save_bytes(
    name: str | Path,
    value: bytes,
    media_type: str = "application/octet-stream",
) -> str:
    del media_type
    target = Path(name)
    _reject_symlink(target)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", dir=str(target.parent))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(value)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
    except OSError as error:
        raise StorageError(f"Unable to write {target}: {error}") from error
    return str(target.resolve())


def save_json(name: str | Path, value, indent: int = 2) -> str:
    if indent is None:
        encoded = encode_json(value)
    else:
        encoded = json.dumps(value, ensure_ascii=False, indent=indent, allow_nan=False).encode("utf-8")
    return save_bytes(name, encoded, "application/json")


def save_text(name: str | Path, value: str, encoding: str = "utf-8") -> str:
    return save_bytes(name, value.encode(encoding), f"text/plain; charset={encoding}")


def read_bytes(name: str | Path) -> bytes:
    target = Path(name)
    if not target.is_file():
        raise FileNotFoundError(f"Document missing: {target}")
    _reject_symlink(target)
    return target.read_bytes()


def read_json(name: str | Path):
    return json.loads(read_bytes(name).decode("utf-8"))


def read_text(name: str | Path) -> str:
    return read_bytes(name).decode("utf-8")


def contains(name: str | Path) -> bool:
    target = Path(name)
    return target.is_file() and not target.is_symlink()


def document_digest(name: str | Path) -> str:
    return hashlib.sha256(read_bytes(name)).hexdigest()


def delete_document(name: str | Path) -> None:
    target = Path(name)
    try:
        if target.is_symlink() or target.is_file():
            target.unlink()
    except OSError as error:
        raise StorageError(f"Unable to delete {target}: {error}") from error


def move_document(source: str | Path, destination: str | Path) -> None:
    origin = Path(source)
    target = Path(destination)
    _reject_symlink(target)
    if not origin.is_file():
        delete_document(target)
        return
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(origin, target)
        except OSError:
            shutil.copyfile(origin, target)
            origin.unlink()
    except OSError as error:
        raise StorageError(f"Unable to move {origin} to {target}: {error}") from error
