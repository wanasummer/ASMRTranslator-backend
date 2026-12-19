"""Atomic, content-addressed stage results and failure audit records.

Only successful records are reusable. Failed units are retried on the next run.
Credentials never appear in serialized configuration or audit messages.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Protocol

from .error import safe_detail


def public_settings(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: public_settings(item) for key, item in value.items()
                if key not in ("transport", "_transport", "client", "adapter", "proxy_provider",
                               "timeout", "max_retries", "batch_size", "max_concurrent",
                               "min_interval_sec")
                if not any(word in key.lower() for word in
                           ("key", "token", "secret", "password", "authorization"))}
    if isinstance(value, (list, tuple)):
        return [public_settings(item) for item in value]
    if isinstance(value, str) and os.path.isfile(value):
        return {"path": os.path.abspath(value), "sha256": file_digest(value)}
    return value


def cache_key(value: Any) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_digest(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ResultCache(Protocol):
    def load(self, key: str) -> Any: ...
    def save(self, key: str, result: Any) -> None: ...
    def fail(self, key: str, error: Exception) -> None: ...


class NullResultCache:
    """No-op cache used when caching is disabled or no cache directory is provided."""

    def load(self, key: str) -> Any:
        del key
        return None

    def save(self, key: str, result: Any) -> None:
        del key, result

    def fail(self, key: str, error: Exception) -> None:
        del key, error


def _safe_namespace(namespace: str) -> Path:
    parts = [re.sub(r"[^A-Za-z0-9._-]+", "_", part).strip("._") or "default"
             for part in Path(namespace).parts if part not in ("", ".", "..", "/", "\\")]
    return Path(*parts) if parts else Path("default")


class FileResultCache:
    """Atomic JSON file cache under `<cache_dir>/<namespace>/<key>.json`."""

    def __init__(self, cache_dir: str | Path, namespace: str = "default"):
        self.root = Path(cache_dir).resolve() / _safe_namespace(namespace)
        self.namespace = namespace

    def _entry_path(self, key: str) -> Path:
        safe_key = re.sub(r"[^A-Za-z0-9._-]+", "_", str(key))
        return self.root / f"{safe_key}.json"

    def load(self, key: str) -> Any:
        path = self._entry_path(key)
        if not path.is_file() or path.is_symlink():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(record, dict) or record.get("status") != "succeeded":
            return None
        return record.get("payload")

    def _write(self, key: str, status: str, value: Any) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._entry_path(key)
        encoded = json.dumps(
            {"status": status, "payload": value, "updated_at": time.time_ns() // 1_000_000},
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.stem}.", dir=str(self.root))
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_name, path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def save(self, key: str, result: Any) -> None:
        self._write(key, "succeeded", result)

    def fail(self, key: str, error: Exception) -> None:
        descriptor = getattr(error, "descriptor", None)
        self._write(
            key,
            "failed",
            {
                "code": getattr(descriptor, "code", ""),
                "detail": safe_detail(error),
                "context": public_settings(getattr(error, "context", {})),
            },
        )


def create_result_cache(cache_dir: str | Path | None, namespace: str = "default") -> ResultCache:
    """Create a file-backed cache when `cache_dir` is supplied, else a no-op cache."""
    if cache_dir is None or not str(cache_dir).strip():
        return NullResultCache()
    return FileResultCache(cache_dir, namespace)
