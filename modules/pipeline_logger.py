"""Logging utilities for the ASMR dubbing pipeline.

Provides:
- PipelineTee: duplicate stdout writes to both the original stream and a log file.
- print_progress: structured progress reporting for the Electron frontend.
"""

from contextlib import contextmanager
import io
import json
import sys
import threading

from .storage import StorageError


class PipelineTee(io.TextIOBase):
    """Duplicate writes to both an original stream and a log file.

    Usage:
        log_fp = open("pipeline.log", "w")
        sys.stdout = PipelineTee(sys.stdout, log_fp)
        # ... all prints go to both stdout and the log file ...
        sys.stdout = sys.stdout.close()
    """

    def __init__(self, original, log_file):
        self._original = original
        self._log = log_file
        self._original_available = True
        self._write_lock = threading.RLock()

    def write(self, data):
        # TextIOWrapper is not safe for concurrent writes. Audio build stages
        # log from worker threads, so serialize both destinations to prevent
        # buffer corruption and invalid UTF-8 reaching the desktop pipe.
        with self._write_lock:
            try:
                self._log.write(data)
            except (OSError, ValueError, StorageError):
                # Do not permanently disable _log on transient DB locks;
                # buffered log entries can flush on subsequent writes/close.
                pass
            if self._original_available:
                try:
                    self._original.write(data)
                except (OSError, ValueError):
                    # The desktop host owns this pipe and may stop reading it. A
                    # failed UI transport must not fail the audio pipeline.
                    self._original_available = False
        return len(data)

    def flush(self):
        with self._write_lock:
            try:
                self._log.flush()
            except (OSError, ValueError, StorageError):
                pass
            if self._original_available:
                try:
                    self._original.flush()
                except (OSError, ValueError):
                    self._original_available = False

    def close(self):
        """Restore the original stream and close the log file."""
        with self._write_lock:
            try:
                self._log.close()
            except (OSError, ValueError, StorageError):
                pass
        return self._original


# ---- Structured progress reporting ----
# Uses a unique prefix so the Electron host can detect and forward as IPC events.
_PROGRESS_LOCK = threading.Lock()


def print_progress(stage: str, label: str, current: int, total: int):
    """Print a machine-readable progress line for the Electron frontend.

    The [PROGRESS] prefix is detected in electron/main.js and forwarded
    as a structured IPC event, while being filtered from the log display.

    Args:
        stage: Short identifier for the pipeline stage (e.g. "parsing", "tts").
        label: Human-readable label shown in the UI (e.g. "正在生成翻译片段").
        current: Current progress count.
        total: Total expected count.
    """
    msg = json.dumps({
        "stage": stage,
        "label": label,
        "current": current,
        "total": total,
    }, ensure_ascii=False)
    with _PROGRESS_LOCK:
        print(f"[PROGRESS]{msg}")
        sys.stdout.flush()


_STDOUT_ROUTER_LOCK = threading.RLock()
_ACTIVE_SESSIONS: dict[int, tuple[int, PipelineTee]] = {}
_ORIGINAL_STDOUT = None
_ROUTER_INSTANCE = None


class _RoutingStdout(io.TextIOBase):
    """Thread-aware stdout proxy supporting concurrent pipeline runs."""

    def _target(self):
        tid = threading.get_ident()
        with _STDOUT_ROUTER_LOCK:
            entry = _ACTIVE_SESSIONS.get(tid)
            if entry is not None:
                return entry[1]
            if len(_ACTIVE_SESSIONS) == 1:
                return next(iter(_ACTIVE_SESSIONS.values()))[1]
            return _ORIGINAL_STDOUT

    def write(self, data):
        target = self._target()
        if target is None:
            return len(data)
        return target.write(data)

    def flush(self):
        target = self._target()
        if target is not None:
            target.flush()

    @property
    def encoding(self):
        base = _ORIGINAL_STDOUT
        return getattr(base, "encoding", "utf-8")


@contextmanager
def capture_pipeline_stdout(log_file):
    """Route current-thread (and worker fallback) stdout writes to ``log_file`` safely."""
    global _ORIGINAL_STDOUT, _ROUTER_INSTANCE
    tid = threading.get_ident()
    with _STDOUT_ROUTER_LOCK:
        if not _ACTIVE_SESSIONS:
            _ORIGINAL_STDOUT = sys.stdout
            _ROUTER_INSTANCE = _RoutingStdout()
            sys.stdout = _ROUTER_INSTANCE
        base = _ORIGINAL_STDOUT
        tee = PipelineTee(base, log_file)
        _ACTIVE_SESSIONS[tid] = (tid, tee)
    try:
        yield tee
    finally:
        with _STDOUT_ROUTER_LOCK:
            _ACTIVE_SESSIONS.pop(tid, None)
            tee.close()
            if not _ACTIVE_SESSIONS and _ORIGINAL_STDOUT is not None:
                if sys.stdout is _ROUTER_INSTANCE:
                    sys.stdout = _ORIGINAL_STDOUT
                _ORIGINAL_STDOUT = None
                _ROUTER_INSTANCE = None
