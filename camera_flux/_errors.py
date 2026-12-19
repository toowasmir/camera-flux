"""Shared low-memory / out-of-memory error detection without importing torch."""

from __future__ import annotations

import ctypes
import re
import sys

_WIN_OOM_CODE_RE = re.compile(r"\b(?:os error|winerror)\s+1455\b")


def _local_win_oom_text() -> str:
    """Return the lowercased localised Windows text for error 1455, or ''."""
    if sys.platform != "win32" or not hasattr(ctypes, "FormatError"):
        return ""
    try:
        text = ctypes.FormatError(1455)
    except OSError:
        return ""
    return text.strip().rstrip(".").strip().lower()


def is_oom_error(exc: BaseException) -> bool:
    """Return True for GPU OOM, CPU MemoryError, allocator OOM, or Windows error 1455."""
    if isinstance(exc, MemoryError):
        return True
    if type(exc).__name__ == "OutOfMemoryError":
        return True
    if isinstance(exc, (OSError, ImportError)) and getattr(exc, "winerror", None) == 1455:
        return True

    msg = str(exc).lower()
    if _WIN_OOM_CODE_RE.search(msg) or "error code: <1455>" in msg:
        return True
    local_oom = _local_win_oom_text()
    if local_oom and local_oom in msg:
        return True

    if isinstance(exc, ImportError) and "paging file" in msg:
        return True
    if isinstance(exc, RuntimeError) or type(exc).__module__.startswith("onnxruntime"):
        return (
            "not enough memory" in msg
            or "out of memory" in msg
            or "paging file" in msg
        )
    if type(exc).__module__ == "cv2" and type(exc).__name__ == "error":
        return "insufficient memory" in msg or "out of memory" in msg
    return False
