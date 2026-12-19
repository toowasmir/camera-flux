"""Atomic file-writing helpers that fail fast without tempfile retry hangs."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

from camera_flux.types import CameraFluxError

_WINDOWS_SHARE_OR_ACCESS_ERRORS = {5, 32, 33}


def unique_temp_path(target: Path, suffix: str = ".tmp") -> Path:
    """Return a unique temporary path in ``target.parent`` without touching disk."""
    return target.parent / f".{target.name}.{uuid.uuid4().hex}{suffix}"


def write_error(target: Path, exc: OSError) -> CameraFluxError:
    """Convert an expected filesystem write error into an actionable ``CameraFluxError``."""
    try:
        is_dir = target.is_dir()
    except OSError:
        is_dir = False

    if is_dir or isinstance(exc, IsADirectoryError):
        return CameraFluxError(
            f"Cannot write {target}: the path is a folder. Choose a file path instead."
        )

    if isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in _WINDOWS_SHARE_OR_ACCESS_ERRORS:
        return CameraFluxError(
            f"Cannot write {target}: access denied ({exc}). "
            "Close any program that uses this file, remove read-only protection, or check the folder permissions."
        )

    return CameraFluxError(
        f"Cannot write {target}: {exc}. "
        "Check that the folder exists and is writable, and close any program that uses this file."
    )


def ensure_parent_dir(target: Path) -> None:
    """Ensure ``target.parent`` exists and ``target`` is not an existing folder."""
    try:
        if target.is_dir():
            raise CameraFluxError(
                f"Cannot write {target}: the path is a folder. Choose a file path instead."
            )
        target.parent.mkdir(parents=True, exist_ok=True)
    except CameraFluxError:
        raise
    except OSError as exc:
        raise write_error(target, exc) from exc


def create_exclusive_temp(target: Path, suffix: str = ".tmp") -> Path:
    """Create a unique empty temp file in ``target.parent`` using exclusive ``'x'`` mode.

    Avoids ``tempfile.mkstemp`` / ``NamedTemporaryFile``, which retry almost
    endlessly on Windows when an ACL denies write access.
    """
    tmp_path = unique_temp_path(target, suffix=suffix)
    try:
        with open(tmp_path, "xb"):
            pass
    except OSError as exc:
        raise write_error(target, exc) from exc
    return tmp_path


def replace_atomic(tmp_path: Path, target: Path) -> None:
    """Atomically replace ``target`` with ``tmp_path``, raising ``CameraFluxError`` on failure."""
    try:
        os.replace(tmp_path, target)
    except OSError as exc:
        raise write_error(target, exc) from exc


def cleanup_temp(tmp_path: Path | None) -> None:
    """Best-effort removal of a temporary file without masking an active exception."""
    if tmp_path is None:
        return
    try:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
    except OSError:
        pass


def atomic_write_text(target: Path, content: str, *, encoding: str) -> None:
    """Write ``content`` to ``target`` atomically using exclusive temp creation."""
    out_path = Path(target)
    ensure_parent_dir(out_path)
    tmp_path = unique_temp_path(out_path, suffix=".tmp")
    created = False
    try:
        with open(tmp_path, "x", encoding=encoding, newline="\n") as fh:
            created = True
            fh.write(content)
        replace_atomic(tmp_path, out_path)
        created = False
    except CameraFluxError:
        raise
    except OSError as exc:
        raise write_error(out_path, exc) from exc
    finally:
        if created:
            cleanup_temp(tmp_path)
