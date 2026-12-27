"""File names, the video probe and clean-up of leftovers for the window server."""

from __future__ import annotations

import json
import math
import re
import shutil
import tempfile
from pathlib import Path

from camera_flux.ui._system import LOCK_FILENAME

REPO_ROOT = Path(__file__).resolve().parents[2]
_WINDOWS_RESERVED = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


_INVALID_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_BLENDER_SCRIPT_NAME_RE = re.compile(r"^camera_flux_open_[A-Za-z0-9_]+\.py$")
def sanitize_filename(raw_name: str, *, default: str = "video.mp4", max_stem_len: int = 120) -> str:
    """Turn a browser-supplied file name into a safe Windows/POSIX file name.

    Preserves Unicode letters (including Turkish ş, ğ, İ, ı, ö, ü, ç) and spaces,
    while stripping directory parts, leading/trailing dots and spaces, reserved
    Windows names, control characters, and excessive length.
    """
    name = (raw_name or "").replace("\\", "/").rsplit("/", 1)[-1]
    name = _INVALID_CHARS_RE.sub("_", name).strip(". \t\r\n")
    if not name or name in (".", ".."):
        return default

    stem, dot, ext = name.rpartition(".")
    if not dot:
        stem, ext = name, ""
    stem = stem.strip(". \t\r\n")
    ext = ext.strip(". \t\r\n")
    if not stem:
        stem = Path(default).stem
    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"_{stem}"
    if len(stem) > max_stem_len:
        stem = stem[:max_stem_len].rstrip(". ")
    if not stem:
        stem = Path(default).stem
    if ext:
        if len(ext) > 16:
            ext = ext[:16]
        return f"{stem}.{ext}"
    return stem


def unique_output_dir(output_root: Path, video_name: str) -> Path:
    """Return ``output/<stem>``, adding `` (2)``, `` (3)``, ... if it already exists."""
    safe = sanitize_filename(video_name)
    stem = Path(safe).stem.strip(". ") or "video"
    if stem.upper() in _WINDOWS_RESERVED:
        stem = f"_{stem}"
    candidate = output_root / stem
    if not candidate.exists():
        return candidate
    idx = 2
    while True:
        candidate = output_root / f"{stem} ({idx})"
        if not candidate.exists():
            return candidate
        idx += 1


def _probe_uploaded_video(path: Path) -> tuple[int, int, float, int, float]:
    """Return ``(width, height, fps, frame_count, duration)`` or raise ``ValueError``."""
    import cv2

    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if not cap.isOpened():
            raise ValueError("The uploaded file could not be opened as a video.")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        if not cap.grab():
            raise ValueError("The uploaded video contains no readable frames.")
        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        count_raw = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = int(round(count_raw)) if math.isfinite(count_raw) and count_raw > 0 else 0
        if frames == 0:
            frames = 1
            while cap.grab():
                frames += 1
        duration = frames / fps if fps > 0.0 else 0.0
        return width, height, fps, frames, duration
    finally:
        cap.release()


def _is_within(path: Path, root: Path) -> bool:
    """Return True if ``path`` resolves strictly inside ``root``."""
    try:
        resolved = path.resolve()
        root_resolved = root.resolve()
        resolved.relative_to(root_resolved)
        return resolved != root_resolved
    except (OSError, ValueError):
        return False


def _cleanup_job_leftovers(job_dir: Path | None, *, output_root: Path | None = None) -> None:
    """Remove temporary ``.work-*``, ``.mask.*.tmp.mp4``, and ``.preview.*.tmp.mp4`` files."""
    if job_dir is None or not job_dir.is_dir():
        return
    if output_root is not None and not _is_within(job_dir, output_root):
        return
    try:
        for entry in list(job_dir.iterdir()):
            if not _is_within(entry, job_dir):
                continue
            if entry.is_dir() and entry.name.startswith(".work-"):
                shutil.rmtree(entry, ignore_errors=True)
            elif entry.is_file() and entry.name.startswith(".mask.") and entry.name.endswith(".tmp.mp4"):
                entry.unlink(missing_ok=True)
        prev_dir = job_dir / ".preview"
        if prev_dir.is_dir() and _is_within(prev_dir, job_dir):
            for entry in list(prev_dir.iterdir()):
                if not _is_within(entry, prev_dir):
                    continue
                if entry.is_file() and entry.name.startswith(".preview.") and entry.name.endswith(".tmp.mp4"):
                    entry.unlink(missing_ok=True)
    except OSError:
        pass


def _cleanup_stale_blender_scripts(scripts: object) -> None:
    if not isinstance(scripts, list):
        return
    sys_temp = Path(tempfile.gettempdir())
    for raw in scripts:
        if not isinstance(raw, str):
            continue
        sp = Path(raw)
        if not _BLENDER_SCRIPT_NAME_RE.match(sp.name):
            continue
        try:
            if sp.resolve().parent != sys_temp.resolve():
                continue
        except OSError:
            continue
        try:
            sp.unlink(missing_ok=True)
        except OSError:
            pass


def _cleanup_from_lock_data(output_root: Path, data: dict[str, object]) -> None:
    stale_temp = data.get("temp_dir")
    if isinstance(stale_temp, str):
        p = Path(stale_temp)
        if p.name.startswith(".ui-") and _is_within(p, output_root):
            shutil.rmtree(p, ignore_errors=True)
    stale_job_dir = data.get("job_dir")
    if isinstance(stale_job_dir, str):
        _cleanup_job_leftovers(Path(stale_job_dir), output_root=output_root)
    _cleanup_stale_blender_scripts(data.get("blender_scripts"))


def _cleanup_stale_ui_dirs(output_root: Path, *, exclude: Path | None = None) -> None:
    if not output_root.is_dir():
        return
    exclude_resolved = exclude.resolve() if exclude is not None else None
    for entry in output_root.iterdir():
        if not (entry.is_dir() and entry.name.startswith(".ui-")):
            continue
        if exclude_resolved is not None:
            try:
                if entry.resolve() == exclude_resolved:
                    continue
            except OSError:
                continue
        shutil.rmtree(entry, ignore_errors=True)


def _read_lock_file(output_root: Path) -> dict[str, object] | None:
    lock_path = output_root / LOCK_FILENAME
    if not lock_path.is_file():
        return None
    try:
        data = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None
