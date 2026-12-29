"""Blender discovery and headless FBX export runner."""

from __future__ import annotations

import errno
import json
import logging
import math
import numbers
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

from camera_flux.export._io import cleanup_temp, create_exclusive_temp, ensure_parent_dir, replace_atomic
from camera_flux.export.bvh import write_bvh
from camera_flux.types import Camera, CameraFluxError, Motion

MIN_BLENDER_VERSION = (4, 5, 0)
_DEFAULT_TIMEOUT_S = 180.0
_VERSION_TIMEOUT_S = 15.0
_VERSION_RE = re.compile(r"Blender\s+(\d+)\.(\d+)(?:\.(\d+))?")
_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "blender" / "export_fbx.py"


def _subprocess_creationflags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return 0


def _format_version(version: tuple[int, int, int]) -> str:
    return f"{version[0]}.{version[1]}.{version[2]}"


def _blender_version(executable: Path) -> tuple[int, int, int] | None:
    """Return ``(major, minor, patch)`` reported by ``executable --version``, or None."""
    try:
        proc = subprocess.run(
            [str(executable), "--version"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_VERSION_TIMEOUT_S,
            check=False,
            creationflags=_subprocess_creationflags(),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None

    if proc.returncode != 0:
        return None

    output = f"{proc.stdout}\n{proc.stderr}"
    match = _VERSION_RE.search(output)
    if match is None:
        return None

    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3)) if match.group(3) is not None else 0
    return (major, minor, patch)


def _standard_blender_paths(platform: str, env: Mapping[str, str], home: Path) -> list[Path]:
    """Return usual Blender executable install paths for ``platform``."""
    paths: list[Path] = []
    if platform == "win32":
        roots = [
            env.get("ProgramFiles"),
            env.get("ProgramFiles(x86)"),
        ]
        for root in roots:
            if not root:
                continue
            foundation = Path(root) / "Blender Foundation"
            if foundation.is_dir():
                paths.extend(foundation.glob("Blender*/blender.exe"))
            steam = Path(root) / "Steam" / "steamapps" / "common" / "Blender" / "blender.exe"
            if steam.is_file():
                paths.append(steam)

        local_app_data = env.get("LOCALAPPDATA")
        if local_app_data:
            foundation = Path(local_app_data) / "Programs" / "Blender Foundation"
            if foundation.is_dir():
                paths.extend(foundation.glob("Blender*/blender.exe"))
    elif platform == "darwin":
        for apps in (Path("/Applications"), home / "Applications"):
            if apps.is_dir():
                paths.extend(apps.glob("Blender*.app/Contents/MacOS/Blender"))
    else:
        for fixed in (Path("/usr/bin/blender"), Path("/usr/local/bin/blender"), Path("/snap/bin/blender")):
            paths.append(fixed)
        for base in (Path("/opt"), Path("/usr/local")):
            if base.is_dir():
                paths.extend(base.glob("blender*/blender"))
    return paths


def _path_blenders(env: Mapping[str, str]) -> list[Path]:
    """Search PATH entries for ``blender`` without Windows' implicit CWD lookup."""
    path_env = env.get("PATH", "")
    if not path_env:
        return []

    cwd = Path.cwd().resolve()
    cwd_key = str(cwd).lower() if sys.platform == "win32" else str(cwd)

    if sys.platform == "win32":
        pathext = env.get("PATHEXT", ".EXE;.CMD;.BAT;.COM")
        exts = [ext for ext in pathext.split(os.pathsep) if ext]
        if not any(ext.lower() == ".exe" for ext in exts):
            exts.insert(0, ".exe")
    else:
        exts = [""]

    found: list[Path] = []
    for raw_entry in path_env.split(os.pathsep):
        entry = raw_entry.strip().strip('"')
        if not entry or entry == ".":
            continue
        dir_path = Path(entry)
        if not dir_path.is_absolute():
            continue
        try:
            resolved_dir = dir_path.resolve()
        except OSError:
            continue
        dir_key = str(resolved_dir).lower() if sys.platform == "win32" else str(resolved_dir)
        if dir_key == cwd_key:
            continue
        for ext in exts:
            candidate = resolved_dir / f"blender{ext}"
            if candidate.is_file() and (sys.platform == "win32" or os.access(candidate, os.X_OK)):
                found.append(candidate)
    return found


def find_blender(explicit: Path | None = None) -> Path | None:
    """Locate Blender 4.5 or newer.

    Search order: ``explicit``, ``PATH``, then standard install folders on
    Windows, macOS, and Linux. Returns the newest version >= 4.5, or ``None``.
    Raises ``CameraFluxError`` if ``explicit`` is missing, unreadable, or < 4.5.
    """
    if explicit is not None:
        exe = Path(explicit)
        if not exe.is_file():
            raise CameraFluxError(
                f"Blender executable not found: {exe}. Install Blender 4.5 or newer or check the path."
            )
        version = _blender_version(exe)
        if version is None:
            raise CameraFluxError(
                f"Could not determine Blender version from {exe}. Make sure it is a valid Blender 4.5+ executable."
            )
        if version < MIN_BLENDER_VERSION:
            raise CameraFluxError(
                f"Blender {_format_version(version)} at {exe} is too old. Install Blender 4.5 or newer."
            )
        return exe.resolve()

    candidates: list[Path] = []
    candidates.extend(_path_blenders(os.environ))
    candidates.extend(_standard_blender_paths(sys.platform, os.environ, Path.home()))

    seen: set[str] = set()
    best_path: Path | None = None
    best_version: tuple[int, int, int] | None = None

    for candidate in candidates:
        if not candidate.is_file():
            continue
        resolved = candidate.resolve()
        key = str(resolved).lower() if sys.platform == "win32" else str(resolved)
        if key in seen:
            continue
        seen.add(key)

        version = _blender_version(resolved)
        if version is None or version < MIN_BLENDER_VERSION:
            continue
        if best_version is None or version > best_version:
            best_version = version
            best_path = resolved

    return best_path


def _extract_error_tail(stdout: str, stderr: str, max_lines: int = 25) -> str:
    combined = "\n".join(part for part in (stderr.strip(), stdout.strip()) if part)
    if not combined:
        return "(no output from Blender)"
    lines = [line for line in combined.splitlines() if line.strip()]
    if len(lines) > max_lines:
        lines = lines[-max_lines:]
    return "\n".join(lines)


def _iter_scalars(value):
    if hasattr(value, "flat"):
        for item in value.flat:
            yield item
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_scalars(item)
    else:
        yield value


def _require_finite(name: str, value) -> None:
    try:
        finite = all(math.isfinite(float(item)) for item in _iter_scalars(value))
    except (TypeError, ValueError, OverflowError) as exc:
        raise CameraFluxError(
            f"Camera {name} contains a value that is not a finite number. Re-run camera estimation."
        ) from exc
    if not finite:
        raise CameraFluxError(
            f"Camera {name} contains NaN or infinite values. Re-run camera estimation."
        )


def _validate_camera(camera: Camera) -> None:
    _require_finite("intrinsics", camera.intrinsics)
    _require_finite("rotation", camera.rotation)
    _require_finite("position", camera.position)
    if camera.is_moving:
        _require_finite("rotations", camera.rotations)
        _require_finite("positions", camera.positions)
    fx = float(camera.intrinsics[0, 0])
    fy = float(camera.intrinsics[1, 1])
    cx = float(camera.intrinsics[0, 2])
    cy = float(camera.intrinsics[1, 2])
    if fx <= 0.0 or fy <= 0.0 or cx <= 0.0 or cy <= 0.0:
        raise CameraFluxError(
            f"Camera intrinsics must have positive focal lengths and principal point (got fx={fx}, fy={fy}, cx={cx}, cy={cy})."
        )


def _validate_moving_camera(camera: Camera, motion: Motion) -> None:
    if not camera.is_moving:
        return
    frames = len(motion.rotations)
    n_rot = len(camera.rotations)
    n_pos = len(camera.positions)
    if n_rot != frames or n_pos != frames:
        raise CameraFluxError(
            f"Moving camera has {n_rot} rotations and {n_pos} positions, but the motion has "
            f"{frames} frames. Pass one camera pose per motion frame."
        )


def validate_blender_exe(blender: Path) -> Path:
    """Validate that ``blender`` exists and return it as a ``Path``."""
    blender_exe = Path(blender)
    if not blender_exe.is_file():
        raise CameraFluxError(
            f"Blender executable not found: {blender_exe}. Install Blender 4.5 or newer."
        )
    return blender_exe


def write_job_json(job_path: Path, job: dict) -> None:
    """Write a Blender job JSON file with clear disk-full / permission errors."""
    try:
        text = json.dumps(job, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise CameraFluxError(
            f"Could not write Blender job file {job_path}: it contains values that are not valid finite JSON numbers."
        ) from exc
    try:
        job_path.write_text(text, encoding="utf-8")
    except OSError as exc:
        if exc.errno == errno.ENOSPC or getattr(exc, "winerror", None) == 112:
            raise CameraFluxError(
                f"Disk is full while writing Blender job file in {job_path.parent}. "
                "Free up disk space and try again."
            ) from exc
        raise CameraFluxError(
            f"Could not write Blender job file {job_path}: {exc}. "
            "Check free disk space and permissions."
        ) from exc


def run_blender(
    blender: Path,
    script: Path,
    job_path: Path,
    *,
    sentinel_path: Path | None = None,
    output_path: Path | None = None,
    timeout_s: float = _DEFAULT_TIMEOUT_S,
    extra_flags: tuple[str, ...] = (),
    label: str = "Blender operation",
) -> subprocess.CompletedProcess[str]:
    """Run ``script`` inside Blender in background mode with strict failure detection."""
    blender_exe = validate_blender_exe(blender)
    if not script.is_file():
        raise CameraFluxError(f"Blender script not found: {script}.")

    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"

    cmd = [
        str(blender_exe),
        "--background",
        "--factory-startup",
        "--offline-mode",
        *extra_flags,
        "--python-exit-code",
        "1",
        "--python",
        str(script),
        "--",
        str(job_path),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=timeout_s,
            check=False,
            creationflags=_subprocess_creationflags(),
        )
    except subprocess.TimeoutExpired as exc:
        raise CameraFluxError(
            f"{label} timed out after {timeout_s:.0f} seconds."
        ) from exc
    except OSError as exc:
        raise CameraFluxError(
            f"Could not start Blender at {blender_exe}: {exc}."
        ) from exc

    ok_marker = (
        True
        if sentinel_path is None
        else (sentinel_path.is_file() and sentinel_path.read_text(encoding="utf-8").strip() == "OK")
    )
    out_ok = (
        True
        if output_path is None
        else (output_path.is_file() and output_path.stat().st_size > 0)
    )
    if proc.returncode != 0 or not ok_marker or not out_ok:
        combined_err = f"{proc.stderr}\n{proc.stdout}"
        logging.getLogger(__name__).debug("%s failed (exit %s):\n%s", label, proc.returncode, combined_err)
        for line in combined_err.splitlines():
            if line.startswith("CAMERA_FLUX_ERROR:"):
                clean = line.split(":", 1)[1].strip()
                if clean:
                    raise CameraFluxError(clean)
        detail = _extract_error_tail(proc.stdout, proc.stderr)
        raise CameraFluxError(
            f"{label} failed (exit code {proc.returncode}):\n{detail}"
        )
    return proc


def _validate_simplify(value: object) -> float:
    """Validate the optional FBX keyframe-reduction amount in [0, 1]."""
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise CameraFluxError("simplify must be a number from 0.0 to 1.0.")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise CameraFluxError("simplify must be a finite number from 0.0 to 1.0.") from None
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise CameraFluxError(f"simplify must be a number from 0.0 to 1.0 (got {value!r}).")
    return number


def write_fbx(
    motion: Motion,
    camera: Camera,
    path: Path,
    blender: Path,
    simplify: float = 0.0,
) -> None:
    """Export ``motion`` and ``camera`` (static or moving) to an FBX file via Blender subprocess.

    ``simplify`` (0.0 to 1.0) optionally reduces the exported keyframes with
    error-bounded Douglas-Peucker decimation. Default ``0.0`` keeps 0.6.0 behavior.
    """
    simplify_value = _validate_simplify(simplify)
    out_path = Path(path)
    blender_exe = validate_blender_exe(blender)
    if not _SCRIPT_PATH.is_file():
        raise CameraFluxError(f"Blender export script not found: {_SCRIPT_PATH}.")
    _validate_camera(camera)
    _validate_moving_camera(camera, motion)
    try:
        motion_fps = float(motion.fps)
    except (TypeError, ValueError, OverflowError) as exc:
        raise CameraFluxError("Motion fps must be a positive finite number.") from exc
    if not math.isfinite(motion_fps) or motion_fps <= 0.0:
        raise CameraFluxError(
            f"Motion fps must be a positive finite number (got {motion.fps!r})."
        )

    ensure_parent_dir(out_path)
    tmp_fbx: Path | None = create_exclusive_temp(out_path, suffix=".fbx")

    try:
        with tempfile.TemporaryDirectory(prefix="camera_flux_fbx_") as work_str:
            work_dir = Path(work_str)
            bvh_path = work_dir / "motion.bvh"
            job_path = work_dir / "job.json"
            sentinel_path = work_dir / "ok.txt"

            write_bvh(motion, bvh_path)

            camera_cfg: dict = {
                "intrinsics": [[float(v) for v in row] for row in camera.intrinsics],
                "rotation": [[float(v) for v in row] for row in camera.rotation],
                "position": [float(v) for v in camera.position],
                "moving": bool(camera.is_moving),
            }
            if camera.is_moving:
                camera_cfg["rotations"] = [
                    [[float(v) for v in row] for row in rotation] for rotation in camera.rotations
                ]
                camera_cfg["positions"] = [
                    [float(v) for v in position] for position in camera.positions
                ]
            job = {
                "bvh_path": str(bvh_path),
                "fbx_path": str(tmp_fbx),
                "sentinel_path": str(sentinel_path),
                "fps": motion_fps,
                "frame_count": int(len(motion.rotations)),
                "simplify": simplify_value,
                "camera": camera_cfg,
            }
            write_job_json(job_path, job)
            run_blender(
                blender_exe,
                _SCRIPT_PATH,
                job_path,
                sentinel_path=sentinel_path,
                output_path=tmp_fbx,
                timeout_s=_DEFAULT_TIMEOUT_S,
                label="Blender FBX export",
            )

            replace_atomic(tmp_fbx, out_path)
            tmp_fbx = None
    finally:
        cleanup_temp(tmp_fbx)
