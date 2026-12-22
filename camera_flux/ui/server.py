"""Localhost-only HTTP server behind ``camera_flux/ui/static/``.

Standard library only at import time (``cv2`` and ``camera_flux.retarget`` are
imported lazily inside functions). Listens on ``127.0.0.1`` with an ephemeral
port, enforces exact ``Host`` and ``Origin`` checks, exchanges a one-time start
key for an ``HttpOnly; SameSite=Strict`` cookie scoped to the port, enforces a
single running instance per output folder via ``output/.ui.lock``, and runs
``main.py`` as a supervised child process inside a Windows Job Object.
"""

from __future__ import annotations

import atexit
import collections
import glob
import http.client
import http.server
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from camera_flux.ui import _ai
from camera_flux.ui._files import (
    _WINDOWS_RESERVED,
    _cleanup_from_lock_data,
    _cleanup_job_leftovers,
    _cleanup_stale_ui_dirs,
    _is_within,
    _probe_uploaded_video,
    _read_lock_file,
    sanitize_filename,
    unique_output_dir,
)
from camera_flux.ui._system import (
    GUARD_FILENAME,
    LOCK_FILENAME,
    InstanceLock,
    _pid_alive,
    _restrict_file_to_current_user,
    _WinJob,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
REPO_ROOT = Path(__file__).resolve().parents[2]
IDLE_TIMEOUT_S = 600.0
CANCEL_GRACE_S = 10.0
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_MAX_DRAIN_BYTES = 16 * 1024**3
_DRAIN_TIMEOUT_S = 120.0
_DRAIN_STALL_S = 5.0
_SHEET_NAME_RE = re.compile(r"^sheet_\d+\.jpg$")
_MAX_REQUEST_CHARS = 2000
_CAMERA_CHOICES = ("auto", "still", "moving")
_STDERR_TAIL_LINES = 40
_ALLOWED_CHARACTER_EXTS = {".fbx", ".glb", ".vrm", ".blend"}


class InstanceAlreadyRunningError(RuntimeError):
    """Raised when another live camera-flux interface already owns the output folder."""

STATIC_FILES: dict[str, tuple[str, str]] = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/index.html": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/api.js": ("api.js", "text/javascript; charset=utf-8"),
    "/figure.js": ("figure.js", "text/javascript; charset=utf-8"),
    "/picture.js": ("picture.js", "text/javascript; charset=utf-8"),
    "/strings.js": ("strings.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/idle.json": ("idle.json", "application/json; charset=utf-8"),
}

_CSP = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self'; "
    "img-src 'self' blob:; "
    "media-src 'self' blob:; "
    "connect-src 'self'; "
    "font-src 'self'; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


def _request_one_time_key(port: int, secret: str) -> str | None:
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
        conn.request(
            "POST",
            "/api/internal/open-key",
            body=b"{}",
            headers={
                "Host": f"127.0.0.1:{port}",
                "Content-Type": "application/json",
                "X-Lock-Secret": secret,
            },
        )
        resp = conn.getresponse()
        raw = resp.read()
        if resp.status != 200:
            return None
        data = json.loads(raw.decode("utf-8"))
        key = data.get("key")
        return key if isinstance(key, str) and key else None
    except (OSError, http.client.HTTPException, json.JSONDecodeError, UnicodeDecodeError):
        return None
    finally:
        if conn is not None:
            conn.close()


def wait_for_existing_instance(output_root: Path | None = None, *, timeout_s: float = 5.0) -> str | None:
    """Wait briefly for the lock-holding instance to publish its lock and return a one-time URL."""
    root = Path(output_root) if output_root is not None else REPO_ROOT / "output"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        data = _read_lock_file(root)
        if data is not None:
            pid = data.get("pid")
            port = data.get("port")
            secret = data.get("secret")
            if isinstance(pid, int) and isinstance(port, int) and isinstance(secret, str) and _pid_alive(pid):
                new_key = _request_one_time_key(port, secret)
                if new_key:
                    return f"http://127.0.0.1:{port}/?key={new_key}"
        time.sleep(0.05)
    return None


def try_existing_instance(output_root: Path | None = None) -> str | None:
    """Return a fresh one-time URL if a live instance owns ``output_root``.

    Uses the OS guard lock so stale locks cannot race with a starting server.
    """
    root = Path(output_root) if output_root is not None else REPO_ROOT / "output"
    lock = InstanceLock(root)
    if not lock.try_acquire():
        return wait_for_existing_instance(root)
    try:
        data = _read_lock_file(root)
        if data is not None:
            _cleanup_from_lock_data(root, data)
            try:
                (root / LOCK_FILENAME).unlink(missing_ok=True)
            except OSError:
                pass
        return None
    finally:
        lock.release()


def _ntsc_fps_pair(fps: float) -> tuple[int, float]:
    for nominal in (24, 30, 60):
        ntsc = nominal * 1000.0 / 1001.0
        if abs(fps - ntsc) / ntsc < 0.0005:
            return nominal, 1.001
    rounded = max(1, round(fps))
    if abs(fps - rounded) < 1e-3:
        return rounded, 1.0
    return rounded, rounded / fps


def _parse_range_header(header: str | None, total_size: int) -> tuple[int, int] | None | str:
    if not header:
        return None
    if "," in header:
        return "invalid"
    match = _RANGE_RE.match(header.strip())
    if match is None or total_size <= 0:
        return "invalid"
    start_str, end_str = match.groups()
    if not start_str and not end_str:
        return "invalid"
    if not start_str:
        suffix = int(end_str)
        if suffix <= 0:
            return "invalid"
        start = max(0, total_size - suffix)
        return (start, total_size - 1)
    start = int(start_str)
    if start >= total_size:
        return "invalid"
    end = int(end_str) if end_str else total_size - 1
    if end < start:
        return "invalid"
    end = min(end, total_size - 1)
    return (start, end)


@dataclass
class UploadedVideo:
    id: str
    name: str
    path: Path
    width: int
    height: int
    fps: float
    frames: int
    duration: float

    def to_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "frames": self.frames,
            "duration": self.duration,
        }


@dataclass
class JobState:
    state: str = "running"  # running | done | failed | cancelled
    stage: int = 1
    done: int = 0
    total: int = 0
    stage_started_at: float = 0.0
    seconds: list[float | None] = field(default_factory=lambda: [None, None, None, None, None])
    frames: int = 0
    files: list[dict[str, object]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: str | None = None
    blender: bool = False
    character: dict[str, object] | None = None
    output_dir: Path | None = None
    fps: float = 30.0
    cancel_requested: bool = False
    request: str = ""
    consent: dict[str, object] | None = None
    sheets: list[str] = field(default_factory=list)
    understood: dict[str, object] | None = None
    filled: list[list[float]] = field(default_factory=list)
    edited_frames: int | None = None
    quality: float | None = None
    asking: bool = False  # the pictures are sent and the answer is awaited

    def to_dict(self, now: float) -> dict[str, object]:
        elapsed = max(0.0, now - self.stage_started_at) if self.state == "running" else 0.0
        data: dict[str, object] = {
            "state": self.state,
            "stage": self.stage,
            "done": self.done,
            "total": self.total,
            "elapsed": elapsed,
            "seconds": list(self.seconds),
            "frames": self.frames,
            "files": [dict(f) for f in self.files],
            "warnings": list(self.warnings),
            "error": self.error,
            "blender": self.blender,
        }
        if self.character is not None:
            data["character"] = dict(self.character)
        for name in ("consent", "asking", "understood", "filled", "quality"):
            value = getattr(self, name)
            if value or value == 0 and name == "quality":
                data[name] = value
        return data


class AppState:
    """Thread-safe controller owning uploads, setup info, lock file, and active jobs."""

    def __init__(
        self,
        *,
        repo_root: Path = REPO_ROOT,
        output_root: Path | None = None,
        weights_dir: Path | None = None,
        child_cmd_builder: Callable[..., list[str]] | None = None,
        character_cmd_builder: Callable[..., list[str]] | None = None,
        video_prober: Callable[[Path], tuple[int, int, float, int, float]] | None = None,
        blender_finder: Callable[[], Path | None] | None = None,
        idle_timeout_s: float = IDLE_TIMEOUT_S,
        cancel_grace_s: float = CANCEL_GRACE_S,
        clock: Callable[[], float] = time.monotonic,
        instance_lock: InstanceLock | None = None,
    ) -> None:
        self.repo_root = Path(repo_root)
        self.output_root = Path(output_root) if output_root is not None else self.repo_root / "output"
        self.weights_dir = Path(weights_dir) if weights_dir is not None else self.repo_root / "weights"
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.lock_path = self.output_root / LOCK_FILENAME
        self._clock = clock
        self.idle_timeout_s = idle_timeout_s
        self.cancel_grace_s = cancel_grace_s
        self._child_cmd_builder = child_cmd_builder
        self._character_cmd_builder = character_cmd_builder or _default_character_cmd
        self._video_prober = video_prober or _probe_uploaded_video
        self._blender_finder = blender_finder

        # Atomically claim the exclusive OS guard lock BEFORE any clean-up.
        self._instance_lock = instance_lock if instance_lock is not None else InstanceLock(self.output_root)
        if not self._instance_lock.try_acquire():
            raise InstanceAlreadyRunningError(
                f"Another camera-flux interface is already running for {self.output_root}."
            )

        stale_data = _read_lock_file(self.output_root)
        if stale_data is not None:
            _cleanup_from_lock_data(self.output_root, stale_data)
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass
        _cleanup_stale_ui_dirs(self.output_root)

        self.temp_dir = Path(tempfile.mkdtemp(prefix=".ui-", dir=self.output_root))
        self.initial_key = secrets.token_urlsafe(32)
        self.lock_secret = secrets.token_urlsafe(32)
        self.cookie_token = secrets.token_urlsafe(32)
        self.port: int = 0
        self.cookie_name: str = "cf_session"

        self._lock = threading.Lock()
        self.ai = _ai.AiSetup(self.output_root)
        self._one_time_keys: set[str] = {self.initial_key}
        self._last_activity = self._clock()
        self._uploads: dict[str, UploadedVideo] = {}
        self._current_video: UploadedVideo | None = None
        self._trim: list[float] = [0.0, 0.0]
        self._job: JobState | None = None
        self._last_finished_dir: Path | None = None
        self._last_finished_frames: int = 0
        self._last_finished_fps: float = 30.0
        self._last_finished_edited_frames: int | None = None
        self._char_proc: subprocess.Popen | None = None
        self._char_job: _WinJob | None = None
        self._char_cancelled = False
        self._last_character_path: Path | None = None
        self._last_character_frames = 0
        self._reserved_char_paths: set[Path] = set()
        self._active_job_dir: Path | None = None
        self._blender_scripts: list[tuple[subprocess.Popen, Path]] = []
        self._proc: subprocess.Popen | None = None
        self._win_job: _WinJob | None = None
        self._setup_cache: list[dict[str, object]] = self._compute_setup()
        self._cleaned = False

    def _compute_setup(self) -> list[dict[str, object]]:
        try:
            from camera_flux.models import list_missing_models

            return list_missing_models(self.weights_dir)
        except Exception:
            return []

    def _find_blender(self) -> Path | None:
        if self._blender_finder is not None:
            return self._blender_finder()
        try:
            from camera_flux.export import find_blender

            return find_blender()
        except Exception:
            return None

    def _prune_blender_scripts_locked(self) -> None:
        alive: list[tuple[subprocess.Popen, Path]] = []
        for proc, script_path in self._blender_scripts:
            if proc.poll() is not None:
                try:
                    script_path.unlink(missing_ok=True)
                except OSError:
                    pass
            else:
                alive.append((proc, script_path))
        self._blender_scripts = alive

    def _write_lock_file_locked(self) -> None:
        if not self.port or self._cleaned:
            return
        self._prune_blender_scripts_locked()
        payload = {
            "pid": os.getpid(),
            "port": self.port,
            "secret": self.lock_secret,
            "temp_dir": str(self.temp_dir),
            "job_dir": str(self._active_job_dir) if self._active_job_dir else None,
            "blender_scripts": [str(sp) for _, sp in self._blender_scripts],
        }
        tmp = self.output_root / f"{LOCK_FILENAME}.{os.getpid()}.tmp"
        try:
            tmp.write_text(json.dumps(payload), encoding="utf-8")
            os.replace(tmp, self.lock_path)
            _restrict_file_to_current_user(self.lock_path)
        except OSError:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass

    def bind_port(self, port: int) -> None:
        with self._lock:
            self.port = port
            self.cookie_name = f"cf_session_{port}"
            self._write_lock_file_locked()

    def mint_one_time_key(self) -> str:
        key = secrets.token_urlsafe(32)
        with self._lock:
            self._one_time_keys.add(key)
        return key

    def consume_one_time_key(self, candidate: str) -> bool:
        with self._lock:
            matched: str | None = None
            for existing in self._one_time_keys:
                if secrets.compare_digest(candidate, existing):
                    matched = existing
            if matched is None:
                return False
            self._one_time_keys.discard(matched)
            return True

    def touch(self) -> None:
        with self._lock:
            self._last_activity = self._clock()

    def is_idle_expired(self) -> bool:
        with self._lock:
            if self._job is not None:
                # A question nobody is there to answer must not keep the server alive.
                if self._job.state == "running" and not self._job.consent:
                    return False
                if self._job.character and self._job.character.get("state") == "running":
                    return False
            return (self._clock() - self._last_activity) >= self.idle_timeout_s

    def get_state(self) -> dict[str, object]:
        with self._lock:
            now = self._clock()
            return {
                "setup": list(self._setup_cache),
                "video": self._current_video.to_dict() if self._current_video else None,
                "trim": list(self._trim),
                "job": self._job.to_dict(now) if self._job else None,
            }

    def save_upload(self, raw_name: str, stream, content_length: int) -> UploadedVideo:
        if content_length <= 0:
            raise ValueError("Uploaded file is empty.")
        free = shutil.disk_usage(self.temp_dir).free
        if free < content_length:
            raise OSError(28, f"Not enough free disk space in {self.temp_dir}.")

        safe_name = sanitize_filename(raw_name)
        upload_id = secrets.token_urlsafe(16)
        target = self.temp_dir / f"{upload_id}_{safe_name}"
        remaining = content_length

        try:
            with target.open("wb") as fh:
                while remaining > 0:
                    chunk = stream.read(min(UPLOAD_CHUNK_SIZE, remaining))
                    if not chunk:
                        raise ValueError("Upload was interrupted before finishing.")
                    fh.write(chunk)
                    remaining -= len(chunk)
            width, height, fps, frames, duration = self._video_prober(target)
        except BaseException:
            target.unlink(missing_ok=True)
            raise

        old_paths: list[Path] = []
        upload = UploadedVideo(
            id=upload_id,
            name=safe_name,
            path=target,
            width=width,
            height=height,
            fps=fps,
            frames=frames,
            duration=duration,
        )
        with self._lock:
            job_busy = self._job is not None and self._job.state == "running"
            if not job_busy:
                old_paths = [u.path for u in self._uploads.values()]
                self._uploads.clear()
            self._uploads[upload_id] = upload
            self._current_video = upload
            self._trim = [0.0, duration]

        for old in old_paths:
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass
        return upload

    def _default_child_cmd(
        self,
        upload: UploadedVideo,
        out_dir: Path,
        *,
        start: float,
        duration: float,
        camera: str,
        refiner: str,
        focal_mm: float | None,
        pass_yes: bool,
        fill: bool,
        request: str,
        ai: str | None,
    ) -> list[str]:
        cmd = [
            sys.executable,
            str(self.repo_root / "main.py"),
            str(upload.path),
            "-o",
            str(out_dir),
            "--start",
            str(start),
            "--duration",
            str(duration),
            "--refiner",
            refiner,
            "--progress-json",
            "--preview",
        ]
        cmd.extend(["--camera", camera])
        if not fill:
            cmd.append("--no-fill")
        if ai:
            cmd.extend(["--ai", ai])
            if ai == "local":
                cmd.append(f"--ai-url={_ai.local_address(self.output_root)}")
            if request:
                cmd.append(f"--request={request}")
        if focal_mm is not None:
            cmd.extend(["--focal-mm", str(focal_mm)])
        if pass_yes:
            cmd.append("--yes")
        return cmd

    def start_job(self, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
        with self._lock:
            if self._job is not None and self._job.state == "running":
                return 409, {"error": "A job is already running."}
            if (
                self._job is not None
                and self._job.character is not None
                and self._job.character.get("state") == "running"
            ):
                return 409, {"error": "Wait until the character animation finishes."}

            upload_id = payload.get("id")
            if not isinstance(upload_id, str) or upload_id not in self._uploads:
                return 400, {"error": "Video not found. Please choose a video again."}
            upload = self._uploads[upload_id]

            try:
                start = float(payload.get("start", 0.0))  # type: ignore[arg-type]
                duration = float(payload.get("duration", upload.duration))  # type: ignore[arg-type]
            except (TypeError, ValueError):
                return 400, {"error": "Invalid start or duration value."}
            if not math.isfinite(start) or start < 0.0:
                return 400, {"error": "Start time must be zero or positive."}
            if not math.isfinite(duration) or duration <= 0.0:
                return 400, {"error": "Duration must be positive."}
            if start >= upload.duration:
                return 400, {"error": "Start time is past the end of the video."}

            camera = str(payload.get("camera", "auto"))
            if camera not in _CAMERA_CHOICES:
                return 400, {"error": "Invalid camera option."}
            fill = bool(payload.get("fill", True))
            ai = payload.get("ai") or None
            if ai is not None and not (isinstance(ai, str) and self.ai.status()["providers"].get(ai)):
                return 400, {"error": "Set up the AI first, or choose no AI."}
            request = str(payload.get("request") or "").replace("\0", "").strip() if ai else ""
            if len(request) > _MAX_REQUEST_CHARS:
                return 400, {"error": f"Please use at most {_MAX_REQUEST_CHARS} characters."}
            refiner = str(payload.get("refiner", "guided"))
            if refiner not in ("guided", "vitmatte"):
                return 400, {"error": "Invalid edge refiner option."}

            raw_focal = payload.get("focal_mm")
            focal_mm: float | None = None
            if raw_focal is not None and raw_focal != "":
                try:
                    focal_mm = float(raw_focal)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    return 400, {"error": "Invalid focal length."}
                if not math.isfinite(focal_mm) or focal_mm <= 0.0:
                    return 400, {"error": "Focal length must be positive."}

            accept_licences = bool(payload.get("accept_licences", False))
            needed_missing = [
                m
                for m in self._setup_cache
                if (not m.get("optional") or refiner == "vitmatte") and (fill or not m.get("fill"))
            ]
            if needed_missing and not accept_licences:
                return (
                    409,
                    {"error": "Please accept the model licences before downloading the models."},
                )
            # Only pass --yes when THIS request explicitly accepted the licences.
            pass_yes = accept_licences

            out_dir = unique_output_dir(self.output_root, upload.name)
            builder = self._child_cmd_builder or self._default_child_cmd
            cmd = builder(
                upload,
                out_dir,
                start=start,
                duration=duration,
                camera=camera,
                refiner=refiner,
                focal_mm=focal_mm,
                pass_yes=pass_yes,
                fill=fill,
                request=request,
                ai=ai,
            )

            creationflags = (
                getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if sys.platform == "win32" else 0
            )
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            win_job = _WinJob()
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(self.repo_root),
                    stdin=subprocess.PIPE if ai else subprocess.DEVNULL,  # the answer about sending
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    creationflags=creationflags,
                )
            except OSError as exc:
                win_job.close()
                return 500, {"error": f"Could not start camera-flux: {exc}"}

            win_job.assign(proc)
            now = self._clock()
            initial_stage = 0 if needed_missing else 1
            job = JobState(
                state="running",
                stage=initial_stage,
                stage_started_at=now,
                output_dir=out_dir,
                fps=upload.fps,
                request=request,
            )
            self._job = job
            self._trim = [start, min(upload.duration, start + duration)]
            self._proc = proc
            self._win_job = win_job
            self._active_job_dir = out_dir
            self._last_character_path = None
            self._write_lock_file_locked()

            threading.Thread(
                target=self._supervise_job,
                args=(job, proc, win_job, out_dir),
                daemon=True,
            ).start()
            return 200, job.to_dict(now)

    def _finish_stage_locked(self, job: JobState, stage: int, now: float) -> None:
        if 0 <= stage < 5 and job.seconds[stage] is None:
            job.seconds[stage] = round(max(0.0, now - job.stage_started_at), 2)

    def _supervise_job(
        self,
        job: JobState,
        proc: subprocess.Popen,
        win_job: _WinJob,
        out_dir: Path,
    ) -> None:
        stderr_tail: collections.deque[str] = collections.deque(maxlen=_STDERR_TAIL_LINES)

        def read_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                stripped = line.rstrip("\r\n")
                if stripped:
                    stderr_tail.append(stripped)

        err_thread = threading.Thread(target=read_stderr, daemon=True)
        err_thread.start()

        saw_done = False
        try:
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    stderr_tail.append(line)
                    continue
                if not isinstance(event, dict):
                    continue
                now = self._clock()
                kind = event.get("event")
                with self._lock:
                    if kind in ("stage", "warning", "understood", "filled"):
                        job.asking = False
                    if kind == "stage":
                        next_stage = int(event.get("stage", job.stage))
                        if next_stage != job.stage:
                            self._finish_stage_locked(job, job.stage, now)
                            job.stage = max(0, min(4, next_stage))
                            job.done = 0
                            job.total = 0
                            job.stage_started_at = now
                    elif kind == "progress":
                        prog_stage = int(event.get("stage", job.stage))
                        if prog_stage == job.stage:
                            job.done = int(event.get("done", 0))
                            job.total = int(event.get("total", 0))
                    elif kind == "warning":
                        text = str(event.get("text", "")).strip()
                        if text:
                            job.warnings.append(text)
                    elif kind == "error":
                        text = str(event.get("text", "")).strip()
                        if text:
                            job.error = text
                    elif kind == "consent":
                        names = [n for n in event.get("sheets", []) if isinstance(n, str) and _SHEET_NAME_RE.match(n)]
                        job.sheets = names
                        job.consent = {
                            "id": str(event.get("id", "")),
                            "provider": str(event.get("provider", "")),
                            "label": str(event.get("label", "")),
                            "destination": str(event.get("destination", "")),
                            "sheets": len(names),
                            "request": job.request,
                        }
                    elif kind == "understood":
                        job.understood = {
                            "summary": str(event.get("summary", "")),
                            "notes": [str(n) for n in event.get("notes", [])],
                        }
                    elif kind == "filled":
                        job.filled = [[float(a), float(b)] for a, b in event.get("spans", [])]
                    elif kind == "done":
                        saw_done = True
                        if event.get("edited_frames") is not None:
                            job.edited_frames = int(event["edited_frames"])
                        if event.get("quality") is not None:
                            job.quality = float(event["quality"])
                        self._finish_stage_locked(job, job.stage, now)
                        job.frames = int(event.get("frames", 0))
        finally:
            rc = proc.wait()
            err_thread.join(timeout=2.0)
            win_job.close()
            _cleanup_job_leftovers(out_dir)

        # Always recompute setup (fast size check, no hashing) so missing/damaged weights show up.
        new_setup = self._compute_setup()
        has_blender = False
        if any((out_dir / name).is_file() for name in ("motion.fbx", "motion_edited.fbx")):
            has_blender = self._find_blender() is not None

        files: list[dict[str, object]] = []
        if out_dir.is_dir():
            for entry in sorted(out_dir.iterdir()):
                if entry.is_file() and not entry.name.startswith("."):
                    try:
                        files.append({"name": entry.name, "size": entry.stat().st_size})
                    except OSError:
                        pass

        with self._lock:
            self._setup_cache = new_setup
            if self._proc is proc:
                self._proc = None
                self._win_job = None
            if self._active_job_dir == out_dir:
                self._active_job_dir = None
            now = self._clock()
            job.consent = None
            _close_stdin(proc)
            if job.cancel_requested:
                job.state = "cancelled"
                job.error = None
            elif saw_done and rc == 0:
                self._finish_stage_locked(job, job.stage, now)
                job.state = "done"
                job.files = files
                job.blender = has_blender
                self._last_finished_dir = out_dir
                self._last_finished_frames = job.frames
                self._last_finished_fps = job.fps
                self._last_finished_edited_frames = job.edited_frames
            else:
                self._finish_stage_locked(job, job.stage, now)
                job.state = "failed"
                if not job.error:
                    tail = "\n".join(list(stderr_tail)[-10:]).strip()
                    job.error = tail or f"The process stopped unexpectedly (exit code {rc})."
            self._write_lock_file_locked()

    def answer_consent(self, send: bool, question: object) -> tuple[int, dict[str, object]]:
        """Answer the question with this id; a page that shows another one gets 409."""
        with self._lock:
            job, proc = self._job, self._proc
            if job is None or proc is None or proc.stdin is None or not job.consent:
                return 409, {"error": "That question is no longer open. Nothing was sent."}
            if question != job.consent["id"]:
                return 409, {"error": "That question is no longer open. Nothing was sent."}
            job.consent = None
            job.asking = send
            try:
                proc.stdin.write(f"{'yes' if send else 'no'} {question}\n")
                proc.stdin.flush()
            except (OSError, ValueError):
                return 409, {"error": "camera-flux stopped before it could be answered."}
            return 200, {"ok": True}

    def sheet_path(self, number: str) -> Path | None:
        """The exact picture the running job asks to send, by its number from 1."""
        with self._lock:
            job = self._job
            if job is None or job.output_dir is None or not number.isdigit():
                return None
            index = int(number) - 1
            if not 0 <= index < len(job.sheets):
                return None
            path = job.output_dir / "ai_sheets" / job.sheets[index]
        return path if path.is_file() else None

    def cancel_job(self) -> tuple[int, dict[str, object]]:
        with self._lock:
            job = self._job
            if job is None:
                return 200, {"ok": True}
            if job.character and job.character.get("state") == "running":
                self._char_cancelled = True
                if self._char_proc is not None:
                    _kill_tree(self._char_proc, self._char_job)
                return 200, {"ok": True}
            proc = self._proc
            win_job = self._win_job
            if proc is None or job.state != "running":
                return 200, {"ok": True}
            job.cancel_requested = True
            job.consent = None

        threading.Thread(target=self._stop_process, args=(proc, win_job), daemon=True).start()
        return 200, {"ok": True}

    def _stop_process(self, proc: subprocess.Popen, win_job: _WinJob | None) -> None:
        if proc.poll() is not None:
            return
        try:
            if sys.platform == "win32":
                os.kill(proc.pid, signal.CTRL_BREAK_EVENT)
            else:
                proc.send_signal(signal.SIGINT)
        except OSError:
            pass
        _close_stdin(proc)  # wakes a child that waits for the answer about sending

        try:
            proc.wait(timeout=self.cancel_grace_s)
            return
        except subprocess.TimeoutExpired:
            pass

        if win_job is not None:
            win_job.terminate()
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            pass

    def _reserve_character_output_locked(self, out_dir: Path, safe_name: str) -> Path:
        stem = f"{Path(safe_name).stem or 'character'}_motion"
        clean_stem = stem.strip(". ") or "character_motion"
        if clean_stem.upper() in _WINDOWS_RESERVED:
            clean_stem = f"_{clean_stem}"
        candidate = out_dir / f"{clean_stem}.fbx"
        idx = 2
        while candidate.exists() or candidate in self._reserved_char_paths:
            candidate = out_dir / f"{clean_stem} ({idx}).fbx"
            idx += 1
        self._reserved_char_paths.add(candidate)
        return candidate

    def start_character_retarget(
        self, raw_name: str, stream, content_length: int
    ) -> tuple[int, dict[str, object]]:
        if content_length <= 0:
            return 400, {"error": "Uploaded character file is empty."}

        safe_name = sanitize_filename(raw_name, default="character.fbx")
        ext = Path(safe_name).suffix.lower()
        if ext == ".gltf":
            return (
                400,
                {
                    "error": (
                        "GLTF files need separate texture and buffer files. "
                        "Please export the character as a single .glb file instead."
                    )
                },
            )
        if ext not in _ALLOWED_CHARACTER_EXTS:
            return (
                400,
                {"error": "Unsupported character format. Use .fbx, .glb, .vrm, or .blend."},
            )

        blender = self._find_blender()
        if blender is None:
            return 409, {"error": "Blender 4.5 or newer is required to apply the motion to a character."}

        free = shutil.disk_usage(self.temp_dir).free
        if free < content_length:
            return 507, {"error": f"Not enough free disk space in {self.temp_dir}."}

        # Reserve both running slot and unique output path atomically under self._lock.
        with self._lock:
            job = self._job
            out_dir = self._last_finished_dir
            if job is None or job.state != "done" or out_dir is None or not (out_dir / "motion.bvh").is_file():
                return 409, {"error": "Finish an animation first before applying it to a character."}
            if job.character and job.character.get("state") == "running":
                return 409, {"error": "A character animation is already running."}
            result_path = self._reserve_character_output_locked(out_dir, safe_name)
            prev_character = job.character
            job.character = {
                "state": "running",
                "name": safe_name,
                "file": None,
                "error": None,
                "warnings": [],
            }
            self._char_cancelled = False
            edited = out_dir / "motion_edited.bvh"
            motion_bvh = edited if edited.is_file() else out_dir / "motion.bvh"
            frames = self._last_finished_frames
            if edited.is_file():
                frames = self._last_finished_edited_frames or frames

        upload_id = secrets.token_urlsafe(12)
        char_path = self.temp_dir / f"{upload_id}_{safe_name}"
        remaining = content_length
        try:
            with char_path.open("wb") as fh:
                while remaining > 0:
                    chunk = stream.read(min(UPLOAD_CHUNK_SIZE, remaining))
                    if not chunk:
                        raise ValueError("Upload was interrupted before finishing.")
                    fh.write(chunk)
                    remaining -= len(chunk)
        except OSError as exc:
            char_path.unlink(missing_ok=True)
            with self._lock:
                self._reserved_char_paths.discard(result_path)
                job.character = prev_character
            status = 507 if (exc.errno == 28 or getattr(exc, "winerror", None) == 112) else 500
            return status, {"error": f"Could not save character file: {exc}"}
        except ValueError as exc:
            char_path.unlink(missing_ok=True)
            with self._lock:
                self._reserved_char_paths.discard(result_path)
                job.character = prev_character
            return 400, {"error": str(exc)}

        work = self.temp_dir / f"char-{upload_id}"
        win_job = _WinJob()
        proc: subprocess.Popen | None = None
        problem = ""
        with self._lock:
            if not self._char_cancelled and not self._cleaned:
                try:
                    work.mkdir()
                    proc = subprocess.Popen(
                        self._character_cmd_builder(motion_bvh, char_path, result_path, blender),
                        cwd=str(REPO_ROOT),
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        # Temporary files of a cancelled Blender go away with the folder.
                        env={**os.environ, "TEMP": str(work), "TMP": str(work)},
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    )
                except OSError as exc:
                    problem = f"Could not start Blender: {exc}"
                else:
                    win_job.assign(proc)
                    self._char_proc, self._char_job = proc, win_job
            resp = job.to_dict(self._clock())

        threading.Thread(
            target=self._finish_character,
            args=(job, safe_name, proc, win_job, char_path, result_path, work, prev_character, problem, frames),
            daemon=True,
        ).start()
        return 200, resp

    def _finish_character(
        self,
        job: JobState,
        safe_name: str,
        proc: subprocess.Popen | None,
        win_job: _WinJob,
        char_path: Path,
        result_path: Path,
        work: Path,
        previous: dict[str, object] | None,
        problem: str,
        frames: int,
    ) -> None:
        report: dict[str, object] = {}
        stderr = ""
        if proc is not None:
            stdout, stderr = proc.communicate()
            for line in reversed(stdout.splitlines()):
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    report = parsed
                    break
        win_job.close()
        shutil.rmtree(work, ignore_errors=True)
        for leftover in result_path.parent.glob(f".{glob.escape(result_path.name)}.*"):
            leftover.unlink(missing_ok=True)
        char_path.unlink(missing_ok=True)

        with self._lock:
            self._char_proc = self._char_job = None
            self._reserved_char_paths.discard(result_path)
            if self._char_cancelled:
                job.character = previous
                return
            done = proc is not None and proc.returncode == 0 and result_path.is_file()
            error = None
            if not done:
                error = str(report.get("error") or problem or stderr.strip()[-2000:] or "Blender stopped unexpectedly.")
            job.character = {
                "state": "done" if done else "failed",
                "name": safe_name,
                "file": result_path.name if done else None,
                "error": error,
                "warnings": [str(w) for w in report.get("warnings", []) if str(w).strip()] if done else [],
            }
            if done:
                job.files.append({"name": result_path.name, "size": result_path.stat().st_size, "character": True})
                self._last_character_path = result_path
                self._last_character_frames = frames

    def _launch_blender_with_fbx(self, fbx_path: Path, frames: int, fps: float) -> tuple[int, dict[str, object]]:
        if not fbx_path.is_file():
            return 404, {"error": f"{fbx_path.name} was not found in the output folder."}
        blender = self._find_blender()
        if blender is None:
            return 404, {"error": "Blender 4.5 or newer was not found."}

        fps_int, fps_base = _ntsc_fps_pair(fps)
        script_fd, script_name = tempfile.mkstemp(prefix="camera_flux_open_", suffix=".py")
        script_path = Path(script_name)
        script_body = (
            "import bpy\n"
            "bpy.ops.wm.read_factory_settings(use_empty=True)\n"
            f"bpy.ops.import_scene.fbx(filepath={str(fbx_path)!r})\n"
            "scene = bpy.context.scene\n"
            f"scene.render.fps = {fps_int}\n"
            f"scene.render.fps_base = {fps_base!r}\n"
            "scene.frame_start = 1\n"
            f"scene.frame_end = {max(1, int(frames))}\n"
            "scene.frame_set(1)\n"
        )
        try:
            with os.fdopen(script_fd, "w", encoding="utf-8") as fh:
                fh.write(script_body)
            proc = subprocess.Popen(
                [str(blender), "--python", str(script_path)],
                close_fds=True,
                creationflags=(
                    getattr(subprocess, "DETACHED_PROCESS", 0) if sys.platform == "win32" else 0
                ),
            )
        except OSError as exc:
            script_path.unlink(missing_ok=True)
            return 500, {"error": f"Could not start Blender: {exc}"}

        with self._lock:
            self._blender_scripts.append((proc, script_path))
            self._write_lock_file_locked()
        return 200, {"ok": True}

    def open_result(self, what: str) -> tuple[int, dict[str, object]]:
        if what not in ("folder", "blender", "character"):
            return 400, {"error": "Invalid open request."}
        with self._lock:
            out_dir = self._last_finished_dir
            frames = self._last_finished_frames
            fps = self._last_finished_fps
            char_fbx = self._last_character_path
            edited_frames = self._last_finished_edited_frames
            char_frames = self._last_character_frames

        if out_dir is None or not out_dir.is_dir():
            return 404, {"error": "No finished animation folder is available yet."}

        if what == "folder":
            if sys.platform == "win32" and hasattr(os, "startfile"):
                os.startfile(str(out_dir))  # type: ignore[attr-defined]
                return 200, {"ok": True}
            return 500, {"error": "Opening folders is only supported on Windows."}

        if what == "character":
            if char_fbx is None:
                return 404, {"error": "No character animation file is available yet."}
            return self._launch_blender_with_fbx(char_fbx, char_frames, fps)

        edited = out_dir / "motion_edited.fbx"
        if edited.is_file():
            return self._launch_blender_with_fbx(edited, edited_frames or frames, fps)
        return self._launch_blender_with_fbx(out_dir / "motion.fbx", frames, fps)

    def preview_path(self, name: str) -> Path | None:
        if name not in ("preview.mp4", "preview.json"):
            return None
        with self._lock:
            out_dir = self._last_finished_dir
        if out_dir is None:
            return None
        candidate = out_dir / ".preview" / name
        return candidate if candidate.is_file() else None

    def shutdown(self) -> None:
        with self._lock:
            if self._cleaned:
                return
            self._cleaned = True
            proc = self._proc
            win_job = self._win_job
            job = self._job
            active_dir = self._active_job_dir
            scripts = list(self._blender_scripts)
            if self._char_proc is not None:
                self._char_cancelled = True
                _kill_tree(self._char_proc, self._char_job)
            if job is not None and job.state == "running":
                job.cancel_requested = True

        if proc is not None and proc.poll() is None:
            if win_job is not None:
                win_job.terminate()
            try:
                proc.kill()
            except OSError:
                pass
            try:
                proc.wait(timeout=5.0)
            except subprocess.TimeoutExpired:
                pass
        if win_job is not None:
            win_job.close()
        _cleanup_job_leftovers(active_dir, output_root=self.output_root)
        for bproc, sp in scripts:
            if bproc.poll() is not None:
                try:
                    sp.unlink(missing_ok=True)
                except OSError:
                    pass
        shutil.rmtree(self.temp_dir, ignore_errors=True)
        # Remove the lock file ONLY if its secret matches our own.
        current_lock = _read_lock_file(self.output_root)
        if current_lock is not None and secrets.compare_digest(
            str(current_lock.get("secret", "")), self.lock_secret
        ):
            try:
                self.lock_path.unlink(missing_ok=True)
            except OSError:
                pass
        self._instance_lock.release()


class _CountingStream:
    def __init__(self, inner) -> None:
        self._inner = inner
        self.count = 0

    def read(self, n: int = -1) -> bytes:
        chunk = self._inner.read(n)
        self.count += len(chunk)
        return chunk


def _default_character_cmd(motion_bvh: Path, character: Path, out: Path, blender: Path) -> list[str]:
    return [sys.executable, "-m", "camera_flux.ui._character", *map(str, (motion_bvh, character, out, blender))]


def _close_stdin(proc: subprocess.Popen) -> None:
    if proc.stdin is not None:
        try:
            proc.stdin.close()
        except (OSError, ValueError):
            pass


def _kill_tree(proc: subprocess.Popen, win_job: _WinJob | None) -> None:
    if win_job is not None:
        win_job.terminate()
    try:
        proc.kill()
    except OSError:
        pass


class CameraFluxHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, state: AppState, port: int = 0) -> None:
        self.app_state = state
        super().__init__(("127.0.0.1", port), _Handler)
        self.port = int(self.server_address[1])
        self.app_state.bind_port(self.port)
        self.expected_host = f"127.0.0.1:{self.port}"
        self.expected_origin = f"http://127.0.0.1:{self.port}"
        self.base_url = f"http://127.0.0.1:{self.port}/"
        self.start_url = f"http://127.0.0.1:{self.port}/?key={state.initial_key}"

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError, TimeoutError)):
            return
        super().handle_error(request, client_address)


class _Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return

    @property
    def srv(self) -> CameraFluxHTTPServer:
        return self.server  # type: ignore[return-value]

    def _add_security_headers(self) -> None:
        self.send_header("Content-Security-Policy", _CSP)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")

    def _send_bytes(
        self,
        status: int,
        content_type: str,
        body: bytes,
        *,
        extra_headers: dict[str, str] | None = None,
        close: bool = False,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self._add_security_headers()
        if close:
            self.send_header("Connection", "close")
            self.close_connection = True
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_json(
        self,
        status: int,
        data: dict[str, object],
        *,
        close: bool = False,
    ) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._send_bytes(status, "application/json; charset=utf-8", raw, close=(close or status >= 400))

    def _check_host(self) -> bool:
        host = (self.headers.get("Host") or "").strip().lower()
        return host == self.srv.expected_host.lower()

    def _check_origin(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        return origin.strip().lower() == self.srv.expected_origin.lower()

    def _has_valid_cookie(self) -> bool:
        raw = self.headers.get("Cookie")
        if not raw:
            return False
        target_name = self.srv.app_state.cookie_name
        for part in raw.split(";"):
            name, sep, value = part.partition("=")
            if sep and name.strip() == target_name:
                return secrets.compare_digest(value.strip(), self.srv.app_state.cookie_token)
        return False

    def _drain_body(self, content_length: int) -> None:
        """Read and drop a refused body: answering early resets the connection on Windows."""
        remaining = min(content_length, _MAX_DRAIN_BYTES)
        deadline = time.monotonic() + _DRAIN_TIMEOUT_S
        try:
            self.connection.settimeout(_DRAIN_STALL_S)
            while remaining > 0 and time.monotonic() < deadline:
                chunk = self.rfile.read1(min(UPLOAD_CHUNK_SIZE, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
        except OSError:
            pass

    def _read_json_body(self) -> dict[str, object] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return {}
        try:
            length = int(raw_len)
        except ValueError:
            return None
        if length < 0 or length > 1024 * 1024:
            return None
        if length == 0:
            return {}
        data = self.rfile.read(length)
        if len(data) != length:
            return None
        try:
            parsed = json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None
        return parsed if isinstance(parsed, dict) else None

    def _serve_file_with_range(self, path: Path, content_type: str) -> None:
        total = path.stat().st_size
        parsed_range = _parse_range_header(self.headers.get("Range"), total)
        if parsed_range == "invalid":
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{total}")
            self.send_header("Content-Length", "0")
            self.send_header("Connection", "close")
            self.close_connection = True
            self._add_security_headers()
            self.end_headers()
            return

        if parsed_range is None:
            start, end = 0, total - 1
            self.send_response(200)
        else:
            start, end = parsed_range
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")

        length = max(0, end - start + 1)
        self.send_header("Content-Type", content_type)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(length))
        self._add_security_headers()
        self.end_headers()

        if length == 0:
            return
        with path.open("rb") as fh:
            fh.seek(start)
            remaining = length
            while remaining > 0:
                chunk = fh.read(min(UPLOAD_CHUNK_SIZE, remaining))
                if not chunk:
                    break
                self.wfile.write(chunk)
                remaining -= len(chunk)

    def do_GET(self) -> None:
        if not self._check_host():
            self._send_json(403, {"error": "Forbidden host."})
            return

        parts = urllib.parse.urlsplit(self.path)
        req_path = parts.path
        query = urllib.parse.parse_qs(parts.query)

        # Start link exchanges a ONE-TIME key for an HttpOnly SameSite=Strict cookie.
        # If the key was already used (e.g. Edge loading twice) and cookie is valid, redirect to /.
        if req_path in ("/", "/index.html") and "key" in query:
            provided = query["key"][0]
            if self.srv.app_state.consume_one_time_key(provided):
                self.srv.app_state.touch()
                cookie_val = (
                    f"{self.srv.app_state.cookie_name}={self.srv.app_state.cookie_token}; "
                    "HttpOnly; SameSite=Strict; Path=/"
                )
                self._send_bytes(
                    302,
                    "text/plain; charset=utf-8",
                    b"",
                    extra_headers={"Set-Cookie": cookie_val, "Location": "/"},
                )
                return
            if self._has_valid_cookie():
                self.srv.app_state.touch()
                self._send_bytes(
                    302,
                    "text/plain; charset=utf-8",
                    b"",
                    extra_headers={"Location": "/"},
                )
                return
            self._send_bytes(403, "text/plain; charset=utf-8", b"Forbidden", close=True)
            return

        if not self._has_valid_cookie():
            if req_path.startswith("/api/"):
                self._send_json(403, {"error": "Forbidden."})
            else:
                self._send_bytes(403, "text/plain; charset=utf-8", b"Forbidden", close=True)
            return

        self.srv.app_state.touch()

        if req_path in STATIC_FILES:
            filename, content_type = STATIC_FILES[req_path]
            file_path = STATIC_DIR / filename
            if not file_path.is_file():
                self._send_bytes(404, "text/plain; charset=utf-8", b"Not found", close=True)
                return
            self._send_bytes(200, content_type, file_path.read_bytes())
            return

        if req_path == "/api/state":
            self._send_json(200, self.srv.app_state.get_state())
            return

        if req_path == "/api/ai":
            self._send_json(200, self.srv.app_state.ai.status())
            return

        if req_path == "/api/sheet":
            fp = self.srv.app_state.sheet_path(query.get("n", [""])[0])
            if fp is None:
                self._send_json(404, {"error": "Picture not found."})
                return
            self._send_bytes(200, "image/jpeg", fp.read_bytes())
            return

        if req_path == "/api/preview.mp4":
            fp = self.srv.app_state.preview_path("preview.mp4")
            if fp is None:
                self._send_json(404, {"error": "Preview video is not available."})
                return
            self._serve_file_with_range(fp, "video/mp4")
            return

        if req_path == "/api/preview.json":
            fp = self.srv.app_state.preview_path("preview.json")
            if fp is None:
                self._send_json(404, {"error": "Preview motion is not available."})
                return
            self._send_bytes(200, "application/json; charset=utf-8", fp.read_bytes())
            return

        self._send_json(404, {"error": "Not found."})

    def do_PUT(self) -> None:
        if not self._check_host() or not self._check_origin() or not self._has_valid_cookie():
            self._send_json(403, {"error": "Forbidden."})
            return

        parts = urllib.parse.urlsplit(self.path)
        self.srv.app_state.touch()
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(400, {"error": "Missing Content-Length header."})
            return
        try:
            content_length = int(raw_len)
        except ValueError:
            self._send_json(400, {"error": "Invalid Content-Length header."})
            return

        query = urllib.parse.parse_qs(parts.query)
        body = _CountingStream(self.rfile)
        app = self.srv.app_state

        if parts.path == "/api/video":
            try:
                upload = app.save_upload(query.get("name", ["video.mp4"])[0], body, content_length)
                status, resp = 200, upload.to_dict()
            except OSError as exc:
                status = 507 if (exc.errno == 28 or getattr(exc, "winerror", None) == 112) else 500
                resp = {"error": f"Could not save video: {exc}"}
            except ValueError as exc:
                status, resp = 400, {"error": str(exc)}
        elif parts.path == "/api/character":
            status, resp = app.start_character_retarget(
                query.get("name", ["character.fbx"])[0], body, content_length
            )
        else:
            status, resp = 404, {"error": "Not found."}

        if status >= 400:
            self._drain_body(content_length - body.count)
        self._send_json(status, resp)

    def do_POST(self) -> None:
        if not self._check_host():
            self._send_json(403, {"error": "Forbidden."})
            return

        parts = urllib.parse.urlsplit(self.path)

        # Internal endpoint for a second camera-flux instance to request a fresh one-time key.
        if parts.path == "/api/internal/open-key":
            secret = self.headers.get("X-Lock-Secret", "")
            self._read_json_body()
            if not secrets.compare_digest(secret, self.srv.app_state.lock_secret):
                self._send_json(403, {"error": "Forbidden."})
                return
            self.srv.app_state.touch()
            self._send_json(200, {"key": self.srv.app_state.mint_one_time_key()})
            return

        if not self._check_origin() or not self._has_valid_cookie():
            self._send_json(403, {"error": "Forbidden."})
            return

        self.srv.app_state.touch()

        if parts.path == "/api/start":
            body = self._read_json_body()
            if body is None:
                self._send_json(400, {"error": "Invalid JSON body."})
                return
            status, resp = self.srv.app_state.start_job(body)
            self._send_json(status, resp)
            return

        if parts.path == "/api/cancel":
            self._read_json_body()  # drain request body so keep-alive stays clean
            status, resp = self.srv.app_state.cancel_job()
            self._send_json(status, resp)
            return

        if parts.path in ("/api/ai", "/api/consent"):
            body = self._read_json_body()
            if body is None:
                self._send_json(400, {"error": "Invalid JSON body."})
                return
            if parts.path == "/api/ai":
                status, resp = self.srv.app_state.ai.setup(body)
            else:
                status, resp = self.srv.app_state.answer_consent(body.get("send") is True, body.get("id"))
            self._send_json(status, resp)
            return

        if parts.path == "/api/open":
            body = self._read_json_body()
            if body is None:
                self._send_json(400, {"error": "Invalid JSON body."})
                return
            status, resp = self.srv.app_state.open_result(str(body.get("what", "")))
            self._send_json(status, resp)
            return

        self._send_json(404, {"error": "Not found."})


def create_server(state: AppState | None = None, *, port: int = 0) -> CameraFluxHTTPServer:
    """Create a configured localhost-only HTTP server and register cleanup."""
    app_state = state if state is not None else AppState()
    atexit.register(app_state.shutdown)
    return CameraFluxHTTPServer(app_state, port=port)
