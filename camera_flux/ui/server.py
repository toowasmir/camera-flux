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
import http.client
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

from camera_flux.ui import _ai
from camera_flux.ui._blender import BlenderOpen
from camera_flux.ui._change import ResultChanges
from camera_flux.ui._charjob import CharacterJobs, _default_character_cmd
from camera_flux.ui._files import (
    REPO_ROOT,
    _cleanup_from_lock_data,
    _cleanup_job_leftovers,
    _cleanup_stale_ui_dirs,
    _probe_uploaded_video,
    _read_lock_file,
    sanitize_filename,
    unique_output_dir,
)
from camera_flux.ui._http import STATIC_FILES, UPLOAD_CHUNK_SIZE, CameraFluxHTTPServer
from camera_flux.ui._jobs import JobRunner, JobState, UploadedVideo, _kill_tree
from camera_flux.ui._queue import StartRequest, VideoQueue
from camera_flux.ui._results import inside
from camera_flux.ui._system import (
    GUARD_FILENAME,
    LOCK_FILENAME,
    InstanceLock,
    _pid_alive,
    _restrict_file_to_current_user,
    _WinJob,
)

IDLE_TIMEOUT_S = 600.0
CANCEL_GRACE_S = 10.0


class InstanceAlreadyRunningError(RuntimeError):
    """Raised when another live camera-flux interface already owns the output folder."""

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


class AppState(JobRunner, VideoQueue, ResultChanges, CharacterJobs, BlenderOpen):
    """Thread-safe controller owning uploads, setup info, lock file, and active jobs."""

    def __init__(
        self,
        *,
        repo_root: Path = REPO_ROOT,
        output_root: Path | None = None,
        weights_dir: Path | None = None,
        child_cmd_builder: Callable[..., list[str]] | None = None,
        change_cmd_builder: Callable[[Path, list[str]], list[str]] | None = None,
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
        self._change_cmd_builder = change_cmd_builder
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
        self._queue: list[StartRequest] = []
        self._queue_stopped = False  # by Cancel, until the user starts something
        self._queue_failed: list[dict[str, str]] = []
        self._last: dict[str, object] | None = None  # how the job ended that a waiting video replaced
        self._normal_start: dict[str, object] = {}  # settings of the last start without ``queue``
        self._accepted: set[str] = set()  # models whose licence was accepted while the program runs
        self._revision = 0
        self._repairing = False  # an older result is being opened
        self._snapshot: dict | None = None  # the current result as it was, while a change is written
        self._editable_cache: dict[str, tuple] = {}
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
            job = self._job
            video = job.video if job else (self._current_video.to_dict() if self._current_video else None)
            return {
                "setup": list(self._setup_cache),
                "video": video,
                "trim": list(job.trim if job else self._trim),
                "job": job.to_dict(now) if job else None,
                "queue": [{"id": w.id, "name": w.upload.name} for w in self._queue],
                "queue_failed": [dict(f) for f in self._queue_failed],
                "last": dict(self._last) if self._last else None,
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
            # waiting videos and the running one keep their copy
            keep = {w.upload.id for w in self._queue}
            if self._job is not None and self._job.state == "running":
                keep.add(self._job.upload_id)
            for old_id in [i for i in self._uploads if i not in keep]:
                old_paths.append(self._uploads.pop(old_id).path)
            self._uploads[upload_id] = upload
            self._current_video = upload
            self._trim = [0.0, duration]

        for old in old_paths:
            try:
                old.unlink(missing_ok=True)
            except OSError:
                pass
        return upload

    def preview_video(self) -> Path | None:
        with self._lock:
            out_dir = self._last_finished_dir
        return inside(out_dir, ".preview", "preview.mp4") if out_dir else None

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


def create_server(state: AppState | None = None, *, port: int = 0) -> CameraFluxHTTPServer:
    """Create a configured localhost-only HTTP server and register cleanup."""
    app_state = state if state is not None else AppState()
    atexit.register(app_state.shutdown)
    return CameraFluxHTTPServer(app_state, port=port)
