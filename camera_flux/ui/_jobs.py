"""A run of main.py as a supervised child process: its state, its events, the question about sending, Cancel."""

from __future__ import annotations

import collections
import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

from camera_flux.ui import _ai
from camera_flux.ui._files import _cleanup_job_leftovers, unique_output_dir
from camera_flux.ui._results import scan_files
from camera_flux.ui._system import _WinJob

_SHEET_NAME_RE = re.compile(r"^sheet_\d+\.jpg$")
_MAX_REQUEST_CHARS = 2000
_CAMERA_CHOICES = ("auto", "still", "moving")
_STDERR_TAIL_LINES = 40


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
    kind: str = "make"  # make | change
    revision: int = 0
    likeness: dict[str, float] | None = None
    video: dict[str, object] | None = None  # None for a result opened from the list
    trim: list[float] = field(default_factory=lambda: [0.0, 0.0])
    upload_id: str | None = None
    queued: bool = False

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
            "kind": self.kind,
            "revision": self.revision,
        }
        if self.likeness is not None:
            data["likeness"] = dict(self.likeness)
        if self.character is not None:
            data["character"] = dict(self.character)
        for name in ("consent", "asking", "understood", "filled", "quality"):
            value = getattr(self, name)
            if value or value == 0 and name == "quality":
                data[name] = value
        return data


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


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


class JobRunner:
    """The part of ``AppState`` that runs jobs."""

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

    def _start_make_locked(self, wanted, *, pass_yes: bool, downloads: bool, queued: bool):
        upload, options = wanted.upload, wanted.options
        out_dir = unique_output_dir(self.output_root, upload.name)
        builder = self._child_cmd_builder or self._default_child_cmd
        cmd = builder(upload, out_dir, pass_yes=pass_yes, **options)
        start = options["start"]
        job = JobState(
            state="running",
            stage=0 if downloads else 1,
            stage_started_at=self._clock(),
            output_dir=out_dir,
            fps=upload.fps,
            request=options["request"],
            revision=self._revision,
            video=upload.to_dict(),
            trim=[start, min(upload.duration, start + options["duration"])],
            upload_id=upload.id,
            queued=queued,
        )
        status, answer = self._spawn_locked(job, cmd, stdin=bool(options["ai"]))  # the answer about sending
        if status == 200:
            self._last_character_path = None
        return status, answer

    def _spawn_locked(self, job: JobState, cmd: list[str], *, stdin: bool = False, temp_file: str | None = None):
        """Run ``cmd`` as the child of ``job`` and make it the current job."""
        creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0) if sys.platform == "win32" else 0
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        win_job = _WinJob()
        try:
            proc = subprocess.Popen(
                cmd,
                cwd=str(self.repo_root),
                stdin=subprocess.PIPE if stdin else subprocess.DEVNULL,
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
            if temp_file:
                Path(temp_file).unlink(missing_ok=True)
            return 500, {"error": f"Could not start camera-flux: {exc}"}

        win_job.assign(proc)
        self._job = job
        self._proc = proc
        self._win_job = win_job
        self._active_job_dir = job.output_dir
        self._write_lock_file_locked()
        threading.Thread(
            target=self._supervise_job, args=(job, proc, win_job, job.output_dir, temp_file), daemon=True
        ).start()
        return 200, job.to_dict(self._clock())

    def _finish_stage_locked(self, job: JobState, stage: int, now: float) -> None:
        if job.kind == "make" and 0 <= stage < 5 and job.seconds[stage] is None:
            job.seconds[stage] = round(max(0.0, now - job.stage_started_at), 2)

    def _supervise_job(
        self,
        job: JobState,
        proc: subprocess.Popen,
        win_job: _WinJob,
        out_dir: Path,
        temp_file: str | None = None,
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
                try:
                    self._apply_event(job, event)
                except (TypeError, ValueError, OverflowError):
                    pass
                saw_done = saw_done or event.get("event") == "done"
        finally:
            rc = proc.wait()
            err_thread.join(timeout=2.0)
            win_job.close()
            _cleanup_job_leftovers(out_dir)

        if temp_file:
            Path(temp_file).unlink(missing_ok=True)
        # Always recompute setup (fast size check, no hashing) so missing/damaged weights show up.
        new_setup = self._compute_setup()
        succeeded = saw_done and rc == 0 and not job.cancel_requested
        if job.kind == "change":
            self._end_change(job, succeeded)
            has_blender, files = job.blender, job.files
        else:
            has_blender = False
            if any((out_dir / name).is_file() for name in ("motion.fbx", "motion_edited.fbx")):
                has_blender = self._find_blender() is not None
            files = scan_files(out_dir)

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
            elif succeeded:
                self._finish_stage_locked(job, job.stage, now)
                job.state = "done"
                job.files = files
                job.blender = has_blender
                self._remember_result_locked(job)
            else:
                self._finish_stage_locked(job, job.stage, now)
                job.state = "failed"
                if not job.error:
                    tail = "\n".join(list(stderr_tail)[-10:]).strip()
                    job.error = tail or f"The process stopped unexpectedly (exit code {rc})."
            self._write_lock_file_locked()
            self._job_ended_locked(job)

    def _apply_event(self, job: JobState, event: dict) -> None:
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
                if event.get("edited_frames") is not None:
                    job.edited_frames = int(event["edited_frames"])
                if _finite(event.get("quality")) is not None:
                    job.quality = _finite(event.get("quality"))
                likeness = event.get("likeness")
                if isinstance(likeness, dict):
                    total, coverage = _finite(likeness.get("total")), _finite(likeness.get("coverage"))
                    if total is not None and coverage is not None:
                        job.likeness = {"total": total, "coverage": coverage}
                self._finish_stage_locked(job, job.stage, now)
                job.frames = int(event.get("frames", job.frames))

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
            self._queue_stopped = True  # also when nothing waits yet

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
