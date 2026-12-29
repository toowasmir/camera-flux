"""Managed background jobs for the MCP server: GPU/folder locks, progress JSON, cancel, shutdown.

All subprocesses are started from a validated argument list with ``shell=False``.
At most one GPU job may run at a time and at most one active job (or locked
operation) may use a given output folder.
"""

from __future__ import annotations

import collections
import contextlib
import json
import math
import os
import secrets
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence


class JobError(Exception):
    """Base error for job management operations."""


class JobNotFoundError(JobError):
    """Raised when a job id is not known (or has aged out of the bounded history)."""


class JobBusyError(JobError):
    """Raised when the GPU lock or an output-folder lock is already held."""


MAX_HISTORY = 100
STDERR_TAIL_LINES = 40


def strip_windows_extended_prefix(text: str) -> str:
    """Normalize Windows extended-length prefixes (``\\\\?\\X:`` and ``\\\\?\\UNC\\``)."""
    if text.startswith("\\\\?\\UNC\\"):
        return "\\\\" + text[len("\\\\?\\UNC\\") :]
    if text.startswith("\\\\?\\"):
        return text[len("\\\\?\\") :]
    return text


def canonical_path_text(resolved: Path) -> str:
    """Canonical, case-normalized comparison key for an already resolved path."""
    text = strip_windows_extended_prefix(str(resolved))
    return os.path.normcase(os.path.normpath(text))


def resolve_path_normalized(path: Path) -> Path:
    """Resolve ``path`` and strip Windows extended-length prefixes from the result."""
    resolved = Path(path).resolve()
    return Path(strip_windows_extended_prefix(str(resolved)))


def _folder_key(path: Path) -> str:
    """Resolve ``path`` and return its canonical lock key; fail closed on resolve errors."""
    try:
        resolved = resolve_path_normalized(Path(path))
    except (OSError, RuntimeError, ValueError) as exc:
        raise JobError(f"Could not resolve folder path: {exc}") from None
    return canonical_path_text(resolved)


def _finite(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _clamp_stage(value: object, default: int) -> int:
    try:
        stage = int(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return default
    return max(0, min(4, stage))


def _cleanup_leftovers(output_dir: Path, output_root: Path) -> None:
    """Remove temporary ``.work-*`` and ``.mask.*.tmp.mp4`` files after a job."""
    try:
        from camera_flux.ui._files import _cleanup_job_leftovers

        _cleanup_job_leftovers(output_dir, output_root=output_root)
    except Exception:
        pass


def _scan_files(folder: Path) -> list[dict[str, object]]:
    try:
        from camera_flux.ui._results import scan_files

        return scan_files(folder)
    except Exception:
        return []


@dataclass
class Job:
    job_id: str
    kind: str
    gpu: bool
    output_dir: Path
    expected_output: Path | None = None
    require_done_event: bool = False
    state: str = "running"  # running | done | failed | cancelled
    stage: int = 0
    done: int = 0
    total: int = 0
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    started_mono: float = field(default_factory=time.monotonic)
    finished_mono: float | None = None
    warnings: list[str] = field(default_factory=list)
    files: list[dict[str, object]] = field(default_factory=list)
    error: str | None = None
    frames: int = 0
    quality: float | None = None
    likeness: dict[str, float] | None = None
    edited_frames: int | None = None
    out_path: Path | None = None
    cancel_requested: bool = False
    saw_done: bool = False
    returncode: int | None = None
    _proc: subprocess.Popen[str] | None = field(default=None, repr=False)
    _win_job: Any = field(default=None, repr=False)
    _done_event: threading.Event = field(default_factory=threading.Event, repr=False)
    _thread: threading.Thread | None = field(default=None, repr=False)
    _locked_keys: tuple[str, ...] = field(default=(), repr=False)

    def snapshot(self) -> dict[str, object]:
        now = time.monotonic()
        end = self.finished_mono if self.finished_mono is not None else now
        elapsed = max(0.0, end - self.started_mono)
        data: dict[str, object] = {
            "job_id": self.job_id,
            "kind": self.kind,
            "state": self.state,
            "stage": int(self.stage),
            "done": int(self.done),
            "total": int(self.total),
            "elapsed_s": round(elapsed, 2),
            "warnings": list(self.warnings),
            "files": [dict(item) for item in self.files],
            "error": self.error,
            "output_dir": str(self.output_dir),
        }
        if self.frames:
            data["frames"] = int(self.frames)
        if self.quality is not None:
            data["quality"] = self.quality
        if self.likeness is not None:
            data["likeness"] = dict(self.likeness)
        if self.edited_frames is not None:
            data["edited_frames"] = int(self.edited_frames)
        if self.out_path is not None:
            data["out_path"] = str(self.out_path)
        return data


class JobManager:
    """Thread-safe owner of active jobs, locks, progress parsing and bounded history."""

    def __init__(
        self,
        repo_root: Path,
        output_root: Path,
        *,
        max_history: int = MAX_HISTORY,
    ) -> None:
        self.repo_root = resolve_path_normalized(Path(repo_root))
        self.output_root = resolve_path_normalized(Path(output_root))
        self.max_history = max(1, int(max_history))
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._active: dict[str, Job] = {}
        self._finished: list[str] = []
        self._active_folders: dict[str, str] = {}
        self._active_gpu_jobs: set[str] = set()
        self._closed = False

    # ---- queries -------------------------------------------------------------------------------

    def is_folder_active(self, folder: Path) -> bool:
        try:
            key = _folder_key(folder)
        except JobError:
            return True  # fail closed: unresolvable paths count as locked
        with self._lock:
            return key in self._active_folders

    def active_job_ids(self) -> list[str]:
        with self._lock:
            return list(self._active)

    def active_folders(self) -> list[Path]:
        with self._lock:
            return [job.output_dir for job in self._active.values()]

    def status(self, job_id: str) -> dict[str, object]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job_id: {job_id}")
            return job.snapshot()

    # ---- internal lock helpers -----------------------------------------------------------------

    def _check_keys_available_locked(self, keys: list[str], gpu: bool) -> None:
        if self._closed:
            raise JobBusyError("The MCP server is shutting down and cannot start new jobs.")
        for key in keys:
            owner = self._active_folders.get(key)
            if owner is not None:
                raise JobBusyError(
                    f"Another job is already writing to this output folder ({owner}). "
                    "Wait for it to finish or cancel it."
                )
        if gpu and self._active_gpu_jobs:
            other = next(iter(self._active_gpu_jobs))
            raise JobBusyError(
                f"Another GPU job is already running ({other}). Wait for it to finish or cancel it."
            )

    def _new_id_locked(self) -> str:
        for _ in range(32):
            candidate = f"job-{secrets.token_hex(6)}"
            if candidate not in self._jobs:
                return candidate
        raise JobError("Could not allocate a unique job id.")

    def _register_locked(self, job: Job, keys: Sequence[str]) -> None:
        deduped: list[str] = []
        for key in keys:
            if key not in deduped:
                deduped.append(key)
        job._locked_keys = tuple(deduped)
        self._jobs[job.job_id] = job
        self._active[job.job_id] = job
        for key in deduped:
            self._active_folders[key] = job.job_id
        if job.gpu:
            self._active_gpu_jobs.add(job.job_id)

    def _release_locked(self, job: Job) -> None:
        self._active.pop(job.job_id, None)
        for key in job._locked_keys:
            if self._active_folders.get(key) == job.job_id:
                self._active_folders.pop(key, None)
        self._active_gpu_jobs.discard(job.job_id)
        if job.job_id not in self._finished:
            self._finished.append(job.job_id)
        while len(self._finished) > self.max_history:
            old = self._finished.pop(0)
            if old not in self._active:
                self._jobs.pop(old, None)

    @contextlib.contextmanager
    def hold_locks(
        self,
        folders: Sequence[Path],
        *,
        gpu: bool = False,
        owner: str | None = None,
    ) -> Iterator[str]:
        """Atomically acquire folder locks (and optionally the GPU lock) for a block."""
        keys: list[str] = []
        for folder in folders:
            key = _folder_key(Path(folder))
            if key not in keys:
                keys.append(key)
        token = owner or f"lock-{secrets.token_hex(8)}"
        with self._lock:
            self._check_keys_available_locked(keys, gpu)
            for key in keys:
                self._active_folders[key] = token
            if gpu:
                self._active_gpu_jobs.add(token)
        try:
            yield token
        finally:
            with self._lock:
                for key in keys:
                    if self._active_folders.get(key) == token:
                        self._active_folders.pop(key, None)
                self._active_gpu_jobs.discard(token)

    # ---- starting processes --------------------------------------------------------------------

    def start_job(
        self,
        *,
        kind: str,
        cmd: list[str],
        output_dir: Path,
        gpu: bool = False,
        expected_output: Path | None = None,
        require_done_event: bool = False,
        out_path: Path | None = None,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> dict[str, object]:
        if not isinstance(cmd, (list, tuple)) or not cmd or not all(isinstance(a, str) for a in cmd):
            raise JobError("Command must be a non-empty list of strings.")
        command = [str(a) for a in cmd]
        out_dir = Path(output_dir)
        key = _folder_key(out_dir)
        try:
            cwd_source = Path(cwd) if cwd is not None else self.repo_root
            resolved_cwd = resolve_path_normalized(cwd_source)
        except (OSError, RuntimeError, ValueError) as exc:
            raise JobError(f"Invalid working directory: {exc}") from None
        with self._lock:
            self._check_keys_available_locked([key], gpu)
            job = Job(
                job_id=self._new_id_locked(),
                kind=str(kind),
                gpu=bool(gpu),
                output_dir=out_dir,
                expected_output=Path(expected_output) if expected_output is not None else None,
                require_done_event=bool(require_done_event),
                out_path=Path(out_path) if out_path is not None else None,
            )
            self._register_locked(job, [key])
            try:
                from camera_flux.ui._system import _WinJob

                win_job = _WinJob()
            except Exception:
                win_job = None
            proc_env = os.environ.copy()
            proc_env["PYTHONUNBUFFERED"] = "1"
            proc_env["PYTHONIOENCODING"] = "utf-8"
            if env:
                proc_env.update(env)
            popen_kwargs: dict[str, object] = {
                "cwd": str(resolved_cwd),
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.PIPE,
                "stderr": subprocess.PIPE,
                "text": True,
                "encoding": "utf-8",
                "errors": "replace",
                "bufsize": 1,
                "env": proc_env,
                "shell": False,
            }
            if sys.platform == "win32":
                popen_kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                proc = subprocess.Popen(command, **popen_kwargs)  # type: ignore[arg-type]
            except OSError as exc:
                job.state = "failed"
                job.error = f"Could not start job process: {exc}"
                self._release_locked(job)
                job._done_event.set()
                if win_job is not None:
                    try:
                        win_job.close()
                    except Exception:
                        pass
                raise JobError(f"Could not start job process: {exc}") from exc
            if win_job is not None:
                try:
                    win_job.assign(proc)
                except Exception:
                    pass
            job._proc = proc
            job._win_job = win_job
            thread = threading.Thread(target=self._monitor, args=(job,), name=f"mcp-{job.job_id}", daemon=True)
            job._thread = thread
            thread.start()
            return job.snapshot()

    def _monitor(self, job: Job) -> None:
        proc = job._proc
        stderr_tail: collections.deque[str] = collections.deque(maxlen=STDERR_TAIL_LINES)
        if proc is None:
            self._finalize(job, -1, stderr_tail)
            return

        def read_stderr() -> None:
            if proc.stderr is None:
                return
            try:
                for raw in proc.stderr:
                    line = raw.rstrip("\r\n")
                    if line:
                        stderr_tail.append(line)
            except (OSError, ValueError):
                pass

        err_thread = threading.Thread(target=read_stderr, daemon=True)
        err_thread.start()
        returncode: int | None = None
        try:
            try:
                if proc.stdout is not None:
                    for raw in proc.stdout:
                        line = raw.strip()
                        if not line:
                            continue
                        try:
                            event = json.loads(line)
                        except (ValueError, RecursionError):
                            if len(stderr_tail) < STDERR_TAIL_LINES:
                                stderr_tail.append(line[:2000])
                            continue
                        if isinstance(event, dict):
                            try:
                                self._apply_event(job, event)
                            except (TypeError, ValueError, OverflowError):
                                pass
                        else:
                            if len(stderr_tail) < STDERR_TAIL_LINES:
                                stderr_tail.append(line[:2000])
            except (OSError, ValueError):
                pass
            finally:
                try:
                    if proc.stdout is not None:
                        proc.stdout.close()
                except Exception:
                    pass
            try:
                returncode = proc.wait()
            except Exception:
                returncode = proc.poll() if proc.poll() is not None else -1
        finally:
            try:
                err_thread.join(timeout=2.0)
            except Exception:
                pass
            if returncode is None:
                try:
                    returncode = proc.wait()
                except Exception:
                    returncode = proc.poll() if proc.poll() is not None else -1
            # Finalize before touching stderr: closing a BufferedReader while err_thread
            # is still blocked reading it can deadlock. _finalize closes the WinJob,
            # which terminates descendants that inherited the stderr pipe.
            self._finalize(job, int(returncode), stderr_tail)
            if err_thread.is_alive():
                try:
                    err_thread.join(timeout=0.25)
                except Exception:
                    pass
            if not err_thread.is_alive():
                try:
                    if proc.stderr is not None:
                        proc.stderr.close()
                except Exception:
                    pass

    def _apply_event(self, job: Job, event: dict) -> None:
        kind = event.get("event")
        with self._lock:
            if kind == "stage":
                job.stage = _clamp_stage(event.get("stage", job.stage), job.stage)
                job.done = 0
                job.total = 0
            elif kind == "progress":
                job.stage = _clamp_stage(event.get("stage", job.stage), job.stage)
                try:
                    job.done = max(0, int(event.get("done", job.done)))
                    job.total = max(0, int(event.get("total", job.total)))
                except (TypeError, ValueError, OverflowError):
                    pass
            elif kind == "warning":
                text = str(event.get("text", "")).strip()
                if text:
                    job.warnings.append(text)
            elif kind == "error":
                text = str(event.get("text", "")).strip()
                if text:
                    job.error = text
            elif kind == "done":
                job.saw_done = True
                try:
                    job.frames = max(0, int(event.get("frames", job.frames)))
                except (TypeError, ValueError, OverflowError):
                    pass
                if event.get("edited_frames") is not None:
                    try:
                        job.edited_frames = max(0, int(event["edited_frames"]))
                    except (TypeError, ValueError, OverflowError):
                        pass
                quality = _finite(event.get("quality"))
                if quality is not None:
                    job.quality = quality
                likeness = event.get("likeness")
                if isinstance(likeness, dict):
                    total = _finite(likeness.get("total"))
                    coverage = _finite(likeness.get("coverage"))
                    if total is not None and coverage is not None:
                        job.likeness = {"total": total, "coverage": coverage}

    def _finalize(self, job: Job, returncode: int, stderr_tail: collections.deque[str]) -> None:
        _cleanup_leftovers(job.output_dir, self.output_root)
        with self._lock:
            if job.job_id not in self._active:
                return
            job.returncode = returncode
            job.finished_at = time.time()
            job.finished_mono = time.monotonic()
            if job.cancel_requested:
                job.state = "cancelled"
                job.error = None
            else:
                ok = returncode == 0
                if job.require_done_event and not job.saw_done:
                    ok = False
                if ok and job.expected_output is not None and not job.expected_output.is_file():
                    ok = False
                if ok:
                    job.state = "done"
                    if job.kind == "extract":
                        job.files = _scan_files(job.output_dir)
                    elif job.expected_output is not None and job.expected_output.is_file():
                        try:
                            job.files = [
                                {
                                    "name": job.expected_output.name,
                                    "size": job.expected_output.stat().st_size,
                                }
                            ]
                        except OSError:
                            job.files = []
                    else:
                        job.files = _scan_files(job.output_dir)
                else:
                    job.state = "failed"
                    if not job.error:
                        tail = "\n".join(list(stderr_tail)[-10:]).strip()
                        job.error = tail[:4000] or f"The process stopped unexpectedly (exit code {returncode})."
            win_job = job._win_job
            if win_job is not None:
                try:
                    win_job.close()
                except Exception:
                    pass
                job._win_job = None
            job._proc = None
            job._thread = None
            self._release_locked(job)
            job._done_event.set()

    # ---- cancellation and shutdown -------------------------------------------------------------

    def _terminate_win_job(self, job: Job) -> None:
        with self._lock:
            win_job = job._win_job
            if win_job is not None:
                try:
                    win_job.terminate()
                except Exception:
                    pass

    def cancel(self, job_id: str) -> dict[str, object]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise JobNotFoundError(f"Unknown job_id: {job_id}")
            if job.state != "running":
                return job.snapshot()
            job.cancel_requested = True
            proc = job._proc
            done_event = job._done_event
        if proc is not None:
            self._terminate_win_job(job)
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._terminate_win_job(job)
                try:
                    proc.kill()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    pass
        done_event.wait(timeout=5.0)
        with self._lock:
            return job.snapshot()

    # ---- synchronous managed work -------------------------------------------------------------

    def run_blocking(
        self,
        *,
        kind: str,
        output_dir: Path,
        fn: Callable[[], Any],
        gpu: bool = False,
        lock_folders: Sequence[Path] = (),
    ) -> tuple[str, Any]:
        out_dir = Path(output_dir)
        keys: list[str] = []
        for folder in (out_dir, *lock_folders):
            key = _folder_key(Path(folder))
            if key not in keys:
                keys.append(key)
        with self._lock:
            self._check_keys_available_locked(keys, gpu)
            job = Job(
                job_id=self._new_id_locked(),
                kind=str(kind),
                gpu=bool(gpu),
                output_dir=out_dir,
            )
            self._register_locked(job, keys)
        try:
            result = fn()
        except BaseException as exc:
            with self._lock:
                job.finished_at = time.time()
                job.finished_mono = time.monotonic()
                if isinstance(exc, Exception):
                    job.state = "failed"
                    job.error = str(exc) or type(exc).__name__
                else:
                    job.state = "cancelled"
                job.files = _scan_files(out_dir) if out_dir.is_dir() else []
                job._proc = None
                job._win_job = None
                job._thread = None
                self._release_locked(job)
                job._done_event.set()
            raise
        with self._lock:
            job.finished_at = time.time()
            job.finished_mono = time.monotonic()
            job.state = "done"
            job.files = _scan_files(out_dir) if out_dir.is_dir() else []
            job._proc = None
            job._win_job = None
            job._thread = None
            self._release_locked(job)
            job._done_event.set()
        return job.job_id, result

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            active = list(self._active.values())
            for job in active:
                job.cancel_requested = True
            processes = [
                (
                    job,
                    job._proc,
                    job._thread,
                    job._done_event,
                )
                for job in active
            ]
        for job, proc, _thread, _done in processes:
            self._terminate_win_job(job)
            if proc is not None:
                if proc.poll() is None:
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    self._terminate_win_job(job)
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=3.0)
                    except subprocess.TimeoutExpired:
                        pass
        for _job, _proc, thread, done in processes:
            done.wait(timeout=5.0)
            if thread is not None and thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=3.0)
        with self._lock:
            # Anything whose monitor did not finalize in time is marked cancelled here.
            for job in list(self._active.values()):
                job.cancel_requested = True
                job.state = "cancelled"
                job.finished_at = time.time()
                job.finished_mono = time.monotonic()
                proc = job._proc
                win_job = job._win_job
                try:
                    if proc is not None and proc.poll() is None:
                        proc.kill()
                except OSError:
                    pass
                try:
                    if win_job is not None:
                        win_job.close()
                except Exception:
                    pass
                job._proc = None
                job._win_job = None
                job._thread = None
                self._release_locked(job)
                job._done_event.set()

    def close(self) -> None:
        self.shutdown()
