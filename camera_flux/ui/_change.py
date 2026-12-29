"""Earlier results, what the page shows of the current one, and the three changes to its project."""

from __future__ import annotations

import dataclasses
import json
import os
import secrets
import subprocess
import sys
from pathlib import Path

from camera_flux.types import CameraFluxError
from camera_flux.ui._jobs import JobState
from camera_flux.ui._results import (
    bvh_header,
    inside,
    load_project,
    project_signature,
    project_view,
    read_only,
    result_folders,
    scan_files,
)
from camera_flux.ui._system import _WinJob

_PREVIEW_JSON = ("preview.json", "edited.json")
_READ_ONLY = "Some files of this result are read-only. Remove the protection to change it."
_STILL_OLD = "Some result files are older than the project and could not be written again"


def _whole(value: object, low: int, high: int) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


class ResultChanges:
    """The part of ``AppState`` that works on finished results."""

    def _default_change_cmd(self, folder: Path, args: list[str]) -> list[str]:
        return [sys.executable, "-m", "camera_flux.project", str(folder), *args, "--progress-json"]

    def _change_command(self, folder: Path, args: list[str]) -> list[str]:
        return (self._change_cmd_builder or self._default_change_cmd)(folder, args)

    def _stale(self, folder: Path) -> bool:
        return bool(getattr(load_project(folder), "stale", False))

    def _repair(self, folder: Path) -> str | None:
        """Finish an export that was cut off (``show`` does that).

        None: there was none. "": it is finished. Otherwise: what the user has to know.
        """
        if not self._stale(folder):
            return None
        if read_only(folder):
            return f"{_STILL_OLD}: they are read-only."
        job = _WinJob()
        try:
            proc = subprocess.Popen(
                self._change_command(folder, ["show"]),
                cwd=str(self.repo_root),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            job.assign(proc)  # ends with the program
            proc.wait(timeout=600)
        except (OSError, subprocess.TimeoutExpired):
            pass
        finally:
            job.close()
        return f"{_STILL_OLD}." if self._stale(folder) else ""

    def _character_running_locked(self) -> bool:
        job = self._job
        return bool(job and job.character and job.character.get("state") == "running")

    def _busy_locked(self) -> bool:
        running = self._job is not None and self._job.state == "running"
        return running or self._repairing or self._character_running_locked()

    # ---- the list of earlier results ----

    def _editable(self, folder: Path) -> bool:
        signature = project_signature(folder)
        if signature is None:
            return False
        known = self._editable_cache.get(folder.name)
        if known is None or known[0] != signature:
            known = self._editable_cache[folder.name] = (signature, load_project(folder) is not None)
        return known[1]

    def results(self) -> list[dict[str, object]]:
        with self._lock:
            job = self._job
            running = job is not None and job.state == "running"
            unfinished = job.output_dir if running and job.kind == "make" else None
            changing = job.output_dir if running and job.kind == "change" else None
        found = []
        for folder in result_folders(self.output_root):
            header = bvh_header(folder / "motion.bvh")
            if folder == unfinished or header is None:
                continue
            frames, fps = header
            try:
                stat = folder.stat()
            except OSError:
                continue
            found.append(
                {
                    "id": folder.name,
                    "name": folder.name,
                    "created": getattr(stat, "st_birthtime", stat.st_ctime),
                    "frames": frames,
                    "fps": fps,
                    "seconds": round(frames / fps, 2),
                    # a project that is being written is not read
                    "editable": folder == changing or self._editable(folder),
                }
            )
        found.sort(key=lambda r: r["created"], reverse=True)
        return found

    def open_earlier(self, result_id: object) -> tuple[int, dict[str, object]]:
        """Show an older result as if it had just finished. Nothing is run."""
        listed = isinstance(result_id, str) and any(r["id"] == result_id for r in self.results())
        if not listed:
            return 404, {"error": "That result is not there any more."}
        folder = self.output_root / result_id  # type: ignore[operator]
        busy = 409, {"error": "Wait until the running job has finished."}
        with self._lock:
            if self._busy_locked():
                return busy
            self._repairing = True  # nothing else may write into this folder now
        try:
            problem = self._repair(folder)
            fields = self._result_fields(folder)
        finally:
            with self._lock:
                self._repairing = False
        if fields is None:
            return 404, {"error": "That result cannot be read."}
        with self._lock:
            if self._busy_locked():
                return busy
            warnings = [problem] if problem else []
            job = JobState(
                state="done", stage=4, output_dir=folder, revision=self._revision, warnings=warnings, **fields
            )
            self._job = job
            self._remember_result_locked(job)
            characters = [folder / str(f["name"]) for f in job.files if f.get("character")]
            self._last_character_path = max(characters, key=lambda p: p.stat().st_mtime, default=None)
            self._last_character_frames = job.edited_frames or job.frames
            return 200, job.to_dict(self._clock())

    def _result_fields(self, folder: Path) -> dict[str, object] | None:
        """What the files of a finished result say about it."""
        header = bvh_header(inside(folder, "motion.bvh"))
        if header is None:
            return None
        edited = bvh_header(inside(folder, "motion_edited.bvh"))
        has_fbx = any(inside(folder, name) for name in ("motion.fbx", "motion_edited.fbx"))
        view = project_view(folder) or {}
        likeness = view.get("likeness")
        return {
            "frames": header[0],
            "fps": header[1],
            "edited_frames": edited[0] if edited else None,
            "files": scan_files(folder),
            "blender": has_fbx and self._find_blender() is not None,
            "quality": view.get("quality"),
            "likeness": {k: likeness[k] for k in ("total", "coverage")} if likeness else None,
        }

    def _remember_result_locked(self, job: JobState) -> None:
        self._last_finished_dir = job.output_dir
        self._last_finished_frames = job.frames
        self._last_finished_fps = job.fps
        self._last_finished_edited_frames = job.edited_frames

    # ---- what the page shows of the current result ----

    def project(self) -> dict[str, object] | None:
        with self._lock:
            folder, snapshot = self._last_finished_dir, self._snapshot
        if folder is None:
            return None
        if snapshot is not None and snapshot["folder"] == folder:
            return snapshot["project"]
        return project_view(folder)

    def preview_json(self, name: str) -> bytes | None:
        """``preview.json`` or ``edited.json``; while a change is written, as it was before."""
        with self._lock:
            folder, snapshot = self._last_finished_dir, self._snapshot
        if folder is None or name not in _PREVIEW_JSON:
            return None
        if snapshot is not None and snapshot["folder"] == folder:
            return snapshot[name]
        return self._read_preview(folder, name)

    def _read_preview(self, folder: Path, name: str) -> bytes | None:
        path = inside(folder, ".preview", name)
        try:
            return path.read_bytes() if path else None
        except OSError:
            return None

    # ---- the changes ----

    def _change_args(self, what: str, body: dict[str, object], view: dict) -> list[str]:
        """The arguments of ``camera_flux.project``; ValueError says what is wrong with the request."""
        frames, fps = view["frames"], view["fps"]
        if what == "choose":
            layer, version = body.get("layer"), body.get("version")
            if not _whole(layer, 0, len(view["layers"]) - 1):
                raise ValueError("That part is not in this result.")
            if not _whole(version, 0, len(view["layers"][layer]["versions"]) - 1):
                raise ValueError("That version is not there.")
            return ["choose", str(layer), str(version)]
        if what == "undo":
            return ["undo"]
        if what == "redo":
            start, end, whole = body.get("start"), body.get("end"), body.get("whole_body", False)
            if not (_whole(start, 0, frames - 1) and _whole(end, start + 1, frames)):
                raise ValueError("Choose a part inside the video.")
            if not isinstance(whole, bool):
                raise ValueError("Invalid whole_body value.")
            args = ["redo", str(start), str(end), "--frames", f"--weights={self.weights_dir}"]
            return args + (["--whole-body"] if whole else [])
        edits = body.get("edits")
        if not isinstance(edits, list):
            raise ValueError("The list of changes is missing.")
        from camera_flux import understand

        plan = {"summary": "", "contacts": [], "edits": edits, "notes": []}
        try:
            understand.plan_from_dict(plan, frames)
        except CameraFluxError as exc:
            raise ValueError(str(exc)) from None
        path = self.temp_dir / f"edits-{secrets.token_hex(8)}.json"
        path.write_text(json.dumps(plan, separators=(",", ":")), encoding="utf-8")
        return ["edits", str(path)]

    def change_project(self, what: str, body: dict[str, object]) -> tuple[int, dict[str, object]]:
        busy = 409, {"error": "Wait until the running job has finished."}
        with self._lock:
            if self._busy_locked():
                return busy
            job, folder = self._job, self._last_finished_dir
        # after a failed or cancelled change the result is still there
        usable = job is not None and (job.state == "done" or job.kind == "change")
        view = project_view(folder) if usable and folder is not None else None
        if view is None:
            return 404, {"error": "This result cannot be changed."}
        if read_only(folder):
            return 409, {"error": _READ_ONLY}
        try:
            args = self._change_args(what, body, view)
        except ValueError as exc:
            return 400, {"error": str(exc)}
        except OSError as exc:
            return 500, {"error": f"Could not save the changes: {exc}"}
        snapshot = {"folder": folder, "project": view}
        snapshot.update({name: self._read_preview(folder, name) for name in _PREVIEW_JSON})

        with self._lock:
            if self._busy_locked() or self._job is not job:
                return busy
            change = dataclasses.replace(
                job,
                state="running",
                kind="change",
                stage=2,
                done=0,
                total=0,
                stage_started_at=self._clock(),
                seconds=list(job.seconds),
                files=list(job.files),
                warnings=list(job.warnings),
                character=dict(job.character) if job.character else None,
                error=None,
                cancel_requested=False,
                output_dir=folder,
                upload_id=None,
                queued=False,
            )
            self._snapshot = snapshot
            temp = args[1] if what == "edits" else None
            status, answer = self._spawn_locked(change, self._change_command(folder, args), temp_file=temp)
            if status != 200:
                self._snapshot = None
            return status, answer

    def _end_change(self, job: JobState, succeeded: bool) -> None:
        """Called once the child of a change has ended, before its state is set."""
        # a change that stopped in the middle of writing is finished: the files must fit the project
        problem = None if succeeded or self._cleaned else self._repair(job.output_dir)
        fields = self._result_fields(job.output_dir) if succeeded or problem == "" else None
        with self._lock:
            self._snapshot = None
            if problem:
                job.warnings.append(problem)
            if fields is None:
                return
            if problem == "":
                job.warnings.append("The change had already been saved, so the result files were written to match it.")
            self._revision += 1
            job.revision = self._revision
            for name, value in fields.items():
                if value is not None or name == "edited_frames":
                    setattr(job, name, value)
