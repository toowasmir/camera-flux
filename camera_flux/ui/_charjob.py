"""Putting the motion of the current result on the user's character, in a child process."""

from __future__ import annotations

import glob
import json
import os
import secrets
import shutil
import subprocess
import sys
import threading
from pathlib import Path

from camera_flux.ui._files import _WINDOWS_RESERVED, REPO_ROOT, sanitize_filename
from camera_flux.ui._jobs import JobState
from camera_flux.ui._results import inside
from camera_flux.ui._system import _WinJob

UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MiB
_ALLOWED_CHARACTER_EXTS = {".fbx", ".glb", ".vrm", ".blend"}
_CHARACTER_PRESETS = ("blender", "unity", "unreal")


def _default_character_cmd(
    motion_bvh: Path, character: Path, out: Path, blender: Path, *, preset: str = "blender", in_place: bool = False
) -> list[str]:
    cmd = [sys.executable, "-m", "camera_flux.ui._character", *map(str, (motion_bvh, character, out, blender))]
    cmd += ["--preset", preset]
    if in_place:
        cmd.append("--in-place")
    return cmd


class CharacterJobs:
    """The part of ``AppState`` that applies a motion to a character."""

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
        self,
        raw_name: str,
        stream,
        content_length: int,
        preset: str = "blender",
        in_place: bool = False,
    ) -> tuple[int, dict[str, object]]:
        if preset not in _CHARACTER_PRESETS:
            return 400, {"error": "Unknown export preset. Choose one of: blender, unity, unreal."}
        if not isinstance(in_place, bool):
            return 400, {"error": "Invalid in_place value."}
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
            usable = job is not None and job.state != "running" and (job.state == "done" or job.kind == "change")
            if not usable or self._repairing or out_dir is None or inside(out_dir, "motion.bvh") is None:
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
                "preset": preset,
                "in_place": in_place,
            }
            self._char_cancelled = False
            edited = inside(out_dir, "motion_edited.bvh")
            motion_bvh = edited or out_dir / "motion.bvh"
            frames = self._last_finished_frames
            if edited:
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
                        self._character_cmd_builder(
                            motion_bvh, char_path, result_path, blender, preset=preset, in_place=in_place
                        ),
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
            args=(
                job, safe_name, proc, win_job, char_path, result_path, work, prev_character, problem, frames,
                preset, in_place,
            ),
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
        preset: str = "blender",
        in_place: bool = False,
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
                "preset": preset,
                "in_place": in_place,
            }
            if done:
                job.files.append({"name": result_path.name, "size": result_path.stat().st_size, "character": True})
                self._last_character_path = result_path
                self._last_character_frames = frames
