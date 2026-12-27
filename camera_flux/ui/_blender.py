"""Opening a result of the window in Blender or in the file manager."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from camera_flux.ui._results import inside


def _ntsc_fps_pair(fps: float) -> tuple[int, float]:
    for nominal in (24, 30, 60):
        ntsc = nominal * 1000.0 / 1001.0
        if abs(fps - ntsc) / ntsc < 0.0005:
            return nominal, 1.001
    rounded = max(1, round(fps))
    if abs(fps - rounded) < 1e-3:
        return rounded, 1.0
    return rounded, rounded / fps


class BlenderOpen:
    """The part of ``AppState`` behind ``POST /api/open``."""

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

        edited = inside(out_dir, "motion_edited.fbx")
        if edited:
            return self._launch_blender_with_fbx(edited, edited_frames or frames, fps)
        return self._launch_blender_with_fbx(out_dir / "motion.fbx", frames, fps)
