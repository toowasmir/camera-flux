"""Run the user's own camera-flux on a video as a child process. No ``bpy`` here."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import tempfile
import threading
from pathlib import Path

from ._shared.retarget_core import CameraFluxError
from ._shared.system import _WinJob

STAGES = ("Downloading models", "Preparing the video", "Estimating the motion", "Writing the motion files", "Cutting out the actor")
LICENCE_HINT = (
    "The model licences have not been accepted yet. Start camera-flux once (camera-flux.bat), "
    "accept them there, then try again."
)


class Job:
    """``poll()`` never blocks; ``state`` is running, done, failed or cancelled."""

    def __init__(self, camera_flux: str | Path, video: str | Path, *, blender: str | None = None) -> None:
        if not str(camera_flux).strip():
            raise CameraFluxError("Set the camera-flux folder in the add-on preferences first.")
        root = Path(camera_flux)
        python = root / ".venv" / "Scripts" / "python.exe"
        if not (root / "main.py").is_file() or not python.is_file():
            raise CameraFluxError(f"{root} is not an installed camera-flux folder (main.py and .venv are needed).")
        if not str(video).strip() or not Path(video).is_file():
            raise CameraFluxError("Choose a video file first.")
        self.video = Path(video).resolve()
        stem = self.video.stem.strip(". ") or "video"
        self.output, number = root / "output" / stem, 2
        while self.output.exists():  # like the camera-flux window: an earlier result is never overwritten
            self.output, number = root / "output" / f"{stem} ({number})", number + 1
        self.state = "running"
        self.stage, self.done, self.total = 1, 0, 0
        self.warnings: list[str] = []
        self.error = ""
        self._finished = False  # the "done" event arrived

        command = [str(python), "main.py", str(self.video), "-o", str(self.output), "--progress-json", "--preview"]
        if blender:
            command += ["--blender", blender]
        # Blender's own Python settings must not reach the other Python.
        env = {k: v for k, v in os.environ.items() if k.upper() not in ("PYTHONHOME", "PYTHONPATH")}
        env["PYTHONIOENCODING"] = "utf-8"
        self._log = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(
                command,
                cwd=root,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except OSError as exc:
            self._log.close()
            raise CameraFluxError(f"Could not start camera-flux: {exc}") from exc
        self._tree = _WinJob()  # kills the whole tree, also when Blender itself ends
        self._tree.assign(self.process)
        # No answers: a licence or consent question ends the run instead of being accepted.
        self.process.stdin.close()
        self._lines: queue.Queue = queue.Queue()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        for line in self.process.stdout:
            self._lines.put(line)

    def poll(self) -> str:
        if self.state != "running":
            return self.state
        ended = self.process.poll() is not None
        if ended:
            self._reader.join(timeout=1.0)
        while not self._lines.empty():
            self._event(self._lines.get())
        if ended:
            if self.process.returncode == 0 and self._finished:
                self.state = "done"
            else:
                self.state = "failed"
                if not self.error:
                    self._log.seek(0)
                    tail = self._log.read().decode("utf-8", errors="replace").strip().splitlines()
                    self.error = tail[-1] if tail else f"camera-flux stopped (exit code {self.process.returncode})."
                if "licence" in self.error.lower():
                    self.error = LICENCE_HINT
            self._close()
        return self.state

    def _event(self, line: bytes) -> None:
        try:
            event = json.loads(line)
            kind = event["event"]
            if kind == "stage":
                self.stage, self.done, self.total = int(event["stage"]), 0, 0
            elif kind == "progress":
                self.done, self.total = int(event["done"]), int(event["total"])
            elif kind == "warning":
                self.warnings.append(str(event["text"]))
            elif kind == "error":
                self.error = str(event["text"])
            elif kind == "done":
                self._finished = True
        except (ValueError, KeyError, TypeError):
            pass  # not an event line

    def describe(self) -> str:
        name = STAGES[self.stage] if 0 <= self.stage < len(STAGES) else "Working"
        if not self.total:
            return f"{name}..."
        return f"{name}: {100 * self.done // self.total}%"

    def cancel(self) -> None:
        """Stop the child and everything it started."""
        if self.state != "running":
            return
        self.state = "cancelled"
        self._tree.terminate()
        self.process.kill()
        self.process.wait(timeout=10)
        self._close()

    def _close(self) -> None:
        self._tree.close()  # also ends anything the child left behind
        self._reader.join(timeout=1.0)
        if not self._reader.is_alive():
            self.process.stdout.close()
        self._log.close()
