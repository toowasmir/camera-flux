"""Starting a video, or letting it wait while another job runs."""

from __future__ import annotations

import math
import secrets
from dataclasses import dataclass

from camera_flux.ui._jobs import _CAMERA_CHOICES, _MAX_REQUEST_CHARS, UploadedVideo

MAX_WAITING = 50
_SETTINGS = ("camera", "refiner", "focal_mm", "fill", "accept_licences")  # what ``queue: true`` takes over
_LICENCES = "Please accept the model licences before downloading the models."


@dataclass
class StartRequest:
    """A checked ``POST /api/start``."""

    upload: UploadedVideo
    options: dict[str, object]  # the arguments of the child command, except pass_yes
    accepted: bool  # the licences were accepted with this request
    id: str = ""  # in the queue


def _finite(value: object) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


class VideoQueue:
    """The part of ``AppState`` that decides which video runs when."""

    def _read_start_locked(self, payload: dict[str, object]) -> StartRequest | str:
        """The request, or the reason why it is refused."""
        upload_id = payload.get("id")
        if not isinstance(upload_id, str) or upload_id not in self._uploads:
            return "Video not found. Please choose a video again."
        upload = self._uploads[upload_id]

        start = _finite(payload.get("start", 0.0))
        duration = _finite(payload.get("duration", upload.duration))
        if start is None or duration is None:
            return "Invalid start or duration value."
        if start < 0.0:
            return "Start time must be zero or positive."
        if duration <= 0.0:
            return "Duration must be positive."
        if start >= upload.duration:
            return "Start time is past the end of the video."

        camera = str(payload.get("camera", "auto"))
        if camera not in _CAMERA_CHOICES:
            return "Invalid camera option."
        ai = payload.get("ai") or None
        if ai is not None and not (isinstance(ai, str) and self.ai.status()["providers"].get(ai)):
            return "Set up the AI first, or choose no AI."
        request = str(payload.get("request") or "").replace("\0", "").strip() if ai else ""
        if len(request) > _MAX_REQUEST_CHARS:
            return f"Please use at most {_MAX_REQUEST_CHARS} characters."
        refiner = str(payload.get("refiner", "guided"))
        if refiner not in ("guided", "vitmatte"):
            return "Invalid edge refiner option."
        focal_mm = None
        if payload.get("focal_mm") not in (None, ""):
            focal_mm = _finite(payload.get("focal_mm"))
            if focal_mm is None:
                return "Invalid focal length."
            if focal_mm <= 0.0:
                return "Focal length must be positive."
        options = {
            "start": start,
            "duration": duration,
            "camera": camera,
            "refiner": refiner,
            "focal_mm": focal_mm,
            "fill": bool(payload.get("fill", True)),
            "request": request,
            "ai": ai,
        }
        return StartRequest(upload, options, bool(payload.get("accept_licences", False)))

    def _missing_locked(self, wanted: StartRequest) -> list[str]:
        """Names of the models this video would have to download."""
        return [
            str(m.get("name"))
            for m in self._setup_cache
            if (not m.get("optional") or wanted.options["refiner"] == "vitmatte")
            and (wanted.options["fill"] or not m.get("fill"))
        ]

    def start_job(self, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
        with self._lock:
            if self._character_running_locked():
                return 409, {"error": "Wait until the character animation finishes."}
            if payload.get("resume") is True:
                return self._resume_locked()
            if payload.get("queue") is True:
                return self._add_locked(payload)
            wanted = self._read_start_locked(payload)
            if isinstance(wanted, str):
                return 400, {"error": wanted}
            missing = self._missing_locked(wanted)
            if self._job is not None and self._job.state == "running":
                status, answer = self._enqueue_locked(wanted, missing)
            elif missing and not wanted.accepted:
                return 409, {"error": _LICENCES}
            else:
                # Only pass --yes when THIS request explicitly accepted the licences.
                status, answer = self._launch_locked(wanted, pass_yes=wanted.accepted, missing=missing)
            if status == 200:
                self._started_by_user_locked()
                self._normal_start = {k: payload[k] for k in _SETTINGS if k in payload}
            return status, answer

    def _started_by_user_locked(self) -> None:
        self._queue_stopped = False  # whatever Cancel stopped goes on
        self._queue_failed.clear()
        self._last = None

    def _add_locked(self, payload: dict[str, object]) -> tuple[int, dict[str, object]]:
        """``queue: true``: wait, with the settings of the last normal start. Starts nothing that Cancel stopped."""
        asked = {k: payload[k] for k in ("id", "start", "duration") if k in payload}
        wanted = self._read_start_locked({**self._normal_start, **asked})
        if isinstance(wanted, str):
            return 400, {"error": wanted}
        status, answer = self._enqueue_locked(wanted, self._missing_locked(wanted))
        running = self._job is not None and self._job.state == "running"
        if status != 200 or running or self._queue_stopped:
            return status, answer
        if not self._start_next_locked():
            return 409, {"error": self._queue_failed[-1]["error"]}
        return 200, self._job.to_dict(self._clock())

    def _enqueue_locked(self, wanted: StartRequest, missing: list[str]) -> tuple[int, dict[str, object]]:
        if wanted.options["ai"]:
            return 400, {"error": "A waiting video cannot use an AI, because nobody may be there to agree."}
        if missing and not (wanted.accepted or set(missing) <= self._accepted):
            return 409, {"error": _LICENCES}
        if len(self._queue) >= MAX_WAITING:
            return 409, {"error": f"At most {MAX_WAITING} videos can wait."}
        if wanted.accepted:
            self._accepted.update(missing)
        wanted.id = secrets.token_urlsafe(8)
        self._queue.append(wanted)
        return 200, self._job.to_dict(self._clock()) if self._job else {}

    def _launch_locked(self, wanted: StartRequest, *, pass_yes: bool, missing: list[str], queued: bool = False):
        status, answer = self._start_make_locked(wanted, pass_yes=pass_yes, downloads=bool(missing), queued=queued)
        if status == 200 and wanted.accepted:
            self._accepted.update(missing)
        return status, answer

    def _record_failure_locked(self, name: str, error: object) -> None:
        self._queue_failed.append({"name": name, "error": str(error)})
        del self._queue_failed[:-MAX_WAITING]

    def _start_next_locked(self) -> bool:
        while self._queue and not self._queue_stopped and not self._cleaned:
            wanted = self._queue.pop(0)
            missing = self._missing_locked(wanted)
            if missing and not (wanted.accepted or set(missing) <= self._accepted):
                self._record_failure_locked(wanted.upload.name, _LICENCES)
                continue
            ended = self._job
            status, answer = self._launch_locked(
                wanted, pass_yes=wanted.accepted or bool(missing), missing=missing, queued=True
            )
            if status == 200:
                if ended is not None:  # the page may not have seen it yet
                    self._last = self._end_of(ended)
                return True
            self._record_failure_locked(wanted.upload.name, answer["error"])
        return False

    def _end_of(self, job) -> dict[str, object]:
        name = (job.video or {}).get("name") if job.kind == "make" else None
        if name is None and job.output_dir is not None:
            name = job.output_dir.name
        return {"kind": job.kind, "state": job.state, "error": job.error, "name": str(name or "")}

    def _job_ended_locked(self, job) -> None:
        """The next video starts, unless Cancel stopped the queue and the user has started nothing since."""
        replaced = bool(self._queue) and not self._queue_stopped
        if job.state == "failed" and job.kind == "make" and (job.queued or replaced):
            self._record_failure_locked(str((job.video or {}).get("name", "")), job.error)
        self._start_next_locked()

    def _resume_locked(self) -> tuple[int, dict[str, object]]:
        if not self._queue:
            return 409, {"error": "No video is waiting."}
        self._started_by_user_locked()
        running = self._job is not None and self._job.state == "running"
        if not running:
            if not self._start_next_locked():
                return 409, {"error": self._queue_failed[-1]["error"]}
            self._last = None  # the user has just started something
        return 200, self._job.to_dict(self._clock())

    def remove_waiting(self, entry_id: object) -> tuple[int, dict[str, object]]:
        with self._lock:
            left = [w for w in self._queue if w.id != entry_id]
            if len(left) == len(self._queue):
                return 404, {"error": "That video is not waiting."}
            self._queue = left
            return 200, {"ok": True}
