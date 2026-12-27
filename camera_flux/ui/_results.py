"""What lies in an output folder: finished results, their files and their project. Reads only, runs nothing."""

from __future__ import annotations

import math
import os
import re
from pathlib import Path

PROJECT_DIRNAME = ".project"
ERROR_POINTS = 600  # at most this many values of the likeness error go to the page
_CHARACTER_RE = re.compile(r".+_motion( \(\d+\))?\.fbx", re.IGNORECASE)
_HEADER_LINES = 5000


def inside(folder: Path, *parts: str) -> Path | None:
    """The file ``folder/parts`` if it is there and no link or junction leads to it from somewhere else."""
    path = folder.joinpath(*parts)
    try:
        if path.is_file() and path.resolve() == folder.resolve().joinpath(*parts):
            return path
    except OSError:
        pass
    return None


def result_folders(output_root: Path) -> list[Path]:
    """Folders directly in ``output_root`` that hold a motion; links and hidden folders do not count."""
    try:
        root = output_root.resolve()
        entries = list(output_root.iterdir())
    except OSError:
        return []
    found = []
    for entry in entries:
        try:
            own = entry.resolve() == root / entry.name
        except OSError:
            continue
        if own and not entry.name.startswith(".") and entry.is_dir() and inside(entry, "motion.bvh"):
            found.append(entry)
    return found


def bvh_header(path: Path | None) -> tuple[int, float] | None:
    """``(frames, fps)`` of a BVH file, read without its motion."""
    if path is None:
        return None
    frames = None
    try:
        with path.open("r", encoding="ascii", errors="replace") as fh:
            for _ in range(_HEADER_LINES):
                line = fh.readline(200)
                if line.startswith("Frames:"):
                    frames = int(line.split(":")[1])
                elif line.startswith("Frame Time:") and frames is not None:
                    seconds = float(line.split(":")[1])
                    if frames > 0 and math.isfinite(seconds) and seconds > 0:
                        return frames, round(1.0 / seconds, 3)
                    return None
    except (OSError, ValueError):
        pass
    return None


def scan_files(folder: Path) -> list[dict[str, object]]:
    files: list[dict[str, object]] = []
    try:
        for entry in sorted(folder.iterdir()):
            if entry.name.startswith(".") or inside(folder, entry.name) is None:
                continue
            item: dict[str, object] = {"name": entry.name, "size": entry.stat().st_size}
            if _CHARACTER_RE.fullmatch(entry.name):
                item["character"] = True
            files.append(item)
    except OSError:
        pass
    return files


_WRITTEN = ("motion.bvh", "motion.fbx", "motion_edited.bvh", "motion_edited.fbx", ".preview/preview.json",
            ".preview/edited.json", f"{PROJECT_DIRNAME}/project.json")


def read_only(folder: Path) -> bool:
    """Whether a file that a change writes is protected. Trying would only leave copies behind."""
    return any((folder / name).is_file() and not os.access(folder / name, os.W_OK) for name in _WRITTEN)


def project_signature(folder: Path) -> tuple | None:
    """Changes when the project does. None: there is none, or a link leads out of the folder."""
    base = folder / PROJECT_DIRNAME
    try:
        if base.resolve() != folder.resolve() / PROJECT_DIRNAME or not base.is_dir():
            return None
        signature = []
        for entry in sorted(base.iterdir()):
            if entry.resolve() != base.resolve() / entry.name:
                return None
            stat = entry.stat()
            signature.append((entry.name, stat.st_mtime_ns, stat.st_size))
    except OSError:
        return None
    return tuple(signature)


def load_project(folder: Path):
    """The project of a result, or None if it has none that can be read."""
    if project_signature(folder) is None:
        return None
    try:
        from camera_flux.project import Project

        return Project.load(folder)
    except Exception:  # damaged, newer or not installed: the result cannot be changed
        return None


def _number(value: object, digits: int) -> float | None:
    number = float(value)  # type: ignore[arg-type]
    return round(number, digits) if math.isfinite(number) else None


def project_view(folder: Path) -> dict[str, object] | None:
    """The answer of ``GET /api/project``, in frames. None if the result has no readable project."""
    project = load_project(folder)
    if project is None:
        return None
    try:
        from camera_flux.project import likeness_detail, summarize

        motion = project.motion()
        view: dict[str, object] = dict(summarize(project))
        scores = view.pop("scores")
    except Exception:
        return None
    try:
        view["likeness"] = likeness_detail(project, ERROR_POINTS)
    except Exception:
        view["likeness"] = None
    view["quality"] = scores.get("quality")
    if view["quality"] is None:  # not stored for a result without made parts
        try:
            from camera_flux import quality

            view["quality"] = _number(quality.measure(motion).total, 1)
        except Exception:
            pass
    return view
