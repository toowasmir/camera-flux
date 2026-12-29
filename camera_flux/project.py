"""A finished result that can be changed later, without reading the video again.

    python -m camera_flux.project <output folder> show
    python -m camera_flux.project <output folder> choose LAYER VERSION
    python -m camera_flux.project <output folder> redo START END [--frames] [--whole-body]
    python -m camera_flux.project <output folder> edits FILE
    python -m camera_flux.project <output folder> undo
    python -m camera_flux.project <output folder> export

The project lives in ``.project`` of the output folder: ``project.json`` (settings) and one ``.npz``
(numbers). Both hold no picture, no path and no key, and loading them never runs code.

``Project.load`` writes nothing. If an export was cut off, it only sets ``project.stale``: some result files
are then older than the project, and ``export`` brings them up to date. The commands choose, redo, edits
and export do that on the way (not with --no-export), and show does it first.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import uuid
import warnings
import zipfile
import zlib
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path

import numpy as np

from camera_flux import edit as edits_module
from camera_flux import fill, likeness, preview, quality
from camera_flux.edit import Edit
from camera_flux.export._io import write_error
from camera_flux.fill import Contact, SpanVersions, Version
from camera_flux.scene import scene_from_dict, scene_to_dict, write_scene_json
from camera_flux.types import (ActorTrack, Camera, CameraFluxError, Clip, Evidence, Motion, PoseResult, Scene)

FORMAT = 1
PROJECT_DIR = ".project"
_SETTINGS = "project.json"
_MARK = "exporting"  # exists while result files may not match the project
_DATA_NAME = re.compile(r"data-[0-9a-f]{32}\.npz")
_JOINT_NAME = re.compile(r"[A-Za-z0-9_.:-]{1,64}")
_MAX_SETTINGS = 2_000_000  # bytes
_MAX_NUMBERS = 1024**3  # bytes, unpacked
_MAX_FRAMES, _MAX_JOINTS, _MAX_LAYERS, _MAX_VERSIONS = 200_000, 200, 500, 32
_MAX_UNDO = 20  # earlier edit lists kept for undo
_FAR = 1e7  # no position or pixel is farther from zero
_OUTPUTS = ("motion.bvh", "motion.fbx", "motion_edited.bvh", "motion_edited.fbx")


class ScoreWarning(UserWarning):
    """A score could not be measured; the change itself was made."""


@dataclass
class Project:
    folder: Path  # the output folder
    name: str  # of the video, without its folder
    width: int
    height: int
    fps: float
    frame_count: int
    start: float  # seconds into the video
    duration: float
    pose: PoseResult  # after refine
    layers: list[SpanVersions] = field(default_factory=list)  # in order, never overlapping
    edits: list[Edit] = field(default_factory=list)
    contacts: list[Contact] = field(default_factory=list)
    summary: str = ""
    notes: list[str] = field(default_factory=list)
    scores: dict = field(default_factory=dict)  # quality; likeness: {total, coverage} or None
    next_seed: int = 1  # for the next redo
    stale: bool = False  # loaded after an export that did not finish: export again
    scene: Scene | None = None  # detected or provided scene geometry and contacts
    undo_stack: list[list[Edit]] = field(default_factory=list)  # earlier edits lists, oldest first

    def motion(self) -> Motion:
        """The read motion with the chosen version of every layer."""
        return _with_layers(self.pose.motion, self.layers)

    def edited(self) -> Motion | None:
        return edits_module.apply_edits(self.motion(), self.edits) if self.edits else None

    def undo_edits(self) -> bool:
        return undo_edits(self)

    def save(self) -> None:
        """A crash at any moment leaves the old state or the new one."""
        with _staging(self.folder) as stage:
            old = _data_name(self.folder)
            change, new = _stage_project(self, stage)
            with _discarding(self.folder, new):
                _commit(stage, [change])
            _drop_old_numbers(self.folder, old, new)

    @classmethod
    def load(cls, folder: Path) -> "Project":
        return _load(Path(folder))


def create(folder: Path, clip: Clip, pose: PoseResult, *, layers=(), start: float = 0.0, edits=(),
           contacts=(), summary: str = "", notes=(), scene: Scene | None = None) -> Project:
    """A new project from a run; ``layers`` are what ``make_versions`` gave. ``save`` or ``export`` writes it."""
    name = "".join("_" if c in '/\\:' or not c.isprintable() else c for c in Path(clip.source_path).name)[:255]
    project = Project(Path(folder), name or "video", clip.width, clip.height, float(clip.fps), clip.frame_count,
                      float(start), clip.frame_count / clip.fps, pose, list(layers), list(edits), list(contacts),
                      str(summary), [str(n) for n in notes])
    project.scene = scene
    project.next_seed = _unused_seed(project)
    _rescore(project)
    return project


# --- changes -------------------------------------------------------------------------------------


def _with_layers(motion: Motion, layers) -> Motion:
    rotations, root = motion.rotations.copy(), motion.root_positions.copy()
    for layer in layers:
        version = layer.versions[layer.chosen]
        rotations[layer.start:layer.end] = version.rotations
        root[layer.start:layer.end] = version.root_positions
    return Motion(motion.fps, motion.joint_names, motion.parents, motion.rest_positions, motion.rest_orientations,
                  rotations, root)


def _measured(what: str, measure):
    try:
        return measure()
    except Exception as exc:  # a score is extra: the change itself stands
        warnings.warn(f"The {what} of the motion could not be measured: {exc}", ScoreWarning, stacklevel=2)
        return None


def _likeness(project: Project) -> likeness.Likeness | None:
    """How well the motion without the edits lies on the video. None without evidence."""
    if project.pose.evidence is None:
        return None
    return _measured("likeness", lambda: likeness.measure(project.motion(), project.pose.evidence,
                                                          project.pose.camera.intrinsics))


def _rescore(project: Project) -> None:
    made = _likeness(project)
    project.scores = {
        "quality": _measured("quality", lambda: round(float(
            quality.measure(project.motion(), scene=project.scene).total), 1)),
        "likeness": None if made is None else {"total": round(float(made.total), 1),
                                               "coverage": round(float(made.coverage), 3)},
    }


def likeness_detail(project: Project, most: int = 600) -> dict | None:
    """``likeness`` of GET /api/project: {total, coverage, error, worst}, or None without evidence.

    ``error`` has at most ``most`` values (the worst of each stretch), None where nothing was seen;
    ``worst`` is in frames.
    """
    made = _likeness(project)
    if made is None:
        return None
    parts = np.array_split(made.error, min(most, len(made.error)))
    error = [None if np.isnan(part).all() else round(float(np.nanmax(part)), 2) for part in parts]
    return {"total": round(float(made.total), 1), "coverage": round(float(made.coverage), 3), "error": error,
            "worst": [[int(a), int(b)] for a, b in made.worst]}


def _unused_seed(project: Project) -> int:
    """Above every seed that the run (one per window, from 0) or an earlier redo has used."""
    return max([project.next_seed] + [v.seed + 1 for s in project.layers for v in s.versions if v.kind == "ai"])


def choose(project: Project, layer: int, version: int) -> None:
    if not 0 <= layer < len(project.layers):
        raise CameraFluxError(f"There is no part {layer}: this project has {len(project.layers)} (counted from 0).")
    span = project.layers[layer]
    if not 0 <= version < len(span.versions):
        raise CameraFluxError(f"There is no version {version}: part {layer} has {len(span.versions)} "
                              "(0 is the motion as it was read).")
    span.chosen = version
    _rescore(project)


def set_edits(project: Project, data: object) -> None:
    """``data``: the list of edits in the form of plan.json, or a whole plan.json. Empty list: no changes."""
    from camera_flux.understand.plan import plan_from_dict

    if isinstance(data, dict):
        data = data.get("edits")
    plan = plan_from_dict({"summary": "", "contacts": [], "edits": data, "notes": []}, project.frame_count)
    if plan.edits:
        edits_module.apply_edits(project.motion(), plan.edits)  # refuses what leaves no frame
    if plan.edits != project.edits:
        project.undo_stack.append(list(project.edits))
        if len(project.undo_stack) > _MAX_UNDO:
            project.undo_stack = project.undo_stack[-_MAX_UNDO:]
    project.edits = plan.edits
    if not {"quality", "likeness"} <= set(project.scores):  # edits leave both as they are
        _rescore(project)


def undo_edits(project: Project) -> bool:
    """Restore the edits from before the last change. False when there is nothing to undo."""
    if not project.undo_stack:
        return False
    project.edits = project.undo_stack.pop()
    return True


def redo(project: Project, start: int, end: int, weights_dir: Path, *, whole_body: bool = False,
         seed: int | None = None) -> SpanVersions:
    """Makes the clip frames [start, end) again. Layers that this touches are covered and replaced.

    The first new version is chosen. ``project`` is changed, not saved.
    """
    if not 0 <= start < end <= project.frame_count:
        raise CameraFluxError(f"Choose a part inside the video: 0 to {project.frame_count / project.fps:.2f} s.")
    touched = [s for s in project.layers if s.start < end and s.end > start]
    wanted = start, end
    start, end = min([start] + [s.start for s in touched]), max([end] + [s.end for s in touched])
    kept = [s for s in project.layers if s not in touched]
    seed = _unused_seed(project) if seed is None else seed
    try:
        made = fill.make_versions(_with_layers(project.pose.motion, kept), project.pose.confidence, weights_dir,
                                  spans=[(start, end)], whole_body=whole_body, contacts=project.contacts, seed=seed)
    except CameraFluxError as exc:
        if (start, end) == wanted:
            raise
        raise CameraFluxError(f"{exc} (Your part was widened to {start / project.fps:.2f} - "
                              f"{end / project.fps:.2f} s, because it touches a part that was made before.)") from exc
    [span] = made
    span.chosen = 1 if len(span.versions) > 1 else 0
    project.layers = sorted(kept + [span], key=lambda s: s.start)
    project.next_seed = max(_unused_seed(project), seed + 1)
    _rescore(project)
    return span


def summarize(project: Project) -> dict:
    """What the window needs to know, in frames."""
    from camera_flux.understand.plan import Plan, plan_to_dict

    return {
        "frames": project.frame_count,
        "fps": project.fps,
        "layers": [{"start": s.start, "end": s.end, "chosen": s.chosen,
                    "versions": [{"kind": v.kind, "score": v.score} for v in s.versions]} for s in project.layers],
        "edits": plan_to_dict(Plan("", edits=project.edits))["edits"],
        "undo_depth": len(project.undo_stack),
        "scores": dict(project.scores),
    }


def _edits_dict(edits: list[Edit]) -> list[dict]:
    from camera_flux.understand.plan import Plan, plan_to_dict

    return plan_to_dict(Plan("", edits=edits))["edits"]


# --- writing -------------------------------------------------------------------------------------


@contextmanager
def _staging(folder: Path):
    """An empty folder on the same disk, where new files are made before they replace the old ones."""
    home = Path(folder) / PROJECT_DIR
    stage = home / f"stage-{uuid.uuid4().hex}"
    try:
        stage.mkdir(parents=True)
    except OSError as exc:
        raise write_error(stage, exc) from exc
    try:
        for left in home.glob("stage-*"):  # of a run that was killed
            if left != stage and time.time() - left.stat().st_mtime > 3600:
                shutil.rmtree(left, ignore_errors=True)
        yield stage
    finally:
        shutil.rmtree(stage, ignore_errors=True)


@contextmanager
def _discarding(folder: Path, name: str):
    """Removes the new numbers again if the settings that point to them were not put in place."""
    try:
        yield
    except BaseException:
        home = Path(folder) / PROJECT_DIR
        if not (home / _SETTINGS).exists() or _data_name(folder) not in (name, None):
            (home / name).unlink(missing_ok=True)
        raise


def _running(mark: Path) -> bool:
    """Whether another process is exporting right now: Windows does not move a file that is held open."""
    moved = mark.with_name(_MARK + ".check")
    try:
        os.replace(mark, moved)
        os.replace(moved, mark)
    except PermissionError:
        return True
    except OSError:
        pass
    return False


def _replace(source: Path, target: Path) -> None:
    """os.replace, tried again for a moment: a reader can have one of the files open."""
    for _ in range(19):
        try:
            return os.replace(source, target)
        except PermissionError:
            time.sleep(0.05)
    os.replace(source, target)


def _commit(stage: Path, changes: list[tuple[Path, Path | None]], mark: Path | None = None) -> None:
    """Puts every (target, new file; None: remove the target) in place, or none of them.

    A target that stays is never missing, so a killed process leaves whole files. ``mark`` is there while
    the files are being replaced: if it stays behind, some of them are old.
    """
    done: list[tuple[Path, Path | None]] = []
    target = stage
    marked_before = mark is not None and mark.exists()
    try:
        held = None if mark is None else open(mark, "a")  # held open: see _running
    except OSError as exc:
        raise write_error(mark, exc) from exc
    whole = False
    try:
        for index, (target, new) in enumerate(changes):
            backup = stage / f"old{index}"
            if new is None:
                if not target.exists():
                    continue
                _replace(target, backup)
            else:
                if target.exists():
                    shutil.copy2(target, backup)
                else:
                    backup = None
                target.parent.mkdir(parents=True, exist_ok=True)
                _replace(new, target)
            done.append((target, backup))
        whole = True
    except BaseException as exc:
        restored = True
        for changed, backup in reversed(done):
            try:
                if backup is None:
                    changed.unlink()
                else:
                    _replace(backup, changed)
            except OSError:
                restored = False
        whole = restored and not marked_before
        if isinstance(exc, OSError):
            raise write_error(target, exc) from exc
        raise
    finally:
        if held is not None:
            held.close()
            if whole:
                mark.unlink(missing_ok=True)


def _arrays(project: Project) -> dict[str, np.ndarray]:
    pose = project.pose
    out = {}
    for prefix, part in (("motion", pose.motion), ("track", pose.track), ("camera", pose.camera),
                         ("evidence", pose.evidence)):
        if part is not None:
            for f in fields(part):
                value = getattr(part, f.name)
                if value is not None:
                    out[f"{prefix}.{f.name}"] = np.asarray(value)
    if pose.confidence is not None:
        out["confidence"] = np.asarray(pose.confidence)
    for i, span in enumerate(project.layers):
        for k, version in enumerate(span.versions):
            out[f"layer{i}.version{k}.rotations"] = version.rotations
            out[f"layer{i}.version{k}.root_positions"] = version.root_positions
    return out


def _stage_project(project: Project, stage: Path) -> tuple[tuple[Path, Path], str]:
    """Writes the numbers under a new name and stages the settings that point to them."""
    home = stage.parent
    name = f"data-{uuid.uuid4().hex}.npz"
    settings = {
        "format": FORMAT,
        "data": name,
        "clip": {key: getattr(project, key) for key in ("name", "width", "height", "fps", "frame_count",
                                                        "start", "duration")},
        "layers": [{"start": s.start, "end": s.end, "chosen": s.chosen,
                    "versions": [{"kind": v.kind, "score": v.score, "seed": v.seed} for v in s.versions]}
                   for s in project.layers],
        "edits": summarize(project)["edits"],
        "undo_stack": [_edits_dict(entry) for entry in project.undo_stack],
        "contacts": [{"joint": c.joint, "start": c.start, "end": c.end,
                      "position": None if c.position is None else [float(x) for x in c.position]}
                     for c in project.contacts[:40]],
        "summary": project.summary[:800],
        "notes": [n[:400] for n in project.notes[:60]],
        "scores": project.scores,
        "next_seed": project.next_seed,
    }
    if project.scene is not None:
        settings["scene"] = scene_to_dict(project.scene)
    try:
        with open(home / name, "xb") as out:
            np.savez_compressed(out, **_arrays(project))
            out.flush()
            os.fsync(out.fileno())
        with open(stage / _SETTINGS, "x", encoding="utf-8") as out:
            json.dump(settings, out, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        # what load would refuse is never put in place
        _require((stage / _SETTINGS).stat().st_size <= _MAX_SETTINGS, "too large")
        _parse(home.parent, json.loads((stage / _SETTINGS).read_text(encoding="utf-8")))
    except BaseException as exc:
        (home / name).unlink(missing_ok=True)
        if isinstance(exc, OSError):
            raise write_error(home / _SETTINGS, exc) from exc
        if isinstance(exc, (CameraFluxError, ValueError, TypeError, KeyError, IndexError)):
            raise CameraFluxError("This result cannot be kept as a project: it is too long or too large, or holds "
                                  f"a value that is out of range ({str(exc)[:120]}). Nothing was changed.") from exc
        raise
    return (home / _SETTINGS, stage / _SETTINGS), name


def _data_name(folder: Path) -> str | None:
    try:
        name = json.loads((Path(folder) / PROJECT_DIR / _SETTINGS).read_text(encoding="utf-8"))["data"]
        return name if _DATA_NAME.fullmatch(name) else None
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None


def _drop_old_numbers(folder: Path, old: str | None, new: str) -> None:
    for path in (Path(folder) / PROJECT_DIR).glob("data-*.npz"):
        try:
            # others may be on their way in from a second process; old ones are left over from a kill
            if path.name != new and (path.name == old or time.time() - path.stat().st_mtime > 3600):
                path.unlink()
        except OSError:
            pass


def _camera_for_motion(camera: Camera, motion: Motion) -> Camera:
    """A static camera when an edited motion's frame count no longer matches a moving camera."""
    if camera.is_moving and camera.rotations is not None and len(camera.rotations) != len(motion.rotations):
        return Camera(camera.intrinsics, camera.rotation, camera.position)
    return camera


def export(project: Project, blender: Path | None, *, save: bool = False) -> list[Path]:
    """Writes motion.bvh/.fbx, the edited ones and, if there is a preview, preview.json and edited.json.

    A failure changes nothing; after a kill in the middle, ``load`` says ``stale`` and another export
    finishes the job. ``save`` puts the project in place first. Files that no longer fit, such as
    edited ones without edits or an FBX without Blender, are removed.
    """
    from camera_flux import export as writers

    folder = Path(project.folder)
    motion, edited = project.motion(), project.edited()
    with _staging(folder) as stage:
        new = stage / "new"
        new.mkdir()
        changes: list[tuple[Path, Path | None]] = []
        for stem, what in (("motion", motion), ("motion_edited", edited)):
            for suffix in (".bvh", ".fbx"):
                name = stem + suffix
                made = None
                if what is not None and suffix == ".bvh":
                    writers.write_bvh(what, made := new / name)
                elif what is not None and blender is not None:
                    writers.write_fbx(what, _camera_for_motion(project.pose.camera, what),
                                      made := new / name, blender)
                changes.append((folder / name, made))
        if project.scene is not None:
            scene_path = folder / "scene.json"
            current = None
            try:
                current = json.loads(scene_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, RecursionError):
                current = None
            if current != scene_to_dict(project.scene):
                made = new / "scene.json"
                write_scene_json(project.scene, made)
                changes.append((scene_path, made))
        else:
            changes.append((folder / "scene.json", None))
        shown = folder / ".preview"
        if (shown / "preview.json").is_file():
            for name, what in (("preview.json", motion), ("edited.json", edited)):
                made = None
                if what is not None:
                    preview.write_preview_json(what, project.pose.camera, project, made := new / name,
                                               scene=project.scene)
                changes.append((shown / name, made))
        written = [target for target, made in changes if made is not None]
        mark = stage.parent / _MARK
        if not save:
            _commit(stage, changes, mark)
        else:
            old = _data_name(folder)
            change, data = _stage_project(project, stage)
            with _discarding(folder, data):
                _commit(stage, [change] + changes, mark)
            _drop_old_numbers(folder, old, data)
    project.stale = False
    return written


# --- loading -------------------------------------------------------------------------------------


def _require(ok: object, what: str) -> None:
    if not ok:
        raise ValueError(what)


def _keys(value: object, what: str, *keys: str) -> dict:
    _require(isinstance(value, dict) and set(value) == set(keys), what)
    return value


def _int(value: object, what: str, low: int, high: int) -> int:
    _require(type(value) is int and low <= value <= high, what)
    return value


def _float(value: object, what: str, low: float = -math.inf, high: float = math.inf) -> float:
    _require(type(value) in (int, float) and math.isfinite(value) and low <= value <= high, what)
    return float(value)


def _read_numbers(path: Path) -> dict[str, np.ndarray]:
    """Every array of the file. Nothing is allocated that the file does not really hold."""
    out = {}
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        _require(sum(m.file_size for m in members) <= _MAX_NUMBERS, "too large")
        for member in members:
            _require(member.filename.endswith(".npy"), "unknown content")
            with archive.open(member) as stream:
                version = np.lib.format.read_magic(stream)
                read = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}
                shape, _, dtype = read[version](stream)
                _require(not dtype.hasobject, "objects")
                _require(math.prod(shape) * dtype.itemsize == member.file_size - stream.tell(), "wrong size")
            with archive.open(member) as stream:
                out[member.filename[:-4]] = np.lib.format.read_array(stream, allow_pickle=False)
    return out


def _take(arrays: dict, name: str, shape: tuple, kind: str = "f", limit: float = _FAR) -> np.ndarray:
    array = arrays.pop(name)
    _require(array.dtype.kind in kind and array.ndim == len(shape)
             and all(want in (None, got) for want, got in zip(shape, array.shape)), name)
    if array.dtype.kind in "fiu":
        _require(np.isfinite(array).all() and (np.abs(array) <= limit).all(), name)
    return array


def _rotations(arrays: dict, name: str, shape: tuple) -> np.ndarray:
    r = _take(arrays, name, shape + (3, 3), limit=1.01)
    _require(np.allclose(r @ np.swapaxes(r, -1, -2), np.eye(3), atol=1e-3) and (np.linalg.det(r) > 0).all(), name)
    return r


def _pose(arrays: dict, frames: int, fps: float) -> PoseResult:
    names = _take(arrays, "motion.joint_names", (None,), "U")
    joints = len(names)
    _require(0 < joints <= _MAX_JOINTS and len(set(names.tolist())) == joints
             and all(_JOINT_NAME.fullmatch(str(n)) for n in names), "joint names")
    motion_fps = _take(arrays, "motion.fps", ())
    _require(math.isclose(float(motion_fps), fps), "fps")
    motion = Motion(float(motion_fps), names, _take(arrays, "motion.parents", (joints,), "iu"),
                    _take(arrays, "motion.rest_positions", (joints, 3)),
                    _rotations(arrays, "motion.rest_orientations", (joints,)),
                    _rotations(arrays, "motion.rotations", (frames, joints)),
                    _take(arrays, "motion.root_positions", (frames, 3)))
    track = ActorTrack(_take(arrays, "track.boxes", (frames, 4), "fiu"),
                       _take(arrays, "track.visible", (frames,), "b"))
    intrinsics = _take(arrays, "camera.intrinsics", (3, 3))
    rotation = _rotations(arrays, "camera.rotation", ())
    position = _take(arrays, "camera.position", (3,))
    if "camera.rotations" in arrays or "camera.positions" in arrays:
        _require("camera.rotations" in arrays and "camera.positions" in arrays, "camera trajectory")
        rotations = _rotations(arrays, "camera.rotations", (frames,))
        positions = _take(arrays, "camera.positions", (frames, 3))
        camera = Camera(intrinsics, rotation, position, rotations=rotations, positions=positions)
    else:
        camera = Camera(intrinsics, rotation, position)
    confidence = evidence = None
    if "confidence" in arrays:
        confidence = _take(arrays, "confidence", (frames, joints), limit=1.001)
        _require((confidence >= -0.001).all(), "confidence")
    if any(name.startswith("evidence.") for name in arrays):
        evidence = Evidence(_take(arrays, "evidence.keypoints", (frames, joints, 3)),
                            _rotations(arrays, "evidence.camera_rotations", (frames,)),
                            _take(arrays, "evidence.camera_positions", (frames, 3)))
    return PoseResult(motion, track, camera, confidence, evidence)


def _layers(data: object, arrays: dict, frames: int, joints: int) -> list[SpanVersions]:
    _require(isinstance(data, list) and len(data) <= _MAX_LAYERS, "layers")
    out, last = [], 0
    for i, item in enumerate(data):
        item = _keys(item, "a layer", "start", "end", "chosen", "versions")
        start = _int(item["start"], "layer start", last, frames - 1)
        end = last = _int(item["end"], "layer end", start + 1, frames)
        listed = item["versions"]
        _require(isinstance(listed, list) and 0 < len(listed) <= _MAX_VERSIONS, "versions")
        versions = []
        for k, v in enumerate(listed):
            v = _keys(v, "a version", "kind", "score", "seed")
            _require(v["kind"] == ("ai" if k else "read"), "version kind")
            prefix = f"layer{i}.version{k}."
            versions.append(Version(_rotations(arrays, prefix + "rotations", (end - start, joints)),
                                    _take(arrays, prefix + "root_positions", (end - start, 3)),
                                    _float(v["score"], "score"), v["kind"], _int(v["seed"], "seed", 0, 2**62)))
        out.append(SpanVersions(start, end, versions, _int(item["chosen"], "chosen", 0, len(versions) - 1)))
    return out


def _parse(folder: Path, data: dict) -> Project:
    from camera_flux.understand.plan import plan_from_dict

    required = ("format", "data", "clip", "layers", "edits", "contacts", "summary", "notes",
                "scores", "next_seed")
    _require(isinstance(data, dict) and set(required) <= set(data) <= set(required) | {"scene", "undo_stack"},
             "settings")
    clip = _keys(data["clip"], "clip", "name", "width", "height", "fps", "frame_count", "start", "duration")
    name = clip["name"]
    _require(isinstance(name, str) and 0 < len(name) <= 255 and name.isprintable()
             and not any(c in name for c in "/\\:"), "name")
    frames = _int(clip["frame_count"], "frame count", 1, _MAX_FRAMES)
    fps = _float(clip["fps"], "fps", 0.1, 1000)

    _require(isinstance(data["contacts"], list) and len(data["contacts"]) <= 40, "contacts")
    positions, plain = [], []
    for c in data["contacts"]:
        c = _keys(c, "a contact", "joint", "start", "end", "position")
        position = c["position"]
        if position is not None:
            _require(isinstance(position, list) and len(position) == 3, "contact position")
            position = np.array([_float(x, "contact position", -_FAR, _FAR) for x in position])
        positions.append(position)
        plain.append({key: c[key] for key in ("joint", "start", "end")})
    # the same strict checks as for a plan file
    plan = plan_from_dict({"summary": data["summary"], "contacts": plain, "edits": data["edits"],
                           "notes": data["notes"]}, frames)
    for contact, position in zip(plan.contacts, positions):
        contact.position = position

    scores = data["scores"]
    _require(isinstance(scores, dict) and len(scores) <= 32, "scores")
    for key, value in scores.items():
        if key == "likeness" and value is not None:
            value = _keys(value, "likeness", "total", "coverage")
            scores[key] = {name: _float(number, "likeness") for name, number in value.items()}
        elif value is not None:
            scores[key] = _float(value, "score")

    scene = scene_from_dict(data["scene"]) if "scene" in data else None
    undo_stack = []
    if "undo_stack" in data:
        entries = data["undo_stack"]
        _require(isinstance(entries, list) and len(entries) <= _MAX_UNDO, "undo stack")
        for entry in entries:
            _require(isinstance(entry, list), "undo stack entry")
            saved = plan_from_dict({"summary": "", "contacts": [], "edits": entry, "notes": []}, frames)
            undo_stack.append(saved.edits)
    path = folder / PROJECT_DIR / data["data"]
    _require(isinstance(data["data"], str) and _DATA_NAME.fullmatch(data["data"]), "data name")
    arrays = _read_numbers(path)
    pose = _pose(arrays, frames, fps)
    layers = _layers(data["layers"], arrays, frames, len(pose.motion.joint_names))
    _require(not arrays, "unknown numbers")
    return Project(folder, name, _int(clip["width"], "width", 1, 32768), _int(clip["height"], "height", 1, 32768),
                   fps, frames, _float(clip["start"], "start", 0), _float(clip["duration"], "duration", 0), pose,
                   layers, plan.edits, plan.contacts, plan.summary, plan.notes, scores,
                   _int(data["next_seed"], "next seed", 0, 2**62), scene=scene, undo_stack=undo_stack)


def _load(folder: Path) -> Project:
    """Tries again for a moment: a save in another process can have a file open or just have replaced it."""
    for attempt in range(20):
        try:
            project = _load_once(folder)
        except (PermissionError, FileNotFoundError) as exc:
            failed = exc
            time.sleep(0.05)
        else:
            project.stale = (folder / PROJECT_DIR / _MARK).exists()
            return project
    if isinstance(failed, PermissionError):
        raise CameraFluxError(f"The project in {folder} is in use by another program. Try again in a moment.")
    raise CameraFluxError(f"The project in {folder} is damaged: its numbers are missing. "
                          "Run camera-flux on the video again.")


def _load_once(folder: Path) -> Project:
    path = folder / PROJECT_DIR / _SETTINGS
    if not path.is_file():
        raise CameraFluxError(f"There is no project in {folder}. Give the output folder of a camera-flux run.")
    try:
        _require(path.stat().st_size <= _MAX_SETTINGS, "too large")
        data = json.loads(path.read_text(encoding="utf-8"))
        _require(isinstance(data, dict) and type(data.get("format")) is int and data["format"] >= 1, "format")
        if data["format"] <= FORMAT:
            return _parse(folder, data)
    except (PermissionError, FileNotFoundError):
        raise
    except (CameraFluxError, OSError, ValueError, TypeError, KeyError, IndexError, OverflowError, MemoryError,
            RecursionError, EOFError, RuntimeError, NotImplementedError, zipfile.BadZipFile, zlib.error) as exc:
        raise CameraFluxError(f"The project in {folder} is damaged and cannot be used. Run camera-flux on the "
                              f"video again. ({str(exc)[:120]})") from exc
    raise CameraFluxError(f"The project in {folder} was made by a newer camera-flux. Update camera-flux.")


# --- the command ---------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--progress-json", action="store_true", help="One JSON object per line on stdout.")
    changing = argparse.ArgumentParser(add_help=False)
    changing.add_argument("--no-export", action="store_true", help="Save the project only; write no motion files.")
    changing.add_argument("--blender", type=Path, help="Blender 4.5 or newer (default: search).")

    parser = argparse.ArgumentParser(prog="python -m camera_flux.project",
                                     description="Change a finished camera-flux result.")
    parser.add_argument("folder", type=Path, help="output folder of a run")
    sub = parser.add_subparsers(dest="command", required=True)
    show = sub.add_parser("show", parents=[common], help="Parts, versions and changes.")
    show.add_argument("--json", action="store_true")
    pick = sub.add_parser("choose", parents=[common, changing], help="Use another version of a part.")
    pick.add_argument("layer", type=int, help="part, counted from 0")
    pick.add_argument("version", type=int, help="0: as read from the video")
    again = sub.add_parser("redo", parents=[common, changing], help="Let the AI make a part again.")
    again.add_argument("start", type=float, help="seconds")
    again.add_argument("end", type=float, help="seconds")
    again.add_argument("--frames", action="store_true", help="START and END are frame numbers, END not included.")
    again.add_argument("--whole-body", action="store_true", help="Not only the legs.")
    again.add_argument("--weights", type=Path, default=Path(__file__).resolve().parent.parent / "weights")
    file = sub.add_parser("edits", parents=[common, changing], help="Set the list of changes (as in plan.json).")
    file.add_argument("file", type=Path)
    sub.add_parser("undo", parents=[common, changing], help="Take back the last change to the list of edits.")
    sub.add_parser("export", parents=[common], help="Write the motion files again.").add_argument(
        "--blender", type=Path, help="Blender 4.5 or newer (default: search).")
    return parser


def _span_in_frames(project: Project, start: float, end: float, frames: bool) -> tuple[int, int]:
    if not (math.isfinite(start) and math.isfinite(end)):
        raise CameraFluxError("Start and end must be numbers.")
    if frames:
        if not (start.is_integer() and end.is_integer()):
            raise CameraFluxError("With --frames, start and end must be whole frame numbers.")
        return int(start), int(end)
    first, stop = round(start * project.fps), round(end * project.fps)
    if 0 < stop - project.frame_count <= round(0.05 * project.fps) + 1:  # the length, rounded up
        stop = project.frame_count
    return first, stop


def _read_edits(path: Path) -> object:
    try:
        if path.stat().st_size > 100_000:
            raise CameraFluxError(f"{path.name} is too large for a list of changes.")
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, RecursionError) as exc:
        raise CameraFluxError(f"{path.name} cannot be read as JSON ({type(exc).__name__}).") from exc


def _text(project: Project) -> str:
    fps = project.fps
    lines = [f"{project.name}: {project.frame_count / fps:.2f} s, {project.frame_count} frames at {fps:.3g} fps"]
    likeness = project.scores.get("likeness")
    if likeness:
        lines.append(f"Likeness to the video: {likeness['total']:.0f} of 100, {likeness['coverage']:.0%} of the joints were seen")
    if project.scores.get("quality") is not None:
        lines.append(f"Steady and smooth: {project.scores['quality']:.0f} of 100")
    for i, span in enumerate(project.layers):
        lines.append(f"Part {i}: {span.start / fps:.2f} - {span.end / fps:.2f} s")
        for k, v in enumerate(span.versions):
            what = "as read" if v.kind == "read" else "AI"
            lines.append(f"  {'*' if k == span.chosen else ' '} {k}  {what:8} score {v.score:.0f}")
    if not project.layers:
        lines.append("No part was made by the AI.")
    lines.extend(f"Change: {e}" for e in project.edits)
    return "\n".join(lines)


def _run(args: argparse.Namespace, emit) -> None:
    project = Project.load(args.folder)
    if args.command == "show":
        if project.stale and not _running(project.folder / PROJECT_DIR / _MARK):
            _repair(project, emit)
        if emit is not None:
            emit({"event": "done", "files": [], "project": summarize(project)})
        else:
            print(json.dumps(summarize(project)) if args.json else _text(project))
        return

    def stage(number: int) -> None:
        if emit is not None:
            emit({"event": "stage", "stage": number})

    if args.command == "choose":
        choose(project, args.layer, args.version)
    elif args.command == "edits":
        set_edits(project, _read_edits(args.file))
    elif args.command == "undo":
        if not undo_edits(project):
            raise CameraFluxError("There is nothing to undo: this project has no earlier changes to its edits.")
    elif args.command == "redo":
        span = _span_in_frames(project, args.start, args.end, args.frames)
        stage(2)
        redo(project, *span, args.weights, whole_body=args.whole_body)

    stage(3)
    files: list[Path] = []
    if getattr(args, "no_export", False):
        project.save()
    else:
        files = _export(project, args.blender, emit, save=args.command != "export")
    names = [p.name for p in files if p.parent == project.folder]
    if emit is not None:
        emit({"event": "done", "files": names, "project": summarize(project)})
    else:
        print(_text(project))
        if names:
            print("Written: " + ", ".join(names))


def _warn(emit, text: str) -> None:
    if emit is not None:
        emit({"event": "warning", "text": text})
    print(f"Warning: {text}", file=sys.stderr)


def _export(project: Project, explicit: Path | None, emit, *, save: bool) -> list[Path]:
    """``export`` with the Blender of this PC, saying what is missing without one."""
    from camera_flux import export as writers

    blender = writers.find_blender(explicit)
    old = [n for n in _OUTPUTS if n.endswith(".fbx") and (project.folder / n).is_file()]
    files = export(project, blender, save=save)
    if blender is None:
        text = "Blender 4.5 or newer was not found, so there is no FBX file."
        if old:
            text += f" {' and '.join(old)} no longer matched and was removed: export again with Blender."
        _warn(emit, text)
    return files


def _repair(project: Project, emit) -> None:
    """Finishes an export that was cut off. If that fails, the project can still be shown."""
    try:
        _export(project, None, emit, save=False)
    except CameraFluxError as exc:
        _warn(emit, f"Some result files are older than the project and could not be written again: {exc}")


def _guarded(args: argparse.Namespace, emit) -> int:
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ScoreWarning)
            try:
                _run(args, emit)
            finally:
                for warning in caught:
                    if issubclass(warning.category, ScoreWarning):
                        _warn(emit, str(warning.message))
                    else:
                        print(f"{warning.category.__name__}: {warning.message}", file=sys.stderr)
        return 0
    except CameraFluxError as exc:
        text = str(exc)
    except KeyboardInterrupt:
        text = "Cancelled."
    except Exception as exc:
        traceback.print_exc(file=sys.stderr)
        text = f"unexpected {type(exc).__name__}: {exc}. This is a bug in camera-flux that can be reported."
    if emit is not None:
        emit({"event": "error", "text": text})
    print(f"Error: {text}", file=sys.stderr)
    return 1


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if not args.progress_json:
        return _guarded(args, None)
    from camera_flux.cli import _configure_offline_env, _redirect_stdout_to_stderr

    _configure_offline_env()
    with _redirect_stdout_to_stderr() as emitter:
        return _guarded(args, emitter.emit)


if __name__ == "__main__":
    sys.exit(main())
