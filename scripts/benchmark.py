"""Scores the pose results of a set of test clips.

    python scripts/benchmark.py CLIPS --cache DIR [--json FILE] [--only NAME] [--duration S] [--no-cover] [--fill]

CLIPS is a folder of videos, or a text file with one clip per line: NAME PATH [START [DURATION]], times in
seconds, paths relative to the file, quoted if they hold spaces.

The pose results are kept in DIR, so only the first run of a clip needs the graphics card. A clip is run
again when its video (path, size or time), its part or the settings changed; delete its folder there to run
it again for any other reason, such as new pose code. Each clip is also run with its legs covered on purpose: the leg error is how
far the legs then lie from those of the uncovered result, on the covered frames, measured from the hips.
--fill also fills the covered legs (needs the card once) and reports that error too.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shlex
import sys
import tempfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from camera_flux import quality  # noqa: E402
from camera_flux.types import (ActorTrack, Camera, CameraFluxError, Evidence, Motion,  # noqa: E402
                               PoseResult, joint_positions)

VIDEOS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".ogv")
COVERED = ((2.0, 1.0), (4.5, 1.4), (7.2, 0.7))  # start and length in seconds
LEG_TOP = 0.52  # share of the actor's box, from the top, that stays visible
PAINT = (110, 105, 95)  # RGB of what covers the rest
CACHE_FORMAT = 1  # raise when what is saved, or how a clip is run, changes
CAMERA_MODE = "auto"
_PARTS = {"motion": Motion, "track": ActorTrack, "camera": Camera, "evidence": Evidence}
_LEGS = tuple(side + part for side in ("Left", "Right") for part in ("Shin", "Foot"))


@dataclass
class Entry:
    name: str
    path: Path
    start: float = 0.0
    duration: float | None = None


def read_clips(source: Path, duration: float | None = None) -> list[Entry]:
    if source.is_dir():
        return [Entry(p.stem, p, 0.0, duration) for p in sorted(source.iterdir()) if p.suffix.lower() in VIDEOS]
    clips = []
    for number, line in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), 1):
        words = shlex.split(line.replace("\\", "/"), comments=True)
        if not words:
            continue
        try:
            name, path, start, length = words + ["0", ""][max(0, len(words) - 2):]
            start, length = float(start), float(length) if length else None
        except ValueError:
            raise CameraFluxError(f"Line {number} of {source} is not: NAME PATH [START [DURATION]]") from None
        clips.append(Entry(name, source.parent / path, start, duration if length is None else length))
    return clips


def _digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def fingerprint(entry: Entry) -> str:
    """Changes with anything that changes the pose result of a clip. A hash: the cache holds no paths."""
    stat = entry.path.stat()
    return _digest(CACHE_FORMAT, str(entry.path.resolve()), stat.st_size, stat.st_mtime_ns, entry.start,
                   entry.duration, CAMERA_MODE)


def covered_fingerprint(entry: Entry) -> str:
    return _digest(fingerprint(entry), COVERED, LEG_TOP, PAINT)


def _fill_code() -> str:
    package = ROOT / "camera_flux"
    files = sorted([*package.glob("fill/*.py"), *package.glob("fill/*.json"), package / "leg_ik.py"])
    return _digest(*(hashlib.sha256(f.read_bytes()).hexdigest() for f in files))


def fill_fingerprint(entry: Entry) -> str:
    return _digest(covered_fingerprint(entry), _fill_code())


def _cached(folder: Path, name: str = "fingerprint") -> str | None:
    try:
        return json.loads((folder / "clip.json").read_text(encoding="utf-8")).get(name)
    except (OSError, ValueError):
        return None


def note_filled(folder: Path, key: str) -> None:
    """Records which code made ``folder``'s filled.npz."""
    info = json.loads((folder / "clip.json").read_text(encoding="utf-8"))
    (folder / "clip.json").write_text(json.dumps({**info, "filled": key}), encoding="utf-8")


def save_result(folder: Path, result: PoseResult, info: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    # Nothing of an earlier run may stay: only files that the benchmark writes are removed.
    for old in (folder, folder / "covered"):
        for name in ("clip.json", "confidence.npz", "filled.npz", *(f"{part}.npz" for part in _PARTS)):
            (old / name).unlink(missing_ok=True)
    for name in _PARTS:
        part = getattr(result, name)
        if part is not None:
            part.save(folder / f"{name}.npz")
    if result.confidence is not None:
        np.savez_compressed(folder / "confidence.npz", confidence=result.confidence)
    (folder / "clip.json").write_text(json.dumps(info), encoding="utf-8")  # last: the folder is complete


def load_result(folder: Path) -> tuple[PoseResult, dict]:
    parts = {name: cls.load(folder / f"{name}.npz") if (folder / f"{name}.npz").is_file() else None
             for name, cls in _PARTS.items()}
    confidence = None
    if (folder / "confidence.npz").is_file():
        with np.load(folder / "confidence.npz", allow_pickle=False) as data:
            confidence = data["confidence"]
    info = json.loads((folder / "clip.json").read_text(encoding="utf-8"))
    return PoseResult(confidence=confidence, **parts), info


def cover_spans(fps: float, frames: int) -> list[tuple[int, int]]:
    spans = [(int(t * fps), min(int((t + length) * fps), frames)) for t, length in COVERED]
    return [(a, b) for a, b in spans if a < b]


def cover(frames: Iterable[np.ndarray], boxes: np.ndarray, spans) -> Iterator[np.ndarray]:
    """The frames with everything below the actor's middle painted over on ``spans``."""
    tops = {}
    for a, b in spans:
        top = int(np.median(boxes[a:b, 1] + LEG_TOP * (boxes[a:b, 3] - boxes[a:b, 1])))
        tops.update(dict.fromkeys(range(a, b), max(0, top)))
    for i, frame in enumerate(frames):
        if i in tops:
            frame = frame.copy()
            frame[tops[i]:] = PAINT
        yield frame


def leg_error(motion: Motion, truth: Motion, spans) -> float | None:
    """Mean distance in cm of the knees and feet from where ``truth`` has them, seen from the hips."""
    count = min(len(motion.rotations), len(truth.rotations))
    frames = [f for a, b in spans for f in range(a, min(b, count))]
    if not frames:
        return None
    names = [str(n) for n in truth.joint_names]
    legs = [names.index(n) for n in _LEGS]
    a, b = (joint_positions(m)[frames] for m in (motion, truth))
    a, b = (p[:, legs] - p[:, :1] for p in (a, b))
    return float(np.linalg.norm(a - b, axis=2).mean() * 100)


def _estimate(video: Path, work: Path, weights: Path, start: float = 0.0, duration: float | None = None):
    from camera_flux import pose
    from camera_flux.cli import _configure_offline_env
    from camera_flux.video import prepare_video

    _configure_offline_env()
    clip = prepare_video(video, work, start=start, duration=duration)
    result = pose.estimate_motion(clip, work, weights, camera_mode=CAMERA_MODE)
    info = {"width": clip.width, "height": clip.height, "fps": clip.fps, "frame_count": clip.frame_count}
    return clip, result, info


def _run(entry: Entry, folder: Path, weights: Path) -> None:
    print(f"Estimating {entry.name} ...", flush=True)
    with tempfile.TemporaryDirectory() as work:
        _, result, info = _estimate(entry.path, Path(work), weights, entry.start, entry.duration)
        save_result(folder, result, {**info, "fingerprint": fingerprint(entry)})


def _run_covered(entry: Entry, folder: Path, weights: Path) -> None:
    import cv2

    from camera_flux.video import iter_frames, prepare_video

    seen, info = load_result(folder)
    spans = cover_spans(info["fps"], info["frame_count"])
    if not spans:
        return
    print(f"Estimating {entry.name} with covered legs ...", flush=True)
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        (work / "first").mkdir()
        (work / "second").mkdir()
        clip = prepare_video(entry.path, work / "first", start=entry.start, duration=entry.duration)
        covered = work / "covered.mp4"
        writer = cv2.VideoWriter(str(covered), cv2.VideoWriter_fourcc(*"mp4v"), clip.fps, (clip.width, clip.height))
        for frame in cover(iter_frames(clip), seen.track.boxes, spans):
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        writer.release()
        _, result, info = _estimate(covered, work / "second", weights)
        info.update(spans=spans, fingerprint=covered_fingerprint(entry))
        save_result(folder / "covered", result, info)


def _fill(folder: Path, weights: Path, key: str) -> None:
    from camera_flux import fill

    result, _ = load_result(folder)
    filled = fill.fill_hidden(result.motion, result.confidence, weights)
    filled.motion.save(folder / "filled.npz")
    note_filled(folder, key)


def score(name: str, folder: Path, *, covered: bool = True, filled: str | None = None) -> dict:
    """One row of the table. ``filled``: the fingerprint that filled.npz must carry to count."""
    from camera_flux import likeness

    result, info = load_result(folder)
    row = {"clip": name, "frames": info.get("frame_count"), "likeness": None, "coverage": None,
           "quality": round(quality.measure(result.motion).total, 1),
           "leg_error_cm": None, "filled_leg_error_cm": None}
    if result.evidence is not None:
        found = likeness.measure(result.motion, result.evidence, result.camera.intrinsics)
        row.update(likeness=round(found.total, 1), coverage=round(found.coverage, 3))
    if covered and (folder / "covered/clip.json").is_file():
        hidden, hidden_info = load_result(folder / "covered")
        error = leg_error(hidden.motion, result.motion, hidden_info["spans"])
        row["leg_error_cm"] = None if error is None else round(error, 1)
        if (folder / "covered/filled.npz").is_file() and hidden_info.get("filled") == filled:
            error = leg_error(Motion.load(folder / "covered/filled.npz"), result.motion, hidden_info["spans"])
            row["filled_leg_error_cm"] = None if error is None else round(error, 1)
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score the pose results of a set of test clips.")
    parser.add_argument("clips", type=Path, help="folder of videos, or list file (NAME PATH [START [DURATION]])")
    parser.add_argument("--cache", type=Path, required=True, help="folder that keeps the pose results")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights")
    parser.add_argument("--duration", type=float, help="use at most this many seconds of each clip")
    parser.add_argument("--only", action="append", help="clip name; may be given more than once")
    parser.add_argument("--no-cover", action="store_true", help="skip the run with covered legs")
    parser.add_argument("--fill", action="store_true", help="also fill the covered legs and score that")
    parser.add_argument("--json", type=Path, help="write the table to this file too")
    args = parser.parse_args(argv)
    rows = []
    try:
        clips = [c for c in read_clips(args.clips, args.duration) if not args.only or c.name in args.only]
        if not clips:
            raise CameraFluxError(f"No clips found in {args.clips}.")
        for entry in clips:
            folder, hidden = args.cache / entry.name, args.cache / entry.name / "covered"
            if _cached(folder) != fingerprint(entry):
                _run(entry, folder, args.weights)
            covered, key = False, fill_fingerprint(entry)
            if not args.no_cover:
                if _cached(hidden) != covered_fingerprint(entry):
                    _run_covered(entry, folder, args.weights)
                covered = _cached(hidden) == covered_fingerprint(entry)  # not for a clip too short to cover
                stale = _cached(hidden, "filled") != key or not (hidden / "filled.npz").is_file()
                if args.fill and covered and stale:
                    _fill(hidden, args.weights, key)
            rows.append(score(entry.name, folder, covered=covered, filled=key))
    except (CameraFluxError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 1

    columns = list(rows[0])
    table = [columns] + [["-" if row[c] is None else str(row[c]) for c in columns] for row in rows]
    widths = [max(len(line[i]) for line in table) for i in range(len(columns))]
    for line in table:
        print("  ".join(cell.ljust(width) for cell, width in zip(line, widths)).rstrip())
    text = json.dumps(rows, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
