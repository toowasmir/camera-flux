"""How clean a motion is, measured without a reference.

    python -m camera_flux.quality <folder or motion.bvh> [...] [--json]

The score only knows the skeleton and the floor (y = 0). It CANNOT see whether the motion matches the
video: an actor who stands still in a perfect pose scores 100. It also takes a foot that rests higher
than the floor for longer than a second (on a box, a wall, stairs) for floating, and a very fast real
move looks like a pop. Use it to compare two motions of the same clip, not to judge a performance.
A jump does not count as floating: only the lowest the feet get within one second does.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.spatial.transform import Rotation

from camera_flux.types import CameraFluxError, Motion, Scene, joint_positions

_SIDES = ("Left", "Right")
_LIMBS = tuple(side + part for side in _SIDES for part in ("Leg", "Shin", "Foot", "Arm", "ForeArm"))
_ENDS = ("Hips", "Head", "LeftFoot", "RightFoot", "LeftHand", "RightHand")
CONTACT_HEIGHT = 0.04  # metres above the lowest point of the last second


@dataclass
class Quality:
    floating_cm: float  # mean height of the lower foot, taken as the lowest of each second
    sinking_cm: float  # mean depth of the lower foot under the floor
    slide_cm_s: float  # median ground speed of the lower foot while it is down
    pop_deg_s2: float  # 95th percentile of the angular acceleration of arms and legs
    jerk_m_s3: float  # 95th percentile of the jerk of hips, head, hands and feet
    total: float  # 0 (bad) to 100 (clean)


def _penalty(value: float, free: float, per_point: float, most: float) -> float:
    return float(np.clip((value - free) / per_point, 0.0, most))


def _scene_support(scene: Scene, frames: int) -> np.ndarray:
    """(2, frames) height of the support surface under each foot; 0 is the floor."""
    surfaces = {s.id: s for s in scene.surfaces}
    support = np.zeros((2, frames))
    for contact in scene.contacts:
        if contact.joint not in ("LeftFoot", "RightFoot"):
            continue
        surface = surfaces.get(contact.surface_id)
        if surface is None or surface.kind == "floor":
            continue
        upward = contact.normal[1] >= 0.7 or surface.normal[1] >= 0.7
        if surface.kind not in ("step", "wall") and not upward:
            continue
        height = max(0.0, float(contact.point[1]))
        start = max(0, int(contact.start))
        end = min(frames, int(contact.end))
        if end <= start:
            continue
        side = 0 if contact.joint == "LeftFoot" else 1
        support[side, start:end] = np.maximum(support[side, start:end], height)
    return support


def measure(motion: Motion, span: tuple[int, int] | None = None, *, scene: Scene | None = None) -> Quality:
    """Measures the whole motion, or the frames ``span`` (end exclusive) of it."""
    names = [str(n) for n in motion.joint_names]
    positions = joint_positions(motion)
    frames, fps = len(positions), motion.fps
    start, end = span if span is not None else (0, frames)
    floor = motion.rest_positions[:, 1].min()  # the floor under the T-pose

    heights, grounds = [], []
    for side in _SIDES:
        feet = [i for i, n in enumerate(names) if n in (side + "Foot", side + "ToeBase", side + "ToeEnd")]
        if not feet:
            raise CameraFluxError(f"Cannot measure this motion: it has no joint named {side}Foot.")
        # height of the sole: each joint less its height above the floor in the T-pose
        heights.append((positions[:, feet, 1] - (motion.rest_positions[feet, 1] - floor)).min(1))
        grounds.append(positions[:, feet[min(1, len(feet) - 1)]][:, [0, 2]])
    raw_heights = np.stack(heights, 1)
    raw_low = raw_heights.min(1)
    if scene is not None:
        # a foot resting on a step, ledge or wall is measured against that surface, not y = 0
        support_height = _scene_support(scene, frames)
        heights = raw_heights - support_height.T
        low = heights.min(1)
    else:
        heights, low = raw_heights, raw_low
    support = minimum_filter1d(low, int(round(fps)) | 1, mode="nearest")

    def inside(values: np.ndarray, offset: int) -> np.ndarray:
        """The entries of a difference series whose centre frame lies in the span."""
        centre = np.arange(len(values)) + offset
        return values[(centre >= start) & (centre < end)]

    def percentile(values: np.ndarray) -> float:
        return float(np.percentile(values, 95)) if values.size else 0.0

    floating = float(np.maximum(support[start:end], 0).mean() * 100)
    sinking = float(np.maximum(-raw_low[start:end], 0).mean() * 100)

    slide = 0.0
    if frames > 1:
        speed = np.linalg.norm(np.diff(np.stack(grounds, 1), axis=0), axis=2) * fps * 100
        lower = heights[:-1].argmin(1)
        down = (low < support + CONTACT_HEIGHT)
        contact = down[:-1] & down[1:]
        values = inside(np.where(contact, speed[np.arange(frames - 1), lower], np.nan), 0)
        if np.isfinite(values).any():
            slide = float(np.nanmedian(values))

    pop = 0.0
    limbs = [i for i, n in enumerate(names) if n in _LIMBS]
    if frames > 2 and limbs:
        local = motion.rotations[:, limbs]
        step = (np.swapaxes(local[:-1], -1, -2) @ local[1:]).reshape(-1, 3, 3)
        velocity = np.degrees(Rotation.from_matrix(step).as_rotvec()).reshape(frames - 1, len(limbs), 3) * fps
        pop = percentile(inside(np.linalg.norm(np.diff(velocity, axis=0), axis=2) * fps, 1))

    jerk = 0.0
    ends = [i for i, n in enumerate(names) if n in _ENDS]
    if frames > 3 and ends:
        jerk = percentile(inside(np.linalg.norm(np.diff(positions[:, ends], 3, axis=0), axis=2) * fps**3, 1))

    total = 100.0 - (_penalty(floating, 0, 0.5, 60) + _penalty(sinking, 0, 1 / 3, 15) + _penalty(slide, 5, 4, 20)
                     + _penalty(pop, 3000, 300, 15) + _penalty(jerk, 500, 150, 15))
    return Quality(floating, sinking, slide, pop, jerk, max(0.0, total))


def read_bvh(path: Path) -> Motion:
    """Reads the BVH layout that camera-flux writes (root position, Z-Y-X rotations, metres)."""
    path = Path(path)
    try:
        words = path.read_text(encoding="ascii").split()
        names, parents, offsets, stack = [], [], [], []
        i = 0
        while words[i] != "MOTION":
            word = words[i]
            if word in ("ROOT", "JOINT"):
                parents.append(stack[-1] if stack else -1)
                stack.append(len(names))
                names.append(words[i + 1])
                i += 2
            elif word == "OFFSET":
                offsets.append([float(v) for v in words[i + 1:i + 4]])
                i += 4
            elif word == "CHANNELS":
                count = int(words[i + 1])
                expected = ["Zrotation", "Yrotation", "Xrotation"]
                if len(names) == 1:
                    expected = ["Xposition", "Yposition", "Zposition"] + expected
                if words[i + 2:i + 2 + count] != expected:
                    raise ValueError("unknown channel order")
                i += 2 + count
            elif word == "End":  # End Site { OFFSET x y z }
                i += 8
            else:
                if word == "}":
                    stack.pop()
                i += 1
        frames, frame_time = int(words[i + 2]), float(words[i + 5])
        data = np.array(words[i + 6:], float).reshape(frames, 3 + 3 * len(names))
        rest = np.array(offsets, float)
        for j in range(1, len(names)):
            rest[j] += rest[parents[j]]
        rotations = Rotation.from_euler("ZYX", data[:, 3:].reshape(-1, 3), degrees=True).as_matrix()
        return Motion(1 / frame_time, np.array(names), np.array(parents), rest,
                      np.tile(np.eye(3), (len(names), 1, 1)), rotations.reshape(frames, len(names), 3, 3), data[:, :3])
    except (OSError, ValueError, IndexError, ZeroDivisionError) as exc:
        raise CameraFluxError(f"Cannot read {path}: {exc}. Give a motion.bvh that camera-flux wrote.") from exc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m camera_flux.quality",
                                     description="Score motions from 0 (bad) to 100 (clean).")
    parser.add_argument("paths", nargs="+", type=Path, help="output folders or motion.bvh files")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    results = []
    try:
        for path in args.paths:
            motion = read_bvh(path / "motion.bvh" if path.is_dir() else path)
            results.append({"path": str(path), **asdict(measure(motion))})
    except CameraFluxError as exc:
        print(exc, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(results, indent=2))
    else:
        for r in results:
            print(f"{r['total']:5.1f}  floating {r['floating_cm']:.1f} cm  sinking {r['sinking_cm']:.1f} cm  "
                  f"slide {r['slide_cm_s']:.0f} cm/s  pops {r['pop_deg_s2']:.0f} deg/s2  "
                  f"jitter {r['jerk_m_s3']:.0f} m/s3  {r['path']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
