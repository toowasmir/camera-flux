"""Correcting itself: move the motion onto what the picture showed (see docs/ARCHITECTURE.md).

Each round fits a small change of the root and of the seen body joints to the 2D keypoints, keeps
planted feet still on the floor, and is kept only if the likeness rises and the quality holds.
One camera cannot see depth, so changes towards the camera are held back strongly.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from camera_flux import likeness, quality
from camera_flux.types import Evidence, Motion, Scene, joint_positions

from ._feet import _gate, _scene_targets
from ._solve import _exp_numpy, _fit, _log, _seen

STRETCH_S, WORSE = 0.3, 1.0  # a stretch whose error rises more (percent of the height) goes back
# one per round: (how strongly the input is held, how strongly the feet are planted, jerk allowed)
# Fast moves shake more than JERK allows, and then a later, looser round is the one that is kept.
ROUNDS = ((1.0, 1.0, 1.0), (1.0, 1.0, 3.0), (3.0, 1.0, 3.0), (3.0, 0.1, 6.0))
MIN_GAIN = 1.0  # likeness points; less is not worth another round


@dataclass
class RefineResult:
    motion: Motion
    before: likeness.Likeness
    after: likeness.Likeness
    rounds: int  # rounds that were kept


def _contact_drift(motion: Motion, scene: Scene | None) -> float | None:
    """Mean gap and frame-to-frame slip of all non-floor scene contacts, in metres."""
    targets = _scene_targets(motion, scene)
    if not targets:
        return None
    positions = joint_positions(motion)
    gaps, slips = [], []
    for target in targets:
        span = target.frames
        diff = positions[span, target.joint] - target.target
        if target.plane_only:
            gaps.append(np.abs(diff @ target.normal))
        else:
            gaps.append(np.linalg.norm(diff, axis=1))
        if len(span) > 1:
            slips.append(np.linalg.norm(np.diff(positions[span, target.joint], axis=0), axis=1))
    gap = float(np.mean(np.concatenate(gaps)))
    slip = float(np.mean(np.concatenate(slips))) if slips else 0.0
    return gap + slip


def refine(motion: Motion, evidence: Evidence, intrinsics: np.ndarray, *, rounds: int = 4,
           scene: Scene | None = None) -> RefineResult:
    before = likeness.measure(motion, evidence, intrinsics)
    best, after, kept = motion, before, 0
    seen = _seen(motion, evidence)
    if seen.any():
        lowest_quality = quality.measure(motion, scene=scene).total - 1.0
        drift = _contact_drift(motion, scene) if scene is not None else None
        for round_ in range(rounds):
            hold, plant, loose = ROUNDS[min(round_, len(ROUNDS) - 1)]
            candidate = _fit(motion, best, evidence, intrinsics, seen, (hold, plant, loose), scene)
            candidate = _guard(motion, candidate, evidence, intrinsics, before.error)
            score = likeness.measure(candidate, evidence, intrinsics)
            if quality.measure(candidate, scene=scene).total < lowest_quality:
                continue
            gain = score.total - after.total
            new_drift = _contact_drift(candidate, scene) if scene is not None else None
            accepted = gain > 0
            if not accepted and drift is not None and new_drift is not None:
                # already high likeness: lock scene contacts if likeness holds and contact drift drops
                accepted = score.total >= after.total and new_drift < drift - max(1e-3, 0.01 * drift)
            if not accepted:
                continue
            best, after, kept = candidate, score, kept + 1
            if new_drift is not None:
                drift = new_drift
            if gain < MIN_GAIN:
                break
    return RefineResult(best, before, after, kept)


def _guard(original: Motion, candidate: Motion, evidence: Evidence, intrinsics: np.ndarray,
           before: np.ndarray) -> Motion:
    """``candidate``, but back to ``original`` in every stretch that left the video clearly more than it."""
    frames = len(before)
    size = min(max(1, round(STRETCH_S * original.fps)), frames)
    back = np.zeros(frames, dtype=bool)
    guarded = candidate
    while True:
        rise = np.nan_to_num(likeness.measure(guarded, evidence, intrinsics).error - before)
        worse = np.convolve(rise, np.ones(size) / size, "valid") > WORSE
        bad = np.convolve(worse, np.ones(size)) > 0
        if not (bad & ~back).any():
            return guarded
        back |= bad
        guarded = _blend(original, candidate, _gate(~back))


def _blend(original: Motion, candidate: Motion, keep: np.ndarray) -> Motion:
    """The share ``keep`` (T,) of the way from ``original`` to ``candidate``; 0 and 1 are exact."""
    change = _log(np.swapaxes(original.rotations, -1, -2) @ candidate.rotations)
    rotations = original.rotations @ _exp_numpy(change * keep[:, None, None])
    root = original.root_positions + keep[:, None] * (candidate.root_positions - original.root_positions)
    unchanged = (original.rotations == candidate.rotations).all((-1, -2)) | (keep == 0)[:, None]
    rotations = np.where(unchanged[..., None, None], original.rotations, rotations)
    rotations = np.where((keep == 1)[:, None, None, None], candidate.rotations, rotations)
    root = np.where((keep == 0)[:, None], original.root_positions, root)
    root = np.where((keep == 1)[:, None], candidate.root_positions, root)
    return replace(original, rotations=rotations, root_positions=root)
