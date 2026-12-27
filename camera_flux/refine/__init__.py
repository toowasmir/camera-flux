"""Correcting itself: move the motion onto what the picture showed (see docs/ARCHITECTURE.md).

Each round fits a small change of the root and of the seen body joints to the 2D keypoints, keeps
planted feet still on the floor, and is kept only if the likeness rises and the quality holds.
One camera cannot see depth, so changes towards the camera are held back strongly.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from camera_flux import likeness, quality
from camera_flux.types import Evidence, Motion

from ._feet import _gate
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


def refine(motion: Motion, evidence: Evidence, intrinsics: np.ndarray, *, rounds: int = 4) -> RefineResult:
    before = likeness.measure(motion, evidence, intrinsics)
    best, after, kept = motion, before, 0
    seen = _seen(motion, evidence)
    if seen.any():
        lowest_quality = quality.measure(motion).total - 1.0
        for round_ in range(rounds):
            hold, plant, loose = ROUNDS[min(round_, len(ROUNDS) - 1)]
            candidate = _fit(motion, best, evidence, intrinsics, seen, (hold, plant, loose))
            candidate = _guard(motion, candidate, evidence, intrinsics, before.error)
            score = likeness.measure(candidate, evidence, intrinsics)
            if score.total <= after.total or quality.measure(candidate).total < lowest_quality:
                continue
            gain = score.total - after.total
            best, after, kept = candidate, score, kept + 1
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
