"""Let a motion model make the parts in which the picture did not show the legs.

Frames that were seen are never replaced by themselves: they are the keyframes. Within a filled span, a
seen upper body is not replaced either: only the legs come from the model. A caller of make_versions can
also name spans and ask for the whole body. See docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Literal

import numpy as np
from scipy.ndimage import label
from scipy.spatial.transform import Rotation, Slerp

from camera_flux import quality
from camera_flux.types import CameraFluxError, Motion, joint_positions

from . import _compose, _model

__all__ = ["Contact", "FillResult", "SpanVersions", "Version", "fill_hidden", "make_versions"]

MODEL_FPS = 30
SEEN, SURELY_SEEN = 0.6, 0.7  # mean 2D confidence of the legs; hysteresis
MIN_SPAN_S = 0.3
MAX_SPAN_S = 8.0  # longest span that a caller can ask for
BLEND_S = 0.2
MAX_GROUP = 240  # model frames from the first to the last hidden one in a window, leaving room for keyframes
KEY_STEP = 8  # full-body keyframes in seen parts, and hands in hidden parts (model frames)
CONTACT_STEP = 4
GAP_WEIGHT = 0.5  # score points per cm that a variant leaves a joint that was seen
CONTACT_WEIGHT = 0.5  # score points per cm from a contact position
KEEP_MARGIN = 5.0  # the input of a hidden span is a guess: its smoother score must be this far ahead to keep it
# two versions look different if some joint is, on average over the span, this far apart (metres)
DIFFERENT_M = 0.05
_LEGS = tuple(side + part for side in ("Left", "Right") for part in ("Leg", "Shin", "Foot", "ToeBase", "ToeEnd"))
_UPPER = ("Head", "LeftForeArm", "RightForeArm", "LeftHand", "RightHand")
_HANDS = ("LeftHand", "RightHand")


@dataclass
class Contact:
    """A hand or foot that rests on something from ``start`` to ``end`` (clip frames, end exclusive)."""

    joint: str
    start: int
    end: int
    position: np.ndarray | None  # world metres; None: where the joint is on the first frame


@dataclass
class Version:
    """One way the frames of a span can go, already blended with its surroundings."""

    rotations: np.ndarray  # (span, J, 3, 3)
    root_positions: np.ndarray  # (span, 3)
    score: float
    kind: Literal["read", "ai"]
    seed: int


@dataclass
class SpanVersions:
    start: int
    end: int  # exclusive
    versions: list[Version]  # versions[0] is the motion as it was read
    chosen: int


@dataclass
class FillResult:
    motion: Motion
    spans: list[tuple[int, int]]  # clip frames that were generated, end exclusive


def hidden_spans(confidence: np.ndarray, names: Sequence[str], fps: float) -> list[tuple[int, int]]:
    """Runs of frames without legs: below SURELY_SEEN throughout and below SEEN somewhere."""
    legs = confidence[:, [i for i, n in enumerate(names) if n in _LEGS]]
    if not legs.size:
        return []
    mean = legs.mean(1)
    runs, count = label(mean < SURELY_SEEN)
    spans = []
    for run in range(1, count + 1):
        frames = np.flatnonzero((runs == run) & (mean < SEEN))
        if not len(frames):
            continue
        # the run starts where the legs are really lost, and ends where they are surely back
        start, end = int(frames[0]), int(np.flatnonzero(runs == run)[-1]) + 1
        if end - start >= MIN_SPAN_S * fps:
            spans.append((start, end))
    return spans


def _resample(rotations: np.ndarray, root: np.ndarray, samples: np.ndarray):
    """``samples`` are fractional frame numbers."""
    times = np.arange(len(root), dtype=float)
    samples = np.clip(samples, 0, len(root) - 1)
    if len(root) == 1:
        return rotations[samples.astype(int)], root[samples.astype(int)]
    out = np.stack([Slerp(times, Rotation.from_matrix(rotations[:, j]))(samples).as_matrix()
                    for j in range(rotations.shape[1])], 1)
    return out, np.stack([np.interp(samples, times, root[:, k]) for k in range(3)], 1)


def _model_range(start: int, end: int, fps: float, count: int) -> tuple[int, int]:
    """The model frames that are interpolated from any hidden clip frame of [start, end).

    Model frame i lies at clip frame i * fps / MODEL_FPS: it is clean only at or before start - 1,
    or at or after end. The margin absorbs rounding where that division should be exact.
    """
    first = max(0, math.floor((start - 1) * MODEL_FPS / fps + 1e-6) + 1)
    first = min(first, count - 1)
    return first, min(count, max(first + 1, math.ceil(end * MODEL_FPS / fps - 1e-6)))


def _windows(spans: list[tuple[int, int]], frames: int, longest: int = MAX_GROUP):
    """Groups model-frame spans into windows: yields (first, length, spans of the group)."""
    groups: list[list] = []
    for span in spans:
        if span[1] - span[0] > longest:
            continue  # too long for the model to invent: the input stays
        if groups and span[1] - groups[-1][0][0] <= MAX_GROUP:
            groups[-1].append(span)
        else:
            groups.append([span])
    length = min(frames, _model.MAX_FRAMES)
    for group in groups:
        centre = (group[0][0] + group[-1][1]) // 2
        yield int(np.clip(centre - length // 2, 0, frames - length)), length, group


def _constraints(hidden, contacts, confidence, names):
    """Keyframes and end-effector targets of one window (model frames, relative to the window)."""
    seen = np.flatnonzero(~hidden)
    changes = np.flatnonzero(np.diff(hidden.astype(int)) != 0)
    keyframes = sorted(set(seen[::KEY_STEP].tolist()) | {int(e + 1 if hidden[e] else e) for e in changes})
    effectors: dict[int, dict] = {}
    for frame in np.flatnonzero(hidden)[::KEY_STEP]:
        for hand in _HANDS:  # an unseen hand would pin height, path and heading to a guess
            if confidence[frame, names.index(hand)] > SEEN:
                effectors.setdefault(int(frame), {})[hand] = None
    for joint, start, end, position in contacts:
        frames = sorted(set(range(start, end, CONTACT_STEP)) | {end - 1})
        for frame in frames:
            if 0 <= frame < len(hidden) and hidden[frame]:
                effectors.setdefault(frame, {})[joint] = position
    return keyframes, effectors


def _pinned(pins, contacts, frames: int, fps: float, span) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """For each joint with a contact: (how firmly it is held, where) on every frame of the span."""
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for contact, (joint, _, _, position) in zip(contacts, pins):
        on = np.zeros(frames, bool)
        on[contact.start:contact.end] = True
        weight = _compose.ramp(on, BLEND_S * fps)[slice(*span)]
        held, at = out.get(joint, (np.zeros(len(weight)), np.zeros((len(weight), 3))))
        at = np.where((weight > held)[:, None], position, at)
        out[joint] = np.maximum(held, weight), at
    return out


def _blend_weight(span: tuple[int, int], frames: int, fps: float) -> np.ndarray:
    """How much of the generated motion each frame of the span takes. 1 away from the seen frames."""
    start, end = span
    ramp = round(BLEND_S * fps) + 1
    k = np.arange(start, end)
    distance = np.full(len(k), float(ramp))
    if start > 0:
        distance = np.minimum(distance, k - start + 1)
    if end < frames:
        distance = np.minimum(distance, end - k)
    x = distance / ramp
    return x * x * (3 - 2 * x)


def _splice(motion: Motion, span, rotations: np.ndarray, root: np.ndarray) -> Motion:
    """``motion`` with the span replaced by the generated values (given for the span only)."""
    start, end = span
    weight = _blend_weight(span, len(motion.rotations), motion.fps)
    new_rotations, new_root = motion.rotations.copy(), motion.root_positions.copy()
    old = motion.rotations[start:end]
    turn = Rotation.from_matrix((np.swapaxes(old, -1, -2) @ rotations).reshape(-1, 3, 3)).as_rotvec()
    turn = turn.reshape(end - start, -1, 3) * weight[:, None, None]
    mixed = old @ Rotation.from_rotvec(turn.reshape(-1, 3)).as_matrix().reshape(old.shape)
    unchanged = np.isclose(old, rotations, atol=1e-9).all((-1, -2))
    new_rotations[start:end] = np.where(unchanged[..., None, None], old, mixed)
    old_root = motion.root_positions[start:end]
    new_root[start:end] = old_root + (root - old_root) * weight[:, None]
    return replace(motion, rotations=new_rotations, root_positions=new_root)


def _score(candidate: Motion, original: np.ndarray, span, confidence, contacts) -> float:
    """Quality of the span, less what it loses of the seen joints and of the contacts."""
    start, end = span
    names = [str(n) for n in candidate.joint_names]
    positions = joint_positions(candidate)
    score = quality.measure(candidate, span).total
    upper = [names.index(n) for n in _UPPER if n in names]
    seen = confidence[start:end][:, upper] > SEEN
    if seen.any():
        gap = np.linalg.norm(positions[start:end][:, upper] - original[start:end][:, upper], axis=2)
        score -= GAP_WEIGHT * 100 * gap[seen].mean()
    gaps = []
    for contact in contacts:
        first, last = max(contact.start, start), min(contact.end, end)
        if first >= last:
            continue
        joint = names.index(contact.joint)
        target = contact.position if contact.position is not None else original[contact.start, joint]
        gaps.extend(np.linalg.norm(positions[first:last, joint] - target, axis=1))
    if gaps:
        score -= CONTACT_WEIGHT * 100 * float(np.mean(gaps))
    return score


def _checked(spans: Sequence[tuple[int, int]], frames: int, fps: float) -> list[tuple[int, int]]:
    """The caller's spans, in order and with overlapping ones joined."""
    merged: list[tuple[int, int]] = []
    for start, end in sorted((int(a), int(b)) for a, b in spans):
        if not 0 <= start < end <= frames:
            raise CameraFluxError(f"The part from {start / fps:.2f} to {end / fps:.2f} s lies outside the video, "
                                  f"which is {frames / fps:.2f} s long.")
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    for start, end in merged:
        part = f"The part from {start / fps:.2f} to {end / fps:.2f} s"
        if (start, end) == (0, frames):
            raise CameraFluxError(f"{part} is the whole video. Leave something before or after it, "
                                  "so that there is something to start from.")
        if end - start < int(MIN_SPAN_S * fps):
            raise CameraFluxError(f"{part} is too short: give at least {MIN_SPAN_S:g} seconds.")
        if end - start > round(MAX_SPAN_S * fps):
            raise CameraFluxError(f"{part} is too long: the motion model can make at most "
                                  f"{MAX_SPAN_S:g} seconds at once.")
    return merged


def _distance(a: np.ndarray, b: np.ndarray) -> float:
    """How different two sets of joint positions (span, J, 3) look: the joint that is farthest apart on average."""
    return float(np.linalg.norm(a - b, axis=2).mean(0).max())


def make_versions(motion: Motion, confidence: np.ndarray | None, weights_dir: Path, *,
                  spans: Sequence[tuple[int, int]] | None = None, whole_body: bool = False,
                  contacts: Sequence[Contact] = (), seed: int = 0, variants: int = 8,
                  keep: int = 4) -> list[SpanVersions]:
    """Several versions of each span; the read motion is always the first.

    ``spans`` None: the parts whose legs were not seen. Given (clip frames, end exclusive): these are made
    again, also where the legs were seen. ``whole_body`` takes the whole body from the model; otherwise a
    seen upper body stays (``confidence`` None counts as seen here). Up to ``keep`` AI versions follow the
    read one, best first, each visibly different from the others. ``chosen`` is the best AI version unless
    even that one is more than KEEP_MARGIN points below the read motion (missing a contact by 10 cm more
    than the read motion costs those 5 points).
    """
    given = spans is not None
    if not given and confidence is None:
        return []
    frames, fps = len(motion.rotations), motion.fps
    names = [str(n) for n in motion.joint_names]
    if confidence is not None and confidence.shape != (frames, len(names)):
        raise ValueError(f"confidence has shape {confidence.shape}, expected {(frames, len(names))}")
    for contact in contacts:
        if contact.joint not in _model.EFFECTORS or not 0 <= contact.start < min(contact.end, frames):
            raise ValueError(f"invalid contact: {contact}")
    if keep < 1:
        raise ValueError("keep must be at least 1")
    if given:
        spans = _checked(spans, frames, fps)
        if confidence is None:
            confidence = np.ones((frames, len(names)))
    else:
        spans = hidden_spans(confidence, names, fps)
    if whole_body:  # nothing that was read holds the new body back
        confidence = np.zeros((frames, len(names)))
    hidden = np.zeros(frames, bool)
    for start, end in spans:
        hidden[start:end] = True
    if not spans or hidden.all():  # without one seen frame there is nothing to build on
        if given and spans:
            raise CameraFluxError("These parts cover the whole video. Leave something to start from.")
        return []

    count = max(1, round(frames / fps * MODEL_FPS))
    to_clip = np.arange(count) / MODEL_FPS * fps  # clip frame number of every model frame
    rotations, root = _resample(motion.rotations, motion.root_positions, to_clip)
    # the worse of the two clip frames around a model frame: interpolating would see an unseen hand
    t = np.minimum(to_clip, frames - 1)
    confidence30 = np.minimum(confidence[np.floor(t + 1e-6).astype(int)], confidence[np.ceil(t - 1e-6).astype(int)])
    clip_span = {}  # model-frame span -> clip span
    hidden30 = np.zeros(count, bool)
    for start, end in spans:
        first, last = _model_range(start, end, fps, count)
        clip_span[first, last] = (start, end)
        hidden30[first:last] = True
    # a span of the longest allowed length can touch a few model frames more
    longest = MAX_GROUP + math.ceil(MODEL_FPS / fps) + 2 if given else MAX_GROUP
    windows = [w for w in _windows(list(clip_span), count, longest) if not hidden30[w[0]:w[0] + w[1]].all()]
    if given and sum(len(w[2]) for w in windows) < len(spans):
        raise CameraFluxError("Too little is left around this part to start from. Make it shorter.")
    if not windows:
        return []

    upper = _compose.upper_weight(confidence, names, fps, SEEN, round(MIN_SPAN_S * fps))
    positions = joint_positions(motion)
    body = [i for i, n in enumerate(names) if not any(k in n for k in _model._FINGERS)]
    pins = []
    for c in contacts:
        position = c.position if c.position is not None else positions[c.start, names.index(c.joint)]
        pins.append((c.joint, int(round(c.start / fps * MODEL_FPS)),
                     int(round(min(c.end, frames) / fps * MODEL_FPS)), np.asarray(position, float)))

    result, out = motion, []
    model = _model.load(weights_dir)
    try:
        for index, (first, length, group) in enumerate(windows):
            window = slice(first, first + length)
            keyframes, effectors = _constraints(
                hidden30[window], [(j, a - first, max(b - first, a - first + 1), p) for j, a, b, p in pins],
                confidence30[window], names)
            if not keyframes:
                continue
            new_rotations, new_root = model.generate(
                names, motion.rest_positions, rotations[window], root[window], hidden30[window], keyframes, effectors,
                seed=seed + index, variants=variants)
            for span30 in group:
                span = clip_span[span30]
                at = np.arange(*span) / fps * MODEL_FPS - first  # window frame of every clip frame
                keep_upper, edge = upper[slice(*span)], _blend_weight(span, frames, fps)
                pinned = _pinned(pins, contacts, frames, fps, span)
                candidates = []
                for variant_rotations, variant_root in zip(new_rotations, new_root):
                    taken = _resample(variant_rotations, variant_root, at)
                    candidates.append(_compose.compose(result, _splice(result, span, *taken), *taken,
                                                       span, keep_upper, edge, pinned))
                scores = [_score(c, positions, span, confidence, contacts) for c in candidates]
                read = _score(result, positions, span, confidence, contacts)

                def version(source: Motion, score: float, kind: str, made_with: int) -> Version:
                    return Version(source.rotations[slice(*span)].copy(), source.root_positions[slice(*span)].copy(),
                                   float(score), kind, made_with)

                versions, shown = [version(result, read, "read", 0)], []
                for i in np.argsort(-np.asarray(scores), kind="stable"):
                    at_joints = joint_positions(replace(motion, rotations=candidates[i].rotations[slice(*span)],
                                                        root_positions=candidates[i].root_positions[slice(*span)]))
                    if all(_distance(at_joints[:, body], other) >= DIFFERENT_M for other in shown):
                        shown.append(at_joints[:, body])
                        versions.append(version(candidates[i], scores[i], "ai", seed + index))
                        if len(shown) == keep:
                            break
                chosen = int(max(scores) >= read - KEEP_MARGIN)
                if chosen:
                    result = candidates[int(np.argmax(scores))]
                out.append(SpanVersions(*span, versions, chosen))
    finally:
        model.close()
    return out


def fill_hidden(motion: Motion, confidence: np.ndarray | None, weights_dir: Path, *,
                contacts: Sequence[Contact] = (), seed: int = 0, variants: int = 8) -> FillResult:
    """Fills the spans without visible legs with the chosen version of ``make_versions``.

    Returns ``motion`` itself if there is nothing to do.
    """
    made = [s for s in make_versions(motion, confidence, weights_dir, contacts=contacts, seed=seed,
                                     variants=variants, keep=1) if s.chosen]
    if not made:
        return FillResult(motion, [])
    rotations, root = motion.rotations.copy(), motion.root_positions.copy()
    for span in made:
        version = span.versions[span.chosen]
        rotations[span.start:span.end] = version.rotations
        root[span.start:span.end] = version.root_positions
    return FillResult(replace(motion, rotations=rotations, root_positions=root),
                      [(s.start, s.end) for s in made])
