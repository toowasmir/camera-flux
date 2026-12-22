"""Did the camera stand still? Cheap optical flow on the background of downscaled frames.

The actor's box is masked out. Points are followed from a key frame, which is renewed
once a second or when too few points survive, so that small errors do not add up.
Traffic, water or a crowd can fill most of the picture in front of a still camera, so
points of the first frame that never leave their place overrule that result.
Memory: two key frames, one frame and a few numbers per frame.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Literal

import cv2
import numpy as np

ANALYSIS_SIDE = 480  # longer side of the analysed frames, px
MOVED_SHIFT_FRACTION = 0.01  # of the longer side; hand shake of a pixel stays well below
MOVED_SCALE = 0.015  # zoom or forward movement
STILL_PIXELS = 1.0
MAX_STILL_ERROR = 0.4  # of the standard deviation of the patch
# Logos, subtitles and black borders stay in place in a moving shot too: still points
# count only away from the edge, and only when they are spread over the picture.
EDGE_FRACTION = 0.15
STILL_FRAME_FRACTION = 0.9
MIN_STILL_EXTENT = 0.15  # of the width and of the height
MIN_POINTS = 12
MAX_LOST_FRACTION = 0.2
BOX_MARGIN = 0.08  # actor box is grown by this fraction on every side
# Mean grey-level change of the background below which an untrackable scene counts as still.
STILL_DIFFERENCE = 4.0

CameraState = Literal["still", "moved", "unknown"]


def _background(shape: tuple[int, int], box: np.ndarray) -> np.ndarray:
    mask = np.full(shape, 255, dtype=np.uint8)
    x0, y0, x1, y1 = (float(v) for v in box)
    mx, my = BOX_MARGIN * (x1 - x0), BOX_MARGIN * (y1 - y0)
    mask[
        max(0, int(y0 - my)) : max(0, int(np.ceil(y1 + my))),
        max(0, int(x0 - mx)) : max(0, int(np.ceil(x1 + mx))),
    ] = 0
    return mask


def _follow(key: np.ndarray, gray: np.ndarray, points: np.ndarray, mask: np.ndarray):
    """Return the 3x3 motion from ``key`` to ``gray`` and the inlier count, or ``(None, 0)``."""
    if points is None or len(points) < MIN_POINTS:
        return None, 0
    ahead, found, _ = cv2.calcOpticalFlowPyrLK(key, gray, points, None)
    back, found_back, _ = cv2.calcOpticalFlowPyrLK(gray, key, ahead, None)
    p0, p1 = points.reshape(-1, 2), ahead.reshape(-1, 2)
    ok = (found.ravel() == 1) & (found_back.ravel() == 1)
    ok &= np.linalg.norm(back.reshape(-1, 2) - p0, axis=1) < 1.0
    # Points now covered by the actor say nothing about the camera.
    xy = np.clip(np.rint(p1).astype(int), 0, [gray.shape[1] - 1, gray.shape[0] - 1])
    ok &= mask[xy[:, 1], xy[:, 0]] > 0
    if ok.sum() < MIN_POINTS:
        return None, 0
    affine, inliers = cv2.estimateAffinePartial2D(p0[ok], p1[ok], ransacReprojThreshold=1.5)
    if affine is None or inliers.sum() < MIN_POINTS:
        return None, 0
    return np.vstack([affine, [0.0, 0.0, 1.0]]), int(inliers.sum())


def _still_background(first: np.ndarray, gray: np.ndarray, points: np.ndarray, mask: np.ndarray) -> bool:
    """True when points spread over the picture are exactly where they were in ``first``."""
    if points is None or len(points) < MIN_POINTS:
        return False
    ahead, found, error = cv2.calcOpticalFlowPyrLK(first, gray, points, None)
    p0, p1 = points.reshape(-1, 2), ahead.reshape(-1, 2)
    height, width = gray.shape
    size = np.array([width, height])
    inner = ((p0 > EDGE_FRACTION * size) & (p0 < (1 - EDGE_FRACTION) * size)).all(axis=1)
    xy = np.clip(np.rint(p0).astype(int), 0, size - 1)
    still = inner & (found.ravel() == 1) & (mask[xy[:, 1], xy[:, 0]] > 0)
    still &= np.linalg.norm(p1 - p0, axis=1) < STILL_PIXELS
    # Sensor noise on a plain wall also "stays put": there the patch does not match itself
    # any better than its own spread. LK compares patches of 21 x 21 pixels.
    values = first.astype(np.float32)
    variance = cv2.blur(values * values, (21, 21)) - cv2.blur(values, (21, 21)) ** 2
    spread = np.sqrt(np.maximum(variance[xy[:, 1], xy[:, 0]], 0.0))
    still &= error.ravel() < MAX_STILL_ERROR * spread
    if still.sum() < MIN_POINTS:
        return False
    # A line of text is flat and a badge is small; a room behind a crowd is neither.
    low, high = np.percentile(p0[still], [5, 95], axis=0)
    return bool(((high - low) >= MIN_STILL_EXTENT * size).all())


def measure_camera_motion(
    frames_rgb: Iterable[np.ndarray],
    boxes_xyxy: np.ndarray,
    *,
    key_interval: int = 30,
) -> tuple[CameraState, float]:
    """Return ``(state, shift)``; ``shift`` is a fraction of the longer picture side.

    ``"unknown"`` means that the picture changed but the background could not be followed.
    """
    key = points = first = first_mask = None
    key_motion = np.eye(3)
    key_age = 0
    shifts: list[float] = []
    differences: list[float] = []
    scales: list[float] = []
    still: list[bool] = []
    lost = 0
    for frame, box in zip(frames_rgb, boxes_xyxy):
        scale = ANALYSIS_SIDE / max(frame.shape[:2])
        gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        mask = _background(gray.shape, np.asarray(box) * scale)
        motion = None
        if key is None:
            first, first_mask = gray, mask
            first_points = cv2.goodFeaturesToTrack(gray, 600, 0.01, 7, mask=mask)
            height, width = gray.shape
            probes = np.array(
                [[x * width, y * height, 1.0] for x in (0.25, 0.75) for y in (0.25, 0.75)]
            ).T
        else:
            both = (mask > 0) & (first_mask > 0)
            if both.any():
                differences.append(float(cv2.absdiff(gray, first)[both].mean()))
            still.append(_still_background(first, gray, first_points, mask))
            step, count = _follow(key, gray, points, mask)
            key_age += 1
            if step is None:
                lost += 1
            else:
                motion = step @ key_motion
                shifts.append(float(np.abs((motion @ probes - probes)[:2]).max()))
                scales.append(abs(float(np.hypot(motion[0, 0], motion[1, 0])) - 1.0))
            if step is not None and count >= 0.5 * len(points) and key_age < key_interval:
                continue
        # New key frame. After a lost frame the last known motion is carried on.
        key, key_age = gray, 0
        if motion is not None:
            key_motion = motion
        points = cv2.goodFeaturesToTrack(gray, 400, 0.01, 7, mask=mask)

    followed = len(shifts)
    shift = float(np.percentile(shifts, 95)) / ANALYSIS_SIDE if followed else 0.0
    if still and np.mean(still) >= STILL_FRAME_FRACTION:
        return "still", shift
    if shift > MOVED_SHIFT_FRACTION or (scales and np.percentile(scales, 95) > MOVED_SCALE):
        return "moved", shift
    if lost > MAX_LOST_FRACTION * (followed + lost):
        changed = np.percentile(differences, 95) if differences else np.inf
        return ("still" if changed < STILL_DIFFERENCE else "unknown"), shift
    return "still", shift
