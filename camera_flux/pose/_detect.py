"""Strided person detection + linear box interpolation using GEM-X's YOLOX + ByteTrack."""

from __future__ import annotations

import logging
import warnings
from collections import defaultdict

import numpy as np

from gem.common.detectors.bytetrack import ByteTracker
from gem.common.detectors.tracks import (
    TrackResult,
    smooth_boxes,
    square_crops,
)

logger = logging.getLogger(__name__)


def _box_area(box: np.ndarray) -> float:
    return float(max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]))


def _format_frame(frame_idx: int, fps: float | None) -> str:
    if fps is not None and fps > 0:
        return f"{frame_idx / fps:.2f}s (frame {frame_idx})"
    return f"frame {frame_idx}"


def _format_span(start_frame: int, end_frame: int, fps: float | None) -> str:
    if fps is not None and fps > 0:
        return f"{start_frame / fps:.2f}s-{end_frame / fps:.2f}s (frames {start_frame}-{end_frame})"
    return f"frames {start_frame}-{end_frame}"


def _stitch_lost_actor_tracks(
    per_sample: list[list[tuple[np.ndarray, int, float]]],
    sample_indices: list[int],
    primary_id: int,
    *,
    fps: float | None = None,
    max_height_ratio: float = 1.75,
    max_center_dist_ratio: float = 0.75,
    min_unjoined_samples: int = 5,
) -> tuple[dict[int, np.ndarray], list[int]]:
    """Join non-overlapping tracks matching the primary actor in both time directions.

    Each candidate track is compared against the nearest already joined segment
    in time. Emits a warning for every joined track, and one combined warning
    for non-trivial unjoined tracks that fall in or overlap with frames where
    the chosen actor was not visible in the primary track.

    Returns ``(accepted_obs_by_sample_pos, accepted_track_ids)``.
    """
    by_tid: dict[int, dict[int, np.ndarray]] = defaultdict(dict)
    area_by_tid: dict[int, float] = defaultdict(float)
    for k, rows in enumerate(per_sample):
        for box, tid, _ in rows:
            box_arr = np.asarray(box, dtype=np.float32)
            tid_i = int(tid)
            by_tid[tid_i][k] = box_arr
            area_by_tid[tid_i] += _box_area(box_arr)

    primary_obs = by_tid[primary_id]
    accepted: dict[int, np.ndarray] = dict(primary_obs)
    accepted_ids = [primary_id]
    accepted_spans: list[tuple[int, int, int]] = [(min(primary_obs), max(primary_obs), primary_id)]

    remaining = [tid for tid in by_tid if tid != primary_id]

    def _nearest_segment_gap(cand_start: int, cand_end: int) -> tuple[int, int, int, int] | None:
        """Return ``(gap, ref_k, cand_k, seg_end_k)`` for nearest non-overlapping segment, or None if overlapping."""
        best: tuple[int, int, int, int] | None = None
        for s_start, s_end, _ in accepted_spans:
            if cand_start <= s_end and cand_end >= s_start:
                return None
            if cand_end < s_start:
                gap = s_start - cand_end
                item = (gap, s_start, cand_end, s_end)
            else:
                gap = cand_start - s_end
                item = (gap, s_end, cand_start, s_start)
            if best is None or gap < best[0]:
                best = item
        return best

    def _check_match(ref_box: np.ndarray, cand_box: np.ndarray) -> str | None:
        h_ref = max(float(ref_box[3] - ref_box[1]), 1.0)
        h_cand = max(float(cand_box[3] - cand_box[1]), 1.0)
        if max(h_cand / h_ref, h_ref / h_cand) > max_height_ratio:
            return "different size"
        cx_ref = 0.5 * float(ref_box[0] + ref_box[2])
        cy_ref = 0.5 * float(ref_box[1] + ref_box[3])
        cx_cand = 0.5 * float(cand_box[0] + cand_box[2])
        cy_cand = 0.5 * float(cand_box[1] + cand_box[3])
        dist = float(np.hypot(cx_cand - cx_ref, cy_cand - cy_ref))
        if dist > max_center_dist_ratio * max(h_ref, h_cand):
            return "too far"
        return None

    # Repeatedly attach the closest compatible non-overlapping segment in either direction.
    while remaining:
        best_join: tuple[int, float, int, int, int] | None = None
        for cand_id in remaining:
            cand_obs = by_tid[cand_id]
            c_start, c_end = min(cand_obs), max(cand_obs)
            nearest = _nearest_segment_gap(c_start, c_end)
            if nearest is None:
                continue
            gap, ref_k, cand_k, _ = nearest
            if _check_match(accepted[ref_k], cand_obs[cand_k]) is not None:
                continue
            key = (gap, -area_by_tid[cand_id], cand_id, ref_k, cand_k)
            if best_join is None or key[:2] < best_join[:2]:
                best_join = key

        if best_join is None:
            break

        _, _, cand_id, ref_k, cand_k = best_join
        cand_obs = by_tid[cand_id]
        c_start, c_end = min(cand_obs), max(cand_obs)
        remaining.remove(cand_id)

        join_span = _format_span(sample_indices[c_start], sample_indices[c_end], fps)
        ref_when = _format_frame(sample_indices[ref_k], fps)
        direction = "before" if c_end < ref_k else "after"
        msg = (
            f"Re-acquired actor track ID {cand_id} and joined it into primary track "
            f"ID {primary_id} at {join_span} ({direction} {ref_when})."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

        accepted.update(cand_obs)
        accepted_ids.append(cand_id)
        accepted_spans.append((c_start, c_end, cand_id))

    primary_start, primary_end = min(primary_obs), max(primary_obs)

    def _matches_primary_edge(cand_obs: dict[int, np.ndarray], c_start: int, c_end: int) -> bool:
        if c_end < primary_start:
            return _check_match(primary_obs[primary_start], cand_obs[c_end]) is None
        if c_start > primary_end:
            return _check_match(primary_obs[primary_end], cand_obs[c_start]) is None
        return False

    # Emit one combined warning for non-trivial unjoined tracks occurring when
    # no accepted track covers the actor, or when a candidate matching the
    # actor's position and size at the gap edge is blocked by a joined segment.
    unjoined_notes: list[str] = []
    for cand_id in sorted(remaining, key=lambda tid: min(by_tid[tid])):
        cand_obs = by_tid[cand_id]
        if len(cand_obs) < min_unjoined_samples:
            continue
        c_start, c_end = min(cand_obs), max(cand_obs)
        outside_accepted = any(k not in accepted for k in cand_obs)
        overlaps_joined = any(
            s_tid != primary_id and c_start <= s_end and c_end >= s_start
            for s_start, s_end, s_tid in accepted_spans
        )
        blocked_match = overlaps_joined and _matches_primary_edge(cand_obs, c_start, c_end)
        if not outside_accepted and not blocked_match:
            continue
        nearest = _nearest_segment_gap(c_start, c_end)
        if nearest is None:
            reason = "overlaps in time with an already joined segment"
        else:
            _, ref_k, cand_k, _ = nearest
            reason = _check_match(accepted[ref_k], cand_obs[cand_k]) or "unmatched"
        span = _format_span(sample_indices[c_start], sample_indices[c_end], fps)
        unjoined_notes.append(f"ID {cand_id} at {span} ({reason})")

    if unjoined_notes:
        msg = (
            f"Kept {len(unjoined_notes)} unjoined track(s) during primary-actor absence: "
            + "; ".join(unjoined_notes)
            + "."
        )
        logger.warning(msg)
        warnings.warn(msg, UserWarning, stacklevel=2)

    return accepted, accepted_ids


def _nearest_sample_indices(all_t: np.ndarray, idx_arr: np.ndarray) -> np.ndarray:
    """Return index of nearest sample in sorted ``idx_arr`` for each ``all_t`` (ties pick left)."""
    pos = np.searchsorted(idx_arr, all_t, side="left")
    right = np.clip(pos, 0, len(idx_arr) - 1)
    left = np.clip(pos - 1, 0, len(idx_arr) - 1)
    pick_right = (all_t - idx_arr[left]) > (idx_arr[right] - all_t)
    return np.where(pick_right, right, left)


def detect_track_strided(
    frames_rgb,
    detector,
    *,
    stride: int = 1,
    bbox_enlarge: float = 1.2,
    tracker_options: dict | None = None,
    fps: float | None = None,
) -> TrackResult:
    """Detect every ``stride``-th frame (plus the last frame) and interpolate boxes.

    Matches ``gem.common.detectors.detect_track``'s output contract, and also
    stitches non-overlapping tracks in both time directions matching the primary
    actor's position and size when the tracker assigns a new ID after an absence.
    Runs in a single streaming pass over ``frames_rgb`` while keeping only one
    frame in RAM.
    """
    frame_count = len(frames_rgb)
    if frame_count == 0:
        raise ValueError("Detection needs at least one decoded RGB frame")
    if stride < 1:
        raise ValueError("stride must be >= 1")

    height, width = frames_rgb[0].shape[:2]
    tracker = ByteTracker(**(tracker_options or {}))
    sample_indices: list[int] = []
    per_sample: list[list[tuple[np.ndarray, int, float]]] = []
    raw_boxes_by_idx: dict[int, np.ndarray] = {}
    raw_scores_by_idx: dict[int, np.ndarray] = {}

    for i, frame in enumerate(frames_rgb):
        if stride > 1 and i % stride != 0 and i != frame_count - 1:
            continue
        boxes, scores = detector.detect(frame[..., ::-1].copy())
        boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(scores, dtype=np.float32)
        valid = (boxes[:, 2:] >= boxes[:, :2]).all(-1)
        boxes, scores = boxes[valid], scores[valid]
        sample_indices.append(i)
        raw_boxes_by_idx[i] = boxes
        raw_scores_by_idx[i] = scores
        per_sample.append(tracker.update(boxes, scores))

    if not any(per_sample):
        raise ValueError("No person track was detected in the decoded video")

    track_area: dict[int, float] = defaultdict(float)
    for rows in per_sample:
        for box, tid, _ in rows:
            track_area[int(tid)] += _box_area(np.asarray(box, dtype=np.float32))
    primary_id = max(track_area, key=track_area.get)

    accepted_obs, accepted_ids = _stitch_lost_actor_tracks(
        per_sample,
        sample_indices,
        primary_id,
        fps=fps,
    )
    accepted_id_set = set(accepted_ids)

    obs_sample_keys = sorted(accepted_obs)
    obs_frame_idx = np.asarray([sample_indices[k] for k in obs_sample_keys], dtype=np.float64)
    obs_boxes = np.stack([accepted_obs[k] for k in obs_sample_keys], axis=0).astype(np.float64)

    all_t = np.arange(frame_count, dtype=np.float64)
    selected = np.stack(
        [np.interp(all_t, obs_frame_idx, obs_boxes[:, c]) for c in range(4)],
        axis=1,
    ).astype(np.float32)
    selected[:, [0, 2]] = np.clip(selected[:, [0, 2]], 0, width - 1)
    selected[:, [1, 3]] = np.clip(selected[:, [1, 3]], 0, height - 1)

    idx_arr = np.asarray(sample_indices, dtype=np.int64)
    obs_s = np.asarray([k in accepted_obs for k in range(len(per_sample))], dtype=bool)
    nearest_sample = _nearest_sample_indices(all_t, idx_arr)
    observed = obs_s[nearest_sample]
    valid_indices = np.flatnonzero(observed)
    track_ids = np.full(frame_count, primary_id, dtype=np.int32)

    all_boxes: list[np.ndarray] = []
    other_boxes: list[np.ndarray] = []
    raw_boxes: list[np.ndarray] = []
    raw_scores: list[np.ndarray] = []
    sample_pos = {idx: k for k, idx in enumerate(sample_indices)}
    for i in range(frame_count):
        k = sample_pos.get(i)
        if k is None:
            all_boxes.append(np.empty((0, 4), dtype=np.float32))
            other_boxes.append(np.empty((0, 4), dtype=np.float32))
            raw_boxes.append(np.empty((0, 4), dtype=np.float32))
            raw_scores.append(np.empty((0,), dtype=np.float32))
        else:
            rows = per_sample[k]
            all_boxes.append(
                np.asarray([b for b, _, _ in rows], dtype=np.float32).reshape(-1, 4)
            )
            other_boxes.append(
                np.asarray(
                    [b for b, tid, _ in rows if int(tid) not in accepted_id_set],
                    dtype=np.float32,
                ).reshape(-1, 4)
            )
            raw_boxes.append(raw_boxes_by_idx[i])
            raw_scores.append(raw_scores_by_idx[i])

    return TrackResult(
        np.arange(frame_count),
        selected,
        square_crops(smooth_boxes(selected), bbox_enlarge),
        track_ids,
        observed,
        (int(valid_indices[0]), int(valid_indices[-1])),
        all_boxes,
        other_boxes,
        raw_boxes,
        raw_scores,
        [
            "primary_track" if (i in sample_pos and obs_s[sample_pos[i]]) else "primary_interpolated"
            for i in range(frame_count)
        ],
    )
