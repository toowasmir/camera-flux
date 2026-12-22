"""Strided person detection + linear box interpolation using GEM-X's YOLOX + ByteTrack."""

from __future__ import annotations

import logging
import warnings
from bisect import bisect_left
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


def _is_duplicate(a: np.ndarray, b: np.ndarray, *, min_across: float = 0.75) -> bool:
    """True when boxes ``(N, 4)`` of the same frames show one person tracked twice.

    One box may be cut short by an obstacle (upper body against whole body), so the
    test is: the smaller lies inside the larger, the horizontal span agrees and the
    heads are level. People beside or behind each other fail at least one of these.
    """
    width = np.clip(np.minimum(a[:, 2], b[:, 2]) - np.maximum(a[:, 0], b[:, 0]), 0, None)
    height = np.clip(np.minimum(a[:, 3], b[:, 3]) - np.maximum(a[:, 1], b[:, 1]), 0, None)
    heights = np.minimum(a[:, 3] - a[:, 1], b[:, 3] - b[:, 1])
    areas = np.minimum(
        (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]), (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    )
    spans = np.maximum(a[:, 2], b[:, 2]) - np.minimum(a[:, 0], b[:, 0])
    inside = width * height / np.maximum(areas, 1.0)
    across = width / np.maximum(spans, 1.0)
    head_offset = np.abs(a[:, 1] - b[:, 1]) / np.maximum(heights, 1.0)
    return bool(
        np.median(inside) >= 0.8
        and np.median(across) >= min_across
        and np.median(head_offset) <= 0.15
    )


def _continues(a: np.ndarray, b: np.ndarray, frames: int) -> bool:
    """True when box ``b`` can be the person of box ``a``, ``frames`` frames apart.

    Judged by the head and the width: an obstacle cuts off the lower end of a box.
    """
    if frames > 5:
        return False
    narrow, wide = sorted((float(a[2] - a[0]), float(b[2] - b[0])))
    move = np.hypot(0.5 * float(b[0] + b[2] - a[0] - a[2]), float(b[1] - a[1]))
    return bool(wide <= 1.4 * narrow and move <= 0.25 * wide * frames)


def _linked_run(start: np.ndarray, start_k: int, keys: list[int], obs: dict) -> list[int]:
    """The ``keys``, in the given order, up to the first one that breaks the chain."""
    box, k, run = start, start_k, []
    for key in keys:
        if not _continues(box, obs[key], abs(key - k)):
            break
        box, k = obs[key], key
        run.append(key)
    return run


def _meets(accepted: dict, cand: dict, key: int, edge: int) -> bool:
    """True when the chain of ``cand``, at ``key``, arrives at the actor's box at ``edge``.

    Either the boxes continue, or the second track has a box on that very frame which
    continues its own and shows the same person as the actor's.
    """
    frames = abs(edge - key)
    if _continues(cand[key], accepted[edge], frames):
        return True
    return (
        edge in cand
        and _continues(cand[key], cand[edge], frames)
        and _is_duplicate(accepted[edge][None], cand[edge][None], min_across=0.6)
    )


def _gap_frames(accepted: dict, cand: dict, *, trusted: bool) -> tuple[list[int], list[int]]:
    """Frames a second track of the actor may fill, and those confirmed from one side only.

    Every filled run has to start at a box of the actor and go on without a break.
    Unless the track is ``trusted`` (long seen together with the actor), the run
    must also end at a box of the actor: both edges then confirm it.
    """
    known = sorted(accepted)
    gaps: dict[int, list[int]] = defaultdict(list)
    for k in sorted(cand):
        if k not in accepted:
            gaps[bisect_left(known, k)].append(k)
    filled: list[int] = []
    one_sided: list[int] = []
    for right_i, keys in gaps.items():
        left = known[right_i - 1] if right_i > 0 else None
        right = known[right_i] if right_i < len(known) else None
        ahead = [] if left is None else _linked_run(accepted[left], left, keys, cand)
        back = [] if right is None else _linked_run(accepted[right], right, keys[::-1], cand)
        both = (
            left is not None
            and right is not None
            and len(ahead) == len(keys)
            and _meets(accepted, cand, keys[-1], right)
        )
        # The same seen from the other end, when the track hands over at the left edge.
        both = both or (
            left is not None
            and right is not None
            and len(back) == len(keys)
            and _meets(accepted, cand, keys[0], left)
        )
        if both or trusted:
            run = sorted(set(ahead) | set(back))
            filled.extend(run)
            if not both:
                one_sided.extend(run)
    return filled, one_sided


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
    rate = fps if fps is not None and fps > 0 else 30.0
    unsure: set[int] = set()  # sample positions that may show somebody else

    def _runs(keys) -> list[tuple[int, int]]:
        runs: list[list[int]] = []
        for k in sorted(keys):
            if runs and runs[-1][1] == k - 1:
                runs[-1][1] = k
            else:
                runs.append([k, k])
        return [(s, e) for s, e in runs]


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

        # A join is doubtful after a long absence, when the box jumps, or when it
        # hangs on a part that is doubtful itself. Judged now, on the boxes before any
        # gap is filled: a filled gap may lead to this very part and confirms nothing.
        frames = abs(sample_indices[cand_k] - sample_indices[ref_k])
        if (
            ref_k in unsure
            or frames - 1 >= 0.5 * rate
            or not _continues(accepted[ref_k], cand_obs[cand_k], min(frames, 5))
        ):
            unsure.update(cand_obs)

        join_span = _format_span(sample_indices[c_start], sample_indices[c_end], fps)
        ref_when = _format_frame(sample_indices[ref_k], fps)
        direction = "before" if c_end < ref_k else "after"
        msg = (
            f"Re-acquired actor track ID {cand_id} and joined it into primary track "
            f"ID {primary_id} at {join_span} ({direction} {ref_when})."
        )
        logger.info(msg)

        accepted.update(cand_obs)
        accepted_ids.append(cand_id)
        accepted_spans.append((c_start, c_end, cand_id))

    # A second tracker ID on the actor fills the frames where the first one has no box.
    for cand_id in sorted(remaining, key=lambda tid: min(by_tid[tid])):
        cand_obs = by_tid[cand_id]
        common = sorted(k for k in cand_obs if k in accepted)
        if not common:
            continue
        pair = (np.stack([accepted[k] for k in common]), np.stack([cand_obs[k] for k in common]))
        # Two shared frames or more are a second track; one is only a hand-over, which
        # both ends of the run must confirm.
        clear = len(common) >= 2 and _is_duplicate(*pair)
        if not clear and not (len(common) == 1 and _is_duplicate(*pair, min_across=0.6)):
            continue
        # Half a second together is enough to follow the second track from one side.
        missing, one_sided = _gap_frames(
            accepted, cand_obs, trusted=clear and len(common) >= 0.5 * rate
        )
        if not missing:
            continue
        unsure.update(one_sided)
        # A run that leads to a doubtful part is as doubtful as that part.
        for run in _runs(missing):
            if run[0] - 1 in unsure or run[1] + 1 in unsure:
                unsure.update(range(run[0], run[1] + 1))
        accepted.update((k, cand_obs[k]) for k in missing)
        accepted_ids.append(cand_id)
        remaining.remove(cand_id)
        span = _format_span(sample_indices[missing[0]], sample_indices[missing[-1]], fps)
        msg = (
            f"Track ID {cand_id} is a second track of the actor; it filled "
            f"{len(missing)} frame(s) without a box at {span}."
        )
        logger.info(msg)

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
        if blocked_match:
            unsure.update(range(c_start, c_end + 1))
        span = _format_span(sample_indices[c_start], sample_indices[c_end], fps)
        unjoined_notes.append(f"ID {cand_id} at {span} ({reason})")

    if unjoined_notes:
        msg = (
            f"Kept {len(unjoined_notes)} unjoined track(s) during primary-actor absence: "
            + "; ".join(unjoined_notes)
            + "."
        )
        logger.info(msg)

    def _seconds(spans: list[tuple[int, int]]) -> str:
        return ", ".join(
            f"{sample_indices[s] / rate:.1f} s to {(sample_indices[e] + 1) / rate:.1f} s"
            for s, e in spans
        )

    if unsure:
        warnings.warn(
            "Another person may have been taken for the actor. "
            f"Check the result from {_seconds(_runs(unsure))}.",
            UserWarning,
            stacklevel=2,
        )
    absent = _runs(k for k in range(len(per_sample)) if k not in accepted)
    long_absent = [
        (s, e) for s, e in absent if sample_indices[e] + 1 - sample_indices[s] >= 0.5 * rate
    ]
    if long_absent:
        warnings.warn(
            f"The actor was not found from {_seconds(long_absent)}; the movement there is a guess.",
            UserWarning,
            stacklevel=2,
        )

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
