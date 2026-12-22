"""Actor alpha matte extraction (contract in docs/ARCHITECTURE.md)."""

from __future__ import annotations

import gc
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import numpy as np

from camera_flux.matte.flicker import FlickerFilter
from camera_flux.matte.refiners import GuidedRefiner, check_vitmatte_weights
from camera_flux.matte.tracker import Sam2Tracker, check_sam2_weights
from camera_flux.matte.trimap import make_trimap
from camera_flux.types import ActorTrack, CameraFluxError, Clip

logger = logging.getLogger(__name__)

VALID_REFINERS = ("guided", "vitmatte")


def _validate_inputs(clip: Clip, track: ActorTrack, weights_dir: Path, refiner: str) -> None:
    if refiner not in VALID_REFINERS:
        raise CameraFluxError(
            f"Unknown matte refiner {refiner!r}. Expected one of: {', '.join(VALID_REFINERS)}."
        )
    if len(track.boxes) != clip.frame_count or len(track.visible) != clip.frame_count:
        raise CameraFluxError(
            f"ActorTrack length ({len(track.boxes)}) does not match clip frame count ({clip.frame_count}). "
            "Re-run pose estimation on the same clip."
        )
    if not bool(np.any(track.visible)):
        raise CameraFluxError(
            "ActorTrack has no visible frames, so there is no actor to matte. "
            "Check the input video or re-run pose estimation."
        )
    check_sam2_weights(weights_dir)
    if refiner == "vitmatte":
        check_vitmatte_weights(weights_dir)


def _create_refiner(refiner: str, weights_dir: Path):
    if refiner == "guided":
        return GuidedRefiner()
    # Import and load ViTMatte only when explicitly requested.
    from camera_flux.matte.refiners import ViTMatteRefiner

    return ViTMatteRefiner(weights_dir)


def _iter_clip_frames(clip: Clip) -> Iterator[np.ndarray]:
    from camera_flux import video

    return video.iter_frames(clip)


def _box_center(box: np.ndarray) -> tuple[float, float]:
    return (0.5 * (float(box[0]) + float(box[2])), 0.5 * (float(box[1]) + float(box[3])))


def extract_matte(
    clip: Clip,
    track: ActorTrack,
    weights_dir: Path,
    *,
    refiner: Literal["guided", "vitmatte"] = "guided",
) -> Iterator[np.ndarray]:
    """Yield exactly ``clip.frame_count`` float32 alpha frames in [0, 1] at clip size."""
    weights_dir = Path(weights_dir)
    _validate_inputs(clip, track, weights_dir, refiner)

    def _generate() -> Iterator[np.ndarray]:
        tracker = None
        edge_refiner = None
        flicker = FlickerFilter()
        prev_center: tuple[float, float] | None = None
        count = 0

        try:
            # A detection gap longer than 2 s is not bridged.
            tracker = Sam2Tracker.from_weights(weights_dir, max_gap=round(2 * clip.fps))
            edge_refiner = _create_refiner(refiner, weights_dir)

            for frame_idx, rgb in enumerate(_iter_clip_frames(clip)):
                if frame_idx >= clip.frame_count:
                    raise CameraFluxError(
                        f"Video yielded more than clip.frame_count ({clip.frame_count}) frames."
                    )

                visible = bool(track.visible[frame_idx])
                box = track.boxes[frame_idx] if visible else None

                if visible:
                    center = _box_center(box)
                    if prev_center is None:
                        speed_px = 0.0
                    else:
                        speed_px = float(np.hypot(center[0] - prev_center[0], center[1] - prev_center[1]))
                    prev_center = center
                else:
                    speed_px = 0.0
                    prev_center = None

                mask = tracker.step(frame_idx, rgb, visible=visible, box=box)

                if not mask.any():
                    if visible:
                        logger.warning("Frame %d: empty mask after tracking; emitting zero alpha.", frame_idx)
                    flicker.reset()
                    alpha = np.zeros((clip.height, clip.width), dtype=np.float32)
                else:
                    trimap, radii = make_trimap(mask, speed_px=speed_px)
                    band_radius = radii.r_out if radii is not None else None
                    alpha = edge_refiner.refine(rgb, mask, trimap, band_radius=band_radius)
                    alpha = flicker.apply(rgb, alpha, trimap)
                    alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32, copy=False)

                count += 1
                yield alpha

            if count != clip.frame_count:
                raise CameraFluxError(
                    f"Video yielded {count} frames, expected clip.frame_count ({clip.frame_count})."
                )
        finally:
            if edge_refiner is not None:
                edge_refiner.close()
                edge_refiner = None
            if tracker is not None:
                tracker.close()
                tracker = None
            gc.collect()

    return _generate()


__all__ = ["extract_matte"]
