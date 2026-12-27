"""Lightweight preview writer (``.preview/preview.mp4`` and ``.preview/preview.json``)."""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from camera_flux.types import Camera, CameraFluxError, Clip, Motion, Scene, joint_positions

PREVIEW_MAX_HEIGHT = 900
_PREVIEW_FOURCC = "vp09"

PREVIEW_JOINTS: tuple[str, ...] = (
    "Hips",
    "Spine1",
    "Spine2",
    "Chest",
    "Neck1",
    "Neck2",
    "Head",
    "HeadEnd",
    "LeftShoulder",
    "LeftArm",
    "LeftForeArm",
    "LeftHand",
    "LeftHandThumb1",
    "LeftHandThumbEnd",
    "LeftHandIndexEnd",
    "LeftHandMiddleEnd",
    "LeftHandRingEnd",
    "LeftHandPinkyEnd",
    "RightShoulder",
    "RightArm",
    "RightForeArm",
    "RightHand",
    "RightHandThumb1",
    "RightHandThumbEnd",
    "RightHandIndexEnd",
    "RightHandMiddleEnd",
    "RightHandRingEnd",
    "RightHandPinkyEnd",
    "LeftLeg",
    "LeftShin",
    "LeftFoot",
    "LeftToeBase",
    "LeftToeEnd",
    "RightLeg",
    "RightShin",
    "RightFoot",
    "RightToeBase",
    "RightToeEnd",
)


def preview_frame_size(width: int, height: int, *, max_height: int = PREVIEW_MAX_HEIGHT) -> tuple[int, int]:
    """Return ``(half_width, height)`` with height <= ``max_height`` and both sides even."""
    scale = min(1.0, max_height / max(1, height))
    out_w = max(2, int(round((width * scale) / 2.0) * 2))
    out_h = max(2, int(round((height * scale) / 2.0) * 2))
    return out_w, out_h


def build_preview_motion(
    motion: Motion, camera: Camera, clip: Clip, *, scene: Scene | None = None
) -> dict[str, object]:
    """Build the compact JSON dict for ``.preview/preview.json``."""
    name_to_idx = {str(name): idx for idx, name in enumerate(motion.joint_names)}
    kept_src_indices: list[int] = []
    kept_names: list[str] = []
    for joint_name in PREVIEW_JOINTS:
        idx = name_to_idx.get(joint_name)
        if idx is not None:
            kept_src_indices.append(idx)
            kept_names.append(joint_name)

    if not kept_src_indices:
        raise CameraFluxError("Motion does not contain any preview skeleton joints.")

    src_to_kept = {src: dst for dst, src in enumerate(kept_src_indices)}
    parents: list[int] = []
    for src in kept_src_indices:
        parent = int(motion.parents[src])
        while parent >= 0 and parent not in src_to_kept:
            parent = int(motion.parents[parent])
        parents.append(src_to_kept[parent] if parent >= 0 else -1)

    world_pos = joint_positions(motion)[:, kept_src_indices, :]  # (T, K, 3)
    frames = [
        [round(float(v), 3) for v in frame.reshape(-1)]
        for frame in world_pos
    ]

    camera_data: dict[str, object] = {
        "K": [[float(v) for v in row] for row in camera.intrinsics],
        "R": [[float(v) for v in row] for row in camera.rotation],
        "t": [float(v) for v in camera.position],
        "size": [int(clip.width), int(clip.height)],
    }
    frame_count = len(world_pos)
    if (
        camera.is_moving
        and camera.rotations is not None
        and camera.positions is not None
        and len(camera.rotations) == frame_count
        and len(camera.positions) == frame_count
    ):
        camera_data["Rs"] = [
            [[round(float(v), 4) for v in row] for row in matrix] for matrix in camera.rotations
        ]
        camera_data["ts"] = [
            [round(float(v), 3) for v in position] for position in camera.positions
        ]

    data: dict[str, object] = {
        "fps": float(motion.fps),
        "names": kept_names,
        "parents": parents,
        "frames": frames,
        "camera": camera_data,
    }
    if scene is not None:
        data["scene"] = [
            {
                "id": surface.id,
                "kind": surface.kind,
                "center": [round(float(v), 4) for v in surface.center],
                "size": [round(float(v), 4) for v in surface.size],
                "rotation": [[round(float(v), 4) for v in row] for row in surface.rotation],
            }
            for surface in scene.surfaces
        ]
    return data


def write_preview_json(
    motion: Motion, camera: Camera, clip: Clip, path: Path, scene: Scene | None = None
) -> None:
    """Atomically write ``.preview/preview.json``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = build_preview_motion(motion, camera, clip, scene=scene)
    tmp = path.parent / f".{path.stem}.{uuid.uuid4().hex[:8]}.tmp{path.suffix}"
    try:
        tmp.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:
        tmp.unlink(missing_ok=True)
        raise CameraFluxError(f"Could not write preview JSON {path}: {exc}.") from exc


class PreviewVideoWriter:
    """Context manager writing side-by-side colour + mask preview frames (VP9 MP4).

    Reads the clip one frame at a time via ``camera_flux.video.iter_frames`` so
    memory stays flat while matting runs.
    """

    def __init__(self, path: Path, clip: Clip, *, max_height: int = PREVIEW_MAX_HEIGHT) -> None:
        self._path = Path(path)
        self._clip = clip
        self._half_w, self._out_h = preview_frame_size(clip.width, clip.height, max_height=max_height)
        self._tmp_path: Path | None = None
        self._writer: cv2.VideoWriter | None = None
        self._frames: Iterator[np.ndarray] | None = None
        self._canvas: np.ndarray | None = None
        self._count = 0

    def __enter__(self) -> PreviewVideoWriter:
        from camera_flux.video import iter_frames

        self._path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self._path.parent / f".{self._path.stem}.{uuid.uuid4().hex[:8]}.tmp{self._path.suffix}"
        writer = cv2.VideoWriter(
            str(tmp),
            cv2.VideoWriter_fourcc(*_PREVIEW_FOURCC),
            self._clip.fps,
            (self._half_w * 2, self._out_h),
            isColor=True,
        )
        if not writer.isOpened():
            writer.release()
            tmp.unlink(missing_ok=True)
            raise CameraFluxError(
                f"Cannot open preview video writer at {self._path} using codec {_PREVIEW_FOURCC}."
            )

        self._tmp_path = tmp
        self._writer = writer
        self._frames = iter_frames(self._clip)
        self._canvas = np.empty((self._out_h, self._half_w * 2, 3), dtype=np.uint8)
        self._count = 0
        return self

    def write(self, alpha: np.ndarray) -> None:
        if self._writer is None or self._frames is None or self._canvas is None:
            raise CameraFluxError("PreviewVideoWriter is not open.")
        try:
            rgb = next(self._frames)
        except StopIteration as exc:
            raise CameraFluxError(
                f"Preview clip ended early after {self._count} frames."
            ) from exc

        interp = (
            cv2.INTER_AREA
            if (self._half_w < rgb.shape[1] or self._out_h < rgb.shape[0])
            else cv2.INTER_LINEAR
        )
        if rgb.shape[1] != self._half_w or rgb.shape[0] != self._out_h:
            rgb_small = cv2.resize(rgb, (self._half_w, self._out_h), interpolation=interp)
        else:
            rgb_small = rgb
        cv2.cvtColor(rgb_small, cv2.COLOR_RGB2BGR, dst=self._canvas[:, : self._half_w])

        if alpha.shape[1] != self._half_w or alpha.shape[0] != self._out_h:
            alpha_small = cv2.resize(alpha, (self._half_w, self._out_h), interpolation=interp)
        else:
            alpha_small = alpha
        mask_u8 = np.rint(np.clip(alpha_small, 0.0, 1.0) * np.float32(255.0)).astype(np.uint8)
        self._canvas[:, self._half_w :, 0] = mask_u8
        self._canvas[:, self._half_w :, 1] = mask_u8
        self._canvas[:, self._half_w :, 2] = mask_u8

        self._writer.write(self._canvas)
        self._count += 1

    def __exit__(self, exc_type, exc, tb) -> None:
        frames = self._frames
        writer = self._writer
        tmp = self._tmp_path
        self._frames = None
        self._writer = None
        self._tmp_path = None
        self._canvas = None

        if frames is not None and hasattr(frames, "close"):
            frames.close()
        if writer is not None:
            writer.release()

        if tmp is None:
            return
        if exc_type is not None or self._count != self._clip.frame_count:
            tmp.unlink(missing_ok=True)
            return
        if not tmp.exists() or tmp.stat().st_size == 0:
            tmp.unlink(missing_ok=True)
            raise CameraFluxError(f"Failed to write preview video to {self._path}.")
        try:
            os.replace(tmp, self._path)
        except OSError as exc_os:
            tmp.unlink(missing_ok=True)
            raise CameraFluxError(f"Cannot save preview video to {self._path}: {exc_os}.") from exc_os
