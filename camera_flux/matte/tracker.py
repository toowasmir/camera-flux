"""Bounded streaming SAM 2.1 Base+ tracker via transformers (0C-matte section 3.1)."""

from __future__ import annotations

import json
import logging
import struct
from pathlib import Path

import numpy as np

from camera_flux._errors import is_oom_error  # noqa: F401
from camera_flux.types import CameraFluxError

logger = logging.getLogger(__name__)

OBJECT_ID = 1
MAX_NON_COND_MEMORY = 20
# Keep at most 4 conditioning frames to bound memory; this changes results from the 5th prompt on.
MAX_COND_MEMORY = 4
REPROMPT_IOU_THRESHOLD = 0.15

SAM2_REQUIRED_FILES = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
)


def check_sam2_weights(weights_dir: Path) -> Path:
    """Return path to SAM 2.1 Base+ weights or raise CameraFluxError with guidance."""
    model_dir = Path(weights_dir) / "sam2.1-hiera-base-plus"
    missing = [name for name in SAM2_REQUIRED_FILES if not (model_dir / name).is_file()]
    if missing:
        raise CameraFluxError(
            f"SAM 2.1 Base+ weights are missing in {model_dir} (missing: {', '.join(missing)}). "
            "Download facebook/sam2.1-hiera-base-plus (safetensors) into weights/sam2.1-hiera-base-plus/."
        )
    return model_dir


def _damaged_file_error(label: str, path: Path, exc: BaseException | str) -> CameraFluxError:
    return CameraFluxError(
        f"Failed to load {label}: {path} appears incomplete or damaged ({exc}). "
        f"Delete {path} and run the program again to download it anew."
    )


def _unreadable_file_error(label: str, path: Path, exc: OSError) -> CameraFluxError:
    return CameraFluxError(
        f"Failed to load {label}: cannot read {path} ({type(exc).__name__}: {exc}). "
        "Close any program using this file or check its permissions and try again."
    )


def _validate_safetensors_file(path: Path, label: str) -> None:
    try:
        file_size = path.stat().st_size
        with path.open("rb") as f:
            raw_len = f.read(8)
            if len(raw_len) < 8:
                raise ValueError("file is shorter than the 8-byte safetensors header length")
            header_len = struct.unpack("<Q", raw_len)[0]
            if header_len == 0 or 8 + header_len > file_size:
                raise ValueError(f"invalid header length {header_len} for file size {file_size}")
            header_bytes = f.read(header_len)
            if len(header_bytes) < header_len:
                raise ValueError("header is truncated")
    except OSError as exc:
        raise _unreadable_file_error(label, path, exc) from exc
    except (ValueError, struct.error) as exc:
        raise _damaged_file_error(label, path, f"{type(exc).__name__}: {exc}") from exc

    try:
        header = json.loads(header_bytes.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError("header is not a JSON object")
        max_end = 0
        for key, entry in header.items():
            if key == "__metadata__":
                continue
            offsets = entry["data_offsets"]
            start, end = int(offsets[0]), int(offsets[1])
            if start < 0 or end < start:
                raise ValueError(f"invalid data_offsets for tensor {key!r}")
            if end > max_end:
                max_end = end
        if 8 + header_len + max_end > file_size:
            raise ValueError(
                f"tensor data is truncated (expected at least {8 + header_len + max_end} bytes, got {file_size})"
            )
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise _damaged_file_error(label, path, f"{type(exc).__name__}: {exc}") from exc


def validate_model_files(model_dir: Path, required_files: tuple[str, ...], label: str) -> None:
    """Verify every required JSON config parses and model.safetensors header fits the file size."""
    for name in required_files:
        path = model_dir / name
        if name.endswith(".json"):
            try:
                text = path.read_text(encoding="utf-8")
            except OSError as exc:
                raise _unreadable_file_error(label, path, exc) from exc
            except UnicodeDecodeError as exc:
                raise _damaged_file_error(label, path, f"{type(exc).__name__}: {exc}") from exc
            try:
                json.loads(text)
            except json.JSONDecodeError as exc:
                raise _damaged_file_error(label, path, f"{type(exc).__name__}: {exc}") from exc
        elif name.endswith(".safetensors"):
            _validate_safetensors_file(path, label)


def clamp_box(box: np.ndarray, width: int, height: int) -> list[float] | None:
    """Clamp an (x0, y0, x1, y1) box to frame bounds. Returns None if degenerate."""
    x0, y0, x1, y1 = [float(v) for v in box]
    x0 = max(0.0, min(float(width), x0))
    x1 = max(0.0, min(float(width), x1))
    y0 = max(0.0, min(float(height), y0))
    y1 = max(0.0, min(float(height), y1))
    if x1 <= x0 + 1.0 or y1 <= y0 + 1.0:
        return None
    return [x0, y0, x1, y1]


def mask_bbox_iou(mask: np.ndarray, box: list[float]) -> float:
    """Compute IoU between a binary mask's tight bounding box and ``box`` (x0, y0, x1, y1)."""
    mask_bool = np.asarray(mask) > 0
    if not mask_bool.any():
        return 0.0
    ys = np.flatnonzero(mask_bool.any(axis=1))
    xs = np.flatnonzero(mask_bool.any(axis=0))
    mx0, my0, mx1, my1 = float(xs[0]), float(ys[0]), float(xs[-1] + 1), float(ys[-1] + 1)
    bx0, by0, bx1, by1 = box

    ix0 = max(mx0, bx0)
    iy0 = max(my0, by0)
    ix1 = min(mx1, bx1)
    iy1 = min(my1, by1)
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_m = (mx1 - mx0) * (my1 - my0)
    area_b = (bx1 - bx0) * (by1 - by0)
    union = area_m + area_b - inter
    return inter / union if union > 0.0 else 0.0


def prune_session(
    session,
    frame_idx: int,
    *,
    max_non_cond: int = MAX_NON_COND_MEMORY,
    max_cond: int = MAX_COND_MEMORY,
) -> None:
    """Remove processed frame and trim session memory dictionaries to constant size."""
    if session.processed_frames is not None:
        session.processed_frames.pop(frame_idx, None)

    for obj_idx in range(session.get_obj_num()):
        outputs = session.output_dict_per_obj[obj_idx]
        non_cond = outputs["non_cond_frame_outputs"]
        while len(non_cond) > max_non_cond:
            non_cond.pop(min(non_cond))

        cond = outputs["cond_frame_outputs"]
        while len(cond) > max_cond:
            cond.pop(min(cond))

        tracked = session.frames_tracked_per_obj[obj_idx]
        while len(tracked) > max_non_cond:
            tracked.pop(min(tracked))

        pts = session.point_inputs_per_obj[obj_idx]
        while len(pts) > max_cond:
            pts.pop(min(pts))

        masks = session.mask_inputs_per_obj[obj_idx]
        while len(masks) > max_cond:
            masks.pop(min(masks))


def _clear_object_memory(session, frame_idx: int, *, clear_cond: bool) -> None:
    """Clear stale tracking memory before re-prompting on ``frame_idx``."""
    for obj_idx in range(session.get_obj_num()):
        outputs = session.output_dict_per_obj[obj_idx]
        outputs["non_cond_frame_outputs"].clear()
        if clear_cond:
            outputs["cond_frame_outputs"].clear()
        session.frames_tracked_per_obj[obj_idx].pop(frame_idx, None)


def _decode_mask(processor, pred_masks, height: int, width: int) -> np.ndarray:
    """Post-process SAM 2 low-res mask logits to a (height, width) uint8 {0, 1} mask."""
    if pred_masks.ndim == 3:
        pred_masks = pred_masks.unsqueeze(0)
    post = processor.post_process_masks([pred_masks], original_sizes=[[height, width]], binarize=True)
    # post is a list (len=1) of tensors shaped (num_obj, num_masks, H, W)
    m = post[0]
    while m.ndim > 2:
        m = m[0]
    return (m.detach().cpu().numpy() > 0).astype(np.uint8)


class Sam2Tracker:
    """Streams one frame at a time through Sam2VideoModel with bounded memory.

    Re-prompt rule (using only the given ``ActorTrack``; never picks a person):
      1. Leading invisible frames emit empty masks and do not initialize tracking.
      2. First visible frame initializes the session with its track box.
      3. Invisible frames after start emit empty masks, skip SAM inference, and
         mark ``needs_reprompt=True`` so reappearance prompts fresh with the box.
      4. On a visible frame after tracking has started, re-prompt with the track
         box (reusing cached vision features) if:
           - ``needs_reprompt`` is True (actor just returned), or
           - the propagated mask is empty, or
           - the mask's bounding-box IoU with the track box drops below 0.15
             (drift or cut recovery).
    """

    def __init__(
        self,
        model,
        processor,
        *,
        device,
        dtype,
        max_non_cond: int = MAX_NON_COND_MEMORY,
        max_cond: int = MAX_COND_MEMORY,
        reprompt_iou_threshold: float = REPROMPT_IOU_THRESHOLD,
        bounded: bool = True,
    ) -> None:
        self._model = model
        self._processor = processor
        self._device = device
        self._dtype = dtype
        self._max_non_cond = max_non_cond
        self._max_cond = max_cond
        self._reprompt_iou_threshold = reprompt_iou_threshold
        self._bounded = bounded
        self._session = None
        self._needs_reprompt = True
        self._owns_model = False

    @classmethod
    def from_weights(
        cls,
        weights_dir: Path,
        *,
        max_non_cond: int = MAX_NON_COND_MEMORY,
        max_cond: int = MAX_COND_MEMORY,
    ) -> "Sam2Tracker":
        model_dir = check_sam2_weights(weights_dir)
        validate_model_files(model_dir, SAM2_REQUIRED_FILES, "SAM 2.1 Base+")

        import torch
        from transformers import Sam2VideoModel, Sam2VideoProcessor

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        if device.type != "cuda":
            logger.warning(
                "CUDA is not available; running SAM 2.1 Base+ on CPU (expect ~4-7 s per frame)."
            )

        try:
            processor = Sam2VideoProcessor.from_pretrained(str(model_dir), local_files_only=True)
            model = Sam2VideoModel.from_pretrained(
                str(model_dir),
                local_files_only=True,
                dtype=dtype,
            )
            model.to(device)
            model.eval()
        except (torch.OutOfMemoryError, MemoryError, OSError, RuntimeError) as exc:
            if not is_oom_error(exc):
                raise
            if device.type == "cuda":
                torch.cuda.empty_cache()
            raise CameraFluxError(
                "Not enough memory while loading SAM 2.1 Base+. Close other programs and try again."
            ) from exc

        tracker = cls(
            model,
            processor,
            device=device,
            dtype=dtype,
            max_non_cond=max_non_cond,
            max_cond=max_cond,
            bounded=True,
        )
        tracker._owns_model = True
        return tracker

    def _ensure_session(self, height: int, width: int):
        if self._session is None:
            self._session = self._processor.init_video_session(
                inference_device=self._device,
                inference_state_device=self._device,
                processing_device=self._device,
                video_storage_device=self._device,
                max_vision_features_cache_size=1,
                dtype=self._dtype,
            )
            self._session.video_height = height
            self._session.video_width = width
        return self._session

    def step(self, frame_idx: int, rgb: np.ndarray, *, visible: bool, box: np.ndarray | None) -> np.ndarray:
        """Process one RGB uint8 frame and return a binary uint8 {0, 1} mask."""
        import torch

        h, w = rgb.shape[:2]

        if not visible:
            self._needs_reprompt = True
            return np.zeros((h, w), dtype=np.uint8)

        clamped_box = clamp_box(box, w, h) if box is not None else None
        if self._session is None and clamped_box is None:
            return np.zeros((h, w), dtype=np.uint8)

        session = self._ensure_session(h, w)

        try:
            inputs = self._processor(images=rgb, device=self._device, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=self._device, dtype=self._dtype)
            with torch.inference_mode():
                # Pass frame= and explicit frame_idx= to model(...) so forward() calls
                # add_new_frame(frame, frame_idx) AND sets streaming=True. Without frame=,
                # streaming=False caps object pointers to len(processed_frames) == 1
                # after popping earlier frames.
                prompted_this_frame = False
                if self._needs_reprompt and clamped_box is not None:
                    if session.get_obj_num() > 0:
                        _clear_object_memory(session, frame_idx, clear_cond=False)
                    self._processor.add_inputs_to_inference_session(
                        session,
                        frame_idx=frame_idx,
                        obj_ids=[OBJECT_ID],
                        input_boxes=[[clamped_box]],
                        original_size=(h, w),
                        clear_old_inputs=True,
                    )
                    output = self._model(inference_session=session, frame=pixel_values, frame_idx=frame_idx)
                    self._needs_reprompt = False
                    prompted_this_frame = True
                else:
                    output = self._model(inference_session=session, frame=pixel_values, frame_idx=frame_idx)

                mask = _decode_mask(self._processor, output.pred_masks, h, w)

                # Drift / empty-mask recovery using the track box (reuses cached vision features).
                # Skip when we already prompted on this frame with the exact same box.
                if (not prompted_this_frame) and clamped_box is not None:
                    is_empty = not mask.any()
                    low_iou = (not is_empty) and (
                        mask_bbox_iou(mask, clamped_box) < self._reprompt_iou_threshold
                    )
                    if is_empty or low_iou:
                        logger.warning(
                            "Frame %d: re-prompting SAM 2 from track box (%s).",
                            frame_idx,
                            "empty mask" if is_empty else "low IoU with track box",
                        )
                        _clear_object_memory(session, frame_idx, clear_cond=low_iou)
                        self._processor.add_inputs_to_inference_session(
                            session,
                            frame_idx=frame_idx,
                            obj_ids=[OBJECT_ID],
                            input_boxes=[[clamped_box]],
                            original_size=(h, w),
                            clear_old_inputs=True,
                        )
                        output = self._model(inference_session=session, frame=pixel_values, frame_idx=frame_idx)
                        mask = _decode_mask(self._processor, output.pred_masks, h, w)
        except torch.OutOfMemoryError as exc:
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            raise CameraFluxError(
                f"Out of GPU memory while tracking frame {frame_idx} with SAM 2.1 Base+. "
                "Close other GPU programs or lower the clip resolution."
            ) from exc
        finally:
            if self._bounded:
                prune_session(
                    session,
                    frame_idx,
                    max_non_cond=self._max_non_cond,
                    max_cond=self._max_cond,
                )

        return mask

    def close(self) -> None:
        if self._session is not None:
            self._session.reset_inference_session()
            if self._session.processed_frames is not None:
                self._session.processed_frames.clear()
            self._session = None

        model = self._model
        self._model = None
        self._processor = None
        owns = self._owns_model
        device = self._device
        del model

        if owns and device is not None and device.type == "cuda":
            import torch

            torch.cuda.empty_cache()
