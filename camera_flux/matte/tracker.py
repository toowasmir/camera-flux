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
MIN_BOX_AREA_RATIO = 0.05
# Detection gaps: the mask must stay where it was one frame ago, and not for ever.
GAP_MIN_OVERLAP = 0.3
GAP_MAX_FRAMES = 60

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


def _object_score(output) -> float | None:
    """Return SAM 2's object presence logit if available (<= 0 means occluded/absent)."""
    logits = getattr(output, "object_score_logits", None)
    if logits is None:
        return None
    return float(logits.detach().float().cpu().reshape(-1)[0])


def _box_area_ratio(mask: np.ndarray, box: list[float]) -> float:
    """Ratio of foreground mask pixels to the box area."""
    box_area = max(1.0, (box[2] - box[0]) * (box[3] - box[1]))
    return float(np.count_nonzero(mask)) / box_area


def _overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Shared pixels as a share of the smaller mask, so pieces of the previous mask score 1."""
    smaller = min(np.count_nonzero(a), np.count_nonzero(b))
    return float(np.count_nonzero((a > 0) & (b > 0))) / smaller if smaller else 0.0


class Sam2Tracker:
    """Streams one frame at a time through Sam2VideoModel with bounded memory.

    Re-prompt rule (using only the given ``ActorTrack``; never picks a person):
      1. Leading invisible frames emit empty masks and do not initialize tracking.
      2. First visible frame initializes the session with its track box.
      3. On an invisible frame after tracking has started, never read ``box``;
         propagate SAM 2 without prompts while it still sees the actor
         (non-empty mask and ``object_score_logits > 0``) where it was: the mask
         must overlap the previous frame's mask (another person taking over jumps),
         for at most ``max_gap`` frames in a row. Once SAM 2 loses the actor, emit
         empty masks, skip inference, and set ``needs_reprompt=True``.
      4. On a visible frame after tracking has started, re-prompt with the track
         box (reusing cached vision features) if:
           - ``needs_reprompt`` is True (actor returned after loss), or
           - the propagated mask is empty, or
           - mask bbox IoU with the track box drops below 0.15, or
           - mask area is under 5% of the track box area.
         Keep whichever mask (original or re-prompted) agrees better with the box;
         if the IoU was low and the re-prompt finds nothing, emit an empty mask.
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
        max_gap: int = GAP_MAX_FRAMES,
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
        self._max_gap = max_gap
        self._gap = 0  # invisible frames in a row
        self._prev_mask: np.ndarray | None = None
        self._owns_model = False

    @classmethod
    def from_weights(
        cls,
        weights_dir: Path,
        *,
        max_non_cond: int = MAX_NON_COND_MEMORY,
        max_cond: int = MAX_COND_MEMORY,
        max_gap: int = GAP_MAX_FRAMES,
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
            max_gap=max_gap,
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
            # Never read box on invisible frames (types.py contract).
            # If tracking is not active or already lost, emit zero and wait for visible=True.
            if self._session is None or self._needs_reprompt:
                self._needs_reprompt = True
                return np.zeros((h, w), dtype=np.uint8)
            clamped_box = None
        else:
            clamped_box = clamp_box(box, w, h) if box is not None else None
            if self._session is None and clamped_box is None:
                return np.zeros((h, w), dtype=np.uint8)

        self._gap = 0 if visible else self._gap + 1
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
                if visible and self._needs_reprompt and clamped_box is not None:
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

                if not visible:
                    # During a track gap, keep SAM 2's mask only while it confidently sees
                    # the same locked actor (handles partial occlusion like a fence).
                    obj_score = _object_score(output)
                    if (
                        (not mask.any())
                        or (obj_score is not None and obj_score <= 0.0)
                        or self._gap > self._max_gap
                        or self._prev_mask is None
                        or _overlap(mask, self._prev_mask) < GAP_MIN_OVERLAP
                    ):
                        self._needs_reprompt = True
                        mask = np.zeros((h, w), dtype=np.uint8)
                elif (not prompted_this_frame) and clamped_box is not None:
                    # Drift / empty-mask / too-small recovery using the observed track box
                    # (reuses cached vision features). Skip if we already prompted this frame.
                    is_empty = not mask.any()
                    orig_iou = 0.0 if is_empty else mask_bbox_iou(mask, clamped_box)
                    low_iou = (not is_empty) and (orig_iou < self._reprompt_iou_threshold)
                    too_small = (not is_empty) and (_box_area_ratio(mask, clamped_box) < MIN_BOX_AREA_RATIO)
                    if is_empty or low_iou or too_small:
                        reason = (
                            "empty mask"
                            if is_empty
                            else ("low IoU with track box" if low_iou else "mask too small for track box")
                        )
                        logger.warning("Frame %d: re-prompting SAM 2 from track box (%s).", frame_idx, reason)
                        _clear_object_memory(session, frame_idx, clear_cond=(low_iou or too_small))
                        self._processor.add_inputs_to_inference_session(
                            session,
                            frame_idx=frame_idx,
                            obj_ids=[OBJECT_ID],
                            input_boxes=[[clamped_box]],
                            original_size=(h, w),
                            clear_old_inputs=True,
                        )
                        output = self._model(inference_session=session, frame=pixel_values, frame_idx=frame_idx)
                        reprompt_mask = _decode_mask(self._processor, output.pred_masks, h, w)
                        if reprompt_mask.any():
                            re_iou = mask_bbox_iou(reprompt_mask, clamped_box)
                            re_big = _box_area_ratio(reprompt_mask, clamped_box) >= MIN_BOX_AREA_RATIO
                            if (
                                is_empty
                                or (too_small and re_big and re_iou >= self._reprompt_iou_threshold)
                                or re_iou >= orig_iou
                            ):
                                mask = reprompt_mask
                        elif low_iou:
                            # Probably another person and nobody at the track box: show nobody.
                            mask = reprompt_mask
                            _clear_object_memory(session, frame_idx, clear_cond=True)
                            self._needs_reprompt = True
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

        self._prev_mask = mask if mask.any() else None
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
