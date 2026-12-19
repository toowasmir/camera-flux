"""Interchangeable edge refiners: known-weighted color guided filter and optional ViTMatte-S."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from camera_flux.matte.tracker import is_oom_error, validate_model_files
from camera_flux.matte.trimap import TRIMAP_FG, TRIMAP_UNKNOWN
from camera_flux.types import CameraFluxError

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class GuidedFilterConfig:
    """Parameters for the 3-channel RGB guided filter refiner (tuned on real footage)."""

    radius_min: int = 6
    radius_max: int = 8
    eps: float = 5e-4


def _box(arr: np.ndarray, ksize: tuple[int, int]) -> np.ndarray:
    return cv2.boxFilter(arr, ddepth=-1, ksize=ksize, normalize=True, borderType=cv2.BORDER_REFLECT_101)


def _solve_3x3_sym(
    c_rr: np.ndarray,
    c_rg: np.ndarray,
    c_rb: np.ndarray,
    c_gg: np.ndarray,
    c_gb: np.ndarray,
    c_bb: np.ndarray,
    b_r: np.ndarray,
    b_g: np.ndarray,
    b_b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form vectorized solve for a symmetric positive-definite 3x3 system per pixel."""
    # Cofactors of the symmetric matrix
    m00 = c_gg * c_bb - c_gb * c_gb
    m01 = -(c_rg * c_bb - c_gb * c_rb)
    m02 = c_rg * c_gb - c_gg * c_rb
    m11 = c_rr * c_bb - c_rb * c_rb
    m12 = -(c_rr * c_gb - c_rg * c_rb)
    m22 = c_rr * c_gg - c_rg * c_rg

    det = c_rr * m00 + c_rg * m01 + c_rb * m02
    inv_det = 1.0 / np.maximum(det, 1e-18)

    a_r = (m00 * b_r + m01 * b_g + m02 * b_b) * inv_det
    a_g = (m01 * b_r + m11 * b_g + m12 * b_b) * inv_det
    a_b = (m02 * b_r + m12 * b_g + m22 * b_b) * inv_det
    return a_r, a_g, a_b


def _color_guided_filter(
    guide_rgb: np.ndarray,
    src: np.ndarray,
    radius: int,
    eps: float,
) -> np.ndarray:
    """3-channel RGB guided filter (He, Sun, Tang 2013)."""
    ksize = (2 * radius + 1, 2 * radius + 1)
    r = guide_rgb[..., 0]
    g = guide_rgb[..., 1]
    b = guide_rgb[..., 2]
    p = src

    mean_r = _box(r, ksize)
    mean_g = _box(g, ksize)
    mean_b = _box(b, ksize)
    mean_p = _box(p, ksize)

    cov_rp = _box(r * p, ksize) - mean_r * mean_p
    cov_gp = _box(g * p, ksize) - mean_g * mean_p
    cov_bp = _box(b * p, ksize) - mean_b * mean_p

    var_rr = _box(r * r, ksize) - mean_r * mean_r + eps
    var_rg = _box(r * g, ksize) - mean_r * mean_g
    var_rb = _box(r * b, ksize) - mean_r * mean_b
    var_gg = _box(g * g, ksize) - mean_g * mean_g + eps
    var_gb = _box(g * b, ksize) - mean_g * mean_b
    var_bb = _box(b * b, ksize) - mean_b * mean_b + eps

    a_r, a_g, a_b = _solve_3x3_sym(
        var_rr, var_rg, var_rb, var_gg, var_gb, var_bb, cov_rp, cov_gp, cov_bp
    )
    intercept = mean_p - (a_r * mean_r + a_g * mean_g + a_b * mean_b)
    return _box(a_r, ksize) * r + _box(a_g, ksize) * g + _box(a_b, ksize) * b + _box(intercept, ksize)


class GuidedRefiner:
    """RGB color guided-filter edge refiner (zero weights, Apache-2.0 clean).

    Uses a tight 3-channel RGB guided filter over the binary mask inside the
    unknown band so edges snap cleanly to colour gradients without wide halos
    or linear-extrapolation bleed on low-contrast clothing, skin, and shoes.
    """

    def __init__(self, config: GuidedFilterConfig = GuidedFilterConfig()) -> None:
        self.config = config

    def refine(
        self,
        rgb: np.ndarray,
        binary_mask: np.ndarray,
        trimap: np.ndarray,
        *,
        band_radius: int | None = None,
    ) -> np.ndarray:
        """Refine alpha inside the unknown band (trimap == 128). Returns float32 [0, 1]."""
        h, w = trimap.shape
        out = np.zeros((h, w), dtype=np.float32)
        fg = trimap == TRIMAP_FG
        unk = trimap == TRIMAP_UNKNOWN
        out[fg] = 1.0

        if not unk.any():
            return out

        cfg = self.config
        if band_radius is None:
            radius = cfg.radius_max
        else:
            radius = int(np.clip(round(band_radius * 0.4), cfg.radius_min, cfg.radius_max))

        # Crop tightly around the unknown band plus 2*radius context for the nested box filters.
        ys = np.flatnonzero(unk.any(axis=1))
        xs = np.flatnonzero(unk.any(axis=0))
        pad = 2 * radius + 4
        y0 = max(0, int(ys[0]) - pad)
        y1 = min(h, int(ys[-1]) + 1 + pad)
        x0 = max(0, int(xs[0]) - pad)
        x1 = min(w, int(xs[-1]) + 1 + pad)

        guide = np.ascontiguousarray(rgb[y0:y1, x0:x1], dtype=np.float32) * (1.0 / 255.0)
        tri_roi = trimap[y0:y1, x0:x1]
        mask_roi = (binary_mask[y0:y1, x0:x1] > 0).astype(np.float32)

        q = np.clip(_color_guided_filter(guide, mask_roi, radius, cfg.eps), 0.0, 1.0)
        unk_roi = tri_roi == TRIMAP_UNKNOWN
        out_roi = out[y0:y1, x0:x1]
        out_roi[unk_roi] = q[unk_roi]
        return out

    def close(self) -> None:
        pass


VITMATTE_REQUIRED_FILES = ("config.json", "model.safetensors", "preprocessor_config.json")


def check_vitmatte_weights(weights_dir: Path) -> Path:
    """Return path to ViTMatte-S weights or raise CameraFluxError with guidance."""
    model_dir = Path(weights_dir) / "vitmatte-small"
    missing = [name for name in VITMATTE_REQUIRED_FILES if not (model_dir / name).is_file()]
    if missing:
        raise CameraFluxError(
            f"Optional ViTMatte-S weights are missing in {model_dir} (missing: {', '.join(missing)}). "
            "Download hustvl/vitmatte-small-composition-1k into weights/vitmatte-small/ "
            "(note: its training data terms are disputed), or use the default --refiner guided."
        )
    return model_dir


class ViTMatteRefiner:
    """Optional ViTMatte-S refiner loaded lazily through transformers, cropped to the actor."""

    def __init__(self, weights_dir: Path, *, max_crop_side: int = 1088, crop_margin: int = 64) -> None:
        model_dir = check_vitmatte_weights(weights_dir)
        validate_model_files(model_dir, VITMATTE_REQUIRED_FILES, "ViTMatte-S")

        import torch
        from transformers import VitMatteForImageMatting, VitMatteImageProcessor

        self._torch = torch
        self._max_crop_side = max_crop_side
        self._crop_margin = crop_margin
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = torch.float16 if self._device.type == "cuda" else torch.float32
        if self._device.type != "cuda":
            logger.warning("CUDA is not available; running ViTMatte-S on CPU (this will be slow).")

        try:
            self._processor = VitMatteImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
            self._model = VitMatteForImageMatting.from_pretrained(
                str(model_dir),
                local_files_only=True,
                dtype=self._dtype,
            )
            self._model.to(self._device)
            self._model.eval()
        except (torch.OutOfMemoryError, MemoryError, OSError, RuntimeError) as exc:
            if not is_oom_error(exc):
                raise
            self.close()
            raise CameraFluxError(
                "Not enough memory while loading ViTMatte-S. Close other programs or use --refiner guided."
            ) from exc

    def refine(
        self,
        rgb: np.ndarray,
        binary_mask: np.ndarray,
        trimap: np.ndarray,
        *,
        band_radius: int | None = None,
    ) -> np.ndarray:
        del binary_mask, band_radius
        h, w = trimap.shape
        out = np.zeros((h, w), dtype=np.float32)
        fg = trimap == TRIMAP_FG
        unk = trimap == TRIMAP_UNKNOWN
        out[fg] = 1.0

        if not unk.any():
            return out

        active = trimap > 0
        ys = np.flatnonzero(active.any(axis=1))
        xs = np.flatnonzero(active.any(axis=0))
        y0 = max(0, int(ys[0]) - self._crop_margin)
        y1 = min(h, int(ys[-1]) + 1 + self._crop_margin)
        x0 = max(0, int(xs[0]) - self._crop_margin)
        x1 = min(w, int(xs[-1]) + 1 + self._crop_margin)

        crop_rgb = np.ascontiguousarray(rgb[y0:y1, x0:x1])
        crop_tri = np.ascontiguousarray(trimap[y0:y1, x0:x1])
        ch, cw = crop_tri.shape

        # Bound VRAM on 4K frames by scaling large crops down to max_crop_side.
        scale = 1.0
        longest = max(ch, cw)
        if longest > self._max_crop_side:
            scale = self._max_crop_side / float(longest)
            in_w = max(32, int(round(cw * scale)))
            in_h = max(32, int(round(ch * scale)))
            in_rgb = cv2.resize(crop_rgb, (in_w, in_h), interpolation=cv2.INTER_AREA)
            in_tri = cv2.resize(crop_tri, (in_w, in_h), interpolation=cv2.INTER_NEAREST)
        else:
            in_h, in_w = ch, cw
            in_rgb, in_tri = crop_rgb, crop_tri

        torch = self._torch
        try:
            inputs = self._processor(images=in_rgb, trimaps=in_tri, return_tensors="pt")
            pixel_values = inputs["pixel_values"].to(device=self._device, dtype=self._dtype)
            with torch.inference_mode():
                alphas = self._model(pixel_values=pixel_values).alphas
            alpha_crop = alphas[0, 0, :in_h, :in_w].float().cpu().numpy()
        except torch.OutOfMemoryError as exc:
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            raise CameraFluxError(
                "Out of GPU memory while running ViTMatte-S. Close other GPU programs or use --refiner guided."
            ) from exc

        if scale < 1.0:
            alpha_crop = cv2.resize(alpha_crop, (cw, ch), interpolation=cv2.INTER_LINEAR)

        alpha_crop = np.clip(alpha_crop, 0.0, 1.0)
        unk_roi = crop_tri == TRIMAP_UNKNOWN
        out_roi = out[y0:y1, x0:x1]
        out_roi[unk_roi] = alpha_crop[unk_roi]
        return out

    def close(self) -> None:
        torch = getattr(self, "_torch", None)
        model = getattr(self, "_model", None)
        device = getattr(self, "_device", None)
        if hasattr(self, "_model"):
            self._model = None
        if hasattr(self, "_processor"):
            self._processor = None
        del model
        if torch is not None and device is not None and device.type == "cuda":
            torch.cuda.empty_cache()
