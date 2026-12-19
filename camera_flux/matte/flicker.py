"""Temporal flicker reduction inside the unknown band (0C-matte section 5).

Audit correction: DIS optical flow is computed from frame t to frame t-1
(``dis.calc(gray_t, gray_prev, None)``) so that ``cv2.remap`` pulls the
previous frame's alpha and RGB cleanly into the current frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from camera_flux.matte.trimap import TRIMAP_UNKNOWN


@dataclass(frozen=True)
class FlickerConfig:
    """Starting parameters for unknown-band temporal smoothing."""

    beta: float = 0.5          # max blend weight toward warped previous alpha
    sigma: float = 0.08        # photometric error scale in [0, 1] RGB
    cut_threshold: float = 0.25  # mean frame-wide RGB jump that triggers state reset
    flow_downsample: float = 0.5  # run DIS flow at half resolution for speed


class FlickerFilter:
    """Streams frame-to-frame optical-flow smoothing strictly inside trimap == 128."""

    def __init__(self, config: FlickerConfig = FlickerConfig()) -> None:
        self.config = config
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        self._prev_rgb: np.ndarray | None = None
        self._prev_gray_small: np.ndarray | None = None
        self._prev_alpha: np.ndarray | None = None
        self._grid_x: np.ndarray | None = None
        self._grid_y: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_rgb = None
        self._prev_gray_small = None
        self._prev_alpha = None

    def _ensure_grid(self, h: int, w: int) -> tuple[np.ndarray, np.ndarray]:
        if self._grid_x is None or self._grid_x.shape != (h, w):
            ys, xs = np.indices((h, w), dtype=np.float32)
            self._grid_x = xs
            self._grid_y = ys
        return self._grid_x, self._grid_y

    def _to_gray_small(self, rgb: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        h, w = gray.shape
        scale = self.config.flow_downsample
        if scale < 1.0 and min(h, w) >= 32:
            sw = max(16, int(round(w * scale)))
            sh = max(16, int(round(h * scale)))
            return cv2.resize(gray, (sw, sh), interpolation=cv2.INTER_AREA)
        return gray

    def apply(self, rgb: np.ndarray, alpha: np.ndarray, trimap: np.ndarray) -> np.ndarray:
        """Smooth ``alpha`` (float32 [0, 1]) inside ``trimap == 128`` and update state."""
        alpha_f = np.clip(np.asarray(alpha, dtype=np.float32), 0.0, 1.0)
        h, w = alpha_f.shape

        # Reset on empty mask.
        if not np.any(trimap > 0):
            self.reset()
            return alpha_f

        rgb_u8 = np.ascontiguousarray(rgb, dtype=np.uint8)
        gray_small = self._to_gray_small(rgb_u8)

        # First frame or frame-size change.
        if (
            self._prev_alpha is None
            or self._prev_rgb is None
            or self._prev_gray_small is None
            or self._prev_alpha.shape != (h, w)
        ):
            self._prev_rgb = rgb_u8.copy()
            self._prev_gray_small = gray_small
            self._prev_alpha = alpha_f.copy()
            return alpha_f

        # Cut detection via mean frame-wide photometric jump.
        mean_jump = float(np.mean(np.abs(rgb_u8.astype(np.float32) - self._prev_rgb.astype(np.float32)))) / 255.0
        if mean_jump > self.config.cut_threshold:
            self._prev_rgb = rgb_u8.copy()
            self._prev_gray_small = gray_small
            self._prev_alpha = alpha_f.copy()
            return alpha_f

        out = alpha_f.copy()
        unk = trimap == TRIMAP_UNKNOWN
        if unk.any():
            # Compute flow from frame t -> frame t-1 so remap pulls t-1 into t.
            flow_small = self._dis.calc(gray_small, self._prev_gray_small, None)
            sh, sw = flow_small.shape[:2]
            if (sh, sw) != (h, w):
                flow = cv2.resize(flow_small, (w, h), interpolation=cv2.INTER_LINEAR)
                flow[..., 0] *= float(w) / float(sw)
                flow[..., 1] *= float(h) / float(sh)
            else:
                flow = flow_small

            grid_x, grid_y = self._ensure_grid(h, w)
            map_x = grid_x + flow[..., 0]
            map_y = grid_y + flow[..., 1]

            warped_prev_alpha = cv2.remap(
                self._prev_alpha, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )
            warped_prev_rgb = cv2.remap(
                self._prev_rgb, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
            )

            # Compute photometric confidence only on unknown-band pixels.
            rgb_u = rgb_u8[unk].astype(np.float32) * (1.0 / 255.0)
            warp_u = warped_prev_rgb[unk].astype(np.float32) * (1.0 / 255.0)
            err = np.mean(np.abs(rgb_u - warp_u), axis=-1)
            weight = np.exp(-err / max(self.config.sigma, 1e-6))
            blend = float(self.config.beta) * weight

            out[unk] = (1.0 - blend) * alpha_f[unk] + blend * warped_prev_alpha[unk]
            out = np.clip(out, 0.0, 1.0)

        self._prev_rgb = rgb_u8.copy()
        self._prev_gray_small = gray_small
        self._prev_alpha = out.copy()
        return out
