"""Picture sheets of the actor: the only pictures that are ever sent."""

from __future__ import annotations

import math

import cv2
import numpy as np

from camera_flux.types import ActorTrack, CameraFluxError, Clip
from camera_flux.video import iter_frames

MAX_SHEETS = 6
TILES_PER_SHEET = 8
MAX_SIDE = 1568


def pick_frames(clip: Clip, track: ActorTrack, limit: int = MAX_SHEETS * TILES_PER_SHEET) -> list[int]:
    """Frames spread over the clip, plus more where the actor leaves the ground or comes back.

    The pose result is not known here, so the bottom of the actor's box stands in for the feet.
    """
    count = min(clip.frame_count, len(track.boxes))
    # About two frames a second, at least 16 for a short clip.
    even = min(count, limit * 2 // 3, max(16, round(2 * count / clip.fps)))
    chosen = set(np.linspace(0, count - 1, even).round().astype(int).tolist())
    seen = np.flatnonzero(track.visible[:count])
    if len(seen) > 2:
        bottom = np.interp(np.arange(count), seen, track.boxes[seen, 3])
        height = float(np.median(track.boxes[seen, 3] - track.boxes[seen, 1]))
        raised = np.percentile(bottom, 85) - bottom > 0.08 * height
        changes = np.flatnonzero(raised[1:] != raised[:-1])  # take-off and landing
        keys = []
        for c in changes:
            keys += [c, c + 1, c - 3, c + 4]
        edges = np.flatnonzero(np.diff(np.concatenate([[False], raised, [False]]).astype(int)))
        keys += [int(a + np.argmin(bottom[a:b])) for a, b in zip(edges[::2], edges[1::2])]  # highest
        for key in keys:
            if len(chosen) >= limit:
                break
            chosen.add(int(np.clip(key, 0, count - 1)))
    return sorted(chosen)


def _crop(clip: Clip, track: ActorTrack, frames: list[int]) -> tuple[int, int, int, int]:
    """One region for a whole sheet, so that a fence or a wall stays at the same place in its tiles."""
    boxes = track.boxes[[f for f in frames if track.visible[f]]]
    if not len(boxes):
        return 0, 0, clip.width, clip.height
    x0, y0 = boxes[:, :2].min(axis=0)
    x1, y1 = boxes[:, 2:].max(axis=0)
    height = float(np.median(boxes[:, 3] - boxes[:, 1]))
    pad_x, above, below = 0.6 * height, 0.25 * height, 0.6 * height  # a fence or wall is often below
    x0, x1 = max(0, int(x0 - pad_x)), min(clip.width, int(math.ceil(x1 + pad_x)))
    y0, y1 = max(0, int(y0 - above)), min(clip.height, int(math.ceil(y1 + below)))
    if x1 - x0 < 16 or y1 - y0 < 16:
        return 0, 0, clip.width, clip.height
    return x0, y0, x1, y1


def make_sheets(clip: Clip, track: ActorTrack) -> list[bytes]:
    """At most six JPEG sheets; every tile carries its clip frame number (counted from 0)."""
    frames = pick_frames(clip, track)
    if not frames:
        raise CameraFluxError("The video has no frames to look at.")
    groups = [frames[i : i + TILES_PER_SHEET] for i in range(0, len(frames), TILES_PER_SHEET)]
    layout = {}  # frame -> sheet, tile number, crop
    sheets = []
    for n, group in enumerate(groups):
        x0, y0, x1, y1 = _crop(clip, track, group)
        width, height = x1 - x0, y1 - y0
        # The number of columns that lets the tiles be largest.
        scale, columns = max(
            (min(1.0, MAX_SIDE / (c * width), MAX_SIDE / (math.ceil(len(group) / c) * height)), c)
            for c in range(1, len(group) + 1)
        )
        tw, th = max(1, int(width * scale)), max(1, int(height * scale))
        rows = math.ceil(len(group) / columns)
        sheets.append(np.zeros((rows * th, columns * tw, 3), np.uint8))
        for i, frame in enumerate(group):
            layout[frame] = (n, (i % columns) * tw, (i // columns) * th, tw, th, (x0, y0, x1, y1))

    images = iter_frames(clip)
    for index, image in enumerate(images):
        if index in layout:
            n, x, y, tw, th, (x0, y0, x1, y1) = layout[index]
            tile = cv2.resize(image[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA)
            tile = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
            _number(tile, index)
            sheets[n][y : y + th, x : x + tw] = tile
        if index >= frames[-1]:
            break
    images.close()

    out = []
    for sheet in sheets:
        ok, data = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])  # writes no metadata
        if not ok:
            raise CameraFluxError("A picture sheet could not be made.")
        out.append(data.tobytes())
    return out


def _number(tile: np.ndarray, frame: int) -> None:
    size = max(0.5, min(tile.shape[:2]) / 400)
    thick = max(1, round(size * 2))
    text = str(frame)
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
    cv2.rectangle(tile, (0, 0), (w + 8, h + base + 8), (0, 0, 0), -1)
    cv2.putText(tile, text, (4, h + 4), cv2.FONT_HERSHEY_SIMPLEX, size, (255, 255, 255), thick, cv2.LINE_AA)
    cv2.rectangle(tile, (0, 0), (tile.shape[1] - 1, tile.shape[0] - 1), (128, 128, 128), 1)
