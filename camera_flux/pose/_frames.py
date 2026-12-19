"""Lazy frame sequence over ``camera_flux.video.iter_frames`` resampled to 30 Hz."""

from __future__ import annotations

import operator
from collections.abc import Callable, Iterator, Sequence

import numpy as np

from camera_flux.types import Clip

from ._timeline import GEMX_FPS, resample_indices


class LazyResampledFrames(Sequence[np.ndarray]):
    """Expose a clip resampled to 30 Hz while keeping at most one frame in RAM.

    GEM-X's detectors, 2D keypoint model, camera estimator and pose encoder
    consume ``Sequence[np.ndarray]`` monotonically from frame 0 to ``N - 1``.
    Backward seeks restart ``iter_frames`` cleanly so random access still works.
    """

    def __init__(
        self,
        clip: Clip,
        *,
        frame_iter_factory: Callable[[], Iterator[np.ndarray]] | None = None,
        dst_fps: float = GEMX_FPS,
    ) -> None:
        self.clip = clip
        self.path = str(clip.path)
        self.width = clip.width
        self.height = clip.height
        self.fps = float(dst_fps)
        self._indices = resample_indices(clip.frame_count, clip.fps, dst_fps)
        if frame_iter_factory is None:
            from camera_flux.video import iter_frames

            def frame_iter_factory() -> Iterator[np.ndarray]:
                return iter_frames(clip)

        self._factory = frame_iter_factory
        self._iter: Iterator[np.ndarray] | None = None
        self._src_index = -1
        self._current: np.ndarray | None = None

    def __len__(self) -> int:
        return int(len(self._indices))

    def _fetch_source(self, target_src: int) -> np.ndarray:
        if self._iter is None or target_src < self._src_index:
            self.close()
            self._iter = self._factory()
            self._src_index = -1
            self._current = None
        while self._src_index < target_src:
            try:
                self._current = next(self._iter)
            except StopIteration as exc:
                raise RuntimeError(
                    f"Video iterator ended at frame {self._src_index + 1}, "
                    f"expected at least {self.clip.frame_count} frames"
                ) from exc
            self._src_index += 1
        assert self._current is not None
        return self._current

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(len(self)))]
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError("frame index out of range")
        return self._fetch_source(int(self._indices[index]))

    def close(self) -> None:
        if self._iter is not None:
            close = getattr(self._iter, "close", None)
            if callable(close):
                close()
            self._iter = None
        self._src_index = -1
        self._current = None

    def __enter__(self) -> LazyResampledFrames:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()
