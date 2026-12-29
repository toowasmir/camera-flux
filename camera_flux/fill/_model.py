"""The only part of the filler that needs torch: keyframes in, generated variants out. 30 fps."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

from camera_flux.types import CameraFluxError

MAX_FRAMES = 300  # longest motion the model was trained on
EFFECTORS = {"LeftHand": ("LeftHand", "LeftHandMiddleEnd"), "RightHand": ("RightHand", "RightHandMiddleEnd"),
             "LeftFoot": ("LeftFoot", "LeftToeBase"), "RightFoot": ("RightFoot", "RightToeBase")}
_FINGERS = ("Thumb", "Index", "Middle", "Ring", "Pinky")


def load(weights_dir: Path) -> "Model":
    weights_dir = Path(weights_dir)
    entries = json.loads((Path(__file__).parent / "weights.json").read_text(encoding="utf-8"))
    missing = [e["path"] for e in entries
               if not (weights_dir / e["path"]).is_file() or (weights_dir / e["path"]).stat().st_size != e["size"]]
    if missing:
        raise CameraFluxError(f"The motion model is missing or incomplete in {weights_dir}: {', '.join(missing)}. "
                              "Download the weights again.")
    return Model(weights_dir / "kimodo")


def _cuda_failed(exc: Exception) -> bool:
    import torch

    return (isinstance(exc, getattr(torch, "AcceleratorError", ()))
            or any(word in str(exc) for word in ("CUDA", "cuBLAS", "cuDNN")))


def _cuda_error(exc: Exception) -> CameraFluxError:
    return CameraFluxError(f"The graphics card failed while filling the hidden parts ({str(exc).splitlines()[0]}). "
                           "Close other programs that use it, update the NVIDIA driver or restart the PC, "
                           "and run again.")


def _out_of_memory() -> CameraFluxError:
    return CameraFluxError("Not enough graphics memory to fill the hidden parts. Close other programs "
                           "that use the graphics card (games, browsers) and run again.")


class Model:
    device = "cuda"

    def __init__(self, folder: Path):
        import torch
        from safetensors import SafetensorError

        from camera_flux._vendor.kimodo.model import Kimodo

        if not torch.cuda.is_available():
            raise CameraFluxError("Filling hidden parts needs an NVIDIA graphics card with CUDA.")
        try:
            # building the network draws random numbers before the weights replace them
            with torch.random.fork_rng(devices=[]):
                self.model = Kimodo.load(folder, self.device)
        except torch.cuda.OutOfMemoryError as exc:
            self.close()
            raise _out_of_memory() from exc
        except (OSError, EOFError, ValueError, RuntimeError, SafetensorError) as exc:
            self.close()
            if _cuda_failed(exc):
                raise _cuda_error(exc) from exc
            raise CameraFluxError(f"The motion model in {folder} cannot be read ({type(exc).__name__}). "
                                  "Delete that folder and run again to download it again.") from exc

    def close(self) -> None:
        import torch

        self.model = None
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except RuntimeError:  # after a CUDA error; the first error is the one to report
                pass

    def generate(self, names, rest, rotations, root, hidden, keyframes, effectors, *, seed, variants,
                 waypoints=None):
        """Generates ``variants`` motions on the input's own rig.

        ``rotations`` (T, J, 3, 3) and ``root`` (T, 3) are the input at 30 fps. ``hidden`` (T,) marks the
        frames that hold anything from unseen clip frames. ``keyframes`` are frames
        whose whole pose is fixed; ``effectors`` maps other frames to {joint: world position}, with None
        for the position that the input has there. ``waypoints`` maps frames to world [x, z] root
        targets, guiding only the smooth root XZ path. Returns (variants, T, J, 3, 3) and (variants, T, 3).
        """
        import torch

        from camera_flux._vendor.kimodo import skeleton

        names = [str(n) for n in names]
        absent = [n for n in skeleton.NAMES if n not in names]
        if absent:
            raise CameraFluxError(f"Hidden parts can only be filled on the SOMA skeleton; missing: {absent[:5]}")
        subset = [names.index(n) for n in skeleton.NAMES]
        neutral = skeleton.neutral_joints().numpy()

        def leg(positions, order):
            a, b, c = (positions[order.index(n)] for n in ("LeftLeg", "LeftShin", "LeftFoot"))
            return np.linalg.norm(a - b) + np.linalg.norm(b - c)

        # the model has one body size: scale the actor to it, and the result back
        scale = leg(neutral, list(skeleton.NAMES)) / leg(rest, names)
        # the path as the seen frames alone tell it: nothing hidden may reach a keyframe
        seen = np.flatnonzero(~hidden) if not hidden.all() else np.arange(len(root))
        path = np.array(root, np.float64)
        for axis in (0, 2):
            path[:, axis] = np.interp(np.arange(len(root)), seen, path[seen, axis])
        # the model wants the first frame at its origin, seen or not: only a shift of the coordinates
        origin = root[0] * [1, 0, 1]
        device = self.device
        try:
            as_tensor = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=device)
            global_rotations, positions = skeleton.fk(as_tensor(rotations[:, subset]), as_tensor((root - origin) * scale))
            smoothed = lambda p: gaussian_filter1d((p - origin)[:, [0, 2]] * scale, 5, axis=0, mode="nearest")
            # hidden frames keep a path that fits their own positions, for the hand keyframes there
            smooth = as_tensor(np.where(hidden[:, None], smoothed(root), smoothed(path)))
            rep = self.model.motion_rep
            frames_total = len(root)
            observed = torch.zeros(frames_total, rep.dim, device=device)
            mask = torch.zeros(frames_total, rep.dim, dtype=torch.bool, device=device)
            keyframe_set = {int(f) for f in keyframes}
            if len(keyframes):
                f = torch.tensor(keyframes, device=device)
                rep.constrain(observed, mask, f, positions[f], smooth[f], range(skeleton.JOINTS))
            active_effectors = {
                int(frame): targets for frame, targets in effectors.items()
                if int(frame) not in keyframe_set
            }
            groups: dict[tuple, list] = {}
            for frame, targets in sorted(active_effectors.items()):
                groups.setdefault(tuple(sorted(targets)), []).append(frame)
            for joints, frames in groups.items():
                f = torch.tensor(frames, device=device)
                pinned = positions[f].clone()
                for joint in joints:
                    ids = [skeleton.NAMES.index(n) for n in EFFECTORS[joint]]
                    for row, frame in enumerate(frames):
                        target = active_effectors[frame][joint]
                        if target is not None:
                            pinned[row, ids] += as_tensor((target - origin) * scale) - pinned[row, ids[0]]
                rep.constrain(observed, mask, f, pinned, smooth[f],
                              [skeleton.NAMES.index(n) for j in joints for n in EFFECTORS[j]],
                              global_rotations[f], [skeleton.NAMES.index(EFFECTORS[j][0]) for j in joints])
            active_waypoints = {
                int(f): waypoints[f] for f in (waypoints or {}) if int(f) not in keyframe_set
            }
            if active_waypoints:
                wp_frames = np.array(sorted(active_waypoints), dtype=np.int64)
                wp_values = np.stack([
                    np.asarray(active_waypoints[int(f)], dtype=np.float64).reshape(2) for f in wp_frames
                ], axis=0)
                wp_model = (wp_values - origin[[0, 2]]) * scale
                rep.constrain_root_2d(observed, mask, torch.tensor(wp_frames, dtype=torch.long, device=device),
                                      as_tensor(wp_model))
            generator = torch.Generator(device).manual_seed(seed)
            features = self.model.generate(observed.repeat(variants, 1, 1), mask.repeat(variants, 1, 1),
                                           skeleton.heading_angle(positions[0]), generator=generator)
            local, new_root = rep.decode(features)
            local = local.double().cpu().numpy()
            new_root = new_root.double().cpu().numpy()
        except torch.cuda.OutOfMemoryError as exc:
            raise _out_of_memory() from exc
        except RuntimeError as exc:
            if _cuda_failed(exc):
                raise _cuda_error(exc) from exc
            raise
        u, _, v = np.linalg.svd(local)
        keep = [i for i, n in enumerate(skeleton.NAMES) if not any(k in n for k in _FINGERS)]
        out = np.repeat(np.asarray(rotations, np.float64)[None], variants, 0)
        out[:, :, [subset[i] for i in keep]] = (u @ v)[:, :, keep]
        return out, new_root / scale + origin
