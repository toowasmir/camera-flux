# Architecture and module contract

`python main.py video.mp4` writes into `output/<video name>/`:

| File | Content |
| --- | --- |
| `motion.bvh` | Skeleton animation, 77 SOMA joints |
| `motion.fbx` | The same animation plus the static camera. Needs an installed Blender 4.5 or newer; skipped with a message if there is none |
| `mask.mp4` | Greyscale actor matte (VP9), one frame per timeline frame, at the source resolution. Video codecs need even sides, so an odd source size loses its last row or column |
| `camera.json` | Intrinsics and the static camera pose |

The reasons behind the choices are in `docs/research/`. Where a research file and this file
disagree, this file wins.

## Data flow

```
video.mp4 -> video.prepare_video -> Clip
Clip -> pose.estimate_motion -> PoseResult (Motion, ActorTrack, Camera)
Clip + ActorTrack -> matte.extract_matte -> alpha frames -> video.MaskWriter -> mask.mp4
Motion -> export.write_bvh -> motion.bvh
Motion + Camera -> export.write_fbx (Blender subprocess) -> motion.fbx
```

`camera_flux/types.py` holds all shared types, the coordinate conventions, and
`joint_positions`, the reference for what a `Motion` means.

**One timeline.** All outputs share the frame count and frame rate of the `Clip`, which keeps the
frame rate of the source. GEM-X needs 30 fps, so `pose` resamples internally and returns a
`Motion` on the clip's timeline (rotations by slerp, positions linearly). `motion.fbx` starts at time 0, so a default
  Blender import of `motion.fbx` or `motion.bvh` places video frame `k` (counted from 1) on Blender frame `k`.

**One actor.** `pose` chooses the actor. `matte` uses that track and never picks a person itself.

**One camera matrix.** `estimate_motion` decides the intrinsics once, gives the same matrix to
every GEM-X stage, and returns it in `Camera`.

**Bounded memory.** The target machine has 16 GB of RAM. Read and write frames one at a time.
Never hold a whole clip in memory. Load one model at a time, and free it before the next one.

## Functions

```python
# camera_flux/video/__init__.py                                                     (1A)
def prepare_video(source: Path, work_dir: Path, *, fps: float | None = None, max_side: int = 1920,
                  start: float = 0.0, duration: float | None = None) -> Clip
    # Resamples by time stamp to a constant rate (the source's nominal rate unless `fps` is given),
    # applies the rotation flag, scales down so that the longer side is at most max_side,
    # makes both sides even, and writes the working file into work_dir.
def iter_frames(clip: Clip) -> Iterator[np.ndarray]           # RGB uint8, exactly clip.frame_count frames
class MaskWriter:                                             # context manager
    def __init__(self, path: Path, clip: Clip) -> None
    def write(self, alpha: np.ndarray) -> None                # float32 [0, 1], clip size -> source size

# camera_flux/pose/__init__.py                                                      (1B)
def estimate_motion(clip: Clip, work_dir: Path, weights_dir: Path, *,
                    camera_mode: Literal["static", "background"] = "static",
                    focal_px: float | None = None) -> PoseResult
    # focal_px is in clip pixels. None means default_intrinsics().
    # "background" raises CameraFluxError when the background cannot be tracked. No silent fallback.

# camera_flux/matte/__init__.py                                                     (1C)
def extract_matte(clip: Clip, track: ActorTrack, weights_dir: Path, *,
                  refiner: Literal["guided", "vitmatte"] = "guided") -> Iterator[np.ndarray]
    # Yields exactly clip.frame_count alpha frames, float32 [0, 1], clip size.

# camera_flux/export/__init__.py                                                    (1D)
def write_bvh(motion: Motion, path: Path) -> None
def find_blender(explicit: Path | None = None) -> Path | None # newest 4.5+, or None
def write_fbx(motion: Motion, camera: Camera, path: Path, blender: Path) -> None
def write_camera_json(camera: Camera, clip: Clip, path: Path) -> None

# camera_flux/models.py, camera_flux/cli.py, main.py                                (1E)
def ensure_weights(weights_dir: Path, *, vitmatte: bool = False, assume_yes: bool = False) -> None
    # Shows the licences, asks before downloading, checks SHA-256.
```

Expected failures raise `CameraFluxError` with a message that tells the user what to do. The CLI
prints that message without a traceback and exits with code 1. Other exceptions are bugs and must
not be swallowed.

## Weights

Weights live in `weights/` (git-ignored) and are never committed or mirrored.

| Path | Source | Licence |
| --- | --- | --- |
| `weights/gem-x/` | `nvidia/GEM-X`: `body_s240000.ckpt`, `vitpose.pth`, `motion_native77_e774_s292175.ckpt`, statistics and YAML files | NVIDIA Open Model License, SAM License, DINOv3 License |
| `weights/soma-x/` | `nvidia/SOMA-X` v0.3.3, only the needed rig files, fetched by name | Apache-2.0 |
| `weights/yolox/yolox_x.onnx` | Megvii YOLOX release 0.1.1rc0 | Apache-2.0 |
| `weights/sam2.1-hiera-base-plus/` | `facebook/sam2.1-hiera-base-plus` | Apache-2.0 |
| `weights/vitmatte-small/` | `hustvl/vitmatte-small-composition-1k`, only with `--refiner vitmatte` | Tagged Apache-2.0; the training data terms are disputed |

Each task that uses weights records the exact file names, the pinned revision, sizes and SHA-256
values in `camera_flux/<module>/weights.json`, and `models.py` reads those files:

```json
[{"path": "yolox/yolox_x.onnx", "url": "https://...", "sha256": "...", "size": 396142663, "licence": "Apache-2.0"}]
```

An entry with `"optional": true` is fetched only when the user selects the feature that needs it.

## File ownership in Phase 1

| Task | Owns |
| --- | --- |
| Orchestrator | `camera_flux/types.py`, `camera_flux/__init__.py`, `tests/conftest.py`, `tests/test_types.py`, `docs/ARCHITECTURE.md`, `pyproject.toml`, `requirements/base.txt`, `requirements/dev.txt`, `LICENSE` |
| 1A video | `camera_flux/video/`, `tests/video/` |
| 1B pose | `camera_flux/pose/`, `tests/pose/`, `requirements/pose.txt` |
| 1C matte | `camera_flux/matte/`, `tests/matte/`, `requirements/matte.txt` |
| 1D export | `camera_flux/export/`, `blender/`, `tests/export/` |
| 1E application | `main.py`, `camera_flux/cli.py`, `camera_flux/models.py`, `tests/app/`, `licenses/`, `NOTICE`, `THIRD_PARTY.md` |

A task that needs a change outside its own files asks for it in its report.

## Rules for every task

- Python 3.12, torch 2.15.0+cu132 (`requirements/torch.txt`). No PyAV, no FFmpeg program, no
  SMPL files, no GPL or non-commercial dependency. Only `blender/` scripts import `bpy`.
- Each worktree has its own `.venv` made with `uv`. The shared `.venv` in the main checkout belongs
  to the orchestrator.
- Tests run with `python -m pytest`. Tests that need the GPU or weights carry the marker `gpu`,
  tests that start Blender carry `blender`. The default run needs neither and takes seconds.
- One task at a time may use the GPU, and only after the orchestrator has handed it the lock.
- Nothing is uploaded, and libraries that report usage are switched off.
- No local user paths or user names in tracked files.
