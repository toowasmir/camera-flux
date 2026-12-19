# camera-flux

`camera-flux` is an Apache-2.0 open-source tool that runs locally on your PC and turns a single-camera video into:

1. Skeleton animation (`motion.bvh` and `motion.fbx`)
2. A per-frame actor matte (`mask.mp4`)
3. A static camera (`camera.json`, and embedded in `motion.fbx`)

```powershell
.venv\Scripts\python.exe main.py video.mp4
```

Use `.venv\Scripts\python.exe` (not plain `python`, which often points to another Python without the installed packages). Results are written to `output/<video name>/` (or the folder given with `-o`):

| File | Purpose |
| --- | --- |
| `motion.bvh` | Skeleton animation with 77 SOMA joints (right-handed, Y-up, metres). |
| `motion.fbx` | Same skeleton animation plus the static camera. Requires Blender 4.5 or newer; skipped with a message if not found. |
| `mask.mp4` | Greyscale actor matte (VP9), one frame per timeline frame at the source resolution. Video codecs require even dimensions, so an odd source side loses its last row or column. |
| `camera.json` | Camera intrinsics, static camera pose (`rotation`, `position`), image size, fps, and coordinate conventions. |

## Requirements

- **OS:** Windows 11
- **Python:** 3.12 (`uv` can install it automatically; Python 3.11 is not supported by the pinned `numpy` and `scipy` versions)
- **GPU:** NVIDIA GPU with CUDA drivers (at least 6 GiB free VRAM required at startup). Tested only on an **RTX 5070 (12 GB VRAM)** with **16 GB RAM**.
- **Tools:** `git` on `PATH` (used during install to fetch GEM-X from GitHub)
- **Disk:** About **4 GB** for the virtual environment plus about **8 GB** for downloaded model weights (about **12 GB** total, plus extra space for temporary video files in the output folder)
- **Optional:** **Blender 4.5 or newer** for `motion.fbx` export (tested with **Blender 5.3.1**). No system `ffmpeg`, C++ compiler, or CUDA Toolkit is needed.

**Not tested:** Linux, macOS, GPUs other than the RTX 5070, and installation with plain `pip` instead of `uv`.

## Install

Clone the repository and open a PowerShell window inside it (requires [uv](https://docs.astral.sh/uv/getting-started/installation/) and `git` on `PATH`):

```powershell
git clone https://github.com/toowasmir/camera-flux.git
cd camera-flux

# 1. Install Python 3.12 (user-level) and create a virtual environment
uv python install 3.12
uv venv --python 3.12 .venv

# 2. Install pinned PyTorch (CUDA 13.2)
uv pip install --python .venv\Scripts\python.exe -r requirements/torch.txt --index-strategy unsafe-best-match

# 3. Install base, pose, and matte dependencies
uv pip install --python .venv\Scripts\python.exe -r requirements/base.txt -r requirements/pose.txt -r requirements/matte.txt --index-strategy unsafe-best-match

# 4. Verify the GPU and PyTorch setup (exit code 0 means pass)
.venv\Scripts\python.exe scripts\check_env.py
```

`--index-strategy unsafe-best-match` lets `uv` fetch `torch` and `torchvision` from PyTorch's `cu132` wheel index while resolving the other packages from PyPI.

**Note for RTX 50 cards:** `requirements/torch.txt` pins `torch==2.15.0+cu132` (not `2.16.0+cu132`). The `cu132` wheel includes `sm_120` support for RTX 50-series GPUs and bundles CUDA/cuDNN in one wheel. PyTorch `2.16.0` removed `torch.jit.*` APIs still used by the SAM 3D Body fallback, optional GEM-X Hand Pose (`SOMA-X`), and the upstream `sam2` image predictor. `pillow==12.3.0` is also pinned to satisfy GEM-X's `pillow>=10,<13` requirement.

If `scripts/check_env.py` exits non-zero, check the printed error: `2` = `torch` missing, `3` = DLL load error, `4` = CPU-only PyTorch, `5` = no CUDA device, `6` = GPU architecture missing from the PyTorch build, `7` = GPU compute check failed.

## First run

On the first run, `camera-flux` reads the manifests in `camera_flux/*/weights.json`, checks free disk space, lists the files with their sizes and licences, and asks you to accept the licences before downloading into `weights/`:

| Folder / file | Source | Files | Size | Licence |
| --- | --- | --- | --- | --- |
| `weights/gem-x/` | `nvidia/GEM-X` (Hugging Face) | 7 | 6.63 GiB | NVIDIA Open Model License; `body_s240000.ckpt` and `vitpose.pth` also treated as covered by SAM License and DINOv3 License |
| `weights/soma-x/` | `nvidia/SOMA-X` v0.3.3 rig files (Hugging Face) | 3 | 52.4 MB | Apache-2.0 |
| `weights/yolox/yolox_x.onnx` | Megvii YOLOX release `0.1.1rc0` (GitHub) | 1 | 377.8 MB | Apache-2.0 |
| `weights/sam2.1-hiera-base-plus/` | `facebook/sam2.1-hiera-base-plus` (Hugging Face) | 5 | 308.5 MB | Apache-2.0 |
| `weights/vitmatte-small/` *(optional)* | `hustvl/vitmatte-small-composition-1k` (Hugging Face) | 3 | 98.5 MB | Tagged Apache-2.0; training data terms disputed |

Total default download: **7.35 GiB (7.89 GB, 16 files)**. Adding `--refiner vitmatte` downloads an extra **98.5 MB** (**7.44 GiB / 7.99 GB** total).

- The interactive prompt asks `Accept these licences and download the weights? [y/N]:`. Pass `--yes` to accept without prompting (for scripts or non-interactive terminals).
- Downloads resume if interrupted and are verified by exact byte size and SHA-256 (results are cached in `weights/.verified.json` so later runs do not re-hash all weights).
- After the weights are downloaded, the tool works offline. Video processing and matte models load local files only, ONNX Runtime telemetry is disabled before session creation, and no video or result leaves your PC.

## Usage

```powershell
.venv\Scripts\python.exe main.py [options] <video>
```

| Option | Default | Description |
| --- | --- | --- |
| `video` | *(required)* | Input video file. |
| `-o`, `--output` | `output/<video name>` | Output folder. |
| `--start` | `0` | Start time in seconds. |
| `--duration` | *(full clip)* | Duration to process in seconds. |
| `--handheld` | off | Track background motion for handheld camera clips (experimental). |
| `--focal-mm` | *(auto)* | 35 mm equivalent focal length. |
| `--refiner` | `guided` | Matte edge refiner: `guided` or `vitmatte`. |
| `--blender` | *(auto-detect)* | Path to Blender 4.5 or newer for FBX export. |
| `--yes` | off | Accept model licences without prompting (for scripts). |
| `--debug` | off | Show the full error report for an unexpected error. |
| `-h`, `--help` | | Show help message and exit. |

### Examples

```powershell
# 1. Default tripod shot (writes to output\clip\)
.venv\Scripts\python.exe main.py clip.mp4

# 2. Trim a 12-second handheld segment with a known 26 mm equivalent lens
.venv\Scripts\python.exe main.py clip.mp4 --start 5 --duration 12 --handheld --focal-mm 26 -o out\shot1

# 3. Use ViTMatte edge refiner, an explicit Blender path, and skip the licence prompt
.venv\Scripts\python.exe main.py clip.mp4 --refiner vitmatte --blender "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --yes
```

### Using the results in Blender

- Import `motion.fbx` via **File -> Import -> FBX (.fbx)** using the default import settings: video frame `k` lands on Blender frame `k` (starting at `1`).
- `motion.fbx` contains the 77-joint SOMA armature and the static camera. You can also import `motion.bvh` directly via **File -> Import -> Motion Capture (.bvh)**.
- Use `mask.mp4` as alpha (white = actor, black = background) in the Video Sequencer, Compositor, or a shader setup, aligned to the same frame rate and frame range as the source clip.

### Unity and Unreal Engine

Neither Unity nor Unreal imports `.bvh` natively, so use `motion.fbx` (and `mask.mp4` as a greyscale alpha/opacity texture if needed). Both engines require retargeting from the 77-joint SOMA skeleton (for example, to a Unity Humanoid rig or an Unreal Engine IK Rig / Mannequin).

## Filming tips and limitations

- **Framing:** Keep one main actor with the whole body visible in the frame. Hidden or cropped legs give poor results.
- **Camera:** Keep the camera on a tripod by default (`static` mode). `--handheld` is experimental, intended only for small camera movement, and requires a background with visible texture and detail. Disable electronic image stabilization (EIS) and avoid changing zoom during a shot.
- **Static camera position:** The exported camera position does not move. Walking shots can drift.
- **Floor:** Assumes a flat floor. Stairs and raised platforms are flattened.
- **Foot contact:** Feet can dip up to about 3 cm into the floor.
- **Matte edge:** A soft edge of about 6-10 pixels remains around the matte.
- **Face:** No face animation is produced.
- **Fingers:** The 77-joint SOMA skeleton includes 24 finger joints per hand (`Thumb` 1-3+End, `Index`/`Middle`/`Ring`/`Pinky` 1-4+End). The repository does not download or run GEM-X's optional separate `EgoHand-v1` hand-pose model.
- **Handheld street clips:** Body poses were good with and without `--handheld`, but the exported camera is always one fixed camera; with `--handheld` the skeleton does not line up with the moving picture, so try the default mode first for small camera movement (it lined up better in our tests).
- **Multiple people:** With two people, the largest and longest-visible person is used and cannot be chosen; the actor must be visible in at least half of the frames, and motion in frames without the actor is not reliable (the matte there is empty).
- **Above 1920 px:** `image_size` and `intrinsics` in `camera.json` refer to the downscaled clip while `mask.mp4` uses the source resolution (scale intrinsics by the width ratio).
- **Sound:** Audio is ignored.
- **Long videos:** The matte takes about 0.55 s per 4K frame on the RTX 5070 (so 5 minutes at 30 fps need more than an hour); not tested above 30 seconds — split long videos with `--start`/`--duration`. Temporary files in the output folder can need several GB.
- **Blender facing:** The actor can open with the back to Blender's front view; rotate the armature if needed.

## Performance

Measured on an RTX 5070 (12 GB VRAM, 16 GB RAM) with a 26.5 s clip (`2160x4096`, `25 fps`, `662 frames`):

| Stage | Time |
| --- | --- |
| Video preparation | 21 s |
| Motion estimation | 2 min 8 s |
| Export | 5 s |
| Matte | 6 min 8 s |
| **Total** | **8 min 51 s** |

Peak VRAM in use on the machine was about **5 GB**, including the desktop.

## Troubleshooting

- **Not enough VRAM / memory:** The CLI checks for at least 6 GiB of free VRAM before starting. Low memory (Windows error 1455) reports a clear message in the motion and matte stages. Close other programs, use a shorter `--duration`, or increase the Windows paging file.
- **Blender not found:** `motion.fbx` is skipped with a message while `motion.bvh`, `camera.json`, and `mask.mp4` are still written. Install Blender 4.5 or newer from [blender.org/download](https://www.blender.org/download/), or pass `--blender <path-to-blender.exe>`.
- **Download stopped:** Re-run the same command. Partial `.part` files are kept and resumed automatically. Damaged files (wrong size or SHA-256) are deleted and re-downloaded. Make sure at least ~8 GB of disk space is free.
- **Background tracking failed (`--handheld`):** `camera-flux` does not silently fall back to static camera mode. Re-run without `--handheld` for tripod footage, or select a segment (`--start` / `--duration`) with more visible textured background.

## How it works

- `main.py` — command-line entry point calling `camera_flux.cli.main`.
- `camera_flux/cli.py` — parses arguments, validates inputs and free VRAM, and runs the 4 pipeline stages.
- `camera_flux/models.py` — reads `camera_flux/*/weights.json`, shows licences, checks disk space, and downloads/verifies weights.
- `camera_flux/video/` — decodes and resamples input video via OpenCV (`work.avi`, max side 1920), streams frames, and writes VP9 `mask.mp4`.
- `camera_flux/pose/` — detects and tracks the actor (YOLOX-X + ByteTrack), estimates 77-joint SOMA motion and camera (GEM-X + SOMA-X), and removes slow floor drift.
- `camera_flux/matte/` — tracks the actor mask (SAM 2.1 Base+), builds a trimap, refines edges (`guided` or `vitmatte`), and smooths flicker with DIS optical flow.
- `camera_flux/export/` — writes `motion.bvh`, `camera.json`, and runs Blender in background mode for `motion.fbx`.
- `blender/export_fbx.py` — standalone Blender script (the only file importing `bpy`) that imports the BVH, keys the rest pose at frame `-1`, stores the clip on frames `0..F-1`, adds the static camera, and exports FBX.
- `camera_flux/types.py` — shared types, coordinate conventions, and `CameraFluxError`.

### Running tests

The default test suite runs on CPU and needs no GPU, model weights, or Blender:

```powershell
uv pip install --python .venv\Scripts\python.exe -r requirements/dev.txt
.venv\Scripts\python.exe -m pytest
```

Optional test markers defined in `pyproject.toml`: `-m gpu` (needs GPU and weights) and `-m blender` (starts Blender in background mode).

### Development

The code was written with AI coding agents under human direction, reviewed by a separate AI auditor, and tested on real video clips. Bug reports with the output of `--debug` are welcome.

## Licences

The `camera-flux` source code is licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). `blender/export_fbx.py` runs only inside the user's separate Blender installation. `opencv-python-headless` bundles FFmpeg libraries under LGPLv2.1.

Built with DINOv3.

Model weights are **not** included in this repository. You download them yourself under their own licences:

| Model | Licence | Key notes |
| --- | --- | --- |
| NVIDIA GEM-X (`motion_native77_e774_s292175.ckpt`, stats, YAMLs) | NVIDIA Open Model License | Commercially usable; litigation against any entity over the model terminates the licence. |
| NVIDIA GEM-X (`body_s240000.ckpt`, `vitpose.pth`) | NVIDIA Open Model License, Meta SAM License, and (treated as applicable) Meta DINOv3 License | **Military, warfare, nuclear, espionage, guns/illegal weapons, ITAR-controlled, and reverse-engineering uses are forbidden.** |
| NVIDIA SOMA-X (v0.3.3 rig files) | Apache-2.0 | `SMPL-Body` (CC BY 4.0) correspondence credit is in `NOTICE`. |
| Megvii YOLOX-X (`yolox_x.onnx`) | Apache-2.0 | Standard COCO export. |
| Meta SAM 2.1 Hiera Base+ | Apache-2.0 | Default actor tracker/segmenter for matting. |
| ViTMatte-S *(optional, `--refiner vitmatte`)* | Tagged Apache-2.0; training data terms disputed | Trained on the **Adobe Image Matting Dataset** (agreement text not public; the IndexNet authors report models trained on it are non-commercial only). Check those terms before commercial use. |

For full third-party details, see [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE). This summary is informational and not legal advice.
