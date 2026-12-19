# 0A: Python + PyTorch Environment for RTX 5070 (Windows 11)

Research date: **2026-12-18** (revised after Phase 0 audit `0Z-audit.md`). Shared contract: [README.md](README.md).
Companion files: [`scripts/check_env.py`](../../scripts/check_env.py), [`requirements/torch.txt`](../../requirements/torch.txt).

> Note on evidence tags: **[V]** = measured on this machine or read directly from a primary source on 2026-12-18; **[R]** = secondary source; **[U]** = unverified or inferred. Where the GitHub REST API returned HTTP 403 (unauthenticated rate limit), repository last-commit dates are explicitly marked as not found and PyPI upload dates or GitHub release dates are given instead. Local paths containing the Windows user name are replaced with `<repo-root>` / `.venv`.

---

## 1. Machine and Toolchain Baseline

All measurements collected natively on Windows 11 on `2026-12-18` (no WSL installed, no administrator rights used).

| Item | Value | Tag |
| --- | --- | --- |
| OS | Microsoft Windows 11 Home, DisplayVersion `26H2`, Build `26300.10251`, Edition `Core` (`Microsoft Windows NT 10.0.26300.0`). Note: registry `ProductName` still reports `Windows 10 Home` (known Windows quirk); `Win32_OperatingSystem.Caption` reports `Microsoft Windows 11 Home`. | [V] |
| CPU | `AMD Ryzen 5 7500F 6-Core Processor` (6 cores / 12 logical threads, max clock `3701 MHz`) | [V] |
| System RAM | `15.62 GiB` visible (`1 × 16 GB` DDR5 @ `4800 MT/s`, part `MMVL16GD560C38BKT`); `5.14 GiB` free at initial snapshot | [V] |
| GPU | `NVIDIA GeForce RTX 5070` (Blackwell, compute capability `12.0` / `sm_120`, `48` SMs, WDDM driver model) | [V] |
| VRAM | `12,227 MiB` total reported by `nvidia-smi` (`12,199.4 MiB` / `11.91 GiB` reported by CUDA `mem_get_info`); `1,394`–`1,456 MiB` used at idle desktop | [V] |
| NVIDIA driver | `617.42` (`KMD Version: 617.42`) | [V] |
| CUDA version reported by driver | `CUDA UMD Version: 13.4` (`nvidia-smi`) | [V] |
| Free disk space | `C:`: `735.00 GiB` free / `930.40 GiB` total (`195.40 GiB` used). `D:`: `575.16 GiB` free / `894.24 GiB` total (`319.07 GiB` used). | [V] |
| Long-path support | Enabled (`HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem\LongPathsEnabled = 1`) | [V] |
| Installed Pythons (system / `uv`) | System: `Python 3.13.17` (`py --list-paths`). Pre-existing `uv`-managed Python: `cpython-3.11.18`. Added for this task (user-level, no admin): `cpython-3.12.16`. | [V] |
| `uv` version | `uv 0.13.12 (093e301bd 2026-12-01 x86_64-pc-windows-msvc)` | [V] |
| MSVC / C++ build toolchain | **Not installed** (`vswhere.exe` not found; `C:\Program Files\Microsoft Visual Studio` and `C:\Program Files (x86)\Microsoft Visual Studio` absent; `cl`, `link`, `nmake`, `cmake`, `ninja` not on `PATH`) | [V] |
| CUDA Toolkit (`nvcc`) | **Not installed** (`nvcc` not on `PATH`; `C:\Program Files\NVIDIA GPU Computing Toolkit` absent; no `CUDA*` env vars) | [V] |
| System `ffmpeg` | **Not installed** (`ffmpeg` not on `PATH`) | [V] |

---

## 2. Python Version and Dependency Constraints (3.11 vs 3.12 vs 3.13)

Wheel availability for Windows x86_64 (`win_amd64` or `py3-none-any`) was queried live on `2026-12-18` from the PyPI JSON API (`https://pypi.org/pypi/<pkg>/json`) and PyTorch wheel indexes (`https://download.pytorch.org/whl/cu132/`).

| Package | Latest version (upload date) | `requires_python` | 3.11 (`win_amd64`) | 3.12 (`win_amd64`) | 3.13 (`win_amd64`) | Source | Tag |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `torch` | `2.15.0+cu132` (pinned; `2.16.0` released `2026-12-17`) | `>=3.11` | Yes (`cp311`) | Yes (`cp312`) | Yes (`cp313`) | [download.pytorch.org/whl/cu132/torch/](https://download.pytorch.org/whl/cu132/torch/) | [V] |
| `torchvision` | `0.29.2+cu132` (GitHub release `2026-10-28`) | `>=3.10, !=3.14.1` | Yes (`py3-none-win_amd64`) | Yes (`py3-none-win_amd64`) | Yes (`py3-none-win_amd64`) | [download.pytorch.org/whl/cu132/torchvision/](https://download.pytorch.org/whl/cu132/torchvision/) | [V] |
| `onnxruntime-gpu` | `1.32.0` (`2026-11-13`) | `>=3.11` | Yes (`cp311`) | Yes (`cp312`) | Yes (`cp313`) | [pypi.org/project/onnxruntime-gpu/](https://pypi.org/project/onnxruntime-gpu/) | [V] |
| `opencv-python-headless` | `4.14.0.94` (`2026-07-28`; latest `<5` for GEM-X) | `>=3.6` | Yes (`cp37-abi3`) | Yes (`cp37-abi3`) | Yes (`cp37-abi3`) | [pypi.org/project/opencv-python-headless/4.14.0.94/](https://pypi.org/project/opencv-python-headless/4.14.0.94/) | [V] |
| `opencv-python` | `5.1.0.95` (`2026-11-17`; conflicts with GEM-X `<5`) | `>=3.6` | Yes (`cp37-abi3`) | Yes (`cp37-abi3`) | Yes (`cp37-abi3`) | [pypi.org/project/opencv-python/](https://pypi.org/project/opencv-python/) | [V] |
| `numpy` | `2.5.5` (`2026-11-15`) | `>=3.12` | **No** (capped at `2.4.6`, `2026-05-18`) | Yes (`cp312`) | Yes (`cp313`) | [pypi.org/project/numpy/](https://pypi.org/project/numpy/) | [V] |
| `av` (PyAV) | `19.1.0` (`2026-12-12`) | `>=3.12` | **No** (capped at `18.1.1`, `2026-11-21`) | Yes (`cp312-abi3`) | Yes (`cp312-abi3`) | [pypi.org/project/av/](https://pypi.org/project/av/) | [V] |
| `imageio-ffmpeg` | `0.8.2` (`2026-11-27`) | `>=3.10` | Yes (`py3-none-win_amd64`) | Yes (`py3-none-win_amd64`) | Yes (`py3-none-win_amd64`) | [pypi.org/project/imageio-ffmpeg/](https://pypi.org/project/imageio-ffmpeg/) | [V] |

Additional pose/matting ecosystem spot check on `2026-12-18` (PyPI JSON API):

| Package | Latest version | `requires_python` | 3.11 | 3.12 | 3.13 | Tag |
| --- | --- | --- | --- | --- | --- | --- |
| `scipy` | `1.18.1` | `>=3.12` | **No** | Yes | Yes | [V] |
| `mediapipe` | `1.5.0` | (unspecified) | Yes (`py3-none-win_amd64`) | Yes | Yes | [V] |
| `onnx` | `1.24.0` | `>=3.11` | Yes | Yes | Yes | [V] |
| `timm` | `1.0.32` | `>=3.10` | Yes | Yes | Yes | [V] |
| `ultralytics` | `8.4.247` | `>=3.8` | Yes | Yes | Yes | [V] |
| `open3d` | `0.20.0` | `>=3.10` | Yes (`cp311`) | Yes (`cp312`) | Yes (`cp313`) | [V] |

### GEM-X compatibility limits

Read directly from [`NVlabs/GEM-X/setup.cfg`](https://raw.githubusercontent.com/NVlabs/GEM-X/main/setup.cfg) on `2026-12-18` [V]:

- `torch>=2.10,<3`
- `transformers==5.3.0`
- `py-soma-x==0.3.3`
- `numpy>=1.26,<3` (`numpy==2.5.5` satisfies this)
- `scipy>=1.11,<2` (`scipy==1.18.1` satisfies this)
- `einops>=0.8,<1`
- `pillow>=10,<13` (**rules out `pillow==13.0.0`**; pinned to `pillow==12.3.0`, uploaded `2026-07-01`)
- `opencv-python-headless>=4.10,<5` (**rules out OpenCV `5.1.0.95`**; use `opencv-python-headless==4.14.0.94`)
- `omegaconf>=2.3,<2.4`
- Extras `video` / `hand`: `onnxruntime>=1.20,<2`

### Decision: Python 3.12 (`cpython-3.12.16`)

- **3.11 is ruled out** because `numpy==2.5.5`, `scipy==1.18.1`, and `av==19.1.0` require Python `>=3.12`. [V]
- **3.12 vs 3.13:** Every package checked above has latest Windows x86_64 wheels for both 3.12 and 3.13 as of `2026-12-18`. Python 3.12 is the **oldest minor version still receiving latest NumPy/SciPy/PyAV releases**, matches GEM-X's own setup guide (per `0Z-audit.md` section 8), and avoids lag in older research dependencies; `uv` downloads it automatically in ~5 seconds without admin rights. [V]
- Note on `onnxruntime-gpu==1.32.0`: its PyPI `requires_dist` extras declare `nvidia-cuda-runtime~=13.0`, `nvidia-cuda-nvrtc~=13.0`, `nvidia-cudnn-cu13~=9.0`, `nvidia-cufft~=12.0`, `nvidia-curand~=10.0` — aligned with CUDA 13.x rather than CUDA 12.x. [V]

---

## 3. PyTorch Build and Reproducible Installation

### Why `torch==2.15.0+cu132` (not `2.16.0+cu132`)

Checked `https://pytorch.org/get-started/locally/`, `https://pytorch.org/assets/quick-start-module.js`, `https://api.github.com/repos/pytorch/pytorch/releases`, and `https://download.pytorch.org/whl/` on `2026-12-18`:

- **Available Windows CUDA wheel indexes:** `cu128` (max `2.11.0`), `cu130` (max `2.14.1`), `cu132` (`2.12.0`–`2.16.0`, **default CUDA channel**), `cu134` (`2.15.0`–`2.16.0`), `cu135` (`2.16.0`). [V]
- **Chosen build:** **`torch==2.15.0+cu132`** (published `2026-10-28T17:09:49Z`) + **`torchvision==0.29.2+cu132`** (`py3-none-win_amd64` ABI-stable wheel). Choosing `cu132` (default) instead of `cu134`/`cu135` supports any NVIDIA GPU with a CUDA 13.2+ driver (including this machine's CUDA 13.4 driver). [V]
- **What breaks on `torch==2.16.0` (published `2026-12-17`):** PyTorch 2.16.0 removed deprecated TorchScript frontend APIs (`torch.jit.script`, `trace`, `load`, `save`, `freeze`, and `torch.load` of TorchScript archives now raise errors; [v2.16.0 release notes](https://github.com/pytorch/pytorch/releases/tag/v2.16.0)) [V]. Impact across our candidate stack:

| Component | Behaviour on `torch==2.16.0` | Source / Tag |
| --- | --- | --- |
| **SAM 3D Body** (pose fallback) | `mhr_head.py:114` calls `torch.jit.load` on `mhr_model.pt`. **Breaks.** | `0Z-audit.md` sec. 3 [R / audit V] |
| **GEM-X Hand Pose** (optional) | `soma/hand/identity_model.py:283` calls `torch.jit.load(`. **Breaks.** | [`NVlabs/SOMA-X`](https://raw.githubusercontent.com/NVlabs/SOMA-X/main/soma/hand/identity_model.py) [V] |
| **`facebookresearch/sam2` image predictor** | `sam2/utils/transforms.py:30` calls `torch.jit.script(`. **Breaks.** (The video predictor does not use it.) | [`facebookresearch/sam2`](https://raw.githubusercontent.com/facebookresearch/sam2/main/sam2/utils/transforms.py) [V] |
| **RF-DETR 1.13.2** | Plain `predict()` works. TorchScript and CUDA-graph backends break (unreleased fix upstream). | `0Z-audit.md` sec. 3 [R / audit V] |
| **GEM-X body path** | No `torch.jit` use found. Upstream validated `torch 2.10` only, so both `2.15` and `2.16` are untested by NVIDIA. | `0Z-audit.md` sec. 3 [R / audit V] |
| **ViTMatte, DINOv3, SAM 2 video in `transformers` 5.3.0** | Work (random-weight forward pass or construction). | `0Z-audit.md` sec. 3 [R / audit V] |
| **BiRefNet** | Uses only `torch.jit.ignore`, which remains in 2.16. Static reading only. | `0Z-audit.md` sec. 3 [U] |

- **Packaging difference between `2.15.0` and `2.16.0`:** PyTorch `2.16.0` switched Windows CUDA wheels to pull separate `nvidia-*`, `cuda-toolkit`, and `cuda-pathfinder` PyPI packages (`27` packages total, `3.25 GiB` installed). `torch==2.15.0+cu132` uses the monolithic `2.0 GiB` wheel with CUDA/cuDNN bundled inside `torch` (**`13` packages total, `3,073.43 MiB` / `3.00 GiB` installed**), so `nvidia-*`, `cuda-toolkit`, and `cuda-pathfinder` pins are removed from `requirements/torch.txt`. [V]
- **Why `pillow==12.3.0`:** `torch 2.16.0` originally pulled `pillow==13.0.0`, which violates GEM-X's `pillow>=10,<13` constraint in `setup.cfg`. Pinning `pillow==12.3.0` satisfies both `torchvision==0.29.2+cu132` and GEM-X. [V]
- Note: `torchaudio` is omitted because `pytorch.org/get-started/locally/` currently recommends installing `torch torchvision` only, and camera-flux Phase 0 does not process audio. [V]

### Copy-paste installation from an empty folder (Windows PowerShell, no admin rights)

Requires `uv` (see [docs.astral.sh/uv/](https://docs.astral.sh/uv/getting-started/installation/)).

```powershell
# 1. Fetch Python 3.12 (user-level, no admin rights) and create the venv
uv python install 3.12
uv venv --python 3.12 .venv

# 2. Install pinned PyTorch 2.15.0 + CUDA 13.2 wheels (13 packages total)
uv pip install --python .venv\Scripts\python.exe -r requirements/torch.txt --index-strategy unsafe-best-match

# 3. Verify GPU compute (exit code 0 = pass)
.venv\Scripts\python.exe scripts\check_env.py
```

Why `--index-strategy unsafe-best-match` is required with `uv`: `uv`'s default `first-index` strategy stops at the first index where a package name appears. Without that flag, `uv` checks `https://pypi.org/simple` first and fails with `error: No solution found when resolving dependencies ... Because there is no version of torch==...`. With `--index-strategy unsafe-best-match`, a fresh empty venv dry-run of the 13-package `requirements/torch.txt` resolved in `263 ms` and exited `0`. [V]

With plain `pip`, run:
```powershell
.venv\Scripts\python.exe -m pip install -r requirements/torch.txt
```
(Not end-to-end tested with `pip` in Phase 0 [U].)

Shared venv created at `<repo-root>\.venv` (`3,073.43 MiB` / `3.00 GiB`). Exact pinned versions are in [`requirements/torch.txt`](../../requirements/torch.txt).

---

## 4. Environment Check Script (`scripts/check_env.py`)

Uses **Python standard library + `torch` (+ `torchvision` inside the GPU check)** only. It checks binary compatibility using the pure helper `find_compatible_arch(major, minor, arch_list)` against the detected GPU's compute capability (`torch.cuda.get_device_properties`). Per NVIDIA's [CUDA C++ Best Practices Guide, Section 16.3.1 (CUDA Binary (cubin) Compatibility)](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/#cuda-binary-cubin-compatibility), *"Binary compatibility for cubins is guaranteed from one compute capability minor revision to the next one, but not from one compute capability minor revision to the previous one or across major compute capability revisions."* [V]

Accordingly, a GPU `(major, minor)` is supported when `torch.cuda.get_arch_list()` contains a strictly `sm_<digits>` entry with the same major version and `entry_minor <= minor` (selecting the highest matching minor and printing `Matched arch: ...`). Entries not matching `^sm_(\d+)$` (such as `compute_*` or `sm_90a`) are ignored.

Tested without a GPU against the real `torch 2.15.0+cu132` arch list `['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']` [V]:

| Compute capability | Result | Expected |
| --- | --- | --- |
| `7.5` | `'sm_75'` | Supported (`sm_75`) |
| `8.0` | `'sm_80'` | Supported (`sm_80`) |
| `8.6` | `'sm_86'` | Supported (`sm_86`) |
| `8.9` (RTX 40-series) | `'sm_86'` | Supported (`sm_86`) |
| `9.0` | `'sm_90'` | Supported (`sm_90`) |
| `12.0` (RTX 50-series) | `'sm_120'` | Supported (`sm_120`) |
| `6.1` | `None` | Not supported |
| `7.0` | `None` | Not supported |

Non-`sm_<digits>` noise entries (`compute_70`, `sm_70a`, `sm_`, `sm_abc`, `sm_9`, `gfx1100`) were also confirmed ignored. [V]

| Exit code | Meaning | Exercised? |
| --- | --- | --- |
| `0` | All checks passed | Yes (shared venv, RTX 5070, `torch 2.15.0+cu132`) [V] |
| `2` | `torch` is not installed (`ImportError`) | Yes (system Python `3.13.17`, no `torch`) [V] |
| `3` | `torch` failed to load a native library / DLL (`OSError`) | Yes (simulated `WinError 126`) [V] |
| `4` | CPU-only PyTorch build (`torch.version.cuda is None`) | Yes (simulated `2.15.0+cpu`) [V] |
| `5` | No CUDA device available (`not torch.cuda.is_available()`) | Yes (simulated `is_available()=False`) [V] |
| `6` | No binary-compatible `sm_<XY>` entry for detected GPU | Yes (simulated V100 `7.0` against real `['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']`) [V] |
| `7` | GPU compute check failed, non-finite output, or mismatch (`matmul`, `conv2d`, or `torchvision.ops.nms`) | Yes (simulated `RuntimeError: CUDA error: simulated kernel failure` on fake RTX 4090 `8.9`, matched `sm_86`) [V] |

GPU checks performed:
- `1024×1024 @ 1024×1024` matrix multiplication in `fp32`, `fp16`, `bf16` vs CPU `fp32` reference.
- `4×32×64×64` 2D convolution (`3×3`, `64` output channels, `padding=1`) in `fp32`, `fp16`, `bf16` vs CPU `fp32` reference.
- `torchvision.ops.nms` on 3 boxes (`iou_threshold=0.5`) vs CPU reference (`keep=[0, 2]`).
- Reports `torch.backends.cuda.matmul.allow_tf32`, `torch.backends.cudnn.allow_tf32`, total/free VRAM (`mem_get_info`), and peak allocated/reserved VRAM (`max_memory_allocated` / `max_memory_reserved`).

---

## 5. Verification Results on RTX 5070 (`torch==2.15.0+cu132`)

Pre-check `nvidia-smi` confirmed the GPU was idle (`1,435 MiB` used / `12,227 MiB` total, `3%` utilization).

### Real output of `check_env.py`

Command: `.venv\Scripts\python.exe scripts\check_env.py` (absolute path redacted for user privacy)
Exit code: **`0`**. [V]

```text
=== camera-flux environment check ===
Python:   3.12.16 (main, Dec  1 2026, 16:01:46) [MSC v.1944 64 bit (AMD64)] (<repo-root>\.venv\Scripts\python.exe)
Platform: Windows-11-10.0.26300-SP0
PyTorch:  2.15.0+cu132
CUDA (build): 13.2
cuDNN:    92600
Device 0: NVIDIA GeForce RTX 5070 | compute capability 12.0 (sm_120) | SMs=48
Compiled arches: sm_75, sm_80, sm_86, sm_90, sm_100, sm_120
Matched arch: sm_120
VRAM total:       12,199.4 MiB (11.91 GiB)
VRAM free (init): 11,035.0 MiB (10.78 GiB)

=== GPU compute verification (vs CPU fp32 reference) ===
  matmul.allow_tf32=False, cudnn.allow_tf32=True
  matmul fp32 [1024x1024 @ 1024x1024]:  0.180 ms | max_abs=8.774e-05 | max_rel=6.151e-05 | OK
  matmul fp16 [1024x1024 @ 1024x1024]:  0.153 ms | max_abs=8.105e-02 | max_rel=4.831e-02 | OK
  matmul bf16 [1024x1024 @ 1024x1024]:  0.107 ms | max_abs=6.039e-01 | max_rel=3.436e-01 | OK
  conv2d fp32 [4x32x64x64, 3x3->64]:  0.160 ms | max_abs=2.428e-02 | max_rel=2.078e-02 | OK
  conv2d fp16 [4x32x64x64, 3x3->64]:  0.087 ms | max_abs=3.931e-02 | max_rel=2.083e-02 | OK
  conv2d bf16 [4x32x64x64, 3x3->64]:  0.088 ms | max_abs=3.084e-01 | max_rel=1.984e-01 | OK
  torchvision 0.29.2+cu132 nms [3 boxes]:  0.501 ms | keep=[0, 2] (ref=[0, 2]) | OK

=== VRAM summary ===
  total:         12,199.4 MiB (11.91 GiB)
  free (after):  10,877.0 MiB (10.62 GiB)
  peak alloc:    48.0 MiB (0.05 GiB)
  peak reserved: 54.0 MiB (0.05 GiB)

PASS: PyTorch GPU environment verified.
```

### `scaled_dot_product_attention` on GPU (`torch==2.15.0+cu132`)

Tested on idle `NVIDIA GeForce RTX 5070`, `q/k/v` shape `[2, 8, 256, 64]`, `float16`, vs `float32` SDPA reference [V]:

```text
flash_sdp_enabled: True
mem_efficient_sdp_enabled: True
math_sdp_enabled: True
cudnn_sdp_enabled: True
  FLASH_ATTENTION     : PASS (max_abs=2.601e-04)
  EFFICIENT_ATTENTION : PASS (max_abs=2.375e-04)
  CUDNN_ATTENTION     : PASS (max_abs=2.375e-04)
  MATH                : PASS (max_abs=2.375e-04)
  AUTO dispatch       : PASS (max_abs=2.601e-04)
```

All four built-in PyTorch SDPA backends work natively on `sm_120` with no external attention package needed.

### `torch.compile` on native Windows (`torch==2.15.0+cu132`)

Tested `f(x) = sin(x) * cos(x) + x`, shape `[1024]`, `float32`, on `cuda:0` [V]:

```text
triton installed: NO - No module named 'triton'
  backend=inductor    : FAIL (TritonMissing: Cannot find a working triton installation. ...)
  backend=cudagraphs  : PASS (max_abs=0.000e+00)
  backend=aot_eager   : PASS (max_abs=0.000e+00)
```

- Default `torch.compile` (`backend="inductor"`) **fails on native Windows** out of the box because official `triton==3.9.0` on PyPI publishes **no `win_amd64` wheel** ([pypi.org/project/triton/](https://pypi.org/project/triton/)) and MSVC (`cl.exe`) is not installed. [V]
- Community package `triton-windows==3.9.0.post30` publishes `cp311` and `cp312-abi3` `win_amd64` wheels ([pypi.org/project/triton-windows/](https://pypi.org/project/triton-windows/)); untested here. [V] / [U]
- Non-Inductor backends (`cudagraphs`, `aot_eager`) work without Triton or MSVC. [V]

---

## 6. Video Decoding and Encoding Without System `ffmpeg`

### Why OpenCV 4.x (`opencv-python-headless`) replaces PyAV and FFmpeg

Comparison based on audit section 9 (`0Z-audit.md`) and primary-source checks on `2026-12-18`:

| Route | Runs GEM-X? | Licence effect on Apache-2.0 repo | Ease for users | Tag |
| --- | --- | --- | --- | --- |
| **`opencv-python-headless` 4.x + GEM-X Python API (`build_body_conditions`, `run_motion`)** | **Yes**, by design (bypasses `normalize_video`) | LGPL FFmpeg DLL (`opencv_videoio_ffmpeg4140_64.dll`, `30.5 MB`) inside OpenCV wheel | **Nothing extra to install** | [V] / [R] |
| User installs GPL `ffmpeg` | Yes (stock CLI) | Separate user-supplied program | One `winget` command + `PATH` | [V] |
| User installs LGPL `ffmpeg` | **No** — `normalize_video` hard-codes `-c:v libx264` ([`gem/inference/video.py`](https://raw.githubusercontent.com/NVlabs/GEM-X/main/gem/inference/video.py)), omitted in LGPL builds | Clean | Fails at runtime | [V] |
| PyAV (`av==19.1.0`) wheel | Only with our own Python wrapper | **Counts as GPL build in our process** (see below) | Easy | [V] |
| `imageio-ffmpeg==0.8.2` wheel | Yes if put on `PATH` | Ships GPLv3 static `ffmpeg.exe` (`GyanD/codexffmpeg 9.0.2`, [gyan.dev](https://www.gyan.dev/ffmpeg/builds/)) | Easy | [V] |

### Why PyAV counts as a GPL build

In the initial 0A run, probing `avcodec-63-*.dll` inside `av==19.1.0` returned `avcodec_license() = "LGPL version 3 or later"` with no `--enable-gpl` flag in `avcodec_configuration()`, even though `libx264-165-*.dll` and `libx265-*.dll` were bundled in `av.libs/`. The decisive explanation is in [`PyAV-Org/pyav-ffmpeg/patches/ffmpeg.patch`](https://raw.githubusercontent.com/PyAV-Org/pyav-ffmpeg/main/patches/ffmpeg.patch) [V]:

```diff
--- a/configure
+++ b/configure
@@ -1996,8 +1996,6 @@ EXTERNAL_LIBRARY_GPL_LIST="
     libdvdread
     librubberband
     libvidstab
-    libx264
-    libx265
     libxavs
@@ -2010,6 +2008,8 @@ EXTERNAL_LIBRARY_NONFREE_LIST="
 "
 
 EXTERNAL_LIBRARY_VERSION3_LIST="
+    libx264
+    libx265
     gmp
```

Moving `libx264` and `libx265` from `EXTERNAL_LIBRARY_GPL_LIST` to `EXTERNAL_LIBRARY_VERSION3_LIST` makes FFmpeg report LGPLv3+ even though the shipped `libx264`/`libx265` libraries remain GPL-licensed unless commercially licensed separately. Therefore **PyAV wheels count as a GPL build** and are **not** recommended as our default video dependency. [V]

*(Note on `normalize_video` 60-second limit: [`gem/inference/video.py`](https://raw.githubusercontent.com/NVlabs/GEM-X/main/gem/inference/video.py) also enforces `0 < duration <= 60` seconds. Calling GEM-X's Python functions after decoding/resampling with OpenCV avoids both the `libx264` and 60-second CLI restrictions.)* [V]

### Recommended video procedure (`opencv-python-headless==4.14.0.94`)

Per `0Z-audit.md` section 9: decode input with OpenCV, resample to `30 fps` using frame timestamps (`CAP_PROP_POS_MSEC`, since reported average fps can mislead on VFR clips), write a temporary lossless **`FFV1`** file (or smaller lossy **`MJPG`** if disk space is tight), and pass the frames to GEM-X's Python API (`build_body_conditions` and `run_motion`). Keep a user-installed GPL `ffmpeg` as an optional extra only for users who want H.264/ProRes output. Note that OpenCV cannot write H.264 without an extra Cisco DLL; `mp4v`, `MJPG`, `VP9`, and lossless `FFV1` work.

### Verified CPU encode/decode round trip (`opencv-python-headless==4.14.0.94`)

Tested in an isolated `uv run --no-project --python 3.12 --with opencv-python-headless==4.14.0.94 --with numpy` environment (`15` synthetic `320×240` RGB frames @ `30 fps`, lossless `FFV1` in `.avi`) [V]:

```text
cv2 version: 4.14.0
bundled ffmpeg DLLs: ['opencv_videoio_ffmpeg4140_64.dll']
  file: opencv_videoio_ffmpeg4140_64.dll size: 30518784
FFV1 VideoWriter opened: True
FFV1 encoded 15 frames (320x240 @ 30 fps) -> 530462 bytes, decoded 15 frames, max_abs_err=0
FFV1 lossless PASS: True
```

*(Earlier isolated `PyAV 19.1.0` round trip also passed with `libx264` at `35.53 dB` mean PSNR, kept only as evidence of what was tested before switching away from PyAV due to GPL bundling.)*

---

## 7. Native Extensions Likely to Be Trouble on Native Windows (`torch 2.15.0+cu132`)

Not attempted to build (no MSVC and no CUDA Toolkit on this machine, and task rules forbid installing them).

| Extension | PyPI `win_amd64` wheel? | Why it is trouble on native Windows + `torch 2.15.0+cu132` | Primary source / evidence | Tag |
| --- | --- | --- | --- | --- |
| **`pytorch3d`** | **No** (`pytorch3d==0.7.4`, uploaded `2023-05-10`, no `win_amd64` wheel) | Prebuilt CUDA wheels are Linux-only; Windows requires compiling custom C++/CUDA ops from source with MSVC + matching `nvcc`. | [PyPI `pytorch3d`](https://pypi.org/project/pytorch3d/), [INSTALL.md](https://raw.githubusercontent.com/facebookresearch/pytorch3d/main/INSTALL.md) | [V] |
| **`detectron2`** | **No** (not on PyPI — HTTP 404) | Docs list *"Linux or macOS with Python ≥ 3.7"*; requires local `nvcc` matching PyTorch's CUDA version and MSVC to compile CUDA extensions. | [INSTALL.md](https://raw.githubusercontent.com/facebookresearch/detectron2/main/INSTALL.md) | [V] |
| **`mmcv`** | **No** (`mmcv==2.2.0`, uploaded `2024-04-24`, no `win_amd64` wheel) | `setup.py` builds `CUDAExtension` ops with `-std=c++14`/`-std=c++17`. OpenMMLab index returned 0 `win_amd64` wheels on `cu121/torch2.4` and HTTP 404 on `cu124/torch2.4`, `cu128/torch2.7`, and `cu132/torch2.15`. | [PyPI `mmcv`](https://pypi.org/project/mmcv/), [setup.py](https://raw.githubusercontent.com/open-mmlab/mmcv/main/setup.py) | [V] |
| **`DROID-SLAM` / `DPVO`-style CUDA extensions** | **No** (source-only repos) | `setup.py` compiles `droid_backends`, `cuda_corr`, `cuda_ba`, `lietorch_backends` via `CUDAExtension` with GCC-style `'-O3'` flags. Not practical for end users without MSVC + matching `nvcc` (not proven impossible to build). | [DROID-SLAM `setup.py`](https://raw.githubusercontent.com/princeton-vl/DROID-SLAM/main/setup.py), [DPVO `setup.py`](https://raw.githubusercontent.com/princeton-vl/DPVO/main/setup.py) | [V] |
| **`xformers` / `mslk` / `flash-attn-3`** | **Mixed** — `xformers==0.0.36` on PyPI has no `win_amd64` wheel; PyTorch `cu132` index ships `xformers-0.0.36-py3-none-any.whl` and `mslk-1.4.0+cu132-py3-none-win_amd64.whl` | `xformers` is pure Python on PyTorch 2.10+ and delegates kernels to `mslk`; optional **`flash-attn-3` has 0 Windows wheels on `cu132`** (CUDA 12.x only on Windows). Untested here; PyTorch built-in SDPA already passes all 4 backends on `sm_120`. | [xformers README](https://raw.githubusercontent.com/facebookresearch/xformers/main/README.md), [cu132/xformers](https://download.pytorch.org/whl/cu132/xformers/), [cu132/mslk](https://download.pytorch.org/whl/cu132/mslk/), [cu132/flash-attn-3](https://download.pytorch.org/whl/cu132/flash-attn-3/) | [V] |
| **`triton`** | **No** (`triton==3.9.0` has no `win_amd64` wheel) | Breaks default `torch.compile` (`inductor`) on native Windows. `triton-windows==3.9.0.post30` publishes `win_amd64` wheels (`cp311`, `cp312-abi3`), untested here. | [PyPI `triton`](https://pypi.org/project/triton/), [PyPI `triton-windows`](https://pypi.org/project/triton-windows/) | [V] |

---

## Recommendation

- **First choice:** **Python `3.12.16` + `uv` + `torch==2.15.0+cu132` + `torchvision==0.29.2+cu132` + `pillow==12.3.0`** pinned in [`requirements/torch.txt`](../../requirements/torch.txt) (13 packages, installed with `--index-strategy unsafe-best-match`), **PyTorch built-in SDPA** (all 4 backends verified on RTX 5070), and **`opencv-python-headless` 4.x (`4.14.0.94`)** for video I/O calling GEM-X's Python API (`build_body_conditions`, `run_motion`) with temporary `FFV1` (or `MJPG`) files. **Reason:** keeps `torch.jit.*` working for SAM 3D Body, optional GEM-X Hand Pose, and `sam2` image predictor; resolves cleanly with GEM-X's `setup.cfg` constraints (`pillow<13`, `opencv-python-headless<5`); avoids GPL FFmpeg bundling inside our process; zero admin rights or C++ compiler needed.
- **Fallback:** Keep a **user-installed GPL `ffmpeg`** as an optional external CLI extra only if users need H.264/ProRes encoding or stock `gem-infer` CLI execution. `torch==2.16.0+cu132` can be revisited only once every selected dependency drops `torch.jit.*` and `pillow<13`.

## Risks

1. **Upstream GEM-X was validated on `torch 2.10` only.** Both `2.15.0+cu132` and `2.16.0+cu132` pass unit/kernel checks here, but real GEM-X inference has not yet been run on Windows.
2. **Tight host RAM (16 GB single-channel DDR5) and 12 GB VRAM (~1.4 GB used by desktop, ~10.5 GB free).** Lossless `FFV1` temporary files for 60 s of 1080p video can also consume several gigabytes of disk space (`MJPG` is smaller with slight loss).
3. **No MSVC / CUDA Toolkit on target machine.** Any dependency needing source-built CUDA extensions (`pytorch3d`, `detectron2`, `mmcv`, SLAM extensions) is not practical for ordinary Windows users unless prebuilt wheels exist.
4. **No official `triton` on Windows.** `torch.compile(backend="inductor")` fails out of the box (`TritonMissing`); run eagerly or with `cudagraphs`/`aot_eager`.
5. **`uv` index strategy pitfall.** Omitting `--index-strategy unsafe-best-match` makes `uv` fail resolving `torch==2.15.0+cu132` from `requirements/torch.txt`.
6. **Pre-existing GPU watchdog reports.** Per `0Z-audit.md` section 3, Windows error archives on this machine contain GPU watchdog reports from `2026-12-09` and `2026-12-10` predating this project; check there first if Phase 1 GPU runs hang.

## Open questions for the user

1. **Plain `pip` route:** Do we want to test `.venv\Scripts\python.exe -m pip install -r requirements/torch.txt` in CI or Phase 1 for contributors who do not install `uv`?
2. **OpenCV real-phone video edge cases:** Test HDR/10-bit HEVC, variable frame rate, and rotation metadata flags on real phone clips in Phase 1 before committing to `FFV1` vs `MJPG` temp files.
3. **Optional `triton-windows` / `mslk`:** Leave both out for Phase 1 unless profiling shows a concrete bottleneck that justifies extra native Windows dependencies.
4. **PyTorch `2.15.0` long-term support:** Track upstream fixes for `torch.jit.*` removal (SAM 3D Body, SOMA-X hand model, `sam2`, RF-DETR) before planning any upgrade to `2.16.0+`.
