# Third-Party Models, Libraries, and Licences

Built with DINOv3.

**Model weights are never redistributed in this repository.** All weights are
downloaded directly by the user from their upstream sources after reviewing and
accepting their licences via `camera_flux/models.py` (or `--yes`). The weights
are not covered by `camera-flux`'s Apache-2.0 `LICENSE`.

For full background, risk notes, and dataset provenance see
[`docs/research/0D-licences.md`](docs/research/0D-licences.md). This file is
informational and not legal advice.

## Licence Texts in `licenses/`

All licence texts below were fetched verbatim from their official sources on
**2026-12-19**.

| Local file | Licence | Source URL | Fetch date |
| --- | --- | --- | --- |
| [`licenses/NVIDIA-Open-Model-License.txt`](licenses/NVIDIA-Open-Model-License.txt) | NVIDIA Open Model License Agreement (October 24, 2025) | https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/ | 2026-12-19 |
| [`licenses/SAM-License.txt`](licenses/SAM-License.txt) | Meta SAM License (2025-11-19, `sam-3d-body/LICENSE`, includes Section 1.a.i Patent License) | https://raw.githubusercontent.com/facebookresearch/sam-3d-body/main/LICENSE | 2026-12-19 |
| [`licenses/DINOv3-License-website.txt`](licenses/DINOv3-License-website.txt) | Meta DINOv3 License (August 14, 2025, website version; requires `"Built with DINOv3"`) | https://ai.meta.com/resources/models-and-libraries/dinov3-license/ | 2026-12-19 |
| [`licenses/DINOv3-License-github.txt`](licenses/DINOv3-License-github.txt) | Meta DINOv3 License (August 19, 2025, GitHub `LICENSE.md` version) | https://raw.githubusercontent.com/facebookresearch/dinov3/main/LICENSE.md | 2026-12-19 |
| [`licenses/Apache-2.0.txt`](licenses/Apache-2.0.txt) | Apache License, Version 2.0 (copied from repo root `LICENSE`) | https://www.apache.org/licenses/LICENSE-2.0 | 2026-12-19 |
| [`licenses/OpenMDW-1.1.txt`](licenses/OpenMDW-1.1.txt) | OpenMDW License 1.1 (referenced by `NVlabs/GEM-X`) | https://raw.githubusercontent.com/NVlabs/GEM-X/4aef1452e5df171deff4f293c08e643eb450981e/LICENSES/LicenseRef-OpenMDW-1.1.txt | 2026-12-19 |
| [`licenses/GEM-X-ATTRIBUTIONS.md`](licenses/GEM-X-ATTRIBUTIONS.md) | Upstream attributions for `NVlabs/GEM-X` code | https://raw.githubusercontent.com/NVlabs/GEM-X/4aef1452e5df171deff4f293c08e643eb450981e/ATTRIBUTIONS.md | 2026-12-19 |

## Model Weights (User-Downloaded, Never Redistributed)

| Model / files | Source | Licence | Local licence text | Notes |
| --- | --- | --- | --- | --- |
| **NVIDIA GEM-X** (`motion_native77_e774_s292175.ckpt`, `motion_stats_raw.npz`, YAMLs, `body_config.json`) | https://huggingface.co/nvidia/GEM-X | NVIDIA Open Model License (2025-10-24) | `licenses/NVIDIA-Open-Model-License.txt` | Commercially usable; litigation against any entity terminates licence; NVIDIA Trustworthy AI & Guardrail terms apply. |
| **NVIDIA GEM-X** (`body_s240000.ckpt`, `vitpose.pth`) | https://huggingface.co/nvidia/GEM-X | NVIDIA Open Model License **AND** Meta SAM License **AND** (treated as applicable) Meta DINOv3 License | `licenses/NVIDIA-Open-Model-License.txt`, `licenses/SAM-License.txt`, `licenses/DINOv3-License-website.txt`, `licenses/DINOv3-License-github.txt` | Initialized from `facebook/sam-3d-body-dinov3`. **Military, warfare, nuclear, espionage, guns/illegal weapons, ITAR-controlled, and reverse-engineering uses are forbidden.** Sources do not settle whether the DINOv3 License attaches; this project acts as if all three apply. |
| **NVIDIA SOMA-X** (`SOMA_neutral.npz`, `SOMA_template_rig.usda`, `SOMA_procedural_transforms.json`) | https://huggingface.co/nvidia/SOMA-X | Apache-2.0 | `licenses/Apache-2.0.txt` | v0.3.3 rig files only; fetched individually by name. `SMPL-Body` (CC BY 4.0) correspondence credit is in `NOTICE`. |
| **NVIDIA Kimodo** (`Kimodo-SOMA-RP-v1.2`: `model.safetensors`, `stats/motion/*.npy`) | https://huggingface.co/nvidia/Kimodo-SOMA-RP-v1.2 | NVIDIA Open Model License | `licenses/NVIDIA-Open-Model-License.txt` | Fills spans in which the legs were not seen. No text encoder is downloaded or used. |
| **Megvii YOLOX-X** (`yolox_x.onnx`) | https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0 | Apache-2.0 | `licenses/Apache-2.0.txt` | Standard COCO export (avoids `yolox_humanart.onnx`). |
| **Meta SAM 2.1 Hiera Base+** (`config.json`, `model.safetensors`, processor configs) | https://huggingface.co/facebook/sam2.1-hiera-base-plus | Apache-2.0 | `licenses/Apache-2.0.txt` | Default actor tracker/segmenter for matting. |
| **ViTMatte-S** (`config.json`, `model.safetensors`, `preprocessor_config.json`) — optional (`--refiner vitmatte`) | https://huggingface.co/hustvl/vitmatte-small-composition-1k | Tagged Apache-2.0; training data terms disputed | `licenses/Apache-2.0.txt` | Not downloaded unless `--refiner vitmatte` is passed. Trained on the Adobe Image Matting Dataset; check its terms before commercial use. |

## Code, Libraries, and External Tools

Licence metadata checked against PyPI JSON and primary repositories on
**2026-12-19** (and [`docs/research/0D-licences.md`](docs/research/0D-licences.md), read 2026-12-18).

| Component | Version / pin | Used by | Licence | Link |
| --- | --- | --- | --- | --- |
| `NVlabs/GEM-X` (`gem`) | commit `4aef1452e5df171deff4f293c08e643eb450981e` | pose | Apache-2.0 (plus `OpenMDW-1.1`, MIT, BSD-3-Clause, and reproduced SAM License notices in `ATTRIBUTIONS.md`) | https://github.com/NVlabs/GEM-X |
| `nv-tlabs/kimodo` (part, in `camera_flux/_vendor/kimodo/`, with `joints.p`, 1.9 kB) | commit `e1c219c99b4b94ba48be1fb6a1cbc64ecee4c954` | fill | Apache-2.0 (`camera_flux/_vendor/kimodo/LICENSE`) | https://github.com/nv-tlabs/kimodo |
| `py-soma-x` | `0.3.3` | pose | Apache-2.0 | https://github.com/NVlabs/SOMA-X |
| `torch` | `2.15.0+cu132` | pose, matte | BSD-3-Clause (PyPI SPDX includes bundled Apache-2.0, Apache-2.0 WITH LLVM-exception, BSD-2/3, BSL-1.0, ISC, MIT, Zlib) | https://pytorch.org |
| `torchvision` | `0.29.2+cu132` | pose, matte | BSD-3-Clause | https://github.com/pytorch/vision |
| `numpy` | `2.5.5` | base | BSD-3-Clause (bundled 0BSD, MIT, Zlib, CC0-1.0) | https://pypi.org/project/numpy/ |
| `opencv-python-headless` | `4.14.0.94` | base (video, matte) | Apache-2.0 (OpenCV), MIT (wrapper), **LGPLv2.1** (bundled FFmpeg DLLs) | https://github.com/opencv/opencv-python |
| `scipy` | `1.18.1` | pose | BSD-3-Clause | https://pypi.org/project/scipy/ |
| `einops` | `0.8.2` | pose | MIT | https://github.com/arogozhnikov/einops |
| `omegaconf` | `2.3.1` | pose | BSD-3-Clause | https://github.com/hydra-ecosystem/omegaconf |
| `onnxruntime` | `1.32.0` | pose | MIT | https://onnxruntime.ai |
| `packaging` | `26.4` | pose, dev | Apache-2.0 OR BSD-2-Clause | https://pypi.org/project/packaging/ |
| `pillow` | `12.3.0` | torch / pose | MIT-CMU | https://python-pillow.org |
| `transformers` | `5.3.0` | pose, matte | Apache-2.0 | https://github.com/huggingface/transformers |
| `huggingface-hub` | `1.33.0` | pose, matte | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| `safetensors` | `0.8.0` | pose, matte | Apache-2.0 | https://github.com/huggingface/safetensors |
| `tokenizers` | `0.22.2` | pose, matte | Apache-2.0 (per `huggingface/tokenizers` repo; PyPI metadata field blank) | https://pypi.org/project/tokenizers/ |
| `trimesh` | `5.2.5` | pose | MIT | https://pypi.org/project/trimesh/ |
| `usd-core` | `26.11` | pose (`py-soma-x`) | LicenseRef-TOST-1.0 (Tomorrow Open Source Technology License 1.0) | https://openusd.org |
| `warp-lang` | `1.20.1` | pose (`py-soma-x`) | Apache-2.0 | https://developer.nvidia.com/warp-python |
| `pywebview` | `6.2.1` | program window | BSD-3-Clause | https://github.com/r0x0r/pywebview |
| Microsoft WebView2 SDK (DLLs inside the `pywebview` wheel) | as bundled | program window | BSD-style licence of Microsoft (`Microsoft.Web.WebView2` NuGet package) | https://www.nuget.org/packages/Microsoft.Web.WebView2 |
| WebView2 Runtime | part of Windows 11, not installed by camera-flux | program window | Microsoft software licence terms | https://developer.microsoft.com/microsoft-edge/webview2/ |
| `pythonnet`, `clr-loader` | `3.2.1`, `0.3.1` | program window | MIT | https://github.com/pythonnet/pythonnet |
| `bottle`, `proxy-tools` | `0.13.5`, `0.1.0` | program window (`pywebview` needs them) | MIT | https://pypi.org/project/bottle/ |
| `typing-extensions` | `4.16.0` | program window, torch | PSF-2.0 | https://github.com/python/typing_extensions |
| `cffi`, `pycparser` | `2.1.1`, `3.12` | program window (`clr-loader`) | MIT-0, BSD-3-Clause | https://pypi.org/project/cffi/ |
| `uv` (downloaded into `.tools/` by `install.bat`) | `0.13.12` | installer | MIT OR Apache-2.0 | https://github.com/astral-sh/uv |
| `pytest` | `9.2.0` | dev only | MIT | https://docs.pytest.org/en/latest/ |
| **Blender** (external executable, 4.5+) | user-installed | export (optional FBX subprocess) | GPLv2+ / GPLv3 (never bundled or imported in-process) | https://www.blender.org/download/ |

Note: Transitive dependencies installed by `requirements/pose.txt`,
`requirements/matte.txt`, `requirements/torch.txt`, `requirements/window.txt`, and `requirements/dev.txt`
retain their own licences as distributed on PyPI.
