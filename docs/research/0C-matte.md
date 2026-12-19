# Phase 0 Research: 0C — Per-Frame Actor Matte Models

**Task:** Recommend the model or model combination that produces the per-frame actor alpha matte for `camera-flux`, plus a fallback, with evidence.  
**Date read / compiled:** `2026-12-18` (all primary sources and audit re-checks read on `2026-12-18`).  
**Revision:** Updated to address all five required corrections and non-blocking notes from the Phase 0 audit (`t3/phase0-research-audit:docs/research/0Z-audit.md`, §5, §8, §9, §11).  
**Target machine & baseline:** Windows 11 native (no WSL), RTX 5070 12 GB (`sm_120`, ~10.5 GB free after ~1.4 GB desktop usage), 16 GB system RAM, project venv **Python 3.12** with **`torch==2.15.0+cu132`** (`uv` available), **`opencv-python-headless` 4.x** (4.14 tested; GEM-X requires `<5`), no `ffmpeg` on `PATH`, **Blender 5.3.1** installed (baseline 4.5 LTS+; see [README.md](README.md) and `0Z-audit.md` §7–§9).  
**Clip target:** 1080p (`1920×1080`), 30–60 s at 30 fps (**900–1,800 frames**), single ordinary (possibly handheld) phone video, potentially with multiple people in shot.

> **Evidence tags:** `[V]` read at the primary source (LICENSE, README, source code, Hugging Face API/card, PyPI JSON) or measured by the auditor on `2026-12-18`; `[R]` reported by a secondary source (web summary, GitHub issue discussion, third-party README statement); `[U]` unverified or inferred.  
> **Body-model licence:** Not applicable (`N/A`) to any pure matte/segmentation model evaluated here (none ship a parametric 3D human body model).  
> **No legal advice:** Licence readings below note what primary texts and third-party sources say; they are not legal advice.

---

## 1. Candidate table

All columns follow the shared contract in [docs/research/README.md](README.md). **Maintained** dates are verified against each repository's **default-branch Atom commit feed** (`https://github.com/<owner>/<repo>/commits/<branch>.atom`) on `2026-12-18`, not GitHub's `pushed_at` (which counts pushes to any branch/tag).

| Name | Year | Repo | Output | Code licence | Weights licence | Extra required assets | VRAM | Native Windows | RTX 50 / recent PyTorch | Maintained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **SAM 2.1** (Hiera T/S/B+/L) | 2024 | [facebookresearch/sam2](https://github.com/facebookresearch/sam2) (use via `transformers==5.3.0`) | Binary segmentation mask (`256×256` grid, temporal ID) | Apache-2.0 `[V]` | Apache-2.0, ungated (`SA-V` data CC BY 4.0) `[V]` | First-frame prompt (GEM-X box or detector); edge refiner for soft alpha | **`0.68 GiB` peak** Base+ bf16, 1024 internal, bounded loop (RTX 5070, random weights) `[V]` | Yes via `transformers==5.3.0` (no `sam2` package or CUDA ext) `[V]` | Video works on `torch 2.15`/`2.16`; **upstream *image* predictor breaks on `torch 2.16`** (`torch.jit.script`) `[V]` | Stable, inactive (`2024-12-16` UTC / `2024-12-15` PST on `main`) `[V]` |
| **ViTMatte** (S / B) | 2023 | [hustvl/ViTMatte](https://github.com/hustvl/ViTMatte) | Soft alpha matte (per-frame) | MIT `[V]` | Tagged Apache-2.0 on HF, ungated; **trained on Adobe Image Matting Dataset (NC restriction reported by IndexNet)** `[V]`/`[R]` | **Trimap** per frame (derived from tracker mask) | **`2.42 GiB`** fp16 `1920×1088`; **`0.84 GiB`** fp16 `1088×1088` crop (RTX 5070, random weights) `[V]` | Yes via `transformers==5.3.0` (no Detectron2) `[V]` | Works on `torch 2.15` & `2.16` (random-weight pass) `[V]` | Moderate (`2025-08-13` on `main`) `[V]` |
| **Matting Anything 2 (MAM2)** | 2026 | [ChenyiZhang007/Matting-Anything-2](https://github.com/ChenyiZhang007/Matting-Anything-2) | Soft alpha matte + mask + trimap (temporal ID) | Apache-2.0 `[V]` | Unlabelled on HF card; ungated (`mam2_main.pt` + `mam2_matter.pth`); upstream SAM 2 Apache-2.0 / MEMatte MIT; Adobe DIM + mixed datasets `[V]` | First-frame prompt (box/points/mask) | Not measured `[U]` (`bfloat16` + `offload_video_to_cpu: true` `[V]`) | Likely yes (no Detectron2 / mandatory CUDA ext; OpenCV hole-fill fallback) `[V]` | `torch>=2.5.1`, pins `numpy<2` (supported on Python 3.12 venv) `[V]` | Active (`2026-12-02` on `main`) `[V]` |
| **BiRefNet (v1)** (`-matting` / `_dynamic-matting` / `_HR-matting`) | 2024–2025 | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | Soft alpha matte + optional GPU `refine_foreground` (per-frame) | MIT `[V]` | MIT, ungated; mixed academic datasets (author argues terms do not bind weight users; not legal advice) `[V]` | None (automatic, but no actor-ID lock) | `3.45 GB` FP16 at `1024×1024` (RTX 4090) `[V]` | Yes (pure PyTorch + SDPA) `[V]` | `torch>=2.5.0`, uses only `torch.jit.ignore` (static read) `[U]`; RTX 5090 tested `[V]` | Active (`2026-12-15` on `main`) `[V]` |
| **BiRefNet-V2** | 2026 | [ZhengPeng7/BiRefNet-V2](https://github.com/ZhengPeng7/BiRefNet-V2) | Soft mask/DIS (no matting weights yet) | MIT `[V]` | MIT + **Meta DINOv3 License** (use restrictions, e.g., no military); DIS/COD/HRSOD only `[V]` | None | `3.2 GB` std / `2.0 GB` lite at `1024×1024` (RTX 5090) `[V]` | Yes `[U]` | Tested on RTX 5090 `[V]` | Active (`2026-12-16` on `main`) `[V]` |
| **SAM 3 / SAM 3.1** | 2025–2026 | [facebookresearch/sam3](https://github.com/facebookresearch/sam3) | Binary segmentation mask (text-prompted temporal ID) | **SAM License** (custom, Nov 2025; `pyproject.toml` classifier wrongly says MIT) `[V]` | **SAM License**, **`gated=manual`** on HF `[V]` | HF account + approval + login; matting refiner for soft alpha | High (`3.28–3.34 GB` weights; 12 GB OOM issues reported) `[V]`/`[R]` | Friction: `triton` & eager `decord` import bugs on Windows `[R]` | Recommends `torch==2.10.0+cu128`, Py 3.12+, pins `numpy<2` `[V]` | Active (`2026-12-18` on `main`) `[V]` |
| **BEN2 (Base)** | 2025 | [PramaLLC/BEN2](https://github.com/PramaLLC/BEN2) | Soft alpha matte + optional `refine_foreground` (per-frame) | MIT `[V]` | MIT, ungated (`BEN2_Base`) `[V]` | None (no actor-ID lock) | Not found `[U]` (`model.safetensors` `362.9 MB` `[V]`) | Yes (pure PyTorch / ONNX) `[V]` | Not specifically tested on RTX 50 `[U]` | Moderate (`2026-01-02` on `main`) `[V]` |
| **EfficientTAM** | 2024 | [yformer/EfficientTAM](https://github.com/yformer/EfficientTAM) | Binary segmentation mask (temporal ID) | Apache-2.0 `[V]` | Apache-2.0 `[V]` | First-frame prompt + matting refiner | Lower than SAM 2 (exact 1080p VRAM not found) `[U]` | Like SAM 2 `[U]` | Adapted from Dec 2024 SAM 2 `[V]` | Stale (`2025-01-06` on `main`) `[V]` |
| **Cutie** | 2024 | [hkchengrex/Cutie](https://github.com/hkchengrex/Cutie) | Binary segmentation mask (temporal ID) | MIT `[V]` | MIT/unlabelled release `.pth` `[V]`/`[U]` | First-frame mask + matting refiner | Not found `[U]` | Untested (`"Tested on Ubuntu only"`) `[V]` | `torch>=1.12` (older) `[V]` | Stale (`2024-11-08` on `main`) `[V]` |
| **XMem** | 2022 | [hkchengrex/XMem](https://github.com/hkchengrex/XMem) | Binary segmentation mask (temporal ID) | MIT `[V]` | MIT/unlabelled release `[V]`/`[U]` | First-frame mask + matting refiner | Not found `[U]` | Untested `[U]` | Older codebase `[V]` | Stale (`2024-11-15` on `main`) `[V]` |
| **MODNet** | 2022 | [ZHKKKe/MODNet](https://github.com/ZHKKKe/MODNet) | Soft portrait alpha matte (per-frame) | Apache-2.0 `[V]` | Not explicitly stated separately from repo `[U]` | None (portrait only) | Very low `[U]` | Yes `[U]` | Older codebase `[V]` | **Stale (`2022-07-29` on `master`)** `[V]` |
| **MediaPipe Selfie Segmentation** | 2021 | [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) | Low-res soft person mask (`256×256` / `144×256`) | Apache-2.0 `[V]` | Apache-2.0, ungated (`litert-community` mirror) `[V]` | None | Negligible (CPU/TFLite) `[R]` | Yes `[R]` | Runs on CPU/TFLite `[R]` | Framework active (`2026-12-18` on `master`) `[V]` |
| **RobustVideoMatting (RVM)** | 2021 | [PeterL1n/RobustVideoMatting](https://github.com/PeterL1n/RobustVideoMatting) | Soft alpha matte **+ clean foreground `fgr`** (recurrent) | **GPL-3.0** `[V]` | Not separately re-licensed `[U]` | None | Very low (104 FPS HD FP32 GTX 1080 Ti; 172 FPS RTX 3090 FP16) `[V]` | Yes `[U]` | Simple PyTorch/ONNX `[V]` | **Stale (`2023-03-13` on `master`)** `[V]` |
| **MatAnyone** | 2025 | [pq-yang/MatAnyone](https://github.com/pq-yang/MatAnyone) | Soft alpha matte + fg (temporal memory) | **S-Lab 1.0 (NC only)** `[V]` | **S-Lab 1.0 (NC only)** `[V]` | First-frame mask | Not found `[U]` | Community wrappers exist `[R]` | Not verified `[U]` | Moderate (`2026-03-04` on `main`) `[V]` |
| **MatAnyone 2** | 2026 | [pq-yang/MatAnyone2](https://github.com/pq-yang/MatAnyone2) | Soft alpha matte + fg (temporal memory) | **S-Lab 1.0 (NC only)** `[V]` | **S-Lab 1.0 (NC only)** `[V]` | First-frame mask | Not found `[U]` | `uv` CLI + HF support `[V]` | Not verified `[U]` | Active (`2026-07-28` on `main`) `[V]` |
| **SAM2Matting** | 2026 | [FudanCVL/SAM2Matting](https://github.com/FudanCVL/SAM2Matting) | Soft alpha matte (temporal ID) | **CC BY-NC 4.0** `[V]` | **CC BY-NC 4.0** `[V]` | Prompt (mask/pts/box/text) | Not found `[U]` | Not verified `[U]` | Not verified `[U]` | Active (`2026-06-30` on `main`) `[V]` |
| **VideoMaMa** | 2026 | [cvlab-kaist/VideoMaMa](https://github.com/cvlab-kaist/VideoMaMa) | Soft alpha matte (mask-guided diffusion) | **CC BY-NC 4.0** `[V]` | **Stability AI Community License** `[V]` | Per-frame coarse mask + SVD-XT base | Heavy (SVD-XT diffusion prior) `[V]`/`[U]` | `setup.sh` bash script `[V]` | Not verified `[U]` | Active (`2026-10-21` on `main`) `[V]` |
| **VideoMaMa++** | 2026 | [cvlab-kaist/VideoMaMa-PlusPlus](https://github.com/cvlab-kaist/VideoMaMa-PlusPlus) | Soft alpha matte (Wan 2.1 1.3B DiT) | **CC BY-NC 4.0** `[V]` | **CC BY-NC 4.0** *(not released yet)* `[V]` | Coarse mask track | Not released `[V]` | Not released `[V]` | Not released `[V]` | Active (`2026-10-06` on `main`) `[V]` |
| **GVM** | 2025 | [aim-uofa/GVM](https://github.com/aim-uofa/GVM) | Soft alpha matte (SVD-based generative) | **2-clause BSD (academic only)** `[V]` | Commercial requires author permission `[V]` | None | Heavy (SVD, `--max_resolution 960`) `[V]` | Not verified `[U]` | Not verified `[U]` | Moderate (`2025-08-12` on `main`) `[V]` |
| **µMatting** | 2026 | [kadatec/mu-Matting](https://github.com/kadatec/mu-Matting) | Soft alpha matte (2-stage CAP+FAR) | **No LICENSE file found** `[V]` | Not found `[V]` | Sapiens 0.3B checkpoint | Not found `[U]` | Unlikely (`spconv 1.2.1` + Linux stack) `[V]`/`[U]` | Pins **`torch 2.0.0+cu118`** (no `sm_120`) `[V]` | Active (`2026-08-13` on `main`) `[V]` |
| **BRIA RMBG-1.4 / 2.0 / 3.0** | 2024–2026 | [briaai/RMBG-1.4](https://huggingface.co/briaai/RMBG-1.4), [briaai/RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) | Soft alpha matte (per-frame) | **Non-commercial / Bria custom** `[V]`/`[R]` | **NC / gated** (`2.0` `gated=auto`, `other`) `[V]` | Commercial license from Bria AI | Not verified `[U]` | Not verified `[U]` | Not verified `[U]` | Active (`2026-11-16` HF) `[V]` |
| **CorridorKey** | 2026 | [nikopueringer/CorridorKey](https://github.com/nikopueringer/CorridorKey) | Alpha + despilled fg (**greenscreen**) | **CC BY-NC-SA 4.0 + extra restrictions** `[V]` | Same; no repackaging/resale `[V]` | Greenscreen footage | Not verified `[U]` | Not verified `[U]` | Not verified `[U]` | Active (`2026-05-28` on `main`) `[V]` |

---

## 2. Dropped candidates (one-line reasons)

- **RobustVideoMatting (RVM):** **GPL-3.0 copyleft** in `LICENSE` (`[V]`); stale since `2023-03-13` (`[V]`); cannot be bundled inside an Apache-2.0 project without imposing GPL-3.0 terms.
- **MatAnyone & MatAnyone 2:** **NTU S-Lab License 1.0** explicitly allows **non-commercial use only** (`[V]`); commercial game makers would need separate written permission.
- **SAM2Matting (ECCV 2026):** **CC BY-NC 4.0** non-commercial licence (`[V]`).
- **VideoMaMa (CVPR 2026):** Code is **CC BY-NC 4.0** and checkpoints fall under **Stability AI Community License** (`[V]`), plus heavy SVD-XT diffusion compute.
- **VideoMaMa++ (NeurIPS 2026):** **CC BY-NC 4.0**, and code/weights are still marked *"under review"* and unreleased as of `2026-12-18` (`[V]`).
- **GVM (SIGGRAPH 2025):** README restricts its 2-clause BSD licence *"For academic usage"* and requires contacting Chunhua Shen for commercial use (`[V]`).
- **µMatting (CVPR 2026):** No `LICENSE` file in repo, requires Sapiens 0.3B checkpoint, `spconv 1.2.1`, and legacy `torch 2.0.0+cu118` (incompatible with Blackwell `sm_120`) (`[V]`).
- **BRIA RMBG-1.4 / 2.0 / 3.0:** Non-commercial / proprietary Bria terms (`1.4` card requires form + NC licence `[V]`; `2.0` is `gated=auto`, `license: other` `[V]`, reported as CC BY-NC 4.0 `[R]`; `3.0` NC `[R]`).
- **CorridorKey:** CC BY-NC-SA 4.0 with additional *"NO REPACKAGING OR RESALE"* restrictions (`[V]`) and aimed at greenscreen keying rather than arbitrary phone backgrounds.
- **EfficientTAM:** Apache-2.0, but stale since `2025-01-06` (`[V]`) and still outputs only binary masks — superseded on desktop GPUs by SAM 2.1.
- **Cutie:** MIT, but stale (`2024-11-08`), `"Tested on Ubuntu only"`, older `torch>=1.12` base (`[V]`), binary mask output — superseded by SAM 2.1.
- **XMem:** MIT, stale (`2024-11-15`), explicitly superseded by the same author's Cutie (`[V]`).
- **MODNet:** Apache-2.0, stale (`2022-07-29` on `master` `[V]`), portrait/upper-body biased, no temporal memory; far behind BiRefNet-matting and ViTMatte on hair and full-body motion.
- **MediaPipe Selfie Segmentation:** Apache-2.0, but capped at `256×256` / `144×256` input/output (`[R]`), designed for webcam upper-body video calls — too low-res for 1080p full-body cutscene matting.

---

## 3. Detailed evaluation of the top five candidates

### 3.1 SAM 2.1 + replaceable edge refiner (default: ViTMatte-S) — Recommended First Choice

- **Repos & last commits (default branch Atom feed):**
  - Tracker: [facebookresearch/sam2](https://github.com/facebookresearch/sam2) (last commit on `main`: **`2024-12-16` UTC / `2024-12-15` PST**, 20,380 stars) `[V]`. Stable, not actively developed. **Use via `transformers==5.3.0` (`Sam2VideoModel`)**, NOT via `pip install sam2` — the PyPI `sam2` package is an unrelated third-party fork (`JinsuaFeito-dev/segment-anything-2`, author Jorge Insua; [pypi.org/pypi/sam2/json](https://pypi.org/pypi/sam2/json)) `[V]`.
  - Default edge refiner (replaceable): [hustvl/ViTMatte](https://github.com/hustvl/ViTMatte) (last commit on `main`: `2025-08-13`, 577 stars) `[V]`, run via `transformers==5.3.0` (no Detectron2 build) `[V]`.
- **Licences (4 separate checks):**
  - *Code:* SAM 2.1 = **Apache-2.0** (`sam2/LICENSE`) `[V]`; `transformers` = Apache-2.0; ViTMatte = **MIT** (`ViTMatte/LICENSE`) `[V]`.
  - *Weights:* SAM 2.1 checkpoints = **Apache-2.0**, ungated (`facebook/sam2.1-hiera-*` + README §License) `[V]`; `hustvl/vitmatte-small-composition-1k` & `base` = tagged **Apache-2.0**, ungated on HF `[V]`.
  - *Body model:* `N/A`.
  - *Training data:* SAM 2.1's SA-V dataset is **CC BY 4.0** (`sam2/sav_dataset/README.md`) `[V]`. **ViTMatte training data caveat:** upstream trained on the **Adobe Image Matting Dataset** (`ViTMatte/docs/train.md`, `[V]`), which is available only by request from Adobe; the agreement text is **not public / not found** `[V]`. The **IndexNet** authors, who trained on the same dataset, state verbatim: *"As covered by the ADOBE IMAGE DATASET LICENSE AGREEMENT, the trained models included in this repository can only be used/distributed for non-commercial purposes"* ([poppinace/indexnet_matting README](https://github.com/poppinace/indexnet_matting#readme)) `[V]`/`[R]`. Accordingly, **ViTMatte weights should be marked `optional, user downloads it` and legally open pending user decision** — do **not** describe the combined stack as unconditionally clear for commercial games (see §3.6 comparison below and `0Z-audit.md` §5, §6, §12).
- **Weights, sizes & download locations (all ungated, no login) `[V]`:**
  - `facebook/sam2.1-hiera-tiny`: `148.7 MB` (safetensors) / `148.8 MB` (`.pt`)
  - `facebook/sam2.1-hiera-small`: `175.8 MB` / `175.9 MB`
  - `facebook/sam2.1-hiera-base-plus`: `308.5 MB` / `308.6 MB` *(recommended balance)*
  - `facebook/sam2.1-hiera-large`: `856.3 MB` / `856.5 MB`
  - `hustvl/vitmatte-small-composition-1k`: `98.5 MB` (safetensors) / `98.6 MB` (`.bin`)
  - `hustvl/vitmatte-base-composition-1k`: `368.9 MB` (`.bin`)
- **Temporal stability & multi-person tracking:**
  - Official SAM 2.1 SA-V test / MOSE val / LVOS v2 J&F: **Base+ `78.2 / 73.7 / 78.2`**, **Large `79.5 / 74.6 / 80.6`** `[V]`. Default memory config keeps `num_maskmem=7` (1 input + 6 previous frames; `configuration_sam2_video.py`, `[V]`), holding identity on the chosen actor even when other people cross the shot.
  - SAM 2 predicts low-res mask logits on a **`256×256` grid** (`image_size=1024 // backbone_stride=16 = 64`, upsampled `×4` in `sam2_base.py`, `[V]`). One cell spans **`1920/256 = 7.5 px` horizontally** (`4.22 px` vertically) on a 1080p frame — this directly sets the trimap lower bound (§4).
- **PyTorch 2.15 / 2.16 compatibility:**
  - Project pins **`torch==2.15.0+cu132`** (for the SAM 3D Body pose fallback and optional hand pose, `0Z-audit.md` §3).
  - Upstream `facebookresearch/sam2` **image** predictor calls `torch.jit.script` at [`sam2/utils/transforms.py:30`](https://github.com/facebookresearch/sam2/blob/main/sam2/utils/transforms.py#L30) `[V]` and **breaks on `torch 2.16.0`** (which removed `torch.jit.script`, `0Z-audit.md` §3) `[V]`. The video predictor does not call it, and both `Sam2VideoModel` and `ViTMatte` in `transformers==5.3.0` work on `torch 2.15.0` and `2.16.0` (random-weight check, `0Z-audit.md` §3) `[V]`.
- **Bounded streaming memory plan (replaces upstream `init_state()`):**
  - **Why upstream `facebookresearch/sam2` `init_state()` fails on 16 GB RAM:** Reading [`sam2/utils/misc.py`](https://github.com/facebookresearch/sam2/blob/main/sam2/utils/misc.py) `[V]` shows:
    - `load_video_frames_from_jpg_images(..., async_loading_frames=False)` pre-allocates `torch.zeros(num_frames, 3, image_size, image_size, dtype=torch.float32)` for the entire clip.
    - `AsyncVideoFrameLoader` (`async_loading_frames=True`) **still caches every loaded frame** in `self.images[index] = img` from a background daemon thread.
    - `load_video_frames_from_video_file` reads the entire MP4 via `decord` and stacks it into one float32 tensor.
    - At `1024×1024×3×4 bytes = 12.58 MB` (`12.0 MiB`) per frame: **900 frames (30 s) = `11.3 GB`**, **1,800 frames (60 s) = `22.6 GB`** — exceeding our 16 GB system RAM even with `offload_video_to_cpu=True`!
  - **Working bounded one-frame-at-a-time loop using `transformers==5.3.0` `Sam2VideoModel`:**
    1. Decode frames one at a time via `opencv-python-headless` `cv2.VideoCapture` (no `decord`, no full temp-folder tensor load).
    2. Create a `Sam2VideoInferenceSession` with `max_vision_features_cache_size=1` (default, [`modeling_sam2_video.py`](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/sam2_video/modeling_sam2_video.py)) `[V]`.
    3. For each `frame_idx = 0, 1, ..., N-1`:
       - Call **`session.add_new_frame(pixel_values, frame_idx=frame_idx)`**. **CRITICAL:** always pass `frame_idx` **explicitly**! At `modeling_sam2_video.py:305-306`, if `frame_idx is None`, `add_new_frame` computes `frame_idx = len(self.processed_frames)` — after removing earlier frames, `len` stops advancing and frames are renumbered/overwritten, corrupting temporal indexing `[V]`.
       - On frame 0 (or re-prompt keyframes), supply the **GEM-X tracked actor box** (or RF-DETR box fallback; §6).
       - Run inference for `frame_idx`, write the mask (and optionally cropped ROI alpha in the same loop or pass 2) immediately to disk / OpenCV writer.
       - **Delete the processed frame** from `session.processed_frames.pop(frame_idx, None)`.
       - **Prune `session.output_dict_per_obj[obj_idx]["non_cond_frame_outputs"]`** to retain only the **last 20 entries** (keep `cond_frame_outputs` anchor frame(s) intact).
    4. **Auditor verification (`0Z-audit.md` §5):** removing each processed frame and keeping only the last 20 memory entries produced **bit-identical masks** compared to the unbounded run over 30 frames `[V, random weights, CPU]`.
    5. Phase 1 test must verify RAM stays flat across a full 60 s (1,800-frame) clip on Windows 11.
- **Measured VRAM & timing on idle RTX 5070 (`0Z-audit.md` §5) `[V]`:**
  > **Caveat:** Measured with **random weights** on an idle RTX 5070 (1.1 GB baseline, 0% load). Memory and frame timing do not depend on weight values, so they reflect runtime cost accurately, **but no matte quality claim is implied**.

  | Stage | Peak VRAM | Time per frame | 1,800 frames (60 s @ 30 fps) compute only |
  | --- | --- | --- | --- |
  | SAM 2.1 Base+, `bf16`, 1024 internal, bounded loop | **`0.68 GiB`** | **`55 ms`** | ~99 s `[U]` |
  | ViTMatte-S, `fp16`, `1920×1088` (full frame) | **`2.42 GiB`** | **`98 ms`** | ~176 s `[U]` |
  | ViTMatte-S, `fp16`, `1088×1088` (actor ROI crop) | **`0.84 GiB`** | **`50 ms`** | ~90 s `[U]` |

  *(Cropping saves ~2× time and ~1.6 GiB VRAM, though even uncropped ViTMatte-S fits easily within 10.5 GB free VRAM. Sequential compute for 60 s ≈ **~3.2 min** cropped, excluding video decode/encode, trimap, flicker filter, and optional foreground decontamination.)*
  - Official A100 reference (`torch 2.5.1, cuda 12.4`, 1024 internal, `sam2/README.md`): Tiny `91.2 FPS`, Small `84.8 FPS`, Base+ `64.1 FPS`, Large `39.5 FPS` `[V]`.
- **Foreground colour decontamination:** Neither SAM 2.1 nor ViTMatte-S outputs clean foreground RGB (`F`) — only mask / `α` `[V]`. Add optional `fast-fg-est` / PyMatting (MIT `[V]`).

---

### 3.2 Matting Anything 2 (MAM2, ICLR 2026 — Top upgrade candidate to watch)

- **Repo & last commit:** [ChenyiZhang007/Matting-Anything-2](https://github.com/ChenyiZhang007/Matting-Anything-2) (`2026-12-02` on `main`, 10 stars, experimental research release) `[V]`.
- **Licences:** Code **Apache-2.0** (`LICENSE`, `THIRD_PARTY_NOTICES.md`) `[V]`. Weights ungated on [Chenyi007/Matting-Anything-2](https://huggingface.co/Chenyi007/Matting-Anything-2), **but HF card omits an explicit `license:` metadata tag** `[V]`. `THIRD_PARTY_NOTICES.md` attributes SAM 2 (Apache-2.0), MEMatte (MIT in README; no standalone `LICENSE` file in `linyiheng123/MEMatte`), and ViTMatte (MIT) `[V]`. Training data includes **Adobe DIM / Composition-1k**, Distinctions-646, AM-2K, P3M-10k, DIS5K, MOSE, VideoMatting108 (`docs/data_preparation.md`, `[V]`) — same Adobe data-agreement question as ViTMatte! Body model: `N/A`.
- **Weights & sizes (ungated) `[V]`:** `mam2_main.pt` (`987.5 MB`, SAM 2.1 Hiera-L + PDD + MSS + rank-16 LoRA), `mam2_matter.pth` (`111.5 MB`, MEMatte ViT-S).
- **Strengths / caveats:** Learned 3-class trimap (PDD) + token-routed MEMatte refiner (`matter_resolution: [1080, 1920]`), `bfloat16`, PNG temp-frame extraction on disk (`mam2/io.py`) `[V]`. **Caveats:** experimental 10-star release, no published VRAM/FPS measurements `[U]`, `offload_state_to_cpu: false` default, and **uses `facebookresearch/sam2`'s `init_state()` pattern** — check for the same 22.6 GB tensor issue before running long clips!
- **Python 3.12 note:** Pins `numpy>=1.24,<2` (`pyproject.toml` `[V]`), which **does** have wheels on Python 3.12 (no longer a blocker per `0Z-audit.md` §8 item 5), though it may conflict with the shared venv's `numpy==2.5.5` pin (`0Z-audit.md` §3).
- **Foreground decontamination:** Alpha only (`pha/*.png`) `[V]`.

---

### 3.3 BiRefNet (v1 matting / dynamic-matting / HR-matting) — Recommended Fallback

- **Repo & last commit:** [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) (`2026-12-15` on `main`, 4,547 stars) `[V]`.
  - *BiRefNet-V2 (`2026-12-16` on `main`):* Faster/lighter (`18.4 FPS`, `3.2 GB` std / `34.1 FPS`, `2.0 GB` lite on RTX 5090 at `1024×1024`), **but** embeds Meta's **DINOv3 License** (use restrictions, e.g., no military use) and **has no general/matting/portrait weights yet** `[V]`.
- **Licences:** Code & weights **MIT**, ungated (`BiRefNet`, `BiRefNet-matting`, `BiRefNet_dynamic-matting`, `BiRefNet_HR-matting`) `[V]`. Body model: `N/A`. Training data: P3M-10k, TR-humans, AM-2k, AIM-500, Human-2k + BG-20k, Distinctions-646 + BG-20k, HIM2K, PPM-100 `[V]`. README (Dec 2026) argues dataset terms do not bind weight users *(author's own assessment, not legal advice; see `0D-licences.md`)* `[V]`. **Security/reproducibility note:** loading via `trust_remote_code=True` executes hub model code — **pin an explicit Hugging Face commit revision** (`0Z-audit.md` §11).
- **Weights & sizes (ungated) `[V]`:** `BiRefNet` `423.9 MB`, `BiRefNet-matting` `843.9 MB`, `BiRefNet_dynamic-matting` `423.9 MB`, `BiRefNet_HR-matting` `423.9 MB`, `BiRefNet_lite-2K` `169.4 MB`.
- **Quality, speed & VRAM:** True soft alpha matte (zero prompts), **frame-by-frame only** (no temporal memory → flicker risk, no actor-ID lock in multi-person shots). Official README: **`3.45 GB` VRAM, `17 FPS` (`57.7 ms`) at `1024×1024` FP16 on RTX 4090** `[V]`. Uses only `torch.jit.ignore` (remains in `torch 2.16`; static check only `[U]`). Bundles GPU `refine_foreground()` (`FB_blur_fusion_foreground_estimator_gpu_2`, `~80 ms` on RTX 5090 `[V]`).
- **Python 3.12 note:** `requirements.txt` pins `numpy<2` `[V]`; acceptable in an isolated Python 3.12 venv if ever needed, though the shared `torch 2.15` environment pins `numpy==2.5.5` (`0Z-audit.md` §3).

---

### 3.4 SAM 3 / SAM 3.1 (not recommended — gating & custom licence)

- **Repo & last commit:** [facebookresearch/sam3](https://github.com/facebookresearch/sam3) (`2026-12-18` on `main`, 12,577 stars) `[V]`.
- **Licences:** Custom **SAM License** (Nov 19, 2025; `pyproject.toml` classifier wrongly says MIT while `license = {file = "LICENSE"}` points to SAM License `[V]`). Royalty-free incl. commercial use (§1a), **but** custom restrictions (no reverse engineering, trade/military/weapons/nuclear/espionage exclusions, indemnity, California law, unilateral modification §8) `[V]`. **`gated=manual`** on HF (`401` unauthenticated) `[V]`.
- **Weights & Windows:** `facebook/sam3` `3,280.6 MB`, `facebook/sam3.1` `3,340.5 MB` `[V]`. Text-prompted tracking solves auto-start, **but still outputs binary masks** (needs refiner). Windows `triton` / eager `decord` import bugs and 12 GB OOM issues reported `[R]`.

---

### 3.5 BEN2 (Base)

- **Repo & last commit:** [PramaLLC/BEN2](https://github.com/PramaLLC/BEN2) (`2026-01-02` on `main`, 309 stars) `[V]`.
- **Licences:** Code & `BEN2_Base` weights **MIT**, ungated (`BEN2_Base.onnx` `212.6 MB`, `model.safetensors` `362.9 MB`, `BEN2_Base.pth` `1,082 MB`) `[V]`. Trained on DIS5K + Prama's 22K proprietary dataset `[V]`.
- **Memory bug:** Built-in `segment_video()` appends all output PIL RGBA images into `foregrounds = []` in RAM (`14.9 GB` for 1,800 × 1080p RGBA frames) `[V]`; must wrap `inference()` frame-by-frame. Frame-by-frame only (no temporal memory, no actor-ID lock).

---

### 3.6 Edge-refiner licence comparison (replaceable stage)

Because **ViTMatte's training-data terms are the weakest licence link** in the matte stack (`0Z-audit.md` §1, §5), the edge refiner sits behind a swappable interface: `refine(rgb, binary_mask, trimap_cfg) -> alpha`. Three commercially evaluated options compare as follows:

| Edge refiner option | Code / HF weight licence | Training data provenance | Quality (hair / motion blur) | Speed / VRAM (RTX 5070) | Key risk |
| --- | --- | --- | --- | --- | --- |
| **ViTMatte-S** (`hustvl/vitmatte-small-composition-1k`) | MIT code / HF tag Apache-2.0 (`optional, user downloads it`) `[V]` | **Adobe Image Matting Dataset** (request-only; agreement text not public; **IndexNet reports NC limit on trained models**) `[V]`/`[R]` | **Best** true soft alpha (fine hair, translucent edges) `[R]` | `50 ms` / `0.84 GiB` (crop, random weights) `[V]` | **Legally open** — user must decide whether Adobe terms are acceptable or swap refiner |
| **BiRefNet-matting / `_dynamic-matting`** | MIT code & weights (pin HF revision) `[V]` | Mixed academic sets (P3M-10k, Distinctions-646, AM-2k, AIM-500, etc.); author argues terms do not bind weight users *(not legal advice)* `[V]` | Very good soft alpha on single frames; **no native trimap input** (must fuse inside SAM 2.1 mask/band) `[V]`/`[U]` | `3.45 GB` @ `1024²` FP16 on RTX 4090 (`17 FPS`) `[V]` | Mixed dataset provenance; executes hub code if `trust_remote_code=True` (pin commit!) |
| **Plain SAM 2.1 + guided filter** *(pure PyTorch/NumPy box-filter, no `opencv-contrib`)* | **Apache-2.0** (SAM 2.1) + own code `[V]` | **SA-V only (CC BY 4.0)** — **zero** Adobe or mixed-matting dataset exposure `[V]` | Edge-aware anti-aliased snapping to RGB gradients; **cannot recover fine stray hair or semi-transparent motion blur** `[U]` | Negligible (<5 ms, <0.1 GiB) `[U]` | Lowest edge fidelity; cleanest licence & zero extra weights |

---

## 4. Trimap specification (buildable and testable)

SAM 2.1 outputs a binary mask predicted on a **`256×256` logit grid** (`sam2_base.py`, `[V]`). On a `1920×1080` frame, one mask cell covers `1920 / 256 = 7.5 px` horizontally (`1080 / 256 = 4.22 px` vertically). Any trimap band narrower than **8 px** (`ceil(7.5)`) cannot span a full mask-grid cell to correct quantization errors along the edge.

### 4.1 Geometry & parameters

Let `M` be the binary actor mask (`0` or `1`, uint8) at native resolution `(W, H_img)`, and let `H` be the actor's bounding-box height in pixels (`y_max - y_min + 1`). Use **elliptical morphological kernels** (`cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))`):

- **Inner band radius (erosion, sure-FG → unknown):**
  `r_in = max(8, round(0.012 * H))` *(lower bound **8 px** from `256×256` grid; e.g., `r_in = 10 px` for an 800 px-tall actor, `13 px` for 1,080 px).*
- **Outer band radius (dilation, sure-BG → unknown):**
  `r_out = max(12, round(0.025 * H))` *(asymmetric ~2× wider than `r_in` because hair/loose clothing/motion blur extend outward past a binary silhouette; e.g., `20 px` for an 800 px actor, `27 px` for 1,080 px).*
- **Wider outer band for hair (head/upper region):**
  In the upper region `y ≤ y_min + 0.25 * H` (or above shoulder keypoints if supplied by GEM-X), apply a wider outer dilation:
  `r_out_hair = max(16, round(0.045 * H))` *(e.g., `36 px` for an 800 px actor).* Composite with `np.maximum` inside that ROI (optionally feathered over 16 px vertically to avoid a sharp band step).
- **Wider band for fast motion (motion blur):**
  Estimate per-frame actor speed `v` (px/frame) from bbox centre displacement or mean optical-flow magnitude inside `M`. When `v > 4 px/frame`, add:
  `delta_v = min(round(0.04 * H), round(0.8 * v))` to `r_out` (and `min(round(0.02 * H), round(0.4 * v))` to `r_in`), covering motion-blurred edges without letting the unknown band swallow the torso.
- **Trimap encoding:**
  - `sure_fg = erode(M, r_in)` → **`255`**
  - `sure_bg = 1 - dilate(M, r_out_eff)` → **`0`**
  - `unknown = (1 - sure_fg) & (1 - sure_bg)` → **`128`**

*(These fractions are initial engineering defaults marked `[U]` until tuned on Phase 1 hair/motion test clips; expose all multipliers via config.)*

### 4.2 Edge cases & unit-test contract

1. **Empty mask (`M.sum() == 0`):** Skip the refiner, emit an all-zero alpha frame (`np.zeros((H_img, W), uint8)`), log a warning with `frame_idx`, and reset temporal flicker state (§5).
2. **Mask touching frame border:** If `M` has foreground pixels on any border (e.g., actor legs cropped at the bottom edge), pad `M` by `r_in` using **`BORDER_REPLICATE`** on touching sides before eroding (non-touching sides keep `BORDER_CONSTANT=0`). Otherwise erosion carves an artificial unknown strip along the frame edge where the actor is actually opaque. Dilation clips naturally at image bounds.
3. **Very small / thin actor (erosion wipes out `sure_fg`):** If `M.sum() > 0` and `sure_fg.sum() == 0`, keep `sure_bg = 1 - dilate(M, r_out_eff)` and mark the entire interior as `128` (unknown) rather than passing an empty sure-FG or crashing. Optionally clamp `r_in` downward only to keep tiny limbs from disappearing completely.
4. **Unit tests (CPU, no weights required):**
   - Solid rectangle/circle mask → verify `r_in >= 8`, `r_out > r_in`, and only `{0, 128, 255}` values appear.
   - Mask touching bottom border → verify bottom-edge interior pixels remain `255` (not eroded to `128`).
   - Empty mask → verify all-zero alpha and warning flag.
   - Synthetic high-speed shift (`v = 20 px/frame`) → verify `r_out_eff` widens relative to `v = 0`.
   - Upper-25% head ROI → verify `r_out_hair > r_out`.

---

## 5. Temporal flicker mitigation (requirement)

Because `ViTMatte-S` (and `BiRefNet`) operate **per-frame**, subtle frame-to-frame alpha boiling/shimmer inside hair and semi-transparent edges is expected unless explicitly mitigated.

- **Method (unknown band only, no external dependencies):**
  1. Compute dense optical flow `F_{t-1 → t}` between consecutive RGB frames (grayscale, half-res for speed) using **`cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)`** (bundled in `opencv-python-headless`, Apache-2.0).
  2. Warp previous refined alpha `α_{t-1}` and previous image `I_{t-1}` into frame `t` using `cv2.remap`.
  3. Compute per-pixel photometric warping confidence:
     `w_t = exp(-|I_t - warp(I_{t-1})| / σ)` (e.g., `σ = 0.08` on `[0, 1]`, averaged across RGB). High error (occlusion, fast disocclusion, scene cut) drives `w_t → 0`, disabling smoothing there to prevent ghosting.
  4. Blend **strictly inside the unknown band `U_t = (trimap == 128)`** (leaving solid `255` interior and pure `0` background untouched):
     `α_t^out = (1 - β · w_t) · α_t + (β · w_t) · warp(α_{t-1})` (initial default `β = 0.5`).
  5. Reset buffer on empty masks, frame-size changes, or mean frame-wide photometric jump (cut detection).
- **Measurable pass criteria (Phase 1 test suite; `[U]` targets to calibrate on real footage):**
  - **Static locked-off shot** (actor standing/breathing, hair-heavy background): compute mean absolute temporal alpha change inside the shared unknown band:
    `MAD_t = mean_{p ∈ U_t ∩ U_{t-1}} |α_t(p) - α_{t-1}(p)|` (alpha in `[0, 1]`).
    **Target:** **`MAD_t ≤ 0.015`** (~3.8 / 255) on static regions, with ≥ 30% reduction in `MAD_t` vs unsmoothed output.
  - **Moving shot:** compute flow-warped temporal derivative SSD (`dtSSD`, as used in RVM/MatAnyone evaluations) inside `U_t ∩ warp(U_{t-1})`; require reduced `dtSSD` vs unsmoothed baseline **without** eroding edge sharpness (gradient energy drop ≤ 5–10%) and zero visible popping/ghosting over 30 consecutive frames in A/B visual review.

---

## 6. Automatic start (`python main.py video.mp4`, no clicks)

| Auto-start prompt source | Licence (code / weights) | Gated? | Role & notes |
| --- | --- | --- | --- |
| **GEM-X tracked actor box (`YOLOX-X` COCO + ByteTrack)** *(recommended when running pose + matte)* | Apache-2.0 (`YOLOX` release `0.1.1rc0`, `yolox_x.onnx`, 396 MB; replaces `yolox_humanart.onnx`) `[V]` (`0Z-audit.md` §4, §8) | No `[V]` | **Primary prompt source.** GEM-X already tracks the actor and returns a bounding box per frame. Passing this box to SAM 2.1 removes the RF-DETR dependency **and** guarantees pose and matte lock onto the exact same person (`0Z-audit.md` §5, §11). |
| **RF-DETR** (Nano / Small / Medium / Large) ([roboflow/rf-detr](https://github.com/roboflow/rf-detr)) | **Apache-2.0** (N/S/M/L detection, all seg sizes, keypoint preview). *(Atto/Femto/Pico/XL/2XL are proprietary **PML 1.0** — do NOT use!)* `[V]` | No `[V]` | **Standalone matte fallback** (when running matting without GEM-X pose). Exact official COCO metrics (`rf-detr` README, `[V]`): **AP₅₀:** N `67.6`, S `72.1`, M `73.6`, L `75.1`; **AP₅₀:₉₅:** N `48.4`, S `53.0`, M `54.7`, L `56.5`. Last commit `2026-12-18` (`develop`) `[V]`. |
| **RT-DETR** ([lyuwenyu/RT-DETR](https://github.com/lyuwenyu/RT-DETR)) | **Apache-2.0** `[V]` | No `[V]` | Alternative standalone detector (`2026-12-04` on `main`) `[V]`. |
| **TorchVision Faster/Mask/Keypoint R-CNN** ([pytorch/vision](https://github.com/pytorch/vision)) | **BSD 3-Clause** `[V]` | No `[V]` | Zero extra dependencies; weaker accuracy than RF-DETR/YOLOX-X. |
| **Grounding DINO** ([IDEA-Research/GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)) | Apache-2.0 `[V]` | No | Stale (`2024-08-12`); Windows/RTX 50 CUDA-ext friction `[R]`. |
| **SAM 3 text prompt** | SAM License `[V]` | **Yes (`manual`)** `[V]` | Native `"person"` prompt, but gated + custom licence. |
| **Ultralytics YOLO (v8/11)** | **AGPL-3.0** `[V]` | No | **Licence blocker — avoid.** |

---

## 7. Combination options & VRAM / RAM budgets

Target ceiling: **~10.5 GB free VRAM**, **16 GB system RAM**, **1,800 frames at `1920×1080`**.  
*(Uncompressed raw frames alone take `1920×1080×3×1800 = 11.2 GB` uint8 RGB, or `22.6 GB` as SAM 2's `1024×1024` float32 tensor — streaming one frame at a time is mandatory.)*

| Pipeline option | Pass 1 (Identity / Mask) | Pass 2 (Edge Alpha) | Pass 3 (Temporal + FG) | Measured / reported VRAM (sequential) | Fits 10.5 GB free VRAM & 16 GB RAM? |
| --- | --- | --- | --- | --- | --- |
| **Recommended:** **GEM-X box** (or RF-DETR) → **SAM 2.1 Base+** (`transformers==5.3.0`) → **ViTMatte-S** (crop) *(swappable refiner)* | Bounded one-frame loop (`add_new_frame(frame_idx=...)`, pop frame, keep last 20 mem entries) | Trimap (§4) → cropped ViTMatte-S (`1088×1088`) | DIS flow flicker filter (§5) + optional `fast-fg-est` | **`0.68 GiB`** (SAM 2.1 Base+) / **`0.84 GiB`** (ViTMatte-S crop) `[V, RTX 5070, random weights]` | **Yes** (huge headroom) |
| **Zero-Adobe-data option:** **GEM-X box** → **SAM 2.1 Base+** → **guided filter** | Same | Pure PyTorch/NumPy box-filter guided filter | Optional DIS flicker smoothing | **`0.68 GiB`** `[V, RTX 5070, random weights]` | **Yes** (soft edges only, no fine hair) |
| **Higher-capacity tracker:** **GEM-X box** → **SAM 2.1 Large** → **ViTMatte-S** | Same, Large checkpoint (`856.5 MB`) | Same | Same | Larger than `0.68 GiB` (unmeasured `[U]`) | **Likely yes** (sequential) |
| **Phase 1 upgrade test:** **GEM-X box** → **MAM2** | PDD+MSS learned trimap + MEMatte | Built-in (`111.5 MB`) | Optional `fast-fg-est` | Unmeasured `[U]` (~1.1 GB weights) | **Unverified** — must fix `init_state()` full-tensor load! |
| **Fallback:** **BiRefNet (`_dynamic-matting` / `-matting`)** + `refine_foreground` | None (per-frame) | BiRefNet (`1024²` FP16) | DIS flicker filter + built-in GPU `fast-fg-est` | `3.45 GB` @ `1024²` FP16 (RTX 4090) `[V]` | **Yes** |
| *Gated alternative:* **SAM 3.1** + **ViTMatte-S** | Text `"person"` | Unload → ViTMatte-S | DIS + `fast-fg-est` | `3.34 GB` weights alone (tight w/ activations) `[V]`/`[R]` | **Tight / risk of OOM** |

---

## 8. Foreground colour contamination

In real-world phone video, semi-transparent edge pixels obey `I = α F + (1 - α) B`. Saving only `α` retains background colour `B` inside hair strands and motion-blurred limbs, causing halos over new game backgrounds.

- **Outputs clean `F` directly:** **RVM** (`fgr, pha`, *blocked by GPL-3.0*) `[V]`; **CorridorKey** (*blocked by NC/custom licence, greenscreen-only*) `[V]`.
- **Outputs `α` + optional post-process foreground estimation:** **BiRefNet** (`image_proc.py: refine_foreground` using GPU `FB_blur_fusion_foreground_estimator_gpu_2`, `~80 ms` on RTX 5090 `[V]`) and **BEN2** (`refine_foreground=True` `[V]`).
- **Outputs `α` (or mask) only:** **SAM 2.1**, **SAM 3 / 3.1**, **ViTMatte-S**, **Matting Anything 2** `[V]`.
- **Recommended solution:** Optional post-process using **PyMatting** (**MIT**, `[V]`) or BiRefNet's GPU `FB_blur_fusion` helper (MIT repo, `[V]`) on `(RGB, α)` to emit decontaminated RGBA alongside the mask video.

---

## 9. Output format advice (OpenCV route, Blender 5.3.1, Unity, Unreal)

**Video I/O route (`0Z-audit.md` §8–§9):** Use **`opencv-python-headless` 4.x** (4.14 tested; GEM-X requires `<5`) for all video decode/encode, with **no `ffmpeg` binary and no PyAV** (the PyAV wheel patches FFmpeg's `configure` to move GPL `libx264`/`libx265` into LGPLv3 reporting — `0Z-audit.md` §8 item 1 `[V]`).  
**OpenCV codec limit on this machine:** OpenCV **cannot write H.264** here without an extra Cisco OpenH264 DLL `[V]`; **`mp4v`, `MJPG`, `VP9`, and lossless `FFV1` work** (`0Z-audit.md` §5, §9 `[V]`). Keep a user-installed GPL FFmpeg only as an optional extra for H.264 or ProRes 4444.

| Format | Carries alpha? | Bit depth | Lossless? | Blender 5.3.1 | Unity | Unreal Engine | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Greyscale mask video (`mask.mp4` via OpenCV `mp4v`, or `.mkv` `FFV1` / `VP9`)** | Separate luma matte | 8-bit (`FFV1`: 8/10/12/16-bit) | `FFV1`: **Yes**; `mp4v`/`VP9`: No | Yes (VSE / Compositor matte) `[R]` | `mp4v`/custom shader: Yes; **`FFV1`: No** `[R]` | `mp4v`/Material Opacity: Yes; **`FFV1`: No** `[R]` | **MVP minimum** — `mp4v` works out of the box with zero FFmpeg (no H.264); lossless `FFV1` works for local interchange/archiving. |
| **PNG sequence** (`alpha/*.png` or RGBA) | Native (RGBA) or greyscale | **8-bit or 16-bit** | **Yes** | **Yes (native)** `[R]` | **Yes (native)** `[R]` | **Yes (ImgMediaSource / Media Plate)** `[R]` | **Best lossless interchange** — universal import, zero codec issues, no FFmpeg needed, supports 16-bit alpha. |
| **ProRes 4444 (`.mov`)** | Native (straight/premult) | 10/12-bit `[R]` | Near-lossless | Yes `[R]` | Yes (*Transcode* + *Keep Alpha*) `[R]` | Yes (Media Framework / ProRes plugin) `[R]` | **Best single-file RGBA delivery**; large files; requires **optional user-installed FFmpeg**. |
| **WebM (VP8 / VP9 with alpha)** | Native (side-channel alpha) | 8-bit (typical) | No | Inconsistent `[R]` | **VP8** natively supported; VP9 varies `[R]` | Needs plugins/workarounds `[R]` | Compact web/UI alpha, inconsistent across engines/DCCs. |

**Bit depth:** Phone videos are typically 8-bit, so an 8-bit mask video or PNG sequence matches source precision for MVP. Offer **16-bit greyscale/RGBA PNG** (or optional ProRes 4444 via user FFmpeg) to avoid banding in soft shadows/motion blur during heavy grading.

---

## Recommendation

- **First choice:** **Bounded `SAM 2.1 Base+` (`transformers==5.3.0`, Apache-2.0, ungated) prompted by the GEM-X tracked actor box (`YOLOX-X` COCO, Apache-2.0; RF-DETR N/S/M/L as standalone fallback) + replaceable edge refiner** (default **`ViTMatte-S`**, ROI-cropped to `1088×1088`, with DIS-flow unknown-band flicker filter §5 and optional `fast-fg-est`/PyMatting MIT decontamination).
  - **Why:** Proven multi-person identity locking; fits easily on RTX 5070 (`0.68 GiB` / `0.84 GiB` random-weight peak VRAM, `55 ms` + `50 ms` per frame `[V]`); stays flat inside 16 GB RAM via the bounded one-frame loop with explicit `frame_idx`; avoids the third-party PyPI `sam2` fork, CUDA extension builds, `torch 2.16` `torch.jit.script` breakage, PyAV/GPL FFmpeg, and the extra RF-DETR dependency when running with GEM-X.
  - **Licence qualifier (important):** SAM 2.1 and the prompt sources are Apache-2.0, **but `ViTMatte-S` weights are legally open** due to Adobe Image Matting Dataset training terms (`IndexNet` reports NC-only for trained models `[R]`). Keep the refiner replaceable (`ViTMatte-S` marked `optional, user downloads it`), and offer **plain SAM 2.1 + guided filter** (pure Apache-2.0 / CC BY 4.0 SA-V provenance) if zero Adobe/mixed-dataset exposure is required.
- **Fallback:** **`BiRefNet` v1 (`BiRefNet_dynamic-matting` or `BiRefNet-matting`, MIT code & weights, pin HF commit revision)** + built-in GPU `refine_foreground()` + DIS-flow flicker filter.
  - **Why:** Zero-prompt single-model backup with strong hair/edge matting and low VRAM (`3.45 GB` FP16 @ `1024²` on RTX 4090 `[V]`). Tradeoff: no actor-ID lock in multi-person shots, and mixed academic training datasets remain under the same `0D` review.

## Risks

1. **ViTMatte Adobe dataset terms (user decision required):** Full Adobe Image Matting Dataset agreement is not public `[V]`; IndexNet warns trained models are NC-only `[R]`. User must accept risk, ask Adobe/authors, or swap to BiRefNet-matting or SAM 2.1 + guided filter (`0Z-audit.md` §12).
2. **Quality unverified (random weights only):** VRAM and timing numbers in §3.1/§7 come from random-weight runs. Real-footage tests are required for hair edges, trimap width tuning (§4), and flicker pass criteria (§5).
3. **Long-video state management bug risk:** Forgetting explicit `frame_idx` in `Sam2VideoInferenceSession.add_new_frame()` silently renumbers frames after popping old frames (`modeling_sam2_video.py:305-306` `[V]`). Must be covered by a unit test and a 60 s memory-flatness test.
4. **OpenCV H.264 gap & FFV1 engine limits:** OpenCV cannot write H.264 here without Cisco's OpenH264 DLL (`[V]`). `mp4v` introduces edge compression artifacts; lossless `FFV1` is not natively imported by Unity/Unreal. PNG sequences remain the lossless cross-tool fallback.
5. **BiRefNet remote code & mixed data:** Using `trust_remote_code=True` executes hub code; always pin a commit SHA. Its author's Dec 2026 commercial-use note is explicitly not legal advice `[V]`.
6. **SAM 2 maintenance & `torch 2.16`:** Upstream `facebookresearch/sam2` has had no commits on `main` since `2024-12-16` UTC `[V]`, and its image predictor breaks on `torch 2.16` (`[V]`). Staying on `transformers==5.3.0` + `torch==2.15.0+cu132` mitigates both.

## Open questions for the user

1. **ViTMatte licence decision:** Accept the open question around Adobe's Image Matting Dataset terms (keeping ViTMatte-S as an optional user-downloaded refiner), ask Adobe/ViTMatte authors, or default to **BiRefNet-matting** or **plain SAM 2.1 + guided filter**?
2. **Standalone matte mode:** Should MVP always reuse the **GEM-X tracked actor box** (dropping RF-DETR from default installs), or also install **RF-DETR** (Apache-2.0 N/S/M/L) for a matte-only CLI mode?
3. **Optional `--box` / `--mask` override:** Do you want manual first-frame box/mask override flags for crowded shots where automatic actor selection picks the wrong person?
4. **Foreground decontamination in MVP:** Is `mask.mp4` (+ optional PNG sequence) paired with the original RGB enough for MVP, or should decontaminated RGBA (`fast-fg-est` / PyMatting) be on by default?
5. **Optional `ffmpeg` extra for H.264 / ProRes 4444:** Keep MVP strictly on OpenCV (`mp4v` / `FFV1` / PNG sequence), with user-installed GPL FFmpeg documented only as an optional H.264 / ProRes 4444 export extra?
