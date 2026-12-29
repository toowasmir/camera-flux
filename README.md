# camera-flux

`camera-flux` is an Apache-2.0 open-source tool that runs locally on your PC and turns a single-camera video into:

1. Skeleton animation (`motion.bvh` and `motion.fbx`)
2. A per-frame actor matte (`mask.mp4`)
3. A static or moving camera (`camera.json`, and embedded in `motion.fbx`)
4. Reconstructed scene surfaces and real hand/foot contacts (`scene.json`)

It compares its own result with the video and corrects it, lets a motion model fill in legs that the video does not show, offers several versions of such parts, and puts the movement on your own character. A written request with an AI of your choice is optional.

Double-click `install.bat` once ([Install](#install)), then `camera-flux.bat`. Or use the command line:

```powershell
.venv\Scripts\python.exe main.py video.mp4
```

Use `.venv\Scripts\python.exe` (not plain `python`, which often points to another Python without the installed packages). Several videos in one call are done one after the other. Results are written to `output/<video name>/` (or the folder given with `-o`):

| File | Purpose |
| --- | --- |
| `motion.bvh` | Skeleton animation with 77 SOMA joints (right-handed, Y-up, metres). |
| `motion.fbx` | Same skeleton animation plus the static or animated moving camera. Requires Blender 4.5 or newer; skipped with a message if not found. |
| `mask.mp4` | Greyscale actor matte (VP9), one frame per timeline frame at the source resolution. Video codecs require even dimensions, so an odd source side loses its last row or column. |
| `camera.json` | Camera intrinsics, pose (`rotation`, `position`), per-frame `rotations`/`positions` when `moving` is true, image size, fps, and coordinate conventions. |
| `scene.json` | Reconstructed scene surfaces (`floor`, `fence`, `wall`, `step`, `prop`) and real hand/foot contacts in world metres (`--no-scene` skips it; `--scene FILE` loads your own). |
| `motion_edited.bvh`, `motion_edited.fbx` | Only if you change the movement: the result with your changes. The original files stay. |
| `plan.json` | Only with an AI: what it understood. `--plan plan.json` uses it again and sends nothing. |

## The window

`camera-flux.bat` opens the program in a window of its own. Everything in it comes from your own PC and cannot be reached from the network.

1. **Choose a video** and the part of it that you want. If you choose several, the others wait and are done one after the other.
2. **Check the settings.** The camera is measured from the picture, and hidden legs are filled in by AI, unless you change it.
3. **Make the animation.** You can cancel at any time.
4. **Look at the result** as a skeleton, a cut-out or in 3D, open it in Blender, or put it on your character. Earlier results are listed on the first page.

![The camera-flux window: the skeleton over the video, with the finished files on the right](docs/images/window.jpg)

### Change the movement

A finished result can be changed without reading the video again. Under the picture, striped parts were made by AI, and orange marks where the movement leaves the video.

- **Another version:** for each part made by AI you can choose between several versions and the movement as it was read from the video.
- **Make a part again:** select any part of up to 8 seconds and let the AI make it anew: only the legs, or the whole body.
- **Speed, jump height, softer landing, mirror, cut, seamless loop, in-place, style (energy/lean/arm spread/head pitch), adaptive smooth, and undo:** written to `motion_edited.*`; the first files stay, and edits can be undone step by step.
- **Extend, join & guided editing:** lengthen a clip before/after its ends, bridge two clips together, or guide motion with pose pins, 3D hand/foot targets, and 2D root waypoints (uses local Kimodo when available, with a smooth CPU fallback).

Results of version 0.2 can be opened, but not changed.

![Changing a part of the movement: versions on the right, parts made by AI striped below the picture](docs/images/change.jpg)

### Put it on my character

Choose an FBX, GLB, VRM or Blender file that has a skeleton, pick an export preset (**Blender**, **Unity**, or **Unreal**), and optionally toggle **In-Place** (removes horizontal root travel while keeping jumps). The bones are recognised by their names (Mixamo, Unreal mannequin, Unity and generic names, VRM, Rigify deform bones). The result is a new FBX file; your character file is not changed. Needs Blender 4.5 or newer.

You can also run extraction and character retargeting in a single command:

```powershell
.venv\Scripts\python.exe main.py clip.mp4 --character hero.glb --preset unity --loop --in-place
```

![Six moments of a fence vault: the video above, the same movement on a sample character below](docs/images/character.jpg)

*In the first three pictures the fence hides the legs, so the AI made them up. The fence itself is not part of the result. Video: "Tuto 0001.ogv", Wikimedia Commons, public domain. The sample character is not included.*

## What the AI does

**Hidden legs (on this PC, on by default).** When a fence, a table or the edge of the picture hides the legs, their movement cannot be read from the video. NVIDIA Kimodo then makes up the movement between the frames in which the legs were seen. It is a believable movement, not a measurement of what the person did. The program says which seconds were made this way. `--no-fill` turns it off.

How far off is it? We covered visible legs in six test clips and compared: the first guess of the pose model was 18 cm away from the legs on average, the version that the program chooses 20 cm, the best of its versions 18 cm. So the AI does not know better where the legs were; what it adds is steps that look right. If a part looks wrong, choose another version or the movement as it was read.

**Understanding the video and your wish (optional, off by default).** A vision model looks at a few still pictures, marks when hands and feet touch something, and turns your request into changes from a fixed list: cut, faster or slower, mirror, jump height, softer landing, loop, in-place, and style. If you want something that is not in the list, it tells you so.

| AI | What you need | Where the pictures go |
| --- | --- | --- |
| `local` | A program such as Ollama or LM Studio with a vision model | To that program on this PC. If its model runs in the cloud, the program passes them on. |
| `chatgpt` | Your own ChatGPT plan (sign-in in the window; a preview feature of OpenAI) | OpenAI |
| `openai`, `gemini`, `claude` | Your own API key, which may cost money | OpenAI, Google, Anthropic |

- Before anything is sent, you see the exact pictures and decide. Your request and a few measured numbers go with them, but no file name, folder or sound.
- Keys are stored encrypted for your Windows user, outside the project folder.
- The connections were tested against a simulated server only, **not yet with real accounts**. Please report what does not work.

```powershell
.venv\Scripts\python.exe main.py jump.mp4 --ai chatgpt --request "make the jump higher and the landing softer"
```

## How good is the result?

The program draws the skeleton back onto the video, finds where it leaves the person, corrects the movement there and looks again (`--no-refine` turns this off). It then shows two scores:

- **Fits the video** (likeness): how well the skeleton covers the person where the person was seen. One camera cannot check the depth.
- **Steady and smooth:** whether planted feet stay still and the movement does not jump.

Our test clips, before and after the correction (hidden legs are filled in after that, which changes the numbers a little):

| Clip | Fits the video | Steady and smooth |
| --- | --- | --- |
| Dance, tripod | 87 → 94 | 99 → 100 |
| Dance, handheld (1) | 91 → 95 | 87 → 92 |
| Dance, handheld (2) | 87 → 94 | 91 → 95 |
| Fence vault, tripod | 80 → 91 | 77 → 80 *(hand-on-fence gap 2.3 → 0.04 cm)* |
| Wall run, moving camera | 89 → 90 | 32 → 74 *(scene-aware; wall foot slide 36 → 9 cm/s)* |
| Dance with extreme close-ups | 47 → 57 | 78 → 80 |

These are six clips from one development PC, not a scientific benchmark. The wall run still needs clean-up by hand, and close-ups that show only a part of the body are not reliable. `scripts/benchmark.py` measures your own clips.

## Requirements

- **OS:** 64-bit Windows 11 (Windows 10 is not tested)
- **GPU:** NVIDIA GPU with 8 GB or more and driver 580 or newer (at least 6 GiB free VRAM required at startup). Tested only on an **RTX 5070 (12 GB VRAM)** with **16 GB RAM**.
- **Python and Git** are not needed: the installer brings its own Python 3.12.
- **Disk:** About **4 GB** for the virtual environment plus about **9 GB** for downloaded model weights (about **13 GB** total, plus extra space for temporary video files in the output folder)
- **Optional:** **Blender 4.5 or newer** for `motion.fbx` export (tested with **Blender 5.3.1**). No system `ffmpeg`, C++ compiler, or CUDA Toolkit is needed.

**Not tested:** other PCs than the one it was made on, Windows 10, Linux, macOS, GPUs other than the RTX 5070, and installation with plain `pip` instead of `uv`.

## Install

No Git, no Python and no administrator rights are needed.

1. Download the program: **Code → Download ZIP** on the GitHub page, and unpack it to a short folder such as `C:\camera-flux` (not inside OneDrive).
2. Double-click **`install.bat`**. It checks the PC, downloads a pinned `uv` into `.tools\` (checksum checked), makes `.venv\`, installs the pinned packages (several GB), tests the graphics card and offers a desktop shortcut.
3. Start **`camera-flux.bat`** (or the shortcut). The models (about 9 GB) are downloaded at the first start, after you accept their licences.

If the installation stops, the window says why; run `install.bat` again and it continues. Nothing system-wide is changed: the only things outside the folder are uv's Python and package cache and the shortcut. If Windows warns about a downloaded script, choose "More info → Run anyway".

**Updating:** close camera-flux and double-click **`update.bat`**. Nothing looks for updates by itself. Your videos, results, models and your own files stay. If you changed a program file, your version is copied to `kept-changes\` first. An update that was stopped half way is taken back the next time you start any of the `.bat` files. The update is downloaded from GitHub over HTTPS and is trusted on that basis alone: it has no signature. In a `git clone`, it runs `git pull --ff-only`.

**Window:** camera-flux opens in its own window (WebView2, part of Windows 11). If that cannot start, it opens in Edge or your default browser. The window remembers its size and place in `output\`.

### By hand (developers)

```powershell
uv venv --python 3.12 .venv
uv pip install --python .venv\Scripts\python.exe -r requirements/torch.txt -r requirements/base.txt -r requirements/pose.txt -r requirements/matte.txt -r requirements/window.txt --index-strategy unsafe-best-match
.venv\Scripts\python.exe scripts\check_env.py
```

`scripts\check_env.py` exit codes: `2` = `torch` missing, `3` = DLL load error, `4` = CPU-only PyTorch, `5` = no CUDA device, `6` = GPU architecture missing from the PyTorch build, `7` = GPU compute check failed.

**Note for RTX 50 cards:** `requirements/torch.txt` pins `torch==2.15.0+cu132` (not `2.16.0+cu132`). The `cu132` wheel includes `sm_120` support for RTX 50-series GPUs and bundles CUDA/cuDNN in one wheel. PyTorch `2.16.0` removed `torch.jit.*` APIs still used by the SAM 3D Body fallback, optional GEM-X Hand Pose (`SOMA-X`), and the upstream `sam2` image predictor. `pillow==12.3.0` is also pinned to satisfy GEM-X's `pillow>=10,<13` requirement.

## First run

On the first run, `camera-flux` reads the manifests in `camera_flux/*/weights.json`, checks free disk space, lists the files with their sizes and licences, and asks you to accept the licences before downloading into `weights/`:

| Folder / file | Source | Files | Size | Licence |
| --- | --- | --- | --- | --- |
| `weights/gem-x/` | `nvidia/GEM-X` (Hugging Face) | 7 | 6.63 GiB | NVIDIA Open Model License; `body_s240000.ckpt` and `vitpose.pth` also treated as covered by SAM License and DINOv3 License |
| `weights/soma-x/` | `nvidia/SOMA-X` v0.3.3 rig files (Hugging Face) | 3 | 52.4 MB | Apache-2.0 |
| `weights/yolox/yolox_x.onnx` | Megvii YOLOX release `0.1.1rc0` (GitHub) | 1 | 377.8 MB | Apache-2.0 |
| `weights/sam2.1-hiera-base-plus/` | `facebook/sam2.1-hiera-base-plus` (Hugging Face) | 5 | 308.5 MB | Apache-2.0 |
| `weights/kimodo/` *(not with `--no-fill`)* | `nvidia/Kimodo-SOMA-RP-v1.2` (Hugging Face) | 7 | 1.13 GB | NVIDIA Open Model License |
| `weights/vitmatte-small/` *(optional)* | `hustvl/vitmatte-small-composition-1k` (Hugging Face) | 3 | 98.5 MB | Tagged Apache-2.0; training data terms disputed |
| `weights/depth-anything-v2-small/` *(optional, `--depth-scene`)* | `depth-anything/Depth-Anything-V2-Small-hf` (Hugging Face) | 3 | 94.6 MB | Apache-2.0 |

Total default download: **8.40 GiB (9.02 GB, 23 files)**. Adding `--refiner vitmatte` downloads an extra **98.5 MB**; adding `--depth-scene` downloads an extra **94.6 MB**.

- The interactive prompt asks `Accept these licences and download the weights? [y/N]:`. Pass `--yes` to accept without prompting (for scripts or non-interactive terminals).
- Downloads resume if interrupted and are verified by exact byte size and SHA-256 (results are cached in `weights/.verified.json` so later runs do not re-hash all weights).
- After the weights are downloaded, the tool works offline. Video processing and matte models load local files only, ONNX Runtime telemetry is disabled before session creation, and no video or result leaves your PC. The only exception is the optional AI above, and it asks first.

## Usage

```powershell
.venv\Scripts\python.exe main.py [options] <video>
```

| Option | Default | Description |
| --- | --- | --- |
| `video` | *(required)* | Input video file, or several of them. |
| `-o`, `--output` | `output/<video name>` | Output folder. With several videos: the folder above theirs. |
| `--start` | `0` | Start time in seconds. |
| `--duration` | *(full clip)* | Duration to process in seconds. |
| `--camera` | `auto` | `auto` measures from the picture whether the camera moved; `still` or `moving` sets it by hand. |
| `--handheld` | off | Same as `--camera moving`. |
| `--no-refine` | off | Do not correct the movement against the video. |
| `--no-fill` | off | Do not let the motion model fill in hidden legs. |
| `--ai` | off | `local`, `chatgpt`, `openai`, `gemini` or `claude`: let a vision model look at a few pictures. Asks before sending them. |
| `--ai-url` | Ollama on this PC | Address of the model server for `--ai local`. |
| `--request` | | What should be different (needs `--ai`). |
| `--plan` | | Use a `plan.json` made earlier. Sends nothing. |
| `--scene` | *(auto)* | Load a custom `scene.json` instead of auto-detecting contacts. |
| `--no-scene` | off | Skip automatic scene/contact detection. |
| `--depth-scene` | off | Also estimate static 3D background planes using optional Depth Anything V2 Small (Apache-2.0, ~95 MB). |
| `--character` | off | Immediately retarget the finished animation onto your character file (`.fbx`, `.glb`, `.vrm`, `.blend`). |
| `--preset` | `blender` | Character FBX export preset: `blender`, `unity`, or `unreal` (used with `--character`). |
| `--loop` | off | Make the finished animation loop seamlessly (`motion_edited.*`). |
| `--in-place` | off | Remove horizontal root travel (for in-place game cycles). |
| `--smooth [0.5]` | off | Adaptive geodesic motion smoothing (`0.0`–`1.0`) preserving grounded foot contacts. |
| `--simplify` | `0.0` | Error-bounded FBX keyframe reduction (`0.0`–`1.0`) for cleaner hand-editable curves in Blender. |
| `--focal-mm` | *(auto)* | 35 mm equivalent focal length. |
| `--refiner` | `guided` | Matte edge refiner: `guided` or `vitmatte`. |
| `--blender` | *(auto-detect)* | Path to Blender 4.5 or newer for FBX export. |
| `--yes` | off | Accept model licences without prompting (for scripts). |
| `--debug` | off | Show the full error report for an unexpected error. |
| `-h`, `--help` | | Show help message and exit. |

### Examples

```powershell
# 1. Default settings (writes to output\clip\)
.venv\Scripts\python.exe main.py clip.mp4

# 2. Trim a 12-second segment with a known 26 mm equivalent lens and a moving camera
.venv\Scripts\python.exe main.py clip.mp4 --start 5 --duration 12 --camera moving --focal-mm 26 -o out\shot1

# 3. Use ViTMatte edge refiner, an explicit Blender path, and skip the licence prompt
.venv\Scripts\python.exe main.py clip.mp4 --refiner vitmatte --blender "C:\Program Files\Blender Foundation\Blender 5.3\blender.exe" --yes
```

### Changing a result on the command line

```powershell
.venv\Scripts\python.exe -m camera_flux.project output\clip show            # parts, versions, scores
.venv\Scripts\python.exe -m camera_flux.project output\clip choose 0 2      # part 0, version 2 (version 0: as read from the video)
.venv\Scripts\python.exe -m camera_flux.project output\clip redo 1.2 2.4    # make seconds 1.2 to 2.4 again
.venv\Scripts\python.exe -m camera_flux.project output\clip undo            # undo the last edit step
```

### Local MCP server (for Claude Desktop, Cursor, Windsurf, VS Code)

`camera-flux` ships a zero-dependency local stdio MCP server (14 tools) so your own AI assistant can inspect results, edit motion (`loop`, `in_place`, `style`, `smooth`, `undo`), extend/join/guide clips (`guide_motion`), render offline Blender PBR showcases (`render_showcase`), and retarget onto your character with optional keyframe simplification — all running locally on your PC:

```powershell
# Print a ready-to-paste MCP client configuration snippet
.venv\Scripts\python.exe -m camera_flux.mcp --print-config

# Start the stdio MCP server (normally launched automatically by your MCP client)
.venv\Scripts\python.exe -m camera_flux.mcp
```

Pass `--no-images` to block preview image frames from leaving the server, and `--allow-root <folder>` to restrict file access to specific directories. All GPU jobs are serialized automatically (one at a time).

### Blender add-on

```powershell
.venv\Scripts\python.exe scripts\build_addon.py
```

makes a zip in `dist\`. In Blender choose **Edit → Preferences → Get Extensions → Install from Disk** and select it. The add-on appears in the sidebar of the 3D view (key **N**) under **camera-flux**: import a result with skeleton, camera and the cut-out person, put the movement on your active armature, or start camera-flux for a video in the background. Tested with Blender 5.3.1 only.

### Using the results in Blender without the add-on

- Import `motion.fbx` via **File -> Import -> FBX (.fbx)** using the default import settings: video frame `k` lands on Blender frame `k` (starting at `1`).
- `motion.fbx` contains the 77-joint SOMA armature and the static camera. You can also import `motion.bvh` directly via **File -> Import -> Motion Capture (.bvh)**.
- Use `mask.mp4` as alpha (white = actor, black = background) in the Video Sequencer, Compositor, or a shader setup, aligned to the same frame rate and frame range as the source clip.

### Unity and Unreal Engine

Neither Unity nor Unreal imports `.bvh` natively, so use `motion.fbx` or the retargeted character FBX (`--preset unity` / `--preset unreal` in the window, CLI, or MCP; `mask.mp4` can be used as a greyscale alpha/opacity texture if needed). The `unity` and `unreal` FBX presets are verified by re-importing in Blender 5.3.1, **not yet tested inside Unity or Unreal Engine directly** — please report any axis or scale quirks you encounter.

## Filming tips and limitations

- **Framing:** Keep one main actor with the whole body visible in the frame. Hidden legs are made up by AI and are less exact than visible ones; parts longer than 8 seconds are not filled in. When the person comes so close that only the chest is in the picture, the skeleton can sit too high.
- **Camera:** A tripod gives the best result. A moving camera is detected and exported frame by frame in `camera.json`, `motion.fbx`, the preview, and the Blender add-on, though its path over the floor comes from planted feet and can still drift over long shots. Disable electronic image stabilization (EIS) and avoid changing zoom during a shot.
- **Scene & hard movements:** `scene.json` detects floors, fences, walls, steps, and stationary props from hand/foot contacts and locks contacts during refinement (`--no-scene` turns it off, `--scene FILE` uses your own). Complex vaults and wall runs can still need light hand clean-up, and surfaces that the actor never touches are not reconstructed.
- **Foot contact:** Feet can dip up to about 3 cm into the floor.
- **Matte edge:** A soft edge of about 6-10 pixels remains around the matte.
- **Face:** No face animation is produced.
- **Fingers:** The 77-joint SOMA skeleton includes 24 finger joints per hand (`Thumb` 1-3+End, `Index`/`Middle`/`Ring`/`Pinky` 1-4+End). The repository does not download or run GEM-X's optional separate `EgoHand-v1` hand-pose model.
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
- **Download stopped:** Re-run the same command. Partial `.part` files are kept and resumed automatically. Damaged files (wrong size or SHA-256) are deleted and re-downloaded. Make sure at least 9 GB of disk space is free.
- **Background tracking failed (`--camera moving`):** Use `--camera still` for tripod footage, or select a segment (`--start` / `--duration`) with more visible detail in the background. With `--camera auto` the program continues as if the camera stood still and warns you.

## How it works

- `main.py` — command-line entry point calling `camera_flux.cli.main`.
- `camera_flux/cli.py` — parses arguments, validates inputs and free VRAM, and runs the 4 pipeline stages.
- `camera_flux/models.py` — reads `camera_flux/*/weights.json`, shows licences, checks disk space, and downloads/verifies weights.
- `camera_flux/video/` — decodes and resamples input video via OpenCV (`work.avi`, max side 1920), streams frames, and writes VP9 `mask.mp4`.
- `camera_flux/pose/` — detects and tracks the actor (YOLOX-X + ByteTrack), estimates 77-joint SOMA motion and camera (GEM-X + SOMA-X), and removes slow floor drift.
- `camera_flux/fill/` — fills spans with hidden legs (NVIDIA Kimodo, small copied part in `camera_flux/_vendor/kimodo/`).
- `camera_flux/understand/`, `camera_flux/edit.py`, `camera_flux/motion_ops.py` — the optional AI (picture sheets, providers, checked answers), non-destructive edits (`loop`, `in_place`, `style`, etc.), and clip composition (`extend`, `join`).
- `camera_flux/mcp/` — zero-dependency local stdio MCP server with 12 tools, GPU job serialization, and path guards (`python -m camera_flux.mcp`).
- `camera_flux/scene/` — detects scene surfaces (`floor`, `fence`, `wall`, `step`, `prop`) and real hand/foot contacts, writes/validates `scene.json`, and measures contact error.
- `camera_flux/likeness.py`, `camera_flux/refine/` — compare the movement with the video, lock real scene contacts, and correct the motion.
- `camera_flux/project.py` — keeps what is needed to change a result later (hidden folder `.project` in the output folder).
- `camera_flux/quality.py` — scores how steady the feet are and how smooth the movement is: `python -m camera_flux.quality motion.bvh`.
- `camera_flux/retarget.py`, `blender/retarget.py` — put the movement on your character.
- `camera_flux/ui/` — the window (a server for this PC only, its page, and the program window).
- `blender/addon/` — the Blender add-on.
- `install.bat`, `update.bat`, `scripts/*.ps1` — installer and updater. After a change of a tracked file, `scripts\update.ps1 -WriteManifest` renews the list of shipped files.
- `camera_flux/matte/` — tracks the actor mask (SAM 2.1 Base+), builds a trimap, refines edges (`guided` or `vitmatte`), and smooths flicker with DIS optical flow.
- `camera_flux/export/` — writes `motion.bvh`, `camera.json`, and runs Blender in background mode for `motion.fbx`.
- `blender/export_fbx.py` — standalone Blender script that imports the BVH, keys the rest pose at frame `-1`, stores the clip on frames `0..F-1`, adds the static or keyframed moving camera, and exports FBX.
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

The `camera-flux` source code is licensed under the Apache License, Version 2.0 ([LICENSE](LICENSE)). The scripts in `blender/` run only inside the user's separate Blender installation. `opencv-python-headless` bundles FFmpeg libraries under LGPLv2.1.

Built with DINOv3.

Model weights are **not** included in this repository. You download them yourself under their own licences:

| Model | Licence | Key notes |
| --- | --- | --- |
| NVIDIA GEM-X (`motion_native77_e774_s292175.ckpt`, stats, YAMLs) | NVIDIA Open Model License | Commercially usable; litigation against any entity over the model terminates the licence. |
| NVIDIA GEM-X (`body_s240000.ckpt`, `vitpose.pth`) | NVIDIA Open Model License, Meta SAM License, and (treated as applicable) Meta DINOv3 License | **Military, warfare, nuclear, espionage, guns/illegal weapons, ITAR-controlled, and reverse-engineering uses are forbidden.** |
| NVIDIA Kimodo (`Kimodo-SOMA-RP-v1.2`) | NVIDIA Open Model License | Commercially usable; fills in hidden legs. No text encoder is downloaded. |
| NVIDIA SOMA-X (v0.3.3 rig files) | Apache-2.0 | `SMPL-Body` (CC BY 4.0) correspondence credit is in `NOTICE`. |
| Megvii YOLOX-X (`yolox_x.onnx`) | Apache-2.0 | Standard COCO export. |
| Meta SAM 2.1 Hiera Base+ | Apache-2.0 | Default actor tracker/segmenter for matting. |
| ViTMatte-S *(optional, `--refiner vitmatte`)* | Tagged Apache-2.0; training data terms disputed | Trained on the **Adobe Image Matting Dataset** (agreement text not public; the IndexNet authors report models trained on it are non-commercial only). Check those terms before commercial use. |

For full third-party details, see [THIRD_PARTY.md](THIRD_PARTY.md) and [NOTICE](NOTICE). This summary is informational and not legal advice.
