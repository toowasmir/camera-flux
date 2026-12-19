# 0E — Export (BVH / FBX / glTF) and Camera Motion

*Research date: 2026-12-18 (updated after 0Z audit)*  
*Target machine: Windows 11 native (no WSL), RTX 5070 12 GB (Blackwell / `sm_120`, ~1.4 GB used by desktop), 16 GB RAM, system Python 3.13.17 (project venv: Python 3.12 per 0Z audit), `uv` 0.13.12, no `ffmpeg` on PATH, **Blender 5.3.1** installed (`C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`).*  
*Primary target DCC: **Blender** (user decision). Unity and Unreal Engine 5 remain documented for optional downstream profiles.*  
*Evidence tags: **[V]** read at primary source or measured on this machine; **[R]** secondary source; **[U]** unverified or inferred.*

---

## Part 1: Export

### 1.1 BVH (Biovision Hierarchy)

#### Format specification and conventions

The BVH format is plain-text ASCII split into `HIERARCHY` and `MOTION` sections (`ROOT`/`JOINT`/`End Site`, `OFFSET`, `CHANNELS`, `Frames:`, `Frame Time:`) [R] ([Wisconsin–Madison BVH description](https://research.cs.wisc.edu/graphics/Courses/cs-838-1999/Jeff/BVH.html); [Sheffield BVH reference](https://staffwww.dcs.shef.ac.uk/people/N.Lawrence/mocap/bvh.html)).

| Property | BVH convention | Tag & source |
| --- | --- | --- |
| Axis convention | Right-handed, **Y-up** (no axis header in file; consumer must assume/map axes) | [R] ([Wisconsin–Madison BVH description](https://research.cs.wisc.edu/graphics/Courses/cs-838-1999/Jeff/BVH.html); [getbvh.com](https://getbvh.com/blog/bvh-file-format-guide)) |
| Forward axis | Convention-dependent; commonly **+Z** (character faces viewer) or **-Z** depending on dataset/exporter | [R] ([Wisconsin–Madison BVH description](https://research.cs.wisc.edu/graphics/Courses/cs-838-1999/Jeff/BVH.html)) |
| Units | **Unspecified** in file. Common values: meters (Blender default export scale `1.0`), centimeters (many mocap packs, including GEM-X's reference `export_soma_bvh`) | [V] [`NVlabs/GEM-X` `retarget_utils.py`](https://github.com/NVlabs/GEM-X/blob/32992550dba114c62243fb55e361311972dce8f9/scripts/demo/retarget_utils.py#L153); [R] ([getbvh.com](https://getbvh.com/blog/bvh-file-format-guide)) |
| Rotation order | Declared per joint in `CHANNELS`, e.g., `CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation` (root) and `CHANNELS 3 Zrotation Xrotation Yrotation` (or `ZYX`, as in GEM-X's `export_soma_bvh`); Euler angles in **degrees**, applied in listed intrinsic order | [V] `retarget_utils.py`; [R] ([Sheffield BVH reference](https://staffwww.dcs.shef.ac.uk/people/N.Lawrence/mocap/bvh.html)) |
| Rest pose | Zero-rotation pose defined implicitly by child `OFFSET` vectors (**no** separate bind-pose matrix or joint orientation) | [R] ([getbvh.com](https://getbvh.com/blog/bvh-file-format-guide)) |
| Frame time | `Frame Time:` in **seconds per frame**. **Write ≥ 10 decimal digits** (e.g., `0.0333333333` for 30 fps): tested on Blender 5.3.1, 7 decimals (`0.0333333`) imported as `30.000030` fps (`fps_base=0.9999989867210388`), whereas 10 decimals (`0.0333333333`) imported as exact `30.000000` fps (`fps_base=1.0`). | [V] local Blender 5.3.1 check (`2026-12-18`) |
| Skin / mesh / camera | **None.** Pure joint hierarchy + animation curves; no mesh, skin weights, or camera track | [R] ([getbvh.com](https://getbvh.com/blog/bvh-file-format-guide)) |

**Practical BVH recommendation for camera-flux:** Write **meters** (matching Blender `1.0 BU = 1 m` without scaling surprises; document unit explicitly since BVH has no unit header), right-handed **Y-up**, character facing **+Z**, root with `Xposition Yposition Zposition` + Euler rotations using raw `R_bp[j]` and plain T-pose `OFFSET[j] = x0[j] - x0[p]` (§1.4.2), `End Site` on terminal tips, and **`Frame Time: {1.0/fps:.10f}`** (do **not** copy `:.6f` from NVIDIA's reference `export_soma_bvh`).

#### What Blender, Unity and Unreal do with BVH

| Program | Native BVH import? | Notes & caveats | Tag & source |
| --- | --- | --- | --- |
| **Blender** *(primary target)* | **Yes** (`io_anim_bvh`, `bpy.ops.import_anim.bvh` / `export_anim.bvh`) | Verified present in local **Blender 5.3.1** as `io_anim_bvh` v`1.0.1`. Importer exposes `axis_forward`, `axis_up`, `global_scale`, `rotate_mode`, and `update_scene_fps`. | [V] local Blender 5.3.1 check (`2026-12-18`) |
| **Unity** *(optional)* | **No** | Dropping `.bvh` into `Assets/` is unrecognized natively. Standard workflow converts BVH → FBX via Blender/DCC, or uses third-party C# parsers. | [R] ([getbvh.com Unity guide](https://getbvh.com/blog/import-bvh-unity)) |
| **Unreal Engine 5** *(optional)* | **No** | Unreal's standard importer does not accept `.bvh` natively (and requires a skinned mesh to create a new Skeletal Mesh). Standard workflow converts BVH → FBX (with dummy skinned mesh) or uses Marketplace plugins. | [R] ([getbvh.com Unreal guide](https://getbvh.com/blog/import-bvh-unreal); [UE forums](https://forums.unrealengine.com/t/import-bvh-files-into-unreal-engine/11333)) |

---

### 1.2 FBX Writing Routes Compared

Even with Blender as the primary target (where `.bvh` and `.glb` already import natively), **FBX** remains valuable for users moving assets into Unity, Unreal, Maya or MotionBuilder.

| Route | Licence | Install effort for end users | Python compatibility | Skeletal anim + camera quality | Blender version needed | Last checked / commit |
| --- | --- | --- | --- | --- | --- | --- |
| **Blender subprocess** (`blender -b -P script.py -- ...`) | Blender itself is GPL; script calling `bpy` sits in its own GPL-compatible folder; calling process is separated by CLI/file IPC [R] | Medium: user installs Blender separately (~300–400 MB) and puts it on `PATH` or passes path | **Yes** — decoupled from host Python (Blender bundles its own Python; 5.3.1 bundles `3.13.13`) [V] | **High** — production `io_scene_fbx` exporter writes binary FBX 7.4 (`AnimationStack`, `Deformer`/`Cluster`, cameras). Requires `Hips` as `ROOT`, zero pose keyed at frame 0, `frame_start=1`/`frame_end=F`, standing on frame 0, `bake_anim_use_all_actions=False`, `bake_anim_use_nla_strips=False`; re-import with `anim_offset=0.0` (§1.4.2, §1.6) [V]. | **4.5 LTS or newer**, tested on **5.2 LTS** and **5.3** (§1.2.7) | [V] Blender 5.3.1 measured `2026-12-18`; `bpy` 5.3.1 uploaded `2026-12-08` |
| **`bpy` wheel from PyPI** (`pip install bpy`) | **GPL-3.0** (PyPI metadata) [V] ([PyPI `bpy`](https://pypi.org/project/bpy/)) | Low-Medium: single wheel, **339.8 MB** download (`win_amd64`) [V] ([PyPI JSON](https://pypi.org/pypi/bpy/json)) | **`5.1.0+` requires `==3.13.*`**; `4.5.0`/`5.0.0` require **`==3.11.*`** (**no `cp312` wheel** for 4.5/5.x — watch mismatch with project Python 3.12!) [V] | **High** — identical `io_scene_fbx` exporter to standalone Blender. Note: pulls GPL-3.0 into the Python process if imported directly. | Embedded **5.3.1** (latest) or **5.1.0+** for 3.13; **4.5 LTS / 5.0** for 3.11 [V] | [V] `bpy 5.3.1` uploaded `2026-12-08` |
| **Autodesk FBX Python SDK** | **Proprietary** Autodesk LSA. **No direct redistribution** of SDK binaries/DLLs/`.pyd` without written permission; mandatory Autodesk copyright notice in docs/EULA/About [R] ([APS FBX SDK](https://aps.autodesk.com/developer/overview/fbx-sdk); [Autodesk forum/LSA](https://forums.autodesk.com/t5/fbx-forum/redistributing-fbx-sdk/td-p/4261586)) | **High / blocker**: users must manually register/download from Autodesk portal; not on PyPI (`fbx` returns 404 on PyPI) [V] | **No official wheel** for Python 3.12/3.13; SDK 2020.3.x historically targets older Python or needs manual SWIG/C++ compilation [R] | **Reference quality** (official Autodesk implementation) | None | [V] PyPI `fbx` 404 (`2026-12-18`); [R] SDK 2020.3.x |
| **Assimp / `pyassimp`** | Assimp: **Modified BSD-3-Clause** [V] ([`assimp/LICENSE`](https://github.com/assimp/assimp/blob/master/LICENSE)); `pyassimp`: **ISC** [V] ([PyPI `pyassimp`](https://pypi.org/project/pyassimp/)) | Medium-High: `pyassimp` 5.2.5 (`2023-06-20`) ships **0 wheels** on PyPI [V] and requires user to supply compiled `assimp.dll` matching arch [R] | Pure `ctypes`, no `requires_python` pin [V], but outdated | **Poor for skeletal FBX export.** Assimp's FBX exporter is widely reported incomplete/buggy for skinned skeletons and animation curves [R] | None | [V] `assimp/assimp` last commit `2026-12-18` (`c7a80a9`); `pyassimp` `2023-06-20` |
| **`ufbx` / `ufbx-write`** | **Dual MIT or Unlicense (Public Domain)** [V] ([`ufbx/LICENSE`](https://github.com/ufbx/ufbx/blob/main/LICENSE); [`ufbx-write/LICENSE`](https://github.com/ufbx/ufbx-write/blob/main/LICENSE)) | High today: C99 single-file library (`ufbx_write.h`/`.c`), **no PyPI package**; requires C compiler + Python ctypes/Cython wrapper [V] | Wrapper-dependent | **Unproven / WIP.** Companion repo `ufbx/ufbx-write` **exists and declares APIs** for `ufbxw_create_bone`, `ufbxw_create_skin_deformer`, `ufbxw_create_skin_cluster`, `ufbxw_create_camera`, `ufbxw_node_animate_translation/rotation`, `ufbxw_scene_set_coordinate_axes`, `ufbxw_scene_set_unit_scale_factor`, and `ufbxw_scene_set_time_mode` [V] ([`ufbx_write.h`](https://github.com/ufbx/ufbx-write/blob/main/ufbx_write.h)). README warns: *"still a work-in-progress, and issues/breaking changes are to be expected"* [V]. | None | [V] `ufbx` `2026-12-13` (`29903ab`); `ufbx-write` `2026-12-06` (`5e41d12`) |
| **Pure-Python FBX writer** | N/A | None found | N/A | **Not found.** Community packages like `fbxloader` v0.0.2 (`2024-08-05`) are **read-only** ("utility to read fbx file") [V] ([PyPI `fbxloader`](https://pypi.org/project/fbxloader/)). Blender's `io_scene_fbx` writes binary FBX in Python (`encode_bin.py`), but is coupled to `bpy` and GPL [R]. | None | [V] `fbxloader` `2024-08-05` |

#### Key findings on specific routes

- **`bpy` wheel exact version / Python coupling [V]** (PyPI JSON, read `2026-12-18`):
  - `bpy 4.5.0` (`2025-07-21`, 311.4 MB) and `5.0.0` (`2025-11-18`, 325.1 MB) require **Python `==3.11.*`**.
  - `bpy 5.1.0` (`2026-03-17`, 333.9 MB) through latest **`bpy 5.3.1`** (`2026-12-08`, 339.8 MB) require **Python `==3.13.*`** and are **GPL-3.0**.
  - Because the project venv targets **Python 3.12** (per 0Z audit §8), the standalone Blender CLI subprocess is even cleaner than `pip install bpy` (which cannot share a Python 3.12 environment).
- **Licence boundary (GPL vs Apache-2.0):** Keep the Blender-side exporter script in its own GPL-compatible folder invoked over CLI subprocess/file IPC so the main Apache-2.0 pipeline never imports `bpy` [R]. (`blender.org/about/license/` returned HTTP 403 when fetched directly on `2026-12-18`, so the exact page wording remains **[U]**.)
- **`ufbx-write` is worth watching as a future permissive escape hatch:** Once `ufbx-write` leaves WIP status and passes 77-joint animation tests in Blender/Unity/Unreal, wrapping it as a small compiled DLL (MIT/Unlicense) could remove the Blender dependency for FBX entirely [V/U].

#### 1.2.7 Blender version baseline and local verification

Support window verified from [`endoflife.date/api/blender.json`](https://endoflife.date/api/blender.json) on `2026-12-18` [V]:

| Blender cycle | Release date | LTS? | Latest build | EOL date | Baseline status |
| --- | --- | --- | --- | --- | --- |
| **4.2** | `2024-07-16` | Yes | `4.2.23` (`2026-07-20`) | **`2026-07-16`** | **End of life — do NOT target** |
| **4.5** | `2025-07-14` | Yes | `4.5.18` (`2026-12-14`) | **`2027-07-14`** | **Minimum supported baseline** |
| **5.2** | `2026-07-14` | Yes | `5.2.6` (`2026-12-14`) | **`2028-07-14`** | **Primary LTS test target** |
| **5.3** | `2026-11-10` | No | `5.3.1` (`2026-12-07`) | Active | **Local dev/test version** |

Local Blender 5.3.1 check (`C:\Program Files\Blender Foundation\Blender 5.3\blender.exe`, CPU background mode, `2026-12-18`) [V]:
- `Blender 5.3.1` (build date `2026-12-08`, commit `6dba84d904e6`, branch `blender-v5.3-release`)
- Embedded Python: **`3.13.13`**
- Bundled add-ons: **`io_scene_fbx (5, 15, 0)`**, **`io_anim_bvh (1, 0, 1)`**, **`io_scene_gltf2 (5, 3, 43)`**
- Operators verified present: `bpy.ops.import_scene.fbx` (`anim_offset` default `1.0`), `bpy.ops.wm.fbx_import` (`anim_offset` default `1.0`), `bpy.ops.export_scene.fbx`, `bpy.ops.import_anim.bvh`, `bpy.ops.export_anim.bvh`, `bpy.ops.export_scene.gltf`, `bpy.ops.import_scene.gltf` [V].

**Baseline policy:** Target **Blender 4.5 LTS or newer**, and test releases on **5.2 LTS** and **5.3**. Do not support Blender 4.2 LTS (EOL July 2026) or older.

---

### 1.3 glTF 2.0 / GLB as an Additional Output

| Program | Native glTF/GLB support | Skeletal animation & skinning | Camera import | Caveats | Tag & source |
| --- | --- | --- | --- | --- | --- |
| **Blender** *(primary target)* | **Yes** (`io_scene_gltf2`, built-in) | Yes | Yes | Clean Y-up meters interchange; v`5.3.43` installed locally | [V] Blender 5.3.1 check (`2026-12-18`) |
| **Unity** *(optional)* | **No built-in core importer**; requires UPM package **`com.unity.cloud.gltfast`** (**Apache-2.0**) [V] ([`glTFast/LICENSE.md`](https://github.com/Unity-Technologies/com.unity.cloud.gltfast/blob/main/LICENSE.md)) | Yes (imports as **Generic** clips driving `SkinnedMeshRenderer`) | Supported via scene instantiation | Does **not** auto-generate a Unity **Humanoid Avatar** on import [R] ([glTFast Avatar issue](https://github.com/atteneder/glTFast/issues/282)) | [V] license; [R] Humanoid limitation |
| **Unreal Engine 5** *(optional)* | **Yes** — native **Interchange Framework** (`UInterchangeGLTFTranslator`) | Yes (Skeletal Mesh, Skeleton, `UAnimSequence`) | Yes (`UInterchangeCameraActorFactory` / `UInterchangeCineCameraActorFactory`) | Needs IK Rig / IK Retargeter to retarget onto UE5 Mannequin | [R] ([UE5 Interchange docs](https://dev.epicgames.com/documentation/en-us/unreal-engine/importing-assets-using-interchange-in-unreal-engine)) |

**Pure-Python writer:** **`pygltflib` 1.16.5** (uploaded `2025-07-24`, `py3-none-any`, `requires_python: >=3.6`, **MIT License**) [V] ([PyPI `pygltflib`](https://pypi.org/project/pygltflib/)). Pure Python + `numpy` + `struct` writes the 77-joint SOMA skeleton, optional proxy mesh, skeletal animation channels (quaternions + root translation), **and** a perspective camera node directly to `.glb` with **zero Blender dependency and zero GPL**.

**Conclusion on glTF/GLB:** **Ship `.glb` as a first-class output alongside `.bvh` and optional `.fbx`.** For Blender (the primary target), `.glb` gives lossless quaternions (no Euler gimbal issues), exact timestamps, and an embedded camera in one file.

---

### 1.4 Skeleton Strategy and Rest-Pose Conversion

#### 1.4.1 Primary export: native 77-joint SOMA skeleton

**GEM-X returns 77 named SOMA body/hand joints** (`global_orient` `(L, 3)` + `body_pose` `(L, 228)` = 76 × 3), backed by Apache-2.0 [`NVlabs/SOMA-X`](https://github.com/NVlabs/SOMA-X/blob/main/LICENSE) and [`NVlabs/GEM-X`](https://github.com/NVlabs/GEM-X/blob/main/LICENSE) [V] (`LICENSE` headers verified `2026-12-18`; note `SOMA` `Skeleton` struct holds `78` entries when counting the padded root transform at index `0` plus joints `1..77`, as seen in `retarget_utils.py` [V]).

- **Primary export = native 77-joint SOMA skeleton.** Exporting the native skeleton preserves finger motion and avoids lossy retargeting or composed rotation bugs before users even inspect the motion in Blender.
- **No restriction on bone names like `Spine1`.** SOMA uses such anatomical names under Apache-2.0 [V]; the restriction on SMPL concerns SMPL's proprietary model weights/topology/regressors, not generic anatomical joint names.
- **Unity / Unreal note:** Blender (the primary target) works directly with all 77 SOMA joints. An optional reduced 23-joint profile for simpler Unity/Unreal mapping is deferred to a later phase (§1.4.3).

#### 1.4.2 Rest-pose conversion: BVH vs GLB

SOMA stores per-joint rest orientations (`t_pose_world`, denoted $R_{\text{orient}}[j]$) and computes local transforms internally via `apply_joint_orient_local`:
$$R_{\text{out}}[j] = R_{\text{orient}}[p]^{-1} \cdot R_{\text{bp}}[j] \cdot R_{\text{orient}}[j], \qquad t_{\text{local}}[j] = R_{\text{orient}}[p]^{-1} (x_0[j] - x_0[p])$$
Because these terms telescope along the kinematic chain (assuming the padded root has identity orientation), world rotations satisfy $W_{\text{SOMA}}[j] = W_{\text{bp}}[j] \cdot R_{\text{orient}}[j]$ and $R_{\text{orient}}[j]$ **cancels out of world joint positions**.

**Crucial format difference — BVH cannot store a rest rotation, whereas GLB can.**

- **BVH recipe (correct):** Because Blender constructs the armature rest pose from `OFFSET` vectors alone (zero-rotation rest pose), do **not** apply $R_{\text{orient}}$ to BVH offsets or rotations:
  1. `OFFSET[j] = x0[j] - x0[p]`, where `x0` are SOMA's zero-pose (T-pose) joint positions in plain world axes for this clip's identity and scale (in meters; or scaled consistently if cm is chosen).
  2. Rotation channels of joint `j` = **`R_bp[j]` unchanged** (`global_orient` for Hips, `body_pose` for the remaining joints). Convert to Euler degrees matching `CHANNELS` intrinsic order — **watch out:** BVH `Zrotation Yrotation Xrotation` is intrinsic $R_z R_y R_x$ (matches `scipy.spatial.transform.Rotation.as_euler("ZYX")` and Blender `mathutils.Matrix.to_euler('XYZ')`, **not** `mathutils.Euler(..., 'ZYX')`, which is extrinsic $R_x R_y R_z$). **Channel order:** Blender's `to_euler('XYZ')` returns `(x, y, z)`, so the BVH channels must be written in order **`z, y, x`** [V].
  3. Hips position channels = `transl`.
  4. **Assumption to verify on real rig:** this assumes SOMA's padded root (`index 0`) has no rotation of its own; the real-rig position test (§1.6) must confirm this.
  - **FBX export from this BVH via Blender (mandatory steps — FBX does NOT automatically keep the T-pose rest pose):** Without a skinned mesh, Blender's FBX exporter sets the FBX rest pose to **whatever frame is current at export**. Follow these exact steps:
    1. Make **`Hips`** the BVH `ROOT` bone with `OFFSET = x0[Hips]` — **drop the padded `Root`** (otherwise Blender connects `Hips` to `Root` and ignores `Hips` translation).
    2. Key the **zero pose** (identity rotations, zero location) at **frame 0**, outside the clip frames `1..F`.
    3. Set `scene.frame_start = 1`, `scene.frame_end = F`, **stand on frame 0** (`scene.frame_set(0)`), and export with **`bake_anim_use_all_actions=False`** and **`bake_anim_use_nla_strips=False`**.
    4. Re-import with **`anim_offset=0.0`** (valid together with those two bake settings; with Blender's default bake settings and no frame-0 key, keys shift one frame early at `anim_offset=0.0`).

- **GLB recipe (only format where `R_orient` belongs):** Because glTF/GLB nodes store an explicit rest rotation and translation, keep SOMA's oriented formula here:
  - Rest rotation: $R_{\text{orient}}[p]^{-1} \cdot R_{\text{orient}}[j]$
  - Rest translation: $R_{\text{orient}}[p]^{-1} \cdot (x_0[j] - x_0[p])$
  - Animated local rotation: $R_{\text{out}}[j] = R_{\text{orient}}[p]^{-1} \cdot R_{\text{bp}}[j] \cdot R_{\text{orient}}[j]$ (and animated Hips translation $R_{\text{orient}}[p]^{-1} \cdot (\text{transl} - x_0[p])$).

- **Why NVIDIA's [`export_soma_bvh`](https://github.com/NVlabs/GEM-X/blob/32992550dba114c62243fb55e361311972dce8f9/scripts/demo/retarget_utils.py#L153) must NOT be copied for BVH:** That exporter applies $R_{\text{out}}[j]$ **and** rotates offsets into the parent's rest frame (`soma_orient[p].inv().apply(world_offset)`), which yields accurate animated positions *only* by collapsing the rest pose away from a T-pose. **That is the bug reported in [`NVlabs/GEM-X` issue #17](https://github.com/NVlabs/GEM-X/issues/17)** (*"bvh rest pose problem"*, where the rest skeleton collapses along one axis) — not the fix [V per 0Z Round 2 audit]. Using raw SOMA rotations with plain T-pose offsets avoids twisting bones and preserves the T-pose rest pose.

**Independent Blender 5.3.1 reproduction [V] (synthetic 23-joint T-pose, random joint orientations up to ±90°, 20 random frames, script kept outside repo):**

| BVH written with | Max motion error | Max rest-pose error | `W_BVH[j] * R_orient[j]` rot err | Effective FPS |
| --- | --- | --- | --- | --- |
| Formula `R_out` + rotated offsets (NVIDIA `export_soma_bvh` pattern) | 0.0019 mm (`RightHand`) | **1,024.0577 mm** (`RightToeBase`) | 129.9983° | 30.000000 |
| Formula `R_out` + plain T-pose offsets | **1,339.6605 mm** (`RightFoot`) | 0.0001 mm (`Head`) | 129.9983° | 30.000000 |
| **Raw `R_bp` + plain T-pose offsets (corrected recipe)** | **0.0004 mm** (`RightHand`) | **0.0001 mm** (`Head`) | **0.0560°** *(float32 `acos` floor)* | **30.000000** |

*Exact error magnitudes depend on the random orientations generated (compare 0Z Round 2's 1,907 mm / 1,886 mm / 0.0005 mm); which rows pass and fail is identical. GLB algebra on the same synthetic skeleton gave `0.000000 mm` motion error and `0.000140 mm` rest-pose error. Note the first row: **a motion-only check passes even with a severely broken rest pose**, so §1.6 requires a separate rest-pose check.*

**Full BVH → Blender → FBX → re-import chain reproduced in Blender 5.3.1 [V] (synthetic 22-joint T-pose, 20 random frames, CPU background mode, script kept outside repo):**

| Export / import setup | Importer | `anim_offset` | BVH rest / motion | FBX rest-pose error | FBX motion error |
| --- | --- | --- | --- | --- | --- |
| Standing on frame 1 (no frame-0 key, clean bake) | `import_scene.fbx` | `0.0` | 0.0001 / 0.0005 mm | **927.0585 mm** (`LeftHand`) | 0.0063 mm (`RightToeBase`) |
| Standing on frame 1 (no frame-0 key, default bake) | `import_scene.fbx` | `0.0` | 0.0001 / 0.0005 mm | **927.0587 mm** (`LeftHand`) | **1,850.9982 mm** (`RightToeBase`) |
| Standing on frame 1 (no frame-0 key, default bake) | `import_scene.fbx` | `1.0` | 0.0001 / 0.0005 mm | **927.0587 mm** (`LeftHand`) | 0.0063 mm (`RightToeBase`) |
| Standing on frame 10 (no frame-0 key, clean bake) | `import_scene.fbx` | `1.0` | 0.0001 / 0.0005 mm | **1,293.4658 mm** (`RightToeBase`) | **1,851.0034 mm** (`RightToeBase`) |
| Zero pose at frame 0, padded `Root` kept | `import_scene.fbx` | `0.0` | 0.0001 / 0.0005 mm | 0.0002 mm (`Head`) | **376.8848 mm** (`Head`) |
| **`Hips` as `ROOT`, zero pose at frame 0, clean bake** | **`import_scene.fbx`** | **`0.0`** | 0.0001 / 0.0005 mm | **0.0003 mm** (`Head`) | **0.0009 mm** (`LeftForeArm`) |
| **`Hips` as `ROOT`, zero pose at frame 0, clean bake** | **`wm.fbx_import`** | **`0.0`** | 0.0001 / 0.0005 mm | **0.0003 mm** (`Head`) | **0.0009 mm** (`RightHand`) |
| `Hips` as `ROOT`, zero pose at frame 0, clean bake | `import_scene.fbx` | `1.0` | 0.0001 / 0.0005 mm | 0.0003 mm (`Head`) | **1,851.0035 mm** (`RightToeBase`) |
| `Hips` as `ROOT`, zero pose at frame 0, clean bake | `wm.fbx_import` | `1.0` | 0.0001 / 0.0005 mm | 0.0003 mm (`Head`) | **1,851.0036 mm** (`RightToeBase`) |

*Note: When frame 0 was keyed, default bake settings also matched (`0.0003 mm` / `0.0009 mm` at `anim_offset=0.0`) because keying frame 0 moved the Action start to frame 0; without that key, default bake shifted keys one frame early (`1,851.0 mm` at `anim_offset=0.0`). Keeping `bake_anim_use_all_actions=False` and `bake_anim_use_nla_strips=False` guarantees exact scene-range baking regardless of other actions or NLA strips.*

#### 1.4.3 Optional later profile: 23-joint Unity / Unreal humanoid skeleton

Deferred as an **optional post-MVP export profile** (`--skeleton-profile humanoid23`) for users who specifically want one-click Unity Humanoid auto-mapping or a minimal UE5 `SK_Mannequin` retarget source without fingers:

| # | Joint name | Parent | Unity Humanoid slot | UE5 Mannequin (`SK_Mannequin`) bone |
| --- | --- | --- | --- | --- |
| 0 | `Root` | *(world)* | *(root node, unmapped)* | `root` |
| 1 | `Hips` | `Root` | **Hips** *(req.)* | `pelvis` |
| 2 | `Spine` | `Hips` | **Spine** *(req.)* | `spine_01` |
| 3 | `Chest` | `Spine` | Chest *(opt.)* | `spine_02` |
| 4 | `UpperChest` | `Chest` | UpperChest *(opt.)* | `spine_03` / `spine_05` |
| 5 | `Neck` | `UpperChest` | Neck *(opt.)* | `neck_01` |
| 6 | `Head` | `Neck` | **Head** *(req.)* | `head` |
| 7–10 | `LeftShoulder` → `LeftUpperArm` → `LeftLowerArm` → `LeftHand` | `UpperChest` | LeftShoulder *(opt.)*, rest *(req.)* | `clavicle_l` → `upperarm_l` → `lowerarm_l` → `hand_l` |
| 11–14 | `RightShoulder` → `RightUpperArm` → `RightLowerArm` → `RightHand` | `UpperChest` | RightShoulder *(opt.)*, rest *(req.)* | `clavicle_r` → `upperarm_r` → `lowerarm_r` → `hand_r` |
| 15–18 | `LeftUpperLeg` → `LeftLowerLeg` → `LeftFoot` → `LeftToes` | `Hips` | LeftToes *(opt.)*, rest *(req.)* | `thigh_l` → `calf_l` → `foot_l` → `ball_l` |
| 19–22 | `RightUpperLeg` → `RightLowerLeg` → `RightFoot` → `RightToes` | `Hips` | RightToes *(opt.)*, rest *(req.)* | `thigh_r` → `calf_r` → `foot_r` → `ball_r` |

*(Maps all 15/15 Unity required Humanoid bones [R] ([Unity Avatar docs](https://docs.unity3d.com/Manual/AvatarCreationandSetup.html)) and core UE5 IK Rig chains [R] ([UE5 IK Rig docs](https://dev.epicgames.com/documentation/en-us/unreal-engine/ik-rig-animation-retargeting-in-unreal-engine)).)*

---

### 1.5 Coordinate Conversions

| System / format | Up axis | Forward axis | Right / Left axis | Handedness | Units | Tag & source |
| --- | --- | --- | --- | --- | --- | --- |
| **Blender** | **+Z** | **-Y** (default view looks toward +Y) | **+X** right | **Right-handed** | **meters** (1.0 BU = 1 m) | [R] Blender docs |
| **Unity** | **+Y** | **+Z** | **+X** right | **Left-handed** | **meters** | [R] Unity docs |
| **Unreal Engine 5** | **+Z** | **+X** | **+Y** right | **Left-handed** | **centimeters** (1 UU = 1 cm) | [R] ([Epic UE coordinate system](https://dev.epicgames.com/documentation/en-us/unreal-engine/coordinate-system-and-spaces-in-unreal-engine)) |
| **BVH convention** | **+Y** | **+Z** (common; unstandardized) | **+X** right (character left when facing +Z) | **Right-handed** | **unspecified** (m or cm common) | [R] ([Wisconsin–Madison BVH](https://research.cs.wisc.edu/graphics/Courses/cs-838-1999/Jeff/BVH.html)) |
| **FBX** | Header-declared (commonly **+Y**) | Header-declared (commonly **+Z**) | Header-declared | **Right-handed** (default) | Header-declared (SDK default **cm** = 1.0) | [V] `ufbx_write.h` (`ufbxw_scene_set_coordinate_axes`, `ufbxw_scene_set_unit_scale_factor`); [R] FBX spec |
| **glTF 2.0 / GLB** | **+Y** | **+Z** | **+X** left when facing +Z | **Right-handed** | **meters** | [R] Khronos glTF 2.0 spec §3.4 |
| **OpenCV camera space** | **-Y** (+Y points **down**) | **+Z** (optical axis into scene) | **+X** right | **Right-handed** | arbitrary / meters | [R] OpenCV camera model docs |

**OpenCV → canonical right-handed Y-up conversion:** Multiply camera-local axes by `diag(1, -1, -1)` (determinant `+1`, proper rotation — preserves handedness) so OpenCV `+Y down, +Z into scene` becomes `+Y up, -Z into scene`. Never apply a reflection (`det = -1`) to rotation matrices directly; verify axis mapping with an asymmetric test pose (e.g., raise left arm forward + turn head right).

---

### 1.6 Automated Correctness Testing (No GUI Required)

Every export format should pass automated headless checks on both synthetic clips and real SOMA outputs:

1. **Synthetic asymmetric test clip:** Rest T-pose + asymmetric joint rotations (e.g., left arm raised forward, right knee bent back, root translated forward and left) + known `fps` (e.g., 24, 30, 59.94) and known camera matrix `K`.
2. **SOMA FK motion + rest-pose checks (both required):**
   - **Motion check:** Compare world-space joint positions from **SOMA/GEM-X forward kinematics** directly against world-space animated joint positions parsed back / imported into Blender from **BVH, GLB, and FBX** (all 77 joints, all frames). **Pass threshold: < 1 mm max joint position error** (and < 0.1° geodesic rotation error).
   - **Rest-pose check (in Blender, mandatory on BOTH the BVH AND the FBX):** After importing the BVH **and** after re-importing the exported FBX into Blender (with both `import_scene.fbx` and `wm.fbx_import`), compare each armature's **rest** joint positions (`bone.head_local`, converted back to canonical space) directly against SOMA's zero-pose positions `x0[j]`. **Pass threshold: < 1 mm max error on both files.** *Why both:* a valid BVH exported without frame-0 zero-pose keying passes the BVH rest-pose check (`0.0001 mm`) while producing an FBX with a `> 900 mm` rest-pose error; and a BVH written with `R_out` + rotated offsets passes motion (`0.0019 mm`) while failing rest pose (`> 1,000 mm`) (§1.4.2) [V].
   - **Rotation check note:** When comparing BVH world rotations against SOMA's oriented world frames $W_{\text{SOMA}}[j]$, right-multiply the BVH world rotation by $R_{\text{orient}}[j]$ first ($W_{\text{BVH}}[j] \cdot R_{\text{orient}}[j]$) [V].
   - *(Note: the 0Z Round 1 audit also measured 0.0009 mm BVH import, 0.0011 mm GLB round trip, and 0.0015 mm FBX round trip on a 15-joint synthetic clip in Blender 5.3.1 [V].)*
3. **Mandatory Blender 5.3+ importer/exporter test settings (verified [V] on Blender 5.3.1):**
   - **FBX import (`import_scene.fbx` and `wm.fbx_import`):** **Always pass `anim_offset=0.0` together with the two clean bake settings below.** Both importers default to `anim_offset=1.0`, which shifts animation by 1 frame (`1,851.0 mm` error in our clean-bake test). Conversely, `anim_offset=0.0` is only right with `bake_anim_use_all_actions=False` and `bake_anim_use_nla_strips=False` (with default bake settings and no frame-0 key, keys come back 1 frame early at `0.0`: `1,851.0 mm` error in our test, `2,109 mm` in Round 3 audit) [V].
   - **FBX export (`export_scene.fbx`):** Follow §1.4.2 (`Hips` as `ROOT`, zero pose keyed at frame 0, `frame_start=1`, `frame_end=F`, stand on frame 0, `bake_anim_use_all_actions=False`, `bake_anim_use_nla_strips=False`) [V].
   - **BVH `Frame Time`:** Assert `scene.render.fps / scene.render.fps_base` equals target `fps` within `1e-5` (achieved by writing ≥ 10 decimal digits in `Frame Time`) [V].
4. **Structural invariants:** Constant bone lengths across frames (< `1e-4` m), no `NaN`/`Inf`, unit quaternions (`| ||q|| - 1 | < 1e-5`), chirality check passing (catches mirrored left/right exports).
5. **glTF schema validation:** Run `pygltflib` parse-back and optionally Khronos `gltf-validator` CLI to verify buffer bounds, timestamps, and camera intrinsics/FOV.

---

## Part 2: Camera Motion

### 2.1 Candidate Comparison Matrix

Repository commit dates and licence files were fetched directly on **2026-12-18**. Code licence, weights licence, body-model licence (N/A for pure camera methods), and training-data terms are kept separate.

| Method (last commit) | Code licence | Weights licence | Training-data terms | VRAM (GPU, res) | Native Windows + PyTorch `sm_120` | Compiled CUDA ext.? | Dynamic / actor mask? | Metric scale / intrinsics |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **GEM-X `background` mode** *(built-in!)* | **Apache-2.0** (`NVlabs/GEM-X/LICENSE`) [V] | None (no weights) | None | **0 GB** (CPU) | **Yes** — uses OpenCV SIFT + homography [V] | **No** | **Yes** — masks primary person's confident keypoint hull [V] | **Rotation only** (`[T, 3, 3]`); uses shared `camera.intrinsics` or diagonal focal default [V] |
| **COLMAP / GLOMAP / `pycolmap`** (`colmap` `2026-12-17` `34d6460`; standalone `glomap` **deprecated/merged** `2026-01-30`) [V] | **BSD-3-Clause** (core; optional 3rd-party deps vary) [V] ([`colmap/LICENSE`](https://github.com/colmap/colmap/blob/main/LICENSE); [`glomap/LICENSE`](https://github.com/colmap/glomap/blob/main/LICENSE)) | None (classical SfM) | None | CPU wheels (`pycolmap` 4.2.1 `win_amd64`, 22.9 MB); **`pycolmap-cuda12` is Linux-only** [V] | **Yes (CPU)** — wheels for `cp310–cp314` [V] | Prebuilt wheel (CPU) | **Yes** — grayscale mask folder (`0` = ignore, `255` = keep) [R] | Up-to-scale; estimates intrinsics (fails on low parallax / tripod) |
| **DROID-SLAM** (`2025-05-04` `2dfd39f`) [V] | **BSD-3-Clause** [V] ([`LICENSE`](https://github.com/princeton-vl/DROID-SLAM/blob/main/LICENSE)) | Separate Google Drive `droid.pth`; model-card licence **not found** in repo [V] | TartanAir etc.; check paper [U] | **≥ 11 GB** inference (README; GPU/res unspecified — tight on 12 GB with ~1.4 GB desktop used) [V] | **Not practical for our users** — Linux-targeted, "tested up to torch 2.7", needs MSVC/`nvcc` [V] | **Yes** — `droid_backends`, `lietorch`, `pytorch_scatter` (`-O3`) [V] | Not built-in [U] | Up-to-scale; requires known `calib` |
| **DPVO** (`2026-09-20` `0ac95b6`) [V] | **MIT** [V] ([`LICENSE`](https://github.com/princeton-vl/DPVO/blob/main/LICENSE)) | Separate download; weights licence **not found** in repo README [V] | TartanAir [U] | ~5–8 GB (secondary report; GPU/res unspecified) [R] | **Not practical for our users** — tested Ubuntu 20/22, CUDA 11/12, needs MSVC/`nvcc` [V] | **Yes** — `cuda_corr`, `cuda_ba`, `lietorch_backends` (`-O3`) [V] | Not built-in [U] | Up-to-scale; needs `calib` |
| **MegaSaM** (`2026-01-05` `a27b4e6`) [V] | **Apache-2.0** [V] ([`LICENSE`](https://github.com/mega-sam/mega-sam/blob/main/LICENSE)) | README says "All other materials: CC-BY 4.0", but relies on external DA / UniDepth / RAFT weights [V] | Mixed monocular depth datasets [U] | Not stated in README [V] | **Not practical for our users** — README pins Python 3.10, **CUDA 11.8, PyTorch 2.0.1**, Linux xformers [V] | **Yes** — camera tracking CUDA ext. (`lietorch`/DROID base) [V] | Designed for **dynamic videos** (estimates motion probability mask) [R] | Near-metric depth + `--opt_focal` [V] |
| **MASt3R-SLAM** (`2025-11-08` `e6f4e3d`) [V] | **CC BY-NC-SA 4.0** *(Non-Commercial!)* [V] ([`LICENSE.md`](https://github.com/rmurai0610/MASt3R-SLAM/blob/main/LICENSE.md)) | **Non-commercial** (`3D_Street_View` NC restriction) [V] ([`CHECKPOINTS_NOTICE`](https://github.com/naver/mast3r/blob/main/CHECKPOINTS_NOTICE)) | 3D_Street_View (NC) + others [V] | Run on RTX 4090 in README; GB not stated [V] | **Not practical for our users** — `windows` branch targets WSL; `setup.py` hardcodes `sm_60..sm_86` (no `sm_120`), pins `torch==2.5.1` [V] | **Yes** — `mast3r_slam_backends` (`gn_kernels.cu`, `matching_kernels.cu`) [V] | Partial (pointmap matching, no actor-matte API) [U] | `intrinsics.yaml` or uncalibrated; arbitrary scale |
| **VGGT** (`2026-05-18` `a288dd0`) [V] | **VGGT License v1** (commercial OK excl. military/ITAR) [V] ([`LICENSE.txt`](https://github.com/facebookresearch/vggt/blob/main/LICENSE.txt)) | **Original `VGGT-1B`: CC BY-NC 4.0.** **`VGGT-1B-Commercial`: gated manual approval** (excl. military/ITAR) [V] | Separate dataset terms [U] | Exact GB not in README (see VGGT-Omega below) [V] | Pure PyTorch; `pyproject.toml` pins **`numpy<2`** (fine on project **Python 3.12**; conflicts on system Python 3.13) [V] | **No** [V] | **Yes** — mask unwanted pixels by setting RGB to `0` or `1` (issue #47) [V] | Extrinsics + intrinsics; up-to-scale |
| **VGGT-Omega** (`2026-09-22` `48b23c8`) [V] | **FAIR Noncommercial Research License v1** *(NC!)* [V] ([`LICENSE`](https://github.com/facebookresearch/vggt-omega/blob/main/LICENSE)) | Non-commercial [V] | Reannotated UCo3D [V] | **A100 @ 624×416:** 1 f = 6.02 GB, 25 f = 7.80 GB, 50 f = **9.66 GB**, 100 f = 13.37 GB [V] | Pure PyTorch [V] | **No** | Not specified | Non-commercial blocker |
| **VGGT-SLAM** (`2026-06-29` `35327ac`) [V] | **BSD-2-Clause** [V] ([`LICENSE`](https://github.com/MIT-SPARK/VGGT-SLAM/blob/main/LICENSE)) | Pulls forked VGGT + Perception Encoder + SAM 3 [V] | Inherits upstream [U] | Not found in README | Untested on Windows [U] | Depends on 3rd-party pulls [V] | Uses SAM 3 [V] | SL(4) submap alignment |
| **StreamVGGT** (`2025-10-22` `05682bc`) [V] | **CC BY-NC-SA 4.0** *(NC!)* [V] ([`LICENSE.txt`](https://github.com/wzzheng/StreamVGGT/blob/main/LICENSE.txt)) | NC [V] | Mixed [U] | Not verified | Not verified | Not verified | Not specified | Causal streaming |
| **FastVGGT** (`2026-01-28` `6526e27`) [V] | `LICENSE` not found (404) [V] | Inherits VGGT weights [U] | Inherits VGGT [U] | Lower than VGGT [R] | Not verified | Not verified | Not specified | VGGT acceleration |
| **Pi3 / Pi3X** (`2026-11-18` `a65e87e`) [V] | **BSD-3-Clause** [V] ([`LICENSE`](https://github.com/yyfz/Pi3/blob/main/LICENSE)) | **CC BY-NC 4.0** *(Strictly NC!)* [V] ([README](https://github.com/yyfz/Pi3/blob/main/README.md)) | NC datasets (per README) [V] | Not stated in README | Pure PyTorch (`bfloat16` on CC≥8) [V] | **No** | Not documented | Pi3X: approx metric scale |
| **MapAnything** (`2026-12-11` `b9e220c`) [V] | **Apache-2.0** [V] ([`LICENSE`](https://github.com/facebookresearch/map-anything/blob/main/LICENSE)) | **`facebook/map-anything-apache`: Apache-2.0, ungated!** (`facebook/map-anything`: CC BY-NC 4.0) [V] ([HF card](https://huggingface.co/facebook/map-anything-apache)) | Apache checkpoint excludes NC datasets [R/V] | Dynamic `minibatch_size=1` + `memory_efficient_inference=True` (exact 12 GB view count not printed in README) [V] | **Strongest Windows fit** — pure PyTorch, unpinned `torch`/CUDA, `>=3.10`, no `numpy<2` pin (optional `colmap` extra pins old `pycolmap==3.10.0`) [V] | **No** (core package) [V] | Outputs validity `mask` & `non_ambiguous_mask` [V] | **Factored metric scale** + recovers pinhole intrinsics [V] |
| **Depth Anything 3 (DA3)** (`2026-07-27` `3d835ec`) [V] | **Apache-2.0** [V] ([`LICENSE`](https://github.com/ByteDance-Seed/Depth-Anything-3/blob/main/LICENSE)) | `DA3-SMALL` (0.08B), `DA3-BASE` (0.12B), `DA3METRIC-LARGE` (0.35B): **Apache-2.0, ungated** [V]. `DA3-GIANT`/`NESTED`: **CC BY-NC 4.0** [V]. **⚠️ `DA3-LARGE-1.1` conflicts:** HF card says `apache-2.0`, GitHub README says `CC BY-NC 4.0`! [V] | Not audited in repo root [U] | `DA3-Streaming` documented < 12 GB (GPU/res unspecified) [R] | Pure PyTorch (`>=3.9, <=3.13`), pins **`numpy<2`** (fine on project **Python 3.12**) + `xformers` [V] | Optional `gsplat` only [V] | Ray-pose / confidence handling [U] | `DA3-BASE`/`SMALL` relative pose + `DA3METRIC-LARGE` metric depth [V] |
| **ViPE** (`2026-12-11` `d3e4f09`) [V] | **Apache-2.0** (NVIDIA code) — **includes 3rd-party code:** **`Segment and Track Anything` (GNU AGPL-3.0)**, **Unik3D (CC BY-NC-SA 4.0)**, SALAD (GPLv3 optional), DPVO (MIT), LieTorch (BSD-3) [V] ([`THIRD_PARTY_LICENSES.md`](https://github.com/nv-tlabs/vipe/blob/main/THIRD_PARTY_LICENSES.md)) | Default `pose_only_long` / `metrictrail` use **MoGe-2 (`moge2-l`)** keyframe-depth prior (CC BY-NC-SA 4.0 per 0Z audit §8); `configs/pipeline/default.yaml` lists `unidepth-l` + Grounding DINO + SAM; `MetricTrail` weights: **NVIDIA One-Way Noncommercial** [V] | Separate per-model terms [V] | `pose_only_long` uses bounded sliding window (exact GB not found in README) [V] | **Not practical for our users** — `pyproject.toml` lists `win32` + `cu128`, **but `vipe/ext/specs.py` hardcodes Linux GCC flags (`-O3`, `-isystem`, `bin/nvcc`)** and users would need MSVC/`nvcc` [V] | **Yes** — `vipe_ext`, fused CUDA BA kernels; MetricTrail adds DPVO CUDA exts [V] | **Yes (built-in!)** — Grounding DINO + SAM instance masks (`person`, `animal`, `vehicle`, ...) [V] | Near-metric depth + intrinsics optimization + ViPE4D (2026-12) [V] |

---

### 2.2 Moving People / Dynamic Actor Masking

Single-person cutscene videos are often dominated by the moving actor (20–60% of pixels). Unmasked SfM/SLAM treats the actor as static background and produces false camera motion.

- **Directly maskable out-of-the-box:**
  - **GEM-X `background` mode:** Masks the primary person's confident keypoint hull automatically while estimating frame-to-frame rotations via OpenCV SIFT + homography [V] ([`NVlabs/GEM-X/docs/DEMO.md`](https://github.com/NVlabs/GEM-X/blob/main/docs/DEMO.md)).
  - **COLMAP / `pycolmap`:** Accepts a grayscale mask directory (`0` = actor/ignore, `255` = background) during feature extraction [R].
  - **VGGT:** README documents masking unwanted pixels by setting RGB to `0` or `1` (issue #47) [V], though commercial weights are gated.
  - **ViPE:** Built-in dynamic instance masking via Grounding DINO + SAM [V], though licences (AGPL-3.0 / NC) and CUDA build requirements keep it out of our easy install.
- **Internally dynamic-aware (no external matte API verified):** **MegaSaM** [R], **MapAnything** / **DA3** (validity/confidence masks; actor-dominated robustness untested) [U].
- **Not mask-ready without patching:** **DROID-SLAM**, **DPVO**, **MASt3R-SLAM** [U].

---

### 2.3 Scale Ambiguity (Aligning Camera Path with Human Motion)

Monocular VO / SfM / VGGT / COLMAP recover translation only **up to an unknown positive scale factor `s`**.

1. **Human-height / bone-length prior (zero extra model):** Align the 3D skeleton's metric height (or user-provided actor height) with the projected person across frames when camera translation is non-trivial [R/U]. Fails on pure-rotation tripod pans (where `t ≈ 0`).
2. **Metric-scale feed-forward prior:** **`facebook/map-anything-apache`** (Apache-2.0) and **`depth-anything/DA3METRIC-LARGE`** (Apache-2.0) predict approximate metric depth/scale directly [V], though monocular scale can drift 10–30% on unusual focal lengths or tight crops [U].
3. **Gravity + ground-plane alignment:** Pair camera pose with gravity/ground-plane alignment so both skeleton and camera share an upright floor at `0`. Note that GEM-X `native77 final775` uses **camera rotations only** — even ViPE's camera translation and depth do **not** anchor GEM-X's predicted world motion to the scene [V] ([`NVlabs/GEM-X/docs/DEMO.md`](https://github.com/NVlabs/GEM-X/blob/main/docs/DEMO.md)).

---

### 2.4 Phone Video Artifacts (How Much Each Hurts)

| Artifact | Impact on camera estimation | Mitigation | Tag |
| --- | --- | --- | --- |
| **Unknown intrinsics (`fx, fy, cx, cy`)** | **Moderate → High.** Wrong focal length skews depth, perspective overlay alignment, and rotation angles. | **Use one shared 3×3 intrinsics matrix `K`** for both GEM-X and the exported camera (§2.5). | [V/R] |
| **Optical/digital zoom (changing focal length)** | **High.** Breaks fixed-`K` assumptions; digital zoom crops pixels and amplifies noise/blur. | Recommend **locked zoom** in shooting guide. | [R] |
| **Rolling shutter (RS)** | **Moderate → High** during fast pans ("jello" skew breaks global-shutter epipolar geometry). Mild on slow tripod/walking shots. | Recommend slow pans / 60 fps. | [R] |
| **Electronic image stabilization (EIS) / video crop** | **Severe (worst artifact).** Per-frame non-rigid warps and dynamic crops shift the principal point and break rigid 3D geometry. | Advise users to **disable EIS / Action Mode** when capturing handheld clips. | [R] |

---

### 2.5 Verdict: Exported Camera vs GEM-X Camera Input, and Shared Intrinsics

**Crucial distinction:** *"Static exported camera"* and *"static camera input to GEM-X"* are **two separate choices**.

1. **Exported camera (MVP): Static camera — DEFER 6-DoF handheld camera tracking to post-MVP.**
   - *Why:* Top dynamic SLAM pipelines (`ViPE`, `MegaSaM`, `DROID-SLAM`, `DPVO`, `MASt3R-SLAM`) require compiled Linux-targeted CUDA extensions (`lietorch`, `cuda_ba`, `gn_kernels.cu`, GCC `-O3`, or `sm_60..sm_86` only in `MASt3R-SLAM`). Building them on native Windows with RTX 5070 (`sm_120`, ~10.5 GB free VRAM, no WSL, no MSVC/`nvcc`) is **not practical for our users** (not claimed to be impossible — `ViPE` even lists `win32` in `pyproject.toml`, though `vipe/ext/specs.py` hardcodes GCC flags) [V]. Licence issues on `ViPE` (AGPL-3.0 `Segment and Track Anything`, NC `Unik3D`/`MoGe-2`/`MetricTrail`) and `MASt3R-SLAM` (CC BY-NC-SA 4.0) further exclude them from a clean default install [V].
   - **Bonus (zero duplicate code):** GEM-X already saves its estimated per-frame `[T, 3, 3]` rotations from `background` mode! Those saved rotations can optionally drive an experimental rotating exported camera at **zero extra cost** — do **not** build a separate duplicate OpenCV rotation estimator.

2. **GEM-X camera input (`--camera-mode`): Match the shot type — NEVER silently fall back.**
   Per [`NVlabs/GEM-X/docs/DEMO.md`](https://github.com/NVlabs/GEM-X/blob/main/docs/DEMO.md) [V]:
   - **Tripod clip:** pass `--camera-mode static`.
   - **Handheld or panning clip:** pass `--camera-mode background` (GEM-X's default: OpenCV SIFT + homography masking the primary actor's confident keypoint hull; zero weights, zero compiled code). **Do NOT pass `static` on handheld clips** — camera pan/tilt would look like actor movement!
   - **Error handling:** `background` mode raises an error when background features are insufficient, **without silently switching camera modes** [V]. Preserve that contract: surface the error clearly to the user instead of silently falling back to `static`.
   - **Walking shots caveat:** Because `native77 final775` consumes rotations only (even with ViPE), walking camera translation still causes world-space drift [V].

3. **One shared intrinsics matrix `K` (required):**
   - Verified in [`NVlabs/GEM-X/docs/DEMO.md`](https://github.com/NVlabs/GEM-X/blob/main/docs/DEMO.md) [V]:
     - When no intrinsics are supplied, **Body Motion (`native77 final775`)** uses a **diagonal-based focal estimate** (≈ 43 mm full-frame equivalent on a 3:2 frame; `sqrt(W² + H²)`), while **Body/Hand Pose** uses `fx = fy = max(W, H)` with principal point at the image center (`(W/2, H/2)`).
   - **Do NOT export a mismatched default FoV (such as 28–35 mm equiv.)!** If the exported camera uses a different `K` than GEM-X, the animated character will not line up with the source video overlay in Blender.
   - **Contract:** Compute **one constant 3×3 matrix `K`** per clip, controlled by **one user option** (e.g., `--intrinsics camera.json` or `--fov`), and pass that **exact same `K`** to **both** GEM-X (`--intrinsics` / `camera.intrinsics`) **and** the exported camera (`.glb`, `.fbx`, and `camera.json` sidecar containing `fps`, `intrinsics`, `camera_mode`, and OpenCV + canonical Y-up `c2w` matrices).

---

## Recommendation

### Export
- **First choice:** Pure-Python **BVH** (`Frame Time` ≥ 10 decimal digits, meters, **native 77-joint SOMA skeleton**, `Hips` as `ROOT` with `OFFSET = x0[Hips]`, plain T-pose offsets `x0[j] - x0[p]`, unchanged raw `R_bp[j]` written `z, y, x`, `transl` on Hips) + **glTF/GLB** (`pygltflib` 1.16.5, MIT, zero Blender needed — stores `R_orient` rest rotation/translation and `R_out[j]` natively) + **optional FBX via Blender CLI subprocess** (`blender -b -P export_fbx.py`, script kept in its own GPL-compatible folder, targeting **Blender 4.5 LTS+**, tested on **5.2 LTS** and **5.3**, keying zero pose at frame 0, standing on frame 0, `frame_start=1`/`frame_end=F`, **`bake_anim_use_all_actions=False`**, **`bake_anim_use_nla_strips=False`**). Verify **both BVH and FBX** in Blender against SOMA/GEM-X forward kinematics for **motion (< 1 mm) and rest pose (< 1 mm)**, re-importing FBX with **`anim_offset=0.0`** (valid together with those two bake settings).
  - *Why:* Blender is the primary target, native 77-joint SOMA preserves fingers and avoids premature retargeting loss, `.glb`/`.bvh` work cleanly under Apache-2.0/MIT with zero 340 MB dependency, and Blender subprocess delivers battle-tested FBX without Python 3.12/`bpy` version mismatch.
- **Fallback:** Keep the 23-joint Unity/Unreal humanoid skeleton as an **optional later profile** (`--skeleton-profile humanoid23`). Long-term, monitor **`ufbx/ufbx-write`** (MIT/Unlicense) as a tiny compiled C DLL FBX writer once it leaves WIP status.

### Camera motion
- **First choice:** **Static exported camera in MVP** + **single shared `K` matrix** (one user option feeds both GEM-X and export) + **GEM-X `--camera-mode static` (tripod) / `background` (handheld/pan, error loudly on failure, no silent fallback)** + `camera.json` sidecar. Optionally expose GEM-X's already-saved `background` rotations as an experimental rotating exported camera (no duplicate OpenCV estimator).
  - *Why:* Avoids CUDA build pain and licence blockers on native Windows while keeping handheld rotation tracking working inside GEM-X and ensuring pixel-accurate overlay alignment in Blender.
- **Fallback / first post-MVP 6-DoF candidate:** **`facebook/map-anything-apache`** (Apache-2.0, ungated, pure PyTorch, metric scale) benchmarked on RTX 5070 12 GB with `memory_efficient_inference=True` and `minibatch_size=1`, with CPU **`pycolmap` 4.2.1** (BSD-3-Clause, masked) as a classical fallback for well-calibrated, non-EIS moving shots.

---

## Risks

1. **SOMA rest-pose / BVH mismatch:** Copying `R_out` + rotated offsets from NVIDIA's `export_soma_bvh` collapses the Blender rest pose (GEM-X issue #17; **1,024 mm** rest error in our synthetic repro), while mixing `R_out` with plain T-pose offsets breaks motion (**1,340 mm** error). A motion-only check does **not** catch the collapsed rest pose. Mitigated by writing raw `R_bp[j]` + plain `x0[j] - x0[p]` for BVH (keeping `R_out` for GLB only) and enforcing **both** the < 1 mm motion check and < 1 mm rest-pose check on the real SOMA rig (also verifying that the padded root has no rotation).
2. **Blender FBX rest pose, one-frame shift & bake settings:** Exporting FBX from a BVH without a skinned mesh uses the **current frame** as the FBX rest pose (`927–1,293 mm` error in our repro), and keeping a padded `Root` causes Blender to ignore `Hips` translation (`377 mm` error). Moreover, `anim_offset=0.0` is right **only** together with `bake_anim_use_all_actions=False` and `bake_anim_use_nla_strips=False` (default bake settings with no frame-0 key shift keys one frame early at `anim_offset=0.0`: `1,851 mm` error in our test, `2,109 mm` in Round 3 audit; default `anim_offset=1.0` shifts clean-bake exports by 1 frame: `1,851 mm` error). Follow the exact §1.4.2 export sequence and verify both BVH and FBX rest pose (< 1 mm).
3. **Walking-shot translation drift:** GEM-X `native77 final775` uses camera rotations only; handheld walking clips will still drift until a metric 6-DoF camera stage is added post-MVP.
4. **Intrinsics mismatch between Pose and Motion defaults:** GEM-X Pose defaults to `max(W, H)` while Motion defaults to a diagonal-based focal estimate; omitting `--intrinsics` causes inconsistency unless camera-flux explicitly constructs and passes one shared `K` to both.
5. **GPL boundary for Blender helper script:** Scripts calling `bpy` must sit in their own GPL-compatible folder; keep the main repository Apache-2.0 and communicate via CLI/files.
6. **Depth Anything 3 licence conflict:** `DA3-LARGE-1.1` states `apache-2.0` on HuggingFace YAML metadata but `CC BY-NC 4.0` in the GitHub README table. Do not use it until clarified upstream.
7. **EIS destroys handheld tracking:** Even GEM-X `background` mode and post-MVP SLAM degrade badly on Electronic Image Stabilization or mid-clip zoom.
8. **Unverified runtime numbers on RTX 5070:** Per Phase 0 limits, no GPU runs or weight downloads were performed here; `MapAnything`/`DA3` VRAM usage at 1080p phone resolution remains **[U]** until Phase 1.

---

## Open questions for the user

1. **Optional rotating camera export in MVP:** Should the MVP also offer an experimental toggle to export GEM-X's already-computed `background` camera rotations (pan/tilt only, zero extra cost) alongside the default static camera?
2. **Default shared focal length when uncalibrated:** When the user gives neither `--intrinsics` nor `--fov`, should camera-flux standardize on GEM-X Motion's diagonal focal default (`sqrt(W² + H²)`, ≈ 43 mm equiv.) across Pose, Motion, and exported camera, or read EXIF/metadata focal length when available?
3. **Blender 5.2 LTS test coverage:** Only Blender 5.3.1 is installed locally right now. Should CI or Phase 1 also verify export/import round-trips on Blender 4.5 LTS and 5.2 LTS?
4. **Unity/Unreal optional profile timing:** Confirm that the 23-joint reduced skeleton profile (`humanoid23`) can wait until after Blender-first MVP ships.

---

## Source index (all checked 2026-12-18)

- Local measurements: **Blender 5.3.1** (build `2026-12-08`, Python `3.13.13`, `io_scene_fbx` `5.15.0`, `io_anim_bvh` `1.0.1`, `io_scene_gltf2` `5.3.43`, `anim_offset=1.0`, BVH `Frame Time` 7 vs 10 decimals, synthetic 23-joint BVH rest-pose vs motion test, and full synthetic 22-joint BVH → Blender → FBX → both-importer round-trip reproduction) [V]
- Blender support window: [`endoflife.date/api/blender.json`](https://endoflife.date/api/blender.json) [V]
- SOMA / GEM-X: [`NVlabs/GEM-X/LICENSE`](https://github.com/NVlabs/GEM-X/blob/main/LICENSE), [`NVlabs/SOMA-X/LICENSE`](https://github.com/NVlabs/SOMA-X/blob/main/LICENSE), [`NVlabs/GEM-X/docs/DEMO.md`](https://github.com/NVlabs/GEM-X/blob/main/docs/DEMO.md), [`NVlabs/GEM-X` `retarget_utils.py`](https://github.com/NVlabs/GEM-X/blob/32992550dba114c62243fb55e361311972dce8f9/scripts/demo/retarget_utils.py#L153) [V]; [GEM-X issue #17](https://github.com/NVlabs/GEM-X/issues/17) [R]
- PyPI JSON API: [`bpy`](https://pypi.org/pypi/bpy/json), [`pycolmap`](https://pypi.org/pypi/pycolmap/json), [`pycolmap-cuda12`](https://pypi.org/pypi/pycolmap-cuda12/json), [`pygltflib`](https://pypi.org/pypi/pygltflib/json), [`pyassimp`](https://pypi.org/pypi/pyassimp/json), [`fbxloader`](https://pypi.org/pypi/fbxloader/json), [`opencv-python`](https://pypi.org/pypi/opencv-python/json) [V]
- Export repos: [`ufbx/ufbx`](https://github.com/ufbx/ufbx), [`ufbx/ufbx-write`](https://github.com/ufbx/ufbx-write), [`assimp/assimp`](https://github.com/assimp/assimp), [`Unity-Technologies/com.unity.cloud.gltfast`](https://github.com/Unity-Technologies/com.unity.cloud.gltfast) [V]
- Camera repos: [`princeton-vl/DROID-SLAM`](https://github.com/princeton-vl/DROID-SLAM), [`princeton-vl/DPVO`](https://github.com/princeton-vl/DPVO), [`mega-sam/mega-sam`](https://github.com/mega-sam/mega-sam), [`rmurai0610/MASt3R-SLAM`](https://github.com/rmurai0610/MASt3R-SLAM), [`naver/mast3r/CHECKPOINTS_NOTICE`](https://github.com/naver/mast3r/blob/main/CHECKPOINTS_NOTICE), [`facebookresearch/vggt`](https://github.com/facebookresearch/vggt), [`facebookresearch/vggt-omega`](https://github.com/facebookresearch/vggt-omega), [`facebookresearch/map-anything`](https://github.com/facebookresearch/map-anything), [`ByteDance-Seed/Depth-Anything-3`](https://github.com/ByteDance-Seed/Depth-Anything-3), [`nv-tlabs/vipe`](https://github.com/nv-tlabs/vipe) ([`THIRD_PARTY_LICENSES.md`](https://github.com/nv-tlabs/vipe/blob/main/THIRD_PARTY_LICENSES.md), [`vipe/ext/specs.py`](https://github.com/nv-tlabs/vipe/blob/main/vipe/ext/specs.py)), [`colmap/colmap`](https://github.com/colmap/colmap), [`colmap/glomap`](https://github.com/colmap/glomap), [`MIT-SPARK/VGGT-SLAM`](https://github.com/MIT-SPARK/VGGT-SLAM), [`wzzheng/StreamVGGT`](https://github.com/wzzheng/StreamVGGT), [`mystorm16/FastVGGT`](https://github.com/mystorm16/FastVGGT), [`yyfz/Pi3`](https://github.com/yyfz/Pi3) [V]
- HuggingFace model cards/API: [`facebook/map-anything-apache`](https://huggingface.co/facebook/map-anything-apache), [`facebook/VGGT-1B-Commercial`](https://huggingface.co/facebook/VGGT-1B-Commercial), [`depth-anything/DA3-BASE`](https://huggingface.co/depth-anything/DA3-BASE), [`depth-anything/DA3-SMALL`](https://huggingface.co/depth-anything/DA3-SMALL), [`depth-anything/DA3METRIC-LARGE`](https://huggingface.co/depth-anything/DA3METRIC-LARGE), [`depth-anything/DA3-LARGE-1.1`](https://huggingface.co/depth-anything/DA3-LARGE-1.1), [`yyfz233/Pi3X`](https://huggingface.co/yyfz233/Pi3X) [V]
- Specs & engine docs: [Wisconsin–Madison BVH](https://research.cs.wisc.edu/graphics/Courses/cs-838-1999/Jeff/BVH.html), [Sheffield BVH](https://staffwww.dcs.shef.ac.uk/people/N.Lawrence/mocap/bvh.html), [Unity Avatar Creation](https://docs.unity3d.com/Manual/AvatarCreationandSetup.html), [UE5 Coordinate System](https://dev.epicgames.com/documentation/en-us/unreal-engine/coordinate-system-and-spaces-in-unreal-engine), [UE5 Interchange](https://dev.epicgames.com/documentation/en-us/unreal-engine/importing-assets-using-interchange-in-unreal-engine), [UE5 IK Rig Retargeting](https://dev.epicgames.com/documentation/en-us/unreal-engine/ik-rig-animation-retargeting-in-unreal-engine), [APS FBX SDK](https://aps.autodesk.com/developer/overview/fbx-sdk) [R]
