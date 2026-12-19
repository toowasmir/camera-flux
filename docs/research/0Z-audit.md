# 0Z: Audit of the Phase 0 reports

Contract: [README.md](README.md). Evidence marks follow the contract: **[V]** read at the primary source or
measured by the auditor, **[R]** secondary source, **[U]** unverified or inferred. "Interpretation" marks the
auditor's reading of a licence. Nothing here is legal advice.

---

## Round 4

Audit date: **2026-12-19**. Diff review only (0E `301394f..1120769`). Blender was not run again.

| Report | Audited commit | Verdict |
| --- | --- | --- |
| 0E export, camera | `1120769` | **ONAY** |

- All Round 3 corrections are in the text: the FBX export steps, the rest pose check on the BVH **and** the FBX, the
  `anim_offset` condition and the `z, y, x` channel order.
- The developer's numbers show the same pass and fail pattern as Round 3. The sizes differ (synthetic skeletons with
  different poses). The frame 10 row has 1,851 mm motion error at `anim_offset=1.0` where Round 3 had 0.004 mm; the
  developer used the clean bake and Round 3 the default bake, so both fit the stated condition.
- No sentence contradicts the corrected steps. Only the report file changed. It has no Windows user name or local
  user path.

Non-blocking notes:

- Lines 46 and 303 say FBX is "tested on 5.2 LTS and 5.3". Only 5.3.1 was measured; 5.2 LTS is a planned test target.
  This wording is older than this diff.
- The optional `humanoid23` profile (section 1.4.3) still has a `Root` above `Hips`. If it is ever exported to FBX by
  this route, it needs the same handling as the 77-joint skeleton.

---

## Round 3

Audit date: **2026-12-19**. Review of the two diffs only (0D `90ec5f7..9b3d8b9`, 0E `4653a85..301394f`).

| Report | Audited commit | Verdict | Reason in one line |
| --- | --- | --- | --- |
| 0D licences | `9b3d8b9` | **ONAY** | The three corrections are done and the quotes match the sources |
| 0E export, camera | `301394f` | **DÜZELT** | The BVH recipe is right, but an FBX made from it does **not** keep its rest pose |

Both diffs change only the owned file. Neither report contains a Windows user name or a local user path.

### R3.1 0D: ONAY

The ViTPose row, the DINOv3 row, line 70, Risk 1, the SAM 3D Body code row, the notice list and the automatic
download cell are corrected. No sentence says that GEM-X has only one or two licences. The quoted clauses match
[GitHub `LICENSE.md`](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md), the "Built with" quote
matches the [ai.meta.com text](https://ai.meta.com/resources/models-and-libraries/dinov3-license/), and the SAM 3D
Body `LICENSE` does contain the patent grant that DINOv3 lacks [V].

Non-blocking: for the `-dinov3` fallback, three places still name only the SAM License (Answer 2 "bundling" row, the
"If we ever redistribute" bullet, the Fallback bullet in the Recommendation). The rows that decide it are correct.

### R3.2 0E: DÜZELT

The five Round 2 corrections are in the text. Own test: padded Root plus 9 joints with random orientations, 25 frames
including the zero pose and two gimbal lock frames, Blender 5.3.1 background mode, CPU [V]:

| BVH written with | Motion error | Rest pose error |
| --- | --- | --- |
| **Report recipe: raw `R_bp`, plain offsets** | **0.0040 mm** (rotation 0.037°) | **0.0002 mm** |
| `R_out`, rotated offsets | 0.0010 mm | 730 mm |
| `R_out`, plain offsets | 819 mm | 0.0002 mm |
| Recipe with Blender Euler order `'ZYX'` | 1,289 mm | 0.0002 mm |

The Euler order note is correct: `to_euler('XYZ')` equals `Rz Ry Rx`, and `Euler(..., 'ZYX')` equals `Rx Ry Rz`.

**The error.** Section 1.4.2 says that FBX exported from this BVH via Blender inherits the T-pose rest pose. It does
not. Without a skinned mesh, the FBX rest pose is **the pose of the frame that is current at export**. Round 2 (R2.2,
item 2) said the same without testing it, so the mistake started here. Section 1.6 does not catch it, because it
allows the rest pose check on the BVH "or" the FBX.

| BVH imported, then exported to FBX (both Blender FBX importers) | FBX rest pose error | FBX motion error |
| --- | --- | --- |
| As described, standing on frame 1 | **753 mm** | 0.004 mm with `anim_offset=1` |
| As described, standing on frame 10 | **1,123 mm** | 0.004 mm with `anim_offset=1` |
| Zero pose keyed at frame 0, padded Root kept | 0.0006 mm | **753 mm**: Blender connects Hips to Root and ignores its translation |
| **Hips as top bone, zero pose keyed at frame 0, scene range bake** | **0.0005 mm** | **0.0066 mm** with `anim_offset=0` |

#### Required corrections

1. **Section 1.4.2.** Replace the "inherits" sentence with the export steps. The last table row is verified:
   - make Hips the top (`ROOT`) bone, `OFFSET = x0[Hips]`, without the padded Root;
   - key the zero pose (identity rotations, zero location) at frame 0, outside the clip frames `1..F`;
   - set `frame_start=1`, `frame_end=F`, stand on frame 0, and export with `bake_anim_use_all_actions=False` and
     `bake_anim_use_nla_strips=False`.
2. **Section 1.6.** Require the rest pose check on the BVH **and** on the FBX.
3. **`anim_offset` (section 1.6, Recommendation, Risk 2).** `0.0` is right with the two bake settings above. With
   Blender's default bake settings and a clip that starts at frame 1, the keys come back one frame early (2,109 mm
   error at `0.0`).

#### Non-blocking notes

- `to_euler('XYZ')` returns `(x, y, z)`. The channels must be written as `z, y, x`.
- SOMA 0.3.3 code confirms that `transl` replaces the Hips translation and that zero rotations give the T-pose [V].
  GEM-X's `get_skeleton` therefore returns the T-pose with Hips at the origin, although a comment in
  `retarget_utils.py` calls it the A-pose.

### R3.3 Not checked

- The real SOMA rig and real weights, so the padded Root assumption is still open.
- The GLB route, Blender 4.5 LTS and 5.2 LTS, and how Unity or Unreal read these FBX files.
- The scipy call `as_euler("ZYX")` (scipy is not installed here) and GEM-X issue #17 (checked in Round 2).

---

## Round 2

Audit date: **2026-12-18**. This section decides whether the corrected reports can be merged.
Round 1 follows below it, with two marked corrections.

| Report | Audited commit | Verdict | Reason in one line |
| --- | --- | --- | --- |
| 0A environment | `66ab0e2` | **ONAY** | All corrections done; the RTX 40 bug is fixed and tested |
| 0B pose | `efc4ecd` | **ONAY** | All seven corrections done |
| 0C matte | `90c254d` | **ONAY** | All five corrections done; the trimap and flicker steps can be built |
| 0D licences | `90ec5f7` | **DÜZELT** | One table row still gives the old licence for `vitpose.pth`; the DINOv3 License is missing |
| 0E export, camera | `4653a85` | **DÜZELT** | The BVH recipe gives Blender a wrong rest pose |

0D and 0E need only the edits in R2.2 and R2.3. Checking the new diff is enough; no full re-audit is needed.

### R2.1 The DINOv3 License and GEM-X

**Short answer.** The sources do not settle whether the DINOv3 License applies to `body_s240000.ckpt` and
`vitpose.pth`. We should act as if it does, because that costs almost nothing. It adds **no new ban** for a
commercial game. For our repository it adds one more licence text and one line: "Built with DINOv3".

#### What the sources say [V]

- The chain is DINOv3 ViT-H/16+ (Meta) -> SAM 3D Body (Meta) -> the two GEM-X checkpoints (NVIDIA).
- NVIDIA says **both** the NVIDIA Open Model License and the SAM License apply. On DINOv3 it says only:
  *"SAM 3D Body's backbone is in turn DINOv3-pretrained; Meta's DINOv3 License has the same structure."*
  It does not say that the DINOv3 License applies, and it does not say that it does not
  ([issue #32](https://github.com/NVlabs/GEM-X/issues/32#issuecomment-7117030270)).
- GEM-X's `ATTRIBUTIONS.md` reproduces the SAM License but not the DINOv3 License.
- GEM-X runs the DINOv3 architecture through `transformers`, whose file is Apache-2.0. It needs no separate
  DINOv3 download and uses none of Meta's DINOv3 code.
- The SAM 3D Body repository names only the SAM License.

**Meta publishes two different current texts.** They are not the same:

| | [GitHub `LICENSE.md`](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) | [ai.meta.com page](https://ai.meta.com/resources/models-and-libraries/dinov3-license/) |
| --- | --- | --- |
| Date in the text | 19 August 2025 | 14 August 2025 |
| Linked from | The repository README | The Hugging Face model card and the repository's `MODEL_CARD.md` |
| When you distribute or make available | Give a copy of the agreement | Give a copy **and** *"prominently display 'Built with DINOv3' on a related website, user interface, blogpost, about page, or product documentation"* |

The "Built with" sentence was never in the GitHub file, so it was not removed there later. The GitHub text is newer.

| Topic | DINOv3 License |
| --- | --- |
| Commercial use | No non-commercial limit. The grant covers use, distribution and derivative works (1.a) |
| Redistribution | The materials *"and any derivative works thereof"* only under the same agreement, with a copy (1.b.i) |
| Prohibited uses | ITAR, military or warfare, nuclear, espionage, guns or illegal weapons; no reverse engineering (1.b.iv, 1.b.v). **Word for word the same as the SAM License** |
| Third parties | *"You agree not to use, or permit others to use"* the materials for those purposes (1.b.v) |
| Attribution | Acknowledge DINO Materials in published **research** (1.b.ii); "Built with DINOv3" in the website version |
| Outputs | No limit on using or selling them. They appear in the warranty disclaimer (3) and in 5.b: suing anyone over the materials **or outputs** ends your licence |
| Other | Meta may change the text with immediate effect (8); you indemnify Meta (5.b); California law. Unlike the SAM License it contains no patent grant |

#### Does it apply? (Interpretation)

- *For:* 1.b.i covers "any derivative works", and the checkpoints come from DINOv3 weights through two training
  steps. The author of BiRefNet-V2 reads it this way and ships DINOv3-based weights under MIT plus the DINOv3
  License [V] ([README](https://github.com/ZhengPeng7/BiRefNet-V2#readme)).
- *Against:* the definition covers material *"distributed by Meta and made available under this Agreement"*.
  Meta owns both models and released SAM 3D Body under the SAM License alone, as far as we could read.
- Whether fine-tuned weights are a "derivative work" is a legal question that nobody here can settle.

#### What it would add

**(a) A user making a commercial game** (interpretation, based on the texts above)

- Selling the game with the exported animation stays allowed. The animation contains no weights, so the copy duty
  and the "Built with" duty are not triggered.
- The banned uses are the ones the SAM License already bans. Nothing new.
- The user accepts one more licence by using the weights.
- If the user ships the **weights** inside a product, they must pass on all three licence texts.

**(b) Our repository, which downloads the weights to the user's machine** (interpretation)

- NVIDIA's server distributes the file, not our repository. Whether a download script "makes available" the
  weights is arguable, so take the safe route:
  1. Show the NVIDIA Open Model License, the SAM License and the DINOv3 License before the download, and ask for
     confirmation.
  2. Put "Built with DINOv3" in the README and keep copies of the three texts in the third-party notices.
  3. State the banned uses in the README, because of the "permit others" wording.
  4. Do not mirror the weights or put them in a release, installer or Docker image.

**The fallback is a clearer case.** `sam-3d-body-dinov3` calls
`torch.hub.load("facebookresearch/dinov3", ..., source="github")`
([dinov3.py](https://github.com/facebookresearch/sam-3d-body/blob/main/sam_3d_body/models/backbones/dinov3.py)) [V].
It downloads and runs Meta's DINOv3 **code**, which is under the DINOv3 License without any doubt. The call is also
not pinned to a revision. The code has a separate backbone for the `-vith` variant. No report mentions this.

### R2.2 0E: DÜZELT

Round 1 corrections 1, 3, 4 and 5 are done. Correction 2 (rest pose) is done wrongly, and **Round 1 is partly to
blame**: it recommended NVIDIA's `export_soma_bvh` as a reference.

**The formula is correct algebra, but the wrong recipe for BVH.**
`R_out[j] = inv(R_orient[p]) * R_bp[j] * R_orient[j]` is exactly what SOMA does internally
(`apply_joint_orient_local`, SOMA 0.3.3) [V]. It works only if every offset is also turned into the parent's rest
frame. NVIDIA's code does that (`offsets[j] = soma_orient[p].inv().apply(world_offset)`) [V]. **0E never mentions it.**

Even then, a BVH cannot store the rest rotation. Blender builds the rest pose from the offsets alone, so it is not
a T-pose. This **is** issue [#17](https://github.com/NVlabs/GEM-X/issues/17): the exporter 0E cites was the current
version when the issue was filed, and the screenshot there shows a skeleton collapsed along one axis [V]. 0E says
the opposite, that *leaving out* the formula causes #17.

Test: a synthetic 23-joint T-pose skeleton with arbitrary joint orientations, 20 random frames, written as BVH and
imported into Blender 5.3.1 in background mode on the CPU [V]:

| BVH written with | Largest motion error | Largest rest pose error |
| --- | --- | --- |
| Formula, offsets in the parent's rest frame (NVIDIA) | 0.001 mm | **1,907 mm** |
| Formula, plain T-pose offsets | **1,886 mm** | 0.00 mm |
| **Raw SOMA rotations, plain T-pose offsets** | **0.0005 mm** | **0.00 mm** |

The sizes depend on the invented joint orientations. Which rows fail does not. The first row also shows that 0E's
test (joint positions below 1 mm) **passes with a wrong rest pose**. Retargeting in Blender would then fail.

#### Required corrections

1. **Section 1.4.2, BVH.** Replace the recipe:
   - `OFFSET[j] = x0[j] - x0[p]`, where `x0` are SOMA's joint positions in the zero pose (the T-pose) for this
     clip's identity and scale, in plain world axes;
   - rotation channels of joint `j` = `R_bp[j]` **unchanged** (`global_orient` for Hips, `body_pose` for the rest);
   - Hips position channels = `transl`.

   Remove the claim that raw rotations give twisted bones. That is true only with offsets in the parent's rest frame.
2. **Keep the formula for GLB only**, where a joint can store a rest rotation: rest rotation
   `inv(R_orient[p]) * R_orient[j]`, rest translation `inv(R_orient[p]) * (x0[j] - x0[p])`, animated rotation
   `R_out[j]`. FBX made from the BVH in Blender takes over the BVH's rest pose. **(Wrong, see R3.2.)**
3. **Issue #17.** Say that the cited `export_soma_bvh` is the exporter with this bug, not the fix.
4. **Section 1.6.** Add a rest pose test: after import into Blender, compare the armature's **rest** joint positions
   with `x0`, limit 1 mm. If rotations are compared too, multiply the BVH world rotation by `R_orient[j]` first.
5. Bring the Recommendation (line 261) and Risk 1 (line 274) into line with this.

VERDICT: DÜZELT. Following the text gives either wrong motion or the rest pose bug it claims to prevent.

#### Non-blocking notes

- The recipe assumes that SOMA's padded root has no rotation of its own. The real rig file was not downloaded, so
  the position test must confirm this.
- The camera part is correct. The two default focal lengths (`max(W, H)` and the diagonal) and the "no silent
  switch" rule match GEM-X's code and documentation [V].

### R2.3 0D: DÜZELT

Corrections 2 to 9 are done. Correction 1 is done in the GEM-X row, the summary, the quotes, the notice list and
the risks, but not everywhere.

#### Required corrections

1. **ViTPose weights row (line 86).** It still lists GEM-X's `vitpose.pth` under the NVIDIA Open Model License only,
   with copyleft "No". This contradicts line 70 and is the error Round 1 rejected. Remove `vitpose.pth` from this
   row and point to the GEM-X row.
2. **Add the DINOv3 License**, using R2.1:
   - a table row for DINOv3 (code and weights), with both published versions;
   - line 70 and Risk 1: replace "full text not separately read [U]" with the finding;
   - the SAM 3D Body code row: the `-dinov3` variant loads DINOv3 code under the DINOv3 License;
   - answer 4 (notice files): the third licence text and the "Built with DINOv3" line.
3. **Answer 2, automatic download.** The cell names only the NVIDIA licence for GEM-X. Name all three texts.

VERDICT: DÜZELT. The licence table and the notice list are what the repository will be built from, and both are
incomplete for the first-choice pose weights. No component changes and no decision changes.

#### Non-blocking notes

- Open question 5 still says that Blender 2.93 is installed. It is 5.3.1.
- The PyTorch row shows 2.16.0. Add that the project pins 2.15.0.

### R2.4 0B: ONAY

All seven corrections are in the text and match the sources. Rechecked: issue #32, the detector file (396,142,663
bytes), the ungated repositories, the ViPE third-party list and the state of issues #9, #10, #11 and #26 [V].

#### Non-blocking notes

- Add one line that points to 0D for the DINOv3 License, and mention the fallback's `torch.hub` call (R2.1).
- "Outputs appear only in the warranty disclaimer" repeats NVIDIA's wording, but is not exact. Section 5.b of the
  SAM License names outputs too. It ends the licence of someone who sues; it does not limit selling animations.

### R2.5 0C: ONAY

All five corrections are done. I built sections 4 and 5 on the CPU with OpenCV 4.14 and synthetic images [V]:

- **Trimap:** consistent. The examples (10, 20 and 36 px at 800 px height) are right, the values are only 0, 128
  and 255, the frame border and thin-actor rules work, and the band widens with speed.
- **Flicker, static shot:** the mean alpha change fell by 52 %, which meets the 30 % target, and the error against
  the true alpha also fell (0.029 to 0.019).
- **Invented numbers** are marked as starting values or [U] targets. The 8 px minimum is derived, not invented.

#### Non-blocking notes (settle these when the code is written)

- **Flow direction.** The text computes the flow from frame `t-1` to `t` and then uses `cv2.remap`. `remap` needs the
  opposite flow. With the flow simply added, the alpha error **rose** by half at 2 px per frame (0.030 to 0.045),
  while the flicker number improved. Compute it from `t` to `t-1`.
- **Moving-shot test.** `dtSSD` in the RVM evaluation needs a true alpha, which phone clips do not have. A measure
  without it can improve while the matte gets worse, as above. Add one synthetic clip with a known alpha and require
  that its error does not rise. Choose one number instead of "5-10 %" for the sharpness limit.
- **On moving fine detail** the starting values blurred more than that limit (21 to 29 % less edge energy on an
  extreme stripe pattern). Expect to tune `β` and `σ`.
- **Larger video.** The 8 px minimum is for 1920 px. Use `ceil(max(width, height) / 256)`, which is 15 for 4K.
- `cv2.erode` with its default border does not cut a strip at the frame edge, so that padding rule is harmless but
  not needed.

### R2.6 0A: ONAY

The fix for RTX 40 cards exists: commit `66ab0e2`. Checked without the GPU [V]:

- **Architecture rule** against `['sm_75','sm_80','sm_86','sm_90','sm_100','sm_120']`, the list this build reports:
  7.5, 8.0, 8.6, 9.0 and 12.0 match themselves, **8.9 matches `sm_86`**, and 6.1 and 7.0 are refused. This agrees with
  NVIDIA's rule and with PyTorch 2.15's own compatibility table.
- **Exit codes** 2, 3, 4, 6 and 7 behave as documented with a simulated torch. Code 5 was confirmed with the real
  torch 2.15 and the GPU hidden.
- **`requirements/torch.txt`** resolves to the 13 listed packages, and also together with GEM-X's main limits
  (`transformers`, `py-soma-x`, OpenCV, `onnxruntime`, `scipy`, `pillow`, `numpy`, `omegaconf`, `einops`) and
  `pygltflib`. Resolver run only, not installed.

#### Non-blocking note

- Some broken Windows installs raise `ImportError: DLL load failed while importing _C` instead of `OSError`. The
  script then says "torch is not installed" (code 2). Only `ModuleNotFoundError` for `torch` should give code 2.

### R2.7 Other results

- **Personal data:** no Windows user name, e-mail address or local user path in any tracked file on the five report
  branches or the audit branch [V].
- **Scope:** each branch adds only the files its task owns [V].
- **Corrections to Round 1:** the rest pose reference in section 7, item 2, and the architecture advice in section 3,
  item 5. Both are marked in place.

### R2.8 Not checked in Round 2

- The GPU part of `check_env.py` was not run again, by instruction. 0A reports a passing run.
- No model ran with real weights, and SOMA's real rig file was not used. The rest pose test is synthetic.
- The licence files inside Meta's gated Hugging Face repositories could not be read.
- Blender 4.5 LTS and 5.2 LTS, the plain `pip` route, Adobe's dataset agreement and real phone footage.
- Rejected candidates and the Unity and Unreal claims were not audited again.

---

## Round 1

Audit date: **2026-12-18**. Contract: [README.md](README.md).

Audited versions: 0A `2cfcf61`, 0B `c4e9b08`, 0C `30efc66`, 0D `e945de3`, 0E `49aafb9`.

Evidence marks follow the contract: **[V]** read at the primary source or measured by the auditor,
**[R]** secondary source, **[U]** unverified or inferred. "Interpretation" marks the auditor's
reading of a licence. Nothing here is legal advice.

---

## 1. Result in one page

| Report | Verdict | Main reason |
| --- | --- | --- |
| 0A environment | **DÜZELT** | Pins conflict with GEM-X, torch 2.16 breaks the fallback path, FFmpeg fallback cannot run GEM-X |
| 0B pose | **DÜZELT** | Licence of the two large GEM-X checkpoints is incomplete; MoGe-2 licence is wrong |
| 0C matte | **DÜZELT** | The memory plan does not work as written; trimap and flicker are not specified; ViTMatte data terms understated |
| 0D licences | **DÜZELT** | Same GEM-X error, plus EgoHand, ViTMatte and ViPE |
| 0E export, camera | **DÜZELT** | 23-joint skeleton does not fit the chosen model; Blender 4.2 LTS is out of support; "static camera" is ambiguous |

**The proposed stack survives.** No finding removes a component. The corrections change licence
disclosures, version pins and several build instructions.

Five things the user should know before choosing:

1. **GEM-X carries two licences, not one.** NVIDIA's maintainers state that `body_s240000.ckpt` and
   `vitpose.pth` were initialised from Meta's SAM 3D Body weights and that **both** the NVIDIA Open
   Model License and Meta's SAM License apply [V]
   ([GEM-X issue #32](https://github.com/NVlabs/GEM-X/issues/32#issuecomment-7117030270)).
   Commercial games stay allowed. Military and weapons uses, among others, do not.
2. **ViTMatte is the weakest licence link.** Its weights are tagged Apache-2.0, but they were trained
   on Adobe's matting dataset. Another project trained on that dataset says Adobe's agreement limits
   *trained models* to non-commercial use [R]. This needs a decision by the user.
3. **Pin torch 2.15.0, not 2.16.0.** The primary path worked on both in our tests. The fallback path
   works only on 2.15.
4. **FFmpeg is not needed at all.** OpenCV alone can decode phone video and feed GEM-X, if we call
   GEM-X's Python functions instead of its command line.
5. **GVHMR is correctly rejected.** The exclusion is quoted accurately.

---

## 2. How this was checked

- Shallow clones of GEM-X, SOMA-X, sam2, rf-detr, BiRefNet, ViTMatte, GVHMR, WHAM, ViPE,
  pyav-ffmpeg and imageio-ffmpeg were read. No code from these clones was executed.
- Licence texts, model cards, Hugging Face API records and PyPI metadata were fetched directly.
- Two throwaway virtual environments **outside** the repository held published PyPI wheels, one with
  torch 2.16.0+cu132 and one with 2.15.0+cu132. The shared `.venv` was not modified.
- Models were built with **random weights**. No model weights were downloaded. Memory use and speed
  do not depend on weight values, but output quality does, so **no quality claim is made here**.
- `check_env.py` was run in the shared `.venv`. A game was using about 9.5 GB of VRAM at the time.
- The final VRAM and timing numbers were taken on an idle RTX 5070 (1.1 GB used, 0 % load).

---

## 3. 0A: environment

### Confirmed

- `check_env.py` reproduces: exit code `0`, real matmul and convolution on the GPU in fp32, fp16 and
  bf16, the same error values as in the report [V].
- Exit codes `2` (no torch), `3` (CPU build, simulated) and `4` (no device) behave as documented [V].
- The `uv` command needs `--index-strategy unsafe-best-match`; without it resolution fails with the
  quoted error. With it, all 27 packages resolve [V].
- torch 2.16.0 was released `2026-12-17` and removed `torch.jit.script`, `trace`, `load`, `save`,
  `freeze` and more. `is_scripting`, `is_tracing`, `ignore`, `unused` and `ScriptModule` remain [V]
  ([release notes](https://github.com/pytorch/pytorch/releases/tag/v2.16.0), and tested).
- Python 3.12 is a good choice. All native GEM-X dependencies installed from wheels on 3.12 [V].

### Required corrections

1. **Make torch 2.15.0+cu132 the first choice.** What breaks on 2.16.0 [V unless marked]:

   | Component | On 2.16.0 |
   | --- | --- |
   | SAM 3D Body (pose fallback) | `mhr_head.py:114` calls `torch.jit.load` on `mhr_model.pt`. Breaks. |
   | GEM-X Hand Pose (optional) | `soma/hand/identity_model.py:283` calls `torch.jit.load`. Breaks. |
   | `facebookresearch/sam2` image predictor | `sam2/utils/transforms.py:30` calls `torch.jit.script`. Breaks. The video predictor does not use it. |
   | RF-DETR 1.13.2 | Plain `predict()` works. The TorchScript and CUDA-graph backends break; a fix exists but is unreleased. |
   | GEM-X body path | No `torch.jit` use found. Upstream validated torch 2.10 only, so 2.15 and 2.16 are both untested by NVIDIA. |
   | ViTMatte, DINOv3, SAM 2 video in `transformers` 5.3.0 | Work (random-weight forward pass or construction). |
   | BiRefNet | Uses only `torch.jit.ignore`, which remains. Static reading only [U]. |

   torch 2.15.0+cu132 with torchvision 0.29.2+cu132 was tested on this RTX 5070: `check_env.py` exits
   `0`, `sm_120` is present, all four attention backends pass, and `torchvision.ops.nms` works [V].
   There is no known cost to using 2.15.

2. **Fix the pins in `requirements/torch.txt`.** `pillow==13.0.0` conflicts with GEM-X, whose
   `setup.cfg` requires `pillow>=10,<13`. The resolver reports the set as unsatisfiable [V]. The
   `nvidia-*`, `cuda-toolkit` and `cuda-pathfinder` pins belong to the 2.16 packaging and must go.
   This set resolves and was tested:

   ```text
   torch==2.15.0+cu132          jinja2==3.1.6        setuptools==84.2.1
   torchvision==0.29.2+cu132    markupsafe==3.0.4    sympy==1.14.0
   filelock==4.6.2              mpmath==1.3.0        typing-extensions==4.16.0
   fsspec==2026.9.0             networkx==3.7        numpy==2.5.5
   pillow==12.3.0
   ```

   Also record the other GEM-X limits in section 2: `transformers==5.3.0`,
   `opencv-python-headless>=4.10,<5` (the report lists 5.1.0.95), `numpy<3`, `scipy<2`.

3. **Replace the video recommendation.** First choice PyAV is a GPL build (section 8, item 1). The
   stated fallback, a user-installed LGPL `ffmpeg`, **cannot run GEM-X**: its `normalize_video`
   hard-codes `-c:v libx264` ([video.py](https://github.com/NVlabs/GEM-X/blob/main/gem/inference/video.py))
   and LGPL builds omit libx264 [V]. Use the OpenCV route in section 9.

4. **Catch `OSError` around `import torch` in `check_env.py`.** A missing DLL is the typical broken
   install on Windows and raises `OSError`, not `ImportError`. Today that ends in a traceback and the
   undocumented exit code `1` [V, simulated]. Give it its own message and code.

5. **Check the GPU that is present, not only `sm_120`.** Other users will have RTX 30 or 40 cards. The
   constant makes the check fail for a working non-Blackwell build. Derive the required architecture
   from `get_device_properties` (major and minor).
   *(Corrected in Round 2: an exact match is wrong. RTX 40 cards are 8.9 and run the `sm_86` binaries. Accept the
   same major version with an equal or lower minor version.)*

VERDICT: DÜZELT. The pin file cannot be installed together with the chosen pose model, torch 2.16
disables the pose fallback, and neither video route fits the stack.

### Non-blocking notes

- `check_env.py` does not exercise torchvision although it is pinned. One `nms` call would cover it.
- The plain `pip` route is still untested, as the report says.
- The report contains local paths with the Windows user name (three lines). Remove them before
  publishing the repository.
- The Windows error archive on this machine lists GPU watchdog reports dated 9 and 10 December 2026
  [V]. They predate this project. If Phase 1 runs hang, look there first.

---

## 4. 0B: pose

### Confirmed

- GEM-X source code is Apache-2.0 with the listed per-file exceptions [V].
- **SMPL and SMPL-X files are not needed** for `motion-video --task body`. The only SMPL references
  are in benchmark preparation, behind the `benchmark` extra [V].
- No `torch.jit`, no `torch.compile`, no compiled extension and no Linux-only call was found in the
  inference path. Mesh rendering is Linux-only and is not needed [V].
- `nvidia/GEM-X` and `nvidia/SOMA-X` are not gated [V].
- Only camera **rotation** reaches the released Motion model. ViPE translation is ignored [V].
- **GVHMR.** The quote is exact: *"We do not currently license other commercial uses, including
  general-purpose motion capture services and animation production for entertainment."* [V]
  ([LICENSE](https://github.com/zju3dv/GVHMR/blob/main/LICENSE), commit `07baa88`, 2026-12-13). It
  grants no patent rights, and SMPL and SMPL-X must be licensed separately. The rejection is solid
  for a tool that others use for commercial games. Personal use without registration is allowed.
- **WHAM.** The code is MIT, but it cannot run without SMPL: `lib/models/smpl.py` subclasses
  `smplx.SMPL` and the setup script asks for SMPL and SMPLify accounts [V].

### GEM-X licence: what the texts say

NVIDIA Open Model License, 24 October 2025 [V]
([text](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)):

| Topic | Text |
| --- | --- |
| Commercial use | *"Models are commercially usable."* |
| Outputs | *"An output is not a Derivative Model."* / *"NVIDIA claims no ownership rights in outputs."* |
| Redistribution | Allowed with a copy of the agreement and the fixed "Notice" line |
| Duration | *"perpetual [...] revocable (as stated in Section 2.1)"* |
| Termination | Copyright or patent litigation against **any entity** over the model; bypassing a "Guardrail" without a similar one |
| Updates | NVIDIA may update it for legal reasons; the user must comply or stop |
| Other | Trustworthy AI terms apply; the user indemnifies NVIDIA; Delaware law |

The [Trustworthy AI terms](https://www.nvidia.com/en-us/agreements/trustworthy-ai/terms/) forbid unlawful
surveillance, unlawful biometric processing and harassment [V]. The GEM-X model card lists
*"character animation [...] for gaming and film applications"* as an intended use [V].

Models downloaded by the `motion-video --task body` path:

| File | Licence | Note |
| --- | --- | --- |
| `body_s240000.ckpt`, `vitpose.pth` | NVIDIA Open Model License **and** SAM License | Maintainer statement, issue #32 [V] |
| `motion_native77_e774_s292175.ckpt` | NVIDIA Open Model License | [V] |
| SOMA-X v0.3.3 rig (three files) | Apache-2.0 | Needed for `--postprocess` only [V] |
| `yolox_humanart.onnx` | **No licence stated**; Human-Art is for non-commercial purposes | Replaceable by configuration [V] |

**Training data.** The card names no datasets. It says all training data is *"owned by NVIDIA or
released under permissive licenses"* [V]. AMASS, BEDLAM and Human3.6M do not appear there. Two facts
qualify this:

- The card cites the GENMO paper, which lists AMASS, BEDLAM, Human3.6M and 3DPW
  ([arXiv 2505.01425](https://arxiv.org/abs/2505.01425)) [V]. That paper describes the earlier, separately
  licensed model. The card's data description differs, so this is not evidence against GEM-X.
- The SAM 3D Body weights used for initialisation were trained on 3DPW and InterHand2.6M, among others
  ([arXiv 2602.15989](https://arxiv.org/abs/2602.15989), Table 1) [V]. 0D lists 3DPW as non-commercial.
  The GEM-X card does not mention the initialisation.

*Interpretation:* GEM-X remains the best-documented commercial option found. It should be described
as "commercially licensed by NVIDIA and Meta", not as "clean provenance".

### Required corrections

1. **Weights licence.** State that both licences apply to `body_s240000.ckpt` and `vitpose.pth`, cite
   issue #32, and update the candidate table, the comparison table and the recommendation. Remove the
   implication that only EgoHand derives from SAM 3D Body. The SAM License adds: no military, weapons,
   nuclear or espionage use, no reverse engineering, redistribution only under the same licence, and
   terms that Meta may modify.
2. **MoGe-2 is not MIT for our purpose.** Its code is MIT. Its weights are **CC BY-NC-SA 4.0** [V]
   ([README](https://github.com/microsoft/MoGe#readme), HF tag `cc-by-nc-sa-4.0`). It must not be used
   as the field-of-view estimator in the SAM 3D Body fallback.
3. **`--camera-mode vipe` is not a commercial option as shipped.** GEM-X's default ViPE pipeline
   `pose_only_long` sets `keyframe_depth: moge2-l` [V]. ViPE also contains UniK3D code
   (CC BY-NC-SA 4.0) and Segment-and-Track-Anything code (**AGPL-3.0**) [V]
   ([THIRD_PARTY_LICENSES.md](https://github.com/nv-tlabs/vipe/blob/main/THIRD_PARTY_LICENSES.md)).
4. **Detector: close the open point.** Use Megvii's COCO-trained `yolox_x.onnx` (Apache-2.0). The GEM-X
   `YOLOXONNX` class decodes that output format, and only `detector.checkpoint` in the YAML changes
   [V, code and maintainer statement]. The file exists in YOLOX release `0.1.1rc0` (396 MB) [V].
5. **FFmpeg and length limit.** GEM-X needs a *GPL* FFmpeg because of `libx264`. `--duration` cannot
   exceed 60 seconds; it selects a window and does not lift the limit. Both restrictions live only in
   `normalize_video`. `build_body_conditions(frames, config)` accepts any frame sequence [V]. Longer
   clips through that function are untested.
6. **Torch.** Say that the SAM 3D Body fallback needs torch 2.15 or older.
7. **Known issues.** The report says no Windows or RTX 50 issues were found, but omits relevant public
   ones: [#17](https://github.com/NVlabs/GEM-X/issues/17) (exported BVH had a wrong rest pose),
   [#26](https://github.com/NVlabs/GEM-X/issues/26) (limb swapping), #11 (person partly out of frame),
   #9 and #10 (heels and legs on the floor). Several predate the October release.

VERDICT: DÜZELT. The licence statement for the first choice is incomplete and one fallback licence is
wrong. The ranking itself does not change.

### Non-blocking notes

- **VRAM risk is overstated.** The ViT-H/16+ backbone that both large models use peaked at 3.32 GiB in
  fp32 at batch 4 (256x256), about 35 ms per frame on the RTX 5070 [V, random weights, heads not
  included]. The models load one at a time, so 12 GB looks comfortable.
- The detector runs on the CPU by default, on every frame. This may dominate the run time [U].
- Copying `soma.geometry.transforms.rotvec_to_matrix` from SOMA 0.3.3 into our exporter would be a
  mistake. It returns non-rotations (determinants from 0.57 to 2.0) [V]; it was fixed in 0.3.6
  ([SOMA-X #23](https://github.com/NVlabs/SOMA-X/issues/23)). Neither SOMA 0.3.3 nor GEM-X calls it,
  so predictions are not affected [V].
- Do not let SOMA-X download its assets itself. `get_assets_dir` fetches the whole repository, which
  includes SMPL and MANO template meshes. Fetch the three needed files by name.

---

## 5. 0C: matte

### Confirmed

- Licences of code and weights [V]: RF-DETR N/S/M/L Apache-2.0 (other detection sizes are PML 1.0),
  SAM 2.1 Apache-2.0 and ungated, ViTMatte code MIT and weights tagged Apache-2.0, BiRefNet code and
  matting weights MIT.
- SA-V, the SAM 2 video dataset, is CC BY 4.0 [V].
- `SAM2_BUILD_CUDA=0` skips the compiled extension [V].
- BiRefNet's author argues that the dataset terms do not bind users of the weights, and says this is
  not legal advice [V].

### Required corrections

1. **The memory plan does not work as written.** The report says a temporary JPEG folder keeps memory
   low. In the official predictor `init_state()` reads the **whole** folder into one float32 tensor of
   1024x1024 frames. `async_loading_frames=True` caches every frame as well [V]
   ([misc.py](https://github.com/facebookresearch/sam2/blob/main/sam2/utils/misc.py)). That is 12.6 MB
   per frame: **11.3 GB for 900 frames, 22.6 GB for 1,800**. The target machine has 16 GB.

   A working design exists. The `Sam2VideoModel` in `transformers` 5.3.0 accepts one frame at a time.
   Removing each processed frame and keeping only the last 20 memory entries gave **bit-identical
   masks** to the unbounded run over 30 frames [V, random weights, CPU]. Pass `frame_idx` explicitly;
   otherwise frames are renumbered after removal and the result is wrong. This route also avoids the
   `sam2` package: the `sam2` project on PyPI is a third-party fork, not Meta's [V].

2. **Specify the trimap.** The text names erosion and dilation but gives no widths, scaling or
   validation, so it cannot be built or tested as is. Add at least:
   - the band width as a fraction of the actor's height, with separate inner and outer values;
   - a lower bound. SAM 2 predicts masks on a 256x256 grid, so one cell spans 7.5 pixels of a
     1920-pixel-wide frame. A band narrower than that cannot correct the mask edge;
   - a wider outer band for hair and for fast motion;
   - behaviour when the mask is empty or touches the frame border.

3. **Treat flicker as a requirement.** It is mentioned once, marked [U], without a method or a
   measure. State a method (for example smoothing alpha only inside the unknown band, guided by optical
   flow) and a pass criterion (for example the mean alpha change between frames in that band on a
   static shot).

4. **State the ViTMatte data terms clearly.** Upstream trained on the Adobe Image Matting Dataset, which
   is available only by request from Adobe [V]
   ([train.md](https://github.com/hustvl/ViTMatte/blob/main/docs/train.md)). The agreement text is not
   public and was not found. The IndexNet authors, who used the same dataset, write: *"As covered by
   the ADOBE IMAGE DATASET LICENSE AGREEMENT, the trained models included in this repository can only be
   used/distributed for non-commercial purposes"* [R]
   ([README](https://github.com/poppinace/indexnet_matting#readme)). The report calls ViTMatte "safe for
   commercial games". That overclaims. BiRefNet matting has a similar, openly discussed question.

5. **Correct three facts.**
   - SAM 2's last commit is `2024-12-15`, not `2026-05-30` [V]. The report used GitHub's `pushed_at`,
     which counts pushes to any branch. The project is stable but not active. Recheck the other dates
     taken this way; 0D gives older dates for RobustVideoMatting and MODNet too.
   - "72.1-75.1 mAP" for RF-DETR is AP50, and it covers S to L. Nano is 67.6. AP50:95 is 48.4 to 56.5 [V].
   - Say that the upstream SAM 2 *image* predictor fails on torch 2.16.

VERDICT: DÜZELT. Following the report would exhaust memory on clips of the target length, and the
central quality step is not specified. The model choice still holds.

### Non-blocking notes

- Measured on the idle RTX 5070 [V, random weights]:

  | Stage | Peak VRAM | Time per frame |
  | --- | --- | --- |
  | SAM 2.1 Base+, bf16, 1024 internal, bounded loop | 0.68 GiB | 55 ms |
  | ViTMatte-S, fp16, 1920x1088 | 2.42 GiB | 98 ms |
  | ViTMatte-S, fp16, 1088x1088 crop | 0.84 GiB | 50 ms |

  Cropping saves time but is not needed for memory.
- **RF-DETR may be unnecessary.** GEM-X already returns the tracked actor box for every frame. Using it
  as the SAM 2.1 prompt removes one dependency and guarantees that pose and matte follow the same
  person, which the report lists as its risk 6.
- OpenCV cannot write H.264 here without an extra Cisco DLL [V]. `mp4v`, MJPG, VP9 and lossless FFV1 work.
- One link points to a local file path with the Windows user name. Replace it.

---

## 6. 0D: licences

### Confirmed

- The PyAV, `imageio-ffmpeg`, GVHMR, SAM License, MoGe-2 and BiRefNet rows are correct [V].
- The proposed repository licence, Apache-2.0, fits the stack. GPL tools stay outside the process.
- Human-Art: the form grants use *"for non-commercial purposes"* [V], so the row can be raised from [R].

### Required corrections

1. **GEM-X weights row.** Add the SAM License for `body_s240000.ckpt` and `vitpose.pth` (section 4).
   Change the "copyleft" cell to "yes-like", as for SAM 3D Body. Remove GEM-X from the "clean-provenance"
   list and correct the executive summary. Add both licence texts to the download notice.
2. **GEM-X code row.** `ATTRIBUTIONS.md` lists OpenMDW-1.1, BSD-3-Clause and MIT parts and reproduces the
   SAM License [V]. The row says only Apache-2.0.
3. **EgoHand row.** The card says its backbone was *"initialized from SAM 3D Body"* [V]. 0B asked 0D to
   review this and 0D did not answer. By the reasoning NVIDIA gives in issue #32, the SAM License
   question applies here too. Change `yes` to `optional, user downloads it`.
4. **ViTMatte weights row.** Change `yes` to `optional, user downloads it`, quote the IndexNet statement
   and list it as a risk the user must accept.
5. **ViPE rows.** Add AGPL-3.0 (Segment-and-Track-Anything) and CC BY-NC-SA 4.0 (UniK3D) to the code row,
   and MoGe-2 to the weights row.
6. **NVIDIA licence note.** Termination is triggered by litigation against **any entity**, not only
   against NVIDIA [V].
7. **FFmpeg advice.** Add that an LGPL FFmpeg cannot satisfy GEM-X's command line. Point to section 9.
8. **PyAV evidence.** Cite the decisive file: [`patches/ffmpeg.patch`](https://github.com/PyAV-Org/pyav-ffmpeg/blob/main/patches/ffmpeg.patch)
   (section 8, item 1). The README alone does not explain the LGPL string that 0A measured.
9. **Align the pose fallback.** 0D proposes MediaPipe, which 0B rejected as unsuitable. Use 0B's choice
   and mention MediaPipe only as the option without custom licence terms.

VERDICT: DÜZELT. The licence table is what the user will rely on, and the rows for the first-choice pose
weights and the matting weights are incomplete.

### Non-blocking notes

- A SOMA-X maintainer confirmed that the released assets are Apache-2.0 and that GPL-3.0
  GarmentMeasurements code was used only to generate training shapes
  ([SOMA-X #24](https://github.com/NVlabs/SOMA-X/issues/24)) [V]. Worth citing.
- The Hugging Face repository `nvidia/GEM-X` contains an Apache-2.0 `LICENSE` file although the card names
  the NVIDIA licence. Maintainers confirmed that the weights are under the NVIDIA licence [V].
- The SOMA-X row says v0.3.0. GEM-X needs v0.3.3.

---

## 7. 0E: export and camera

### Confirmed, with new tests on the installed Blender 5.3.1

- The route BVH -> Blender subprocess -> FBX works headless. A 15-joint asymmetric test clip gave these
  maximum joint errors [V]: BVH import 0.0009 mm, GLB round trip 0.0011 mm, FBX round trip 0.0015 mm.
- `import_anim.bvh`, `export_scene.fbx`, `import_scene.fbx`, `wm.fbx_import` and the glTF operators exist
  in 5.3.1 [V].
- `facebook/map-anything-apache` is Apache-2.0 and ungated [V].
- Licence and toolchain facts for DROID-SLAM, DPVO, MASt3R-SLAM and MegaSaM match their sources where
  checked [V].

### Required corrections

1. **Skeleton.** GEM-X returns 77 named joints, including fingers. Reducing them to 23 in the main export
   discards the fingers and forces a retarget with composed rotations before anything can be checked.
   Make the **native SOMA skeleton the primary export** and the 23-joint skeleton an optional later
   profile for Unity and Unreal. Blender, the main target, does not need the reduction. Drop the rule
   against names such as `Spine1`: SOMA uses them under Apache-2.0.
2. **Rest pose.** SOMA rotations are relative to a T-pose with joint orientations. A BVH has no such
   concept, and an earlier GEM-X exporter got it wrong (issue #17). Add the conversion and a test that
   compares exported joint positions with the model's own forward kinematics. NVIDIA's earlier
   Apache-2.0 [`export_soma_bvh`](https://github.com/NVlabs/GEM-X/blob/32992550dba114c62243fb55e361311972dce8f9/scripts/demo/retarget_utils.py#L153)
   is a useful reference.
   *(Corrected in Round 2: this is the exporter that **has** the bug from issue #17. Do not copy it for BVH. See R2.2.)*
3. **Blender baseline.** Blender 4.2 LTS ended support in July 2026 [R]
   ([endoflife.date](https://endoflife.date/blender)); its last build, 4.2.23, is dated 21 July 2026 [V].
   Use **4.5 LTS or newer**, and test on 5.2 LTS and 5.3.
4. **Separate two meanings of "static camera".** Exporting a static camera is a sound MVP choice. Telling
   GEM-X the camera is static is correct **only for tripod shots**. On a handheld clip it makes camera
   movement look like actor movement. See section 10.
5. **Use one set of intrinsics.** The report suggests a default field of view of 28 to 35 mm equivalent.
   GEM-X assumes a focal length equal to the image diagonal, about 43 mm equivalent, when none is given
   [V]. The exported camera must use the same matrix as GEM-X, or the character will not line up with the
   video. A user option should set both.

VERDICT: DÜZELT. The proposed skeleton and Blender baseline do not match the chosen model and the current
Blender support window. The route and the licence analysis hold.

### Non-blocking notes

- Blender's FBX importers shift animation by one frame by default (`anim_offset=1.0`). The same test showed a
  27.7 mm error until this was set to `0` [V]. The automated test must set it.
- The FBX exporter bakes the scene range, so set `frame_start` and `frame_end` to the clip length [V].
- `Frame Time` with seven decimals imports as 30.00003 fps [V]. Write more digits.
- In the candidate table, add to ViPE the AGPL-3.0 part and the MoGe-2 default.

---

## 8. Contradictions and their resolution

| # | Contradiction | Resolution |
| --- | --- | --- |
| 1 | PyAV wheel: GPL (0D) or `LGPL version 3 or later` (0A) | **0D is right in effect.** The build patches FFmpeg's `configure` and moves `libx264` and `libx265` from the GPL list to the version-3 list [V]. FFmpeg then reports LGPL although the wheel ships both libraries. x264's header says GPL-2.0-or-later or commercial [V]. The measured string is real but proves nothing about x264. |
| 2 | Blender 4.2 LTS or newer (0E) | Out of support since July 2026. Use 4.5 LTS or newer. |
| 3 | 23 joints (0E) or 77 (0B) | Export the native 77 first. Offer the reduced skeleton later. |
| 4 | Camera deferred (0E) or supported (0B) | Both are right about different things: camera *export* can wait, camera *rotation as input to GEM-X* cannot. Section 10. |
| 5 | Python 3.13 wheels (0B, 0E) or 3.12 (0A) | **3.12.** All needed wheels exist, GEM-X's own guide uses it, and it also allows `numpy<2`. The `numpy<2` risks in 0C and 0E no longer apply. |
| 6 | GEM-X weights: NVIDIA licence only (0B, 0D) | Both incomplete. The SAM License applies as well. |
| 7 | MoGe-2: MIT (0B) or CC BY-NC-SA (0D) | **0D is right** for the weights. |
| 8 | Pose fallback: SAM 3D Body (0B) or MediaPipe (0D) | SAM 3D Body. MediaPipe has no joint rotations. |
| 9 | Detector: RF-DETR (0C), YOLOX-HumanArt (0B), YOLOX or RT-DETR with COCO (0D) | YOLOX-X COCO in GEM-X. Reuse its box for the matte. |
| 10 | Video: PyAV (0A), OpenCV or FFmpeg (0D), `ffmpeg` on PATH (0B) | OpenCV. Section 9. |
| 11 | SAM 2 last commit: 2026-05-30 (0C) or 2024-12-16 (0D) | 0D is right apart from the time zone. |
| 12 | torch 2.16 is fine (0A) while the fallback ships a TorchScript file (0B) | Incompatible. Pin 2.15. |
| 13 | OpenCV 5.1 (0A, 0D, 0E) or `<5` (GEM-X) | Use 4.14. It resolves with the whole stack [V]. |

---

## 9. FFmpeg route

**Recommendation: `opencv-python-headless` 4.x for all video input and output, GEM-X called as a Python
library, and no FFmpeg program.**

| Route | Runs GEM-X | Licence effect on an Apache-2.0 repository | Ease for users |
| --- | --- | --- | --- |
| **OpenCV + GEM-X Python functions** | Yes, by design | LGPL FFmpeg DLL inside the OpenCV wheel | **Nothing to install** |
| User installs a GPL FFmpeg | Yes, with the stock command line | Separate program, user-supplied | One `winget` command, PATH setup |
| User installs an LGPL FFmpeg | **No**, `libx264` is missing | Clean | Fails at run time |
| PyAV wheel | Only with our own code | GPL libraries in our process | Easy |
| `imageio-ffmpeg` wheel | Yes, if placed on PATH | Ships a GPLv3 program | Easy |

Tested with OpenCV 4.14 in the target Python version [V]:

- H.264 and 10-bit HEVC clips with a variable frame rate decode, and `CAP_PROP_POS_MSEC` returns the
  correct times. The reported average fps was misleading (25), so resample by time stamp.
- FFV1 writes and reads back with zero error.

Procedure: read with OpenCV, resample to 30 fps by time stamp, write a temporary FFV1 file, then call
GEM-X's `build_body_conditions` and `run_motion`. Keep the GPL FFmpeg as an optional extra for users who
want H.264 or ProRes.

A lossless 60-second 1080p file can take several gigabytes of temporary disk space [U]. MJPG is the smaller
alternative; it also worked, with a small loss.

Not tested: real phone files, rotation flags, HDR video, and GEM-X itself on this route.

*Interpretation:* a source repository that only lists PyAV as a dependency does not become GPL by itself.
The question becomes real when a program or installer containing it is distributed. Avoiding it is simpler.

---

## 10. Camera motion

**A static exported camera in the MVP is justified. A static camera assumption inside GEM-X is not,**
because the project accepts handheld video.

GEM-X already contains a rotation estimator, `--camera-mode background`. It uses OpenCV SIFT and a
homography, masks the actor, needs no weights and no compiled code, and is the default [V]. So:

- Tripod clip: `static`.
- Handheld or panning clip: `background`. It raises an error when the background is not trackable. Show
  that to the user; do not fall back to `static` silently.
- The estimated rotations are saved with the result. They can drive an experimental rotating camera in the
  export at no extra cost. 0E's separate OpenCV experiment would duplicate this.
- Translation remains unsolved. Walking shots will drift, because the model does not use it.

**Was the rejection of SLAM on Windows evidenced?** Partly.

- Evidenced [V]: DROID-SLAM, DPVO, MegaSaM, MASt3R-SLAM and ViPE need compiled CUDA code. This machine has
  neither MSVC nor `nvcc` (0A). MASt3R-SLAM sends Windows users to WSL and compiles only up to `sm_86`.
  DROID-SLAM asks for at least 11 GB.
- Assumed [U]: that they *cannot* be built on native Windows. Nobody tried. ViPE even lists `win32` in its
  `pyproject.toml`.

The conclusion holds anyway, because the licence findings on ViPE and MASt3R-SLAM and the compiler
requirement are enough to keep them out of an easy install. Write "not practical for our users", not
"impossible".

---

## 11. The proposed stack

| Part | Holds? | Remaining risk | Cheapest Phase 1 test |
| --- | --- | --- | --- |
| **Pose: GEM-X + SOMA-X** | **Yes**, with both licences disclosed | Quality on real phone clips; never run here on Windows | 10-second clip through `build_body_conditions`; record VRAM, time and foot sliding. Half a day |
| **Detector: YOLOX-X COCO** | **Yes** (replaces HumanArt) | Accuracy against HumanArt not benchmarked | Same clip, draw the boxes |
| **Pose fallback: SAM 3D Body + MHR** | **Yes, on torch 2.15 only** | Gated download; no temporal model; MoGe-2 must stay out | Do not build now. Keep the interface open |
| **Matte: RF-DETR** | Probably **not needed** | Extra dependency; could select another person | Prompt SAM 2.1 with the GEM-X box first |
| **Matte: SAM 2.1 Base+** | **Yes**, through `transformers` with a bounded loop | Mask quality on real clips | 60-second clip; watch RAM stay flat |
| **Matte: ViTMatte-S** | **Technically yes, legally open** | Adobe dataset terms; flicker; trimap width | Compare with BiRefNet and with plain SAM 2.1 plus a guided filter on one hair-heavy clip |
| **Matte fallback: BiRefNet** | **Yes** | Mixed training data; no actor lock; runs model code from the hub, so pin a revision | Part of the comparison above |
| **Export: own BVH writer** | **Yes**, with the 77-joint SOMA skeleton | Rest pose conversion | Export one clip, import into Blender 5.3, compare joint positions, target below 1 mm |
| **Export: GLB** | **Yes** | None found for Blender | Same test |
| **Export: FBX through Blender** | **Yes**, tested on 5.3.1 | User needs Blender; one-frame offset | Already passed on a synthetic clip; repeat with 77 joints |
| **Camera: static in the MVP** | **Yes for export**, use `background` as GEM-X input | Walking shots drift | One tripod clip and one panning clip, compare both modes |
| **Repository licence: Apache-2.0** | **Yes** | The Blender-side script should sit in its own GPL-compatible folder | None |
| **Python 3.12** | **Yes** | None found | None |
| **torch 2.16.0+cu132** | **No. Use 2.15.0+cu132** | GEM-X validated only on 2.10 | `check_env.py` already passes on 2.15 |

Dependency check: GEM-X's requirements, RF-DETR and pygltflib resolve together on Python 3.12 for Windows
with torch 2.15.0+cu132 [V, resolver run; not installed as one set].

---

## 12. Decisions for the user

1. **SAM License for GEM-X.** Is it acceptable that users of the tool may not apply it to military or
   weapons-related work? It does not affect ordinary commercial games.
2. **ViTMatte.** Accept the open question around Adobe's terms, ask Adobe or the ViTMatte authors, or start
   with another edge step? The refiner should be replaceable in any case.

---

## 13. Not checked

- No model was run with real weights, so there is no evidence here about quality, jitter, matte edges or
  hand accuracy.
- The Adobe dataset agreement, the Autodesk FBX SDK licence and the Blender licence page were not read at
  the source.
- The GitHub API rate limit was reached. Issue lists were read from web pages, so older issues may be missing.
- Not re-audited: candidates that were already rejected (except GVHMR and WHAM), the Unity and Unreal
  claims, and the Depth Anything 3 and VGGT rows.
- BiRefNet was checked by reading its code only.
- The plain `pip` installation route was not tested.
