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

## Graphical interface

`camera-flux.bat` starts `python -m camera_flux.ui`: a small web server for this PC only (Python
standard library, no new dependency) and a window that shows `camera_flux/ui/static/`. The
interface never runs models itself. It starts `main.py` as a child process, so the command line
stays the one place where the pipeline lives, and Cancel can always stop it.

The command line gives the interface two extras:

- `--progress-json`: standard output carries one JSON object per line and nothing else.
  `{"event": "stage", "stage": 0-4}` when a stage starts (0 = download, only if something is
  missing), `{"event": "progress", "stage": s, "done": n, "total": n}` at most four times a second
  (bytes for stage 0, frames for stage 4), `{"event": "warning", "text": ...}`,
  `{"event": "error", "text": ...}`, `{"event": "done", "files": [...], "frames": n}`.
- `--preview`: also writes `preview.mp4` and `preview.json` into the hidden folder `.preview` of
  the output folder. `preview.mp4` has the colour picture in the left half and the mask in the
  right half of every frame, at most 900 px high. `preview.json` is
  `{fps, names, parents, frames, camera: {K, R, t, size}}`: main joints only, `frames[i]` is a flat
  list of x, y, z in metres, and the camera follows `types.Camera` for a picture of `size` pixels.

| Request | Meaning |
| --- | --- |
| `GET /api/state` | `{setup, video, trim, job}`. `setup` lists missing models: `{name, licence, url, size, optional}`. Asked twice a second while a job runs |
| `PUT /api/video?name=` | Body is the file. Answer: `{id, name, width, height, fps, frames, duration}` |
| `POST /api/start` | `{id, start, duration, handheld, refiner, focal_mm, accept_licences}`. Answer: the job |
| `POST /api/cancel` | Stops the child process and everything it started |
| `POST /api/open` | `{"what": "folder"}` or `{"what": "blender"}` or `{"what": "character"}` |
| `PUT /api/character?name=` | Body is a character file. Puts the motion of the last finished job on it in the background (`retarget.apply_to_character`). Answer at once: the job with `character` = `{state: running/done/failed, name, file, error, warnings}`. The result `<character>_motion.fbx` is written beside the other results and listed in `files` with `character: true` |
| `GET /api/preview.mp4`, `GET /api/preview.json` | Preview of the last finished job. The video supports `Range` |

A job is `{state: running/done/failed/cancelled, stage, done, total, elapsed, seconds: [5 values or
null], frames, files: [{name, size}], warnings: [text], error: text, blender: bool}`. `elapsed` is
the time in the current stage, `seconds[i]` the length of finished stage i. Errors are
`{"error": text}` with a 4xx or 5xx status.

**Only this PC, only this window.** The server listens on 127.0.0.1 with a free port, checks the
`Host` header, and needs a random key that the start page turns into an `HttpOnly`,
`SameSite=Strict` cookie. One copy of the interface runs per folder; a second start opens the window of the
first one. The page asks `GET /api/state` at least once a minute while it is open, and the server ends
10 minutes after the last request if no job runs. No page from the internet can start a job, read a result or open a file.

## Apply to a character

`camera_flux/retarget.py` puts a finished motion on the user's own character. Blender does the
work in the background (`blender/retarget.py`); no model and no GPU is needed, so it can run
again at any time on an old result.

```python
def apply_to_character(motion_bvh: Path, character: Path, out: Path, blender: Path, *,
                       bone_map: Path | None = None, with_mesh: bool = True,
                       keep_heading: bool = False) -> RetargetReport
    # character: .fbx, .glb, .gltf, .vrm or .blend with one armature. out: .fbx with the character's own
    # bone names, rest pose and size, and the motion on frames 1..N of a default Blender import.
    # Raises CameraFluxError with the bones that could not be found; never guesses silently.
```

Command: `python -m camera_flux.retarget output/clip hero.fbx [-o out.fbx] [--bones map.json] [--no-mesh] [--keep-heading]`.

- **Bones** are recognised by name (Mixamo, Unreal mannequin, Unity / generic, VRM, Rigify deform bones) and
  checked by the hierarchy and by left and right. The map can be given as JSON: `{"Hips": "pelvis", ...}`.
- **Rotation**: the character is first brought from its own rest pose (A-pose or T-pose) to the direction of
  our T-pose; then every mapped bone gets the same change of world rotation as ours. Twist bones and bones
  that are not mapped keep their rest pose relative to their parent.
- **Heading**: the whole motion is turned around the vertical axis so that the character starts at its own origin and
  faces its own forward direction (that of its rest pose) in the first frame. `keep_heading=True` / `--keep-heading` leaves the direction of the video.
- **Position**: only the hips move. The path is scaled by the ratio of the leg lengths, and the floor stays at height 0.

## Camera movement

`estimate_motion(camera_mode="auto")` is the default. It measures the movement of the background
(the actor is masked out) and picks the static or the moving path itself; `"static"` and `"background"`
stay as explicit choices. All modes use one and the same root, contact and flight code, so a jump keeps its
height and the feet stay on the floor whether or not the camera moved. The exported camera is still one
static camera; when the real camera moved, a warning says that it does not match the picture. With a moving
camera the path over the floor comes only from the planted feet, so it can drift away from the video.
`PoseResult.confidence` holds how well each joint was seen.

## Filling hidden parts

`camera_flux/fill/` lets a motion model (NVIDIA Kimodo, SOMA skeleton) make the spans in which the
picture did not show the legs. Frames that were seen are never replaced: they are the keyframes.

```python
# camera_flux/fill/__init__.py
@dataclass
class Contact: joint: str; start: int; end: int; position: np.ndarray | None  # clip frames, world metres
@dataclass
class FillResult: motion: Motion; spans: list[tuple[int, int]]  # clip frames that were generated, end exclusive
def fill_hidden(motion: Motion, confidence: np.ndarray | None, weights_dir: Path, *,
                contacts: Sequence[Contact] = (), seed: int = 0, variants: int = 8) -> FillResult
    # Same timeline, skeleton and fingers as the input. No hidden span: returns the input unchanged and loads no model.
```

- The needed part of Kimodo lives in `camera_flux/_vendor/kimodo/` (Apache-2.0, pinned commit, changes noted).
  No text encoder, no C++ build. The empty text is a zero embedding, as in Kimodo itself.
- Weights: `weights/kimodo/` (NVIDIA Open Model License).
- Several variants are made and `camera_flux/quality.py` picks the best one.

Where the upper body was seen, the hips, spine, head and arms stay exactly as they were read; only the legs come from the
generated motion, reached with two-bone IK (`camera_flux/leg_ik.py`, shared with the soft landing). An arm is only changed to
reach a contact that was given for its hand. Where the upper body was not seen either, the whole body is generated.

Eight variants are made and the best-scored one is taken, unless it is more than 5 points below the input: the input in a hidden
span is a guess too. With legs covered on purpose (11 spans in 5 clips) the mean leg error fell from 19.8 to 16.5 cm.

## Quality score

`camera_flux/quality.py` measures a motion without a reference: floating and sinking feet, foot slide in
contact, limb pops, jitter. `python -m camera_flux.quality <folder or motion.bvh> [...] [--json]` prints it. It is the
gate for changes to the motion code: a change that makes the score of the test clips worse is not merged.

## Understanding the video and the request

`camera_flux/understand/` asks a vision model what happens in the video and what the user wants. It is
optional: without it every step above works, nothing is sent and no account is needed.

```python
# camera_flux/understand/__init__.py
@dataclass
class Plan: summary: str; contacts: list[Contact]; edits: list[Edit]; notes: list[str]
def make_sheets(clip: Clip, track: ActorTrack) -> list[bytes]          # JPEG picture sheets with frame numbers, made on this PC
def ask(sheets, motion: Motion, request: str, provider: Provider) -> Plan  # the only function that sends anything
def anchor(plan: Plan, motion: Motion) -> list[Contact]                # gives every contact its place in the world

# camera_flux/edit.py
def apply_edits(motion: Motion, edits: Sequence[Edit], weights_dir: Path | None) -> Motion
```

- **Edits are a closed list**: trim, speed (whole or a span), mirror, jump height, softer landing. A wish that is not in the
  list becomes a note for the user, never a silent guess. The answer of the model is data: it is
  checked against a strict schema and can only choose from this list; it never becomes code, a path or a command.
- **Providers**: `local` (an OpenAI-compatible server on this PC such as Ollama or LM Studio, loopback addresses only), `chatgpt` (the user's own
  ChatGPT plan through "Sign in with ChatGPT"), `openai`, `gemini` and `claude` (the user's own API key).
  Claude.ai login is not offered, because Anthropic does not allow it in other applications.
- **Consent**: before anything leaves the PC the user sees the provider and the exact pictures, and agrees for this video.
  Only the sheets, the request text and a few measured numbers are sent: no file name, path or sound.
- **Secrets** are encrypted for the Windows user (DPAPI), kept outside the repository, and never shown, logged or put on a command line.
- `mask.mp4`, `camera.json` and the preview keep the timeline of the video. An edited motion is written beside the
  original as `motion_edited.bvh` / `motion_edited.fbx`; the original files stay.

## Command line and window additions

`--camera auto|still|moving` (default auto; `--handheld` stays as an alias of `moving`), `--no-fill`, `--request "text"`,
`--ai local|chatgpt|openai|gemini|claude`, `--plan plan.json` (a plan made earlier; sends nothing). `plan.json` is written into the output folder.
Filling and editing belong to stage 2 and 3; the stage numbers of `--progress-json` do not change.

`--ai-url` gives the address of the `local` provider (this PC only); the window keeps it in `output/.local-ai`.
`--progress-json` gains the events `consent` (random `id`, provider and pictures; answered with `yes <id>` or `no <id>` on stdin,
so that an answer only ever counts for the pictures it belongs to), `understood`
(summary and notes) and `filled` (seconds made by the AI). `done` gains `edited_frames` and `quality`.
The plan is saved before `anchor` runs, because `anchor` drops contacts and adds notes.
The window server is split into `server` (routes), `_system` (processes), `_files`, `_ai` and `_character`.
`models.ensure_weights(..., fill=)` leaves out Kimodo with `--no-fill`.
