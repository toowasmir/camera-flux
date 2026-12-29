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
| `POST /api/start` | `{id, start, duration, camera, fill, refiner, focal_mm, ai, request, accept_licences}`, or with `queue: true` (see below). Answer: the job |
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
span is a guess too. With legs covered on purpose (13 spans in 6 clips) the mean leg error was 18.1 cm for the input, 20.4 cm for the
chosen variant and 18.2 cm for the best of the variants: filling gives believable steps, not a better measurement. An earlier, smaller test (11 spans in 5 clips)
had shown a gain. So every version is kept and can be chosen later.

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

## Likeness to the video

`PoseResult.evidence` keeps what the picture showed: 2D keypoints and the path of the real camera. With a still camera that path is
the exported camera on every frame.

```python
# camera_flux/likeness.py  (no torch, no GPU)
@dataclass
class Likeness: total: float; error: np.ndarray; coverage: float; worst: list[tuple[int, int]]
    # total 0-100; error (T,) in percent of the actor's height, NaN where too little was seen;
    # coverage: share of the joint-frames that were seen; worst: clip frames that leave the video most, end exclusive
def project(motion: Motion, evidence: Evidence, intrinsics: np.ndarray) -> np.ndarray      # (T, J, 2) clip pixels
def measure(motion: Motion, evidence: Evidence, intrinsics: np.ndarray, span=None) -> Likeness
```

Joints that were not seen do not count, and the result says how much was seen. A high score is no proof of depth: one camera cannot see it.

## Correcting itself

```python
# camera_flux/refine/
@dataclass
class RefineResult: motion: Motion; before: Likeness; after: Likeness; rounds: int
def refine(motion: Motion, evidence: Evidence, intrinsics: np.ndarray, *, rounds: int = 4) -> RefineResult
```

It runs before the filling. Each round compares the motion with the evidence, finds where it leaves the video, corrects root and joints there,
keeps planted feet still and on the floor, and looks again. A round is kept only when the likeness rises and
`quality.measure` does not get worse by more than one point; otherwise the motion of the round before stays. A stretch that clearly
leaves the video more than before goes back to the input. What was seen wins over the floor: unseen feet never lift a seen body. Where nothing
was seen for more than about half a second nothing is corrected; shorter gaps take the correction of their neighbours, so a very fast turn inside such a gap can get
some centimetres worse. Bone lengths, fingers and the timeline are never changed.

## Projects: versions, making a part again, edits

Every run leaves a hidden folder `.project` in its output folder, so that a result can be changed later without reading the video again.

```python
# camera_flux/fill/__init__.py
@dataclass
class Version: rotations: np.ndarray; root_positions: np.ndarray; score: float; kind: Literal["read", "ai"]; seed: int  # frames of the span only
@dataclass
class SpanVersions: start: int; end: int; versions: list[Version]; chosen: int   # versions[0] is always the motion as it was read
def make_versions(motion, confidence, weights_dir, *, spans=None, whole_body=False, contacts=(), seed=0, variants=8, keep=4) -> list[SpanVersions]
    # spans None: the hidden ones. Given: these clip frames are made again, also where the legs were seen.
    # keep: the best AI versions that also differ visibly from each other.
def fill_hidden(...)  # unchanged for its callers; built on make_versions

# camera_flux/project.py
class Project: folder; clip facts; pose: PoseResult (after refine); layers: list[SpanVersions]; edits: list[Edit]
    def motion(self) -> Motion      # pose.motion with the chosen version of every layer
    def edited(self) -> Motion | None
    def save(self) / load(folder)   # atomic, checked, "format": 1; a damaged or newer file is a CameraFluxError
def redo(project, start, end, weights_dir, *, whole_body=False, seed=None) -> SpanVersions
def export(project, blender: Path | None) -> list[Path]   # motion.*, motion_edited.*, preview.json
```

- Layers never overlap. A part made again that touches a layer is widened to cover it and replaces it.
- Command: `python -m camera_flux.project <output folder> show | choose LAYER VERSION | redo START END [--whole-body] | edits FILE | export`,
  times in seconds, with `--progress-json` like the main program.
- The files hold numbers and settings only: no picture, no absolute path, no key. Loading never runs code (`allow_pickle=False`).

### The pipeline and the window

`main.py` runs refine (`--no-refine` leaves it out), then `make_versions` (not with `--no-fill`), and saves the project before the matte starts.
A failure in refine, versions or project is a warning, never the end of the run. `done` gains `likeness` (`{total, coverage}` or null).
`main.py` also takes several videos; they run one after the other, each into its own folder, and one failure does not stop the rest.
`-o` is then the parent folder. With `--progress-json` every line gains `"video": n` when there is more than one. `--ai` works with one video only.

| Request | Meaning |
| --- | --- |
| `GET /api/results` | Finished results directly inside `output/`, newest first: `[{id, name, created, frames, fps, seconds, editable}]`. `id` is the folder name and is only accepted if it is in this list. `editable`: has a readable `.project` |
| `POST /api/result` | `{id}` opens an older result as if it had just finished: answer is the job |
| `GET /api/project` | Of the current result: `{fps, frames, layers: [{start, end, chosen, versions: [{kind, score}]}], edits, likeness: {total, coverage, error, worst}, quality}` in frames; `error` has at most 600 values, null where nothing was seen. 404 if it has no project |
| `POST /api/project/choose` | `{layer, version}` |
| `POST /api/project/redo` | `{start, end, whole_body}` in frames |
| `POST /api/project/edits` | `{edits: [...]}`, the whole list, frames of the motion before the changes, in the form of `plan.json`; an empty list removes the changes |
| `GET /api/edited.json` | The edited motion in the form of `preview.json`; 404 without changes |
| `POST /api/queue/remove` | `{id}` takes a waiting video out |

- The three changes run `python -m camera_flux.project` as a child process. They are a job with `kind: "change"` (a normal run has `kind: "make"`), can be cancelled, and leave the
  old result untouched when they fail. After `done` the page loads the preview and the project again. The key "revision" in the job rises with every change.
- `POST /api/start` while a job runs puts the video in the queue (`state.queue = [{id, name}]`, at most 50) with its own settings. The next one starts when a job has ended in any way
  except Cancel, which also stops the queue from going on until the user starts it (`POST /api/start` with `{"resume": true}`). Finished ones are found in the results. A queued
  video cannot use an AI, because nobody may be there to agree. Licences must have been accepted before.
- `project.export` also writes `.preview/edited.json` while there are changes.
- `created` is in seconds since 1970. A `change` job carries the fields of the result it belongs to (frames, files, warnings, quality, ...) in every state, also after
  a failure or Cancel, and `GET /api/project` and the preview then still give the old result. `state.video` belongs to the current job; it is null for an opened older result.
- `state.queue_failed = [{name, error}]`: queued videos that failed since the user last started something, so that the page can tell.
- `PUT /api/video` works while a job runs and does not disturb it.
- `POST /api/start` with `{"queue": true, id, start, duration}` only ever waits in the queue: it takes all other settings from the last normal start, never uses an AI, and does not
  start a queue that Cancel has stopped. If nothing runs and the queue is not stopped, its turn comes at once. Only a start without `queue`, or `resume`, is a start by the user.
- A waiting video starts only after the page had the chance to see how the job before it ended: its end stays in `state.last = {kind, state, error, name}` until the user starts something.
- New static files: `studio.js` (changing a result), `library.js` (earlier results and the queue).

## Installing, updating and the program window

- `install.bat` (double click, no administrator, no Git, no Python needed): checks Windows, GPU, driver and disk, fetches a pinned `uv` into `.tools/`
  (SHA-256 checked), makes `.venv`, installs the pinned requirements, runs `scripts/check_env.py`, and offers a desktop shortcut.
  It can be started again after a stop, and never touches anything outside the project folder, except uv's Python and cache and the shortcut.
- `update.bat` brings a newer version only when the user starts it. Nothing looks for updates by itself.
  The download is trusted because it comes from GitHub over HTTPS: there is no signature. Program files that the user changed
  are copied to `kept-changes/` first (`scripts/shipped.txt` holds the hashes of the shipped files; written with
  `scripts/update.ps1 -WriteManifest`). An update that was stopped half way is taken back by the next start of any `.bat` file.
- The window is a program window of its own (pywebview with the WebView2 that Windows 11 has), with name and icon. If that does not
  start, the Edge application window or the default browser is used, as before. The server and its rules stay the same.

## Blender add-on

`blender/addon/camera_flux/` (packed as a zip by `scripts/build_addon.py`) works without the camera-flux environment for finished results: import a result folder (skeleton, camera,
the video behind it, the mask), and put the motion on the selected armature with the code of `blender/retarget.py`. With the path of a camera-flux folder in its
settings it can also start `main.py` for a video in the background and import the result. It never blocks Blender and sends nothing.

## Scene and moving camera (0.5)

Milestone 0.5 adds **moving camera export**, **reconstructed scene geometry** (`floor`, `fence`, `wall`, `step`, `prop`), and **real surface contacts** in `refine` and `quality`, without any new model weights or licences.

### Moving camera (`types.Camera`, `camera.json`, `motion.fbx`, Blender add-on, preview)

- `Camera` keeps `rotation (3, 3)` and `position (3,)` (frame 0 / representative pose) and adds optional per-frame `rotations (T, 3, 3)` and `positions (T, 3)` (`None` when static). `Camera.is_moving` is True when both are set.
- `pose.estimate_motion` populates `Camera.rotations` and `Camera.positions` from the measured camera path when the camera moved (the same frames stored in `Evidence`), and no longer warns that the exported camera is static.
- `camera.json` stays backward-compatible with schema 1: `intrinsics`, `rotation`, `position`, `fps`, `image_size`, plus:
  - `"moving": bool`
  - When `"moving"` is true: `"rotations"` (`T x 3 x 3`) and `"positions"` (`T x 3`) in world metres / OpenCV `world_from_camera`.
- `export.write_fbx` / `blender/export_fbx.py`: when `camera.is_moving`, keyframes `Camera` `location` and `rotation_quaternion` (with shortest-path sign continuity so rotations never flip) on frames `0..F-1` (matching the shifted armature action, landing on frames `1..F` under default Blender import). Frame `-1` holds frame 0's camera pose.
- `blender/addon/camera_flux/importer.py`: when `camera.json` has `"moving": true` and valid `rotations`/`positions`, keyframes the imported camera on frames `1..F` (quaternion shortest-path).
- `preview.py` / `figure.js`: when `camera.is_moving`, `preview.json`'s `camera` object also carries `Rs` (list of `T` 3x3 matrices, rounded to 4 decimals) and `ts` (list of `T` 3-vectors, rounded to 3 decimals) so the overlay tracks moving-camera videos frame by frame.

### Scene geometry and real contacts (`camera_flux/scene/`)

Shared types in `camera_flux/types.py`:
- `Surface(id, kind, center, normal, size, rotation, confidence)` where `kind` is one of `"floor" | "fence" | "wall" | "step" | "prop"`.
- `SceneContact(joint, start, end, surface_id, point, normal, source)` where `joint` is `"LeftHand" | "RightHand" | "LeftFoot" | "RightFoot"`, `start..end` are clip frames (end exclusive), and `source` is `"auto" | "ai" | "manual"`.
- `Scene(surfaces, contacts)`: always includes `"floor"` at `y = 0` when detected from a motion.

Functions in `camera_flux/scene/`:

```python
# camera_flux/scene/__init__.py
def detect_scene(motion: Motion, evidence: Evidence | None = None, intrinsics: np.ndarray | None = None, *,
                 ai_contacts: Sequence[Contact] = ()) -> Scene
    # Detects stationary hand/foot contacts from motion + optional 2D evidence + optional AI contacts,
    # classifies them into floor, fence, wall, step, and prop surfaces in world metres.
    # Plain floor motions (e.g. dance on flat floor) emit only the floor surface and floor contacts.

def write_scene_json(scene: Scene, path: Path) -> None     # atomic, schema_version 1
def read_scene_json(path: Path) -> Scene                   # strict validation -> CameraFluxError on damage
def scene_contact_error(motion: Motion, scene: Scene) -> dict[str, float]
    # Honest contact diagnostics in cm: mean/max surface gap and slide across non-floor (and all) contacts.
```

### Real contacts in `refine` and `quality`

- `refine.refine(motion, evidence, intrinsics, *, rounds: int = 4, scene: Scene | None = None) -> RefineResult`:
  - When `scene` is provided, non-floor `SceneContact` spans lock the contacting joint (`LeftHand`/`RightHand`/`LeftFoot`/`RightFoot`, plus `ToeBase` for feet) to the contact `point` and surface plane during `[start, end)` with zero-slide penalty and surface non-penetration, while elevated foot contacts (`step`/`wall`) are NOT pulled down to `y = 0`.
  - When `scene` is `None`, behavior is identical to 0.4.0.
- `quality.measure(motion, span=None, *, scene: Scene | None = None) -> Quality`:
  - When `scene` is `None`, behavior is identical to 0.4.0.
  - When `scene` is provided, frames where a foot rests on a detected `step` or `wall` surface measure floating relative to that support surface's top height instead of penalizing standing on an elevated surface as floating above `y = 0`.

### Output files, CLI, Project, and Blender add-on

- Output folder gains `scene.json` (listed in `OUTPUT_FILENAMES`).
- CLI gains `--no-scene` (skip scene detection / use floor-only refine) and `--scene FILE` (use a user-provided `scene.json`).
- `project.py` saves and loads moving `Camera` and optional `Scene` in `.project` (backward-compatible with format 1 projects that lack them).
- `preview.py` / `figure.js` include compact `scene` surfaces in `preview.json` and draw detected non-floor surfaces (fence, wall, step, prop) in the 3D orbit view as subtle studio wireframes.
- `blender/addon/camera_flux/` reads `scene.json` if present and imports clean named proxy meshes (`Scene_Floor`, `Scene_Fence_*`, `Scene_Wall_*`, `Scene_Step_*`, `Scene_Prop_*`) into a `Scene` sub-collection with semi-transparent viewport display.

## Director, game-ready motion, presets, and MCP (0.6)

Milestone 0.6 turns `camera-flux` into a video-first, game-ready animation studio controlled either from the desktop window/CLI or by the user's own AI over a local stdio **MCP** server — with zero new heavy model weights or licences.

### Extended edits and clip composition (`camera_flux/edit.py`, `camera_flux/motion_ops.py`, `camera_flux/understand/plan.py`)

`Edit` union gains three deterministic CPU edit types alongside `Trim`, `Speed`, `Mirror`, `JumpHeight`, `SoftLanding`:

```python
@dataclass(frozen=True)
class Loop:
    blend_frames: int | None = None   # None = auto (~0.25s, clamped to [4, T // 3])

@dataclass(frozen=True)
class InPlace:
    axes: Literal["xz", "z", "xyz"] = "xz"  # default removes horizontal root travel, keeps vertical bounce

@dataclass(frozen=True)
class Style:
    energy: float = 1.0       # [0.5, 1.5] scales pose motion around mean/rest posture
    lean: float = 0.0         # [-0.4, 0.4] rad forward/back spine pitch
    arm_spread: float = 0.0   # [-0.4, 0.4] rad shoulder/arm abduction
    head_pitch: float = 0.0   # [-0.4, 0.4] rad neck/head pitch
```

Execution order in `apply_edits`: `JumpHeight` → `SoftLanding` → `Style` → `Mirror` → `Speed`/`Trim` → `InPlace` → `Loop` (so trimming/retiming happens on input-frame indices, and loop closure seals the final trimmed/retimed boundaries cleanly). Neutral `Style(1.0, 0.0, 0.0, 0.0)` is an exact no-op. All three are serialized in `plan.json` and `.project` via `plan_to_dict`/`plan_from_dict` (`type`: `"loop"`, `"in_place"`, `"style"`).

`camera_flux/motion_ops.py`:

```python
def loop_seam_error(motion: Motion) -> dict[str, float]
    # {"joint_gap_mean_cm", "joint_gap_max_cm", "root_y_gap_cm", "rot_gap_max_deg"} between last and first frame.

def extend_motion(motion: Motion, *, before_s: float = 0.0, after_s: float = 0.0,
                  weights_dir: Path | None = None, seed: int = 0) -> Motion
    # Extends start/end by up to 8.0 s each. Uses Kimodo keyframe conditioning when weights_dir has Kimodo weights,
    # otherwise falls back to smooth CPU damped continuation (keeping floor y = 0).

def join_motions(motions: Sequence[Motion], *, transition_s: float = 0.35, align_heading: bool = True,
                 weights_dir: Path | None = None, seed: int = 0) -> Motion
    # Joins >= 2 motions (resampling later clips to motions[0].fps, validating matching skeletons).
    # Aligns each clip's start root XZ (and horizontal yaw when align_heading=True) to the previous clip's end,
    # bridging with Kimodo when weights exist or C2-smooth SLERP + Hermite root on CPU.
```

### Character-first retarget and engine export presets (`camera_flux/retarget.py`, `blender/retarget.py`)

```python
ExportPreset = Literal["blender", "unity", "unreal"]

def apply_to_character(motion_bvh: Path, character: Path, out: Path, blender: Path, *,
                       bone_map: Path | None = None, with_mesh: bool = True,
                       keep_heading: bool = False, preset: ExportPreset = "blender",
                       in_place: bool = False) -> RetargetReport
```

- `preset="blender"` (default): identical to 0.5.0.
- `preset="unity"`: Unity Humanoid-compatible FBX (`apply_scale_options="FBX_SCALE_ALL"`, `bake_space_transform=True`, `axis_forward="-Z"`, `axis_up="Y"`, `add_leaf_bones=False`).
- `preset="unreal"`: Unreal Mannequin/IK Rig-compatible FBX (`axis_forward="-Y"`, `axis_up="Z"`, `primary_bone_axis="Y"`, `secondary_bone_axis="X"`, `mesh_smooth_type="FACE"`, `armature_nodetype="NULL"`, `add_leaf_bones=False`).
- `in_place=True`: removes horizontal root travel during retargeting while keeping vertical Y bounce and facing rotation.
- CLI (`python -m camera_flux.retarget`) gains `--preset blender|unity|unreal` and `--in-place`.
- `RetargetReport` gains `preset: str = "blender"` and `in_place: bool = False`.

### Local stdio MCP server (`camera_flux/mcp/`)

`python -m camera_flux.mcp [--output DIR] [--weights DIR] [--blender PATH] [--no-images] [--allow-root DIR ...]` serves standard JSON-RPC 2.0 MCP (`2025-03-26` / `2024-11-05`) over stdio with Python standard library only (zero new packages, zero network ports).
`python -m camera_flux.mcp --print-config` prints a ready-to-paste MCP client configuration snippet.

- **Security:** no shell execution, no network calls, path traversal rejected, all outputs confined inside `output_root`, input video/character files never overwritten, `--allow-root` optionally restricts input file reads, `--no-images` disables returning preview JPEG bytes.
- **GPU lock & async jobs:** heavy operations (`start_extract`, `apply_to_character`, `compose_motions`) run as managed background jobs with unique `job_id`, strictly 1 active GPU job at a time, and clean subprocess cancellation via `cancel_job`.
- **Tools:** `list_results`, `inspect_video`, `start_extract`, `job_status`, `cancel_job`, `inspect_result`, `get_preview_sheets`, `edit_motion`, `undo_edit`, `choose_version`, `compose_motions`, `apply_to_character`.

### Project undo, CLI shortcuts, and Studio UI (6D)

- `Project` adds `undo_stack: list[list[Edit]]` (persisted in `project.json`, max 20 entries, backward-compatible with format-1 projects lacking it) and `undo_edits(project) -> bool`; `python -m camera_flux.project <folder> undo` restores the prior edit state and re-exports.
- `main.py` gains `--character FILE`, `--preset blender|unity|unreal`, `--loop`, `--in-place` for one-command video-to-game-character output.
- Desktop Studio UI adds Loop, In-Place, Style (energy/lean), Undo, and character Export Preset (`Blender`/`Unity`/`Unreal`) + In-Place controls in EN and TR.

## Polishing, guided motion, showcase, and optional depth scene (0.6.1)

Four additive capabilities built cleanly on 0.6.0, preserving offline-by-default privacy and existing approved licences (`Apache-2.0`, `NVIDIA Open Model License`, `MIT`/`CC0` for optional dev/asset helpers):

### 6E — Adaptive motion smoothing (`Smooth`) and FBX keyframe reduction (`simplify`)

- `camera_flux/edit.py` adds a deterministic CPU edit type to the `Edit` union:
  ```python
  @dataclass(frozen=True)
  class Smooth:
      amount: float = 0.5             # [0.0, 1.0]; 0.0 is an exact no-op
      preserve_contacts: bool = True  # keep grounded soles planted and never sink below y = 0
  ```
- Execution order in `apply_edits`: `JumpHeight` → `SoftLanding` → `Style` → `Smooth` → `Mirror` → `Speed`/`Trim` → `InPlace` → `Loop`.
- Adaptive per-bone geodesic low-pass filtering in `so(3)` suppresses micro-jitter and single-frame spikes (`pop_deg_s2`, `jerk_m_s3`) while reducing smoothing weight on fast intentional rotations/arcs; `preserve_contacts=True` prevents floating or sinking on originally grounded frames.
- Serialized in `camera_flux/understand/plan.py` as `{"type": "smooth", "amount": 0.5, "preserve_contacts": true}` (`amount` defaults to `0.5`, `preserve_contacts` defaults to `True`).
- Optional FBX keyframe reduction `simplify: float = 0.0` (`[0.0, 1.0]`, default `0.0` = disabled/unchanged) in `camera_flux/export/blender_runner.py::write_fbx`, `blender/export_fbx.py`, `camera_flux/retarget.py::apply_to_character`, and `blender/retarget.py`: error-bounded Douglas-Peucker F-curve decimation keeping endpoints and setting `AUTO_CLAMPED` Bezier handles so baked FBX curves are clean and hand-editable in Blender. `RetargetReport` gains `simplify: float = 0.0`.

### 6F — Kimodo constrained motion editing (`guide_motion`)

- `camera_flux/motion_ops.py` adds:
  ```python
  def guide_motion(
      motion: Motion,
      *,
      pin_frames: Sequence[int] = (),
      effectors: dict[int, dict[str, Sequence[float]]] | None = None,
      waypoints: dict[int, Sequence[float]] | None = None,
      edit_span: tuple[int, int] | None = None,
      weights_dir: Path | None = None,
      seed: int = 0,
  ) -> Motion
  ```
- Supports full-body pose keyframes (`pin_frames`), end-effector 3D world targets (`LeftHand`, `RightHand`, `LeftFoot`, `RightFoot`), and 2D root XZ waypoints (`waypoints`) over the whole clip or `edit_span` (<= 8.0 s, C2-blended seamlessly at span edges).
- Uses the already-installed `Kimodo-SOMA-RP-v1.2` weights (`camera_flux/_vendor/kimodo/motion_rep.py` + `camera_flux/fill/_model.py`, adding 2D root waypoint conditioning) when weights + CUDA exist, with deterministic C2 CPU fallback (smooth root waypoint spline + damped limb/effector guidance + floor `y >= 0`) when absent. Zero new model weights or licences.

### 6G — Blender 5.3 PBR scene showcase and opt-in Poly Haven CC0 assets

- `camera_flux/scene/showcase.py` + `blender/scene_showcase.py`:
  ```python
  def fetch_polyhaven_assets(cache_dir: Path, *, preset: str = "rooftop",
                             allow_network: bool = False) -> dict[str, Path]

  def render_showcase(result_dir: Path, out_dir: Path, blender: Path, *,
                      character_fbx: Path | None = None,
                      style: Literal["studio", "rooftop", "outdoor"] = "studio",
                      frames: Sequence[int] | None = None,
                      render_video: bool = False,
                      assets_dir: Path | None = None,
                      fetch_assets: bool = False) -> dict
  ```
- Offline by default (`allow_network=False` / `fetch_assets=False`): builds a PBR-lit Blender 5.3 scene from `scene.json` (`floor`, `wall`, `step`, `fence`, `prop`) + `motion.fbx` or `character_fbx` using procedural PBR materials (or locally cached CC0 Poly Haven HDRI/PBR textures when present), writes `showcase.blend`, hero PNGs, contact sheet, and optional MP4.
- When `allow_network=True`, downloads only CC0 Poly Haven HDRI/PBR files over HTTPS with strict size/timeout caps and atomic caching into `cache_dir` alongside `assets_manifest.json`.

### 6H — Optional depth-based 3D scene geometry (`--depth-scene`, Apache-2.0)

- `camera_flux/scene/depth.py` + `camera_flux/scene/weights.json` (optional model manifest for `depth-anything/Depth-Anything-V2-Small-hf`, **Apache-2.0**, ~95 MB, loaded via already-installed `transformers.DepthAnythingForDepthEstimation` with `local_files_only=True` — zero new pip packages).
- Pure-CPU testable geometry helpers (`calibrate_metric_depth`, `backproject_background`, `extract_planes_ransac`, `merge_depth_surfaces`) + end-to-end `estimate_depth_surfaces(video_path, motion, camera, evidence, *, weights_dir, base_scene=None, sample_count=8) -> Scene`.
- Never downloaded or executed unless the user explicitly enables `--depth-scene` (and accepts the manifest licence or passes `--yes`).

### 6I — Integration across CLI, MCP, and Studio UI

- `main.py` gains `--smooth [0.5]`, `--simplify [0.0]`, and `--depth-scene`.
- `camera_flux/mcp/tools.py` supports `smooth` in `edit_motion`, `simplify` in `apply_to_character`, plus `guide_motion` and `render_showcase` tools (preserving GPU lock, path confinement, and offline-by-default rules).
- Desktop Studio UI adds a Smooth slider (EN/TR) alongside Loop, In-Place, and Style.
