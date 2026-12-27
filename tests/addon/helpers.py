"""A small made-up result folder and a fake camera-flux folder."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from camera_flux.export import write_bvh
from camera_flux.types import Motion
from tests.export.helpers import rot_x, rot_y, rot_z

_JOINTS = (  # name, parent, rest position (+Y up, +X is the actor's left)
    ("Hips", None, (0, 1.0, 0)), ("Spine1", "Hips", (0, 1.15, 0)), ("Chest", "Spine1", (0, 1.35, 0)),
    ("Neck1", "Chest", (0, 1.5, 0)), ("Head", "Neck1", (0, 1.62, 0)), ("HeadEnd", "Head", (0, 1.8, 0)),
    ("LeftShoulder", "Chest", (0.05, 1.45, 0)), ("LeftArm", "LeftShoulder", (0.18, 1.45, 0)),
    ("LeftForeArm", "LeftArm", (0.46, 1.45, -0.01)), ("LeftHand", "LeftForeArm", (0.72, 1.45, 0)),
    ("RightShoulder", "Chest", (-0.05, 1.45, 0)), ("RightArm", "RightShoulder", (-0.18, 1.45, 0)),
    ("RightForeArm", "RightArm", (-0.46, 1.45, -0.01)), ("RightHand", "RightForeArm", (-0.72, 1.45, 0)),
    ("LeftLeg", "Hips", (0.1, 0.95, 0)), ("LeftShin", "LeftLeg", (0.1, 0.52, 0.01)),
    ("LeftFoot", "LeftShin", (0.1, 0.09, -0.01)), ("LeftToeBase", "LeftFoot", (0.1, 0.02, 0.12)),
    ("RightLeg", "Hips", (-0.1, 0.95, 0)), ("RightShin", "RightLeg", (-0.1, 0.52, 0.01)),
    ("RightFoot", "RightShin", (-0.1, 0.09, -0.01)), ("RightToeBase", "RightFoot", (-0.1, 0.02, 0.12)),
)
FPS, FRAMES, SIZE = 25.0, 8, (160, 120)


def make_motion() -> Motion:
    names = [n for n, _, _ in _JOINTS]
    rotations = np.tile(np.eye(3), (FRAMES, len(names), 1, 1))
    for t in range(FRAMES):
        for name, turn in (("Hips", rot_y(5 * t)), ("Spine1", rot_x(3 * t)), ("Head", rot_y(-4 * t)),
                           ("LeftArm", rot_z(-8 * t)), ("RightForeArm", rot_y(9 * t)), ("LeftLeg", rot_x(-7 * t)),
                           ("LeftShin", rot_x(10 * t))):
            rotations[t, names.index(name)] = turn
    return Motion(
        fps=FPS,
        joint_names=np.array(names),
        parents=np.array([-1 if p is None else names.index(p) for _, p, _ in _JOINTS]),
        rest_positions=np.array([xyz for _, _, xyz in _JOINTS], dtype=np.float64),
        rest_orientations=np.tile(np.eye(3), (len(names), 1, 1)),
        rotations=rotations,
        root_positions=np.array([[0.02 * t, 1.0, 0.0] for t in range(FRAMES)]),
    )


def write_video(path: Path, frames: list[np.ndarray], fourcc: str) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), FPS, SIZE)
    assert writer.isOpened()
    for frame in frames:
        writer.write(frame)
    writer.release()


def moving_camera_data(frames: int = FRAMES) -> dict:
    """A valid moving camera.json payload with ``frames`` poses (static fields hold frame 0)."""
    w, h = SIZE
    base = np.array([[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]])
    rotations = [rot_y(15.0 * i) @ base for i in range(frames)]
    positions = [np.array([0.05 * i, 1.0 + 0.01 * i, -4.0], dtype=np.float64) for i in range(frames)]
    return {
        "fps": FPS,
        "intrinsics": [[200.0, 0, w / 2], [0, 200.0, h / 2], [0, 0, 1]],
        "rotation": rotations[0].tolist(),
        "position": positions[0].tolist(),
        "moving": True,
        "rotations": [r.tolist() for r in rotations],
        "positions": [p.tolist() for p in positions],
    }


def scene_data() -> dict:
    """A valid scene.json payload covering all five surface kinds."""
    return {
        "schema_version": 1,
        "conventions": {
            "units": "metres",
            "up": [0, 1, 0],
            "handedness": "right-handed",
            "rotation": "world_from_local",
            "normal": "unit outward normal",
            "contact_frames": "clip frames, start inclusive, end exclusive",
        },
        "surfaces": [
            {"id": "floor", "kind": "floor", "center": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0],
             "size": [10.0, 0.1, 10.0], "rotation": np.eye(3).tolist(), "confidence": 1.0},
            {"id": "fence_1", "kind": "fence", "center": [0.0, 1.0, 2.0], "normal": [0.0, 0.0, -1.0],
             "size": [3.0, 2.0, 0.1], "rotation": np.eye(3).tolist(), "confidence": 0.9},
            {"id": "wall_1", "kind": "wall", "center": [2.0, 1.5, -1.0], "normal": [-1.0, 0.0, 0.0],
             "size": [0.1, 3.0, 4.0], "rotation": np.eye(3).tolist(), "confidence": 0.8},
            {"id": "step_1", "kind": "step", "center": [-1.0, 0.1, 0.5], "normal": [0.0, 1.0, 0.0],
             "size": [1.2, 0.2, 0.6], "rotation": np.eye(3).tolist(), "confidence": 0.85},
            {"id": "prop_1", "kind": "prop", "center": [1.0, 0.5, -0.5], "normal": [0.0, 1.0, 0.0],
             "size": [0.5, 1.0, 0.5], "rotation": rot_y(30.0).tolist(), "confidence": 0.75},
        ],
        "contacts": [
            {"joint": "LeftFoot", "start": 0, "end": 4, "surface_id": "floor",
             "point": [0.0, 0.0, 0.0], "normal": [0.0, 1.0, 0.0], "source": "auto"},
        ],
    }


def make_result(folder: Path, *, moving: bool = False, scene: bool = False) -> Path:
    """motion.bvh, camera.json (camera 4 m in front), mask.mp4: white in the left half of the picture."""
    folder.mkdir(parents=True, exist_ok=True)
    write_bvh(make_motion(), folder / "motion.bvh")
    w, h = SIZE
    if moving:
        camera = moving_camera_data()
    else:
        camera = {
            "fps": FPS,
            "intrinsics": [[200.0, 0, w / 2], [0, 200.0, h / 2], [0, 0, 1]],
            "rotation": [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],  # looks along +Z, picture upright
            "position": [0.0, 1.0, -4.0],
        }
    (folder / "camera.json").write_text(json.dumps(camera), encoding="utf-8")
    if scene:
        (folder / "scene.json").write_text(json.dumps(scene_data()), encoding="utf-8")
    mask = np.zeros((h, w, 3), np.uint8)
    mask[:, : w // 2] = 255
    write_video(folder / "mask.mp4", [mask] * FRAMES, "vp09")
    return folder


FAKE_MAIN = r'''
import json, os, shutil, subprocess, sys, time
from pathlib import Path

args = sys.argv[1:]
video, out = Path(args[0]), Path(args[args.index("-o") + 1])
mode = video.stem.split("_")[0]
def say(**event):
    print(json.dumps(event), flush=True)
say(event="stage", stage=2)
if mode == "licence":
    say(event="error", text="Re-run in a terminal or pass --yes to accept the licences.")
    sys.exit(1)
if mode == "crash":
    sys.exit("something broke")
if mode == "slow":  # leaves a grandchild behind that only the process tree kill can reach
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    Path("child.pid").write_text(str(child.pid))
    time.sleep(60)
say(event="progress", stage=2, done=1, total=2)
say(event="warning", text="fake warning")
shutil.copytree("result", out, dirs_exist_ok=True)
Path("args.json").write_text(json.dumps(args))
say(event="done", files=["motion.bvh"], frames=8)
'''


def make_fake_camera_flux(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "main.py").write_text(FAKE_MAIN, encoding="utf-8")
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(root / ".venv")], check=True)
    make_result(root / "result")
    return root
