"""The window with the real project module and its real command, on a small made-up result (no GPU, no Blender)."""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from camera_flux import preview, project
from camera_flux.export import write_bvh
from camera_flux.fill import SpanVersions, Version
from camera_flux.quality import read_bvh
from camera_flux.types import ActorTrack, Camera, Clip, Evidence, Motion, PoseResult

from window_fakes import Window

REPO = Path(__file__).resolve().parents[2]
NO_BLENDER = (
    "import sys, camera_flux.export as e; e.find_blender = lambda *a: None; "
    "from camera_flux.project import main; sys.exit(main())"
)
FRAMES = 30


def _motion() -> Motion:
    names = ["Hips", "Spine1", "Head", "LeftLeg", "LeftFoot", "RightLeg", "RightFoot",
             "LeftToeBase", "RightToeBase", "LeftToeEnd", "RightToeEnd"]
    rest = np.array([[0, 1, 0], [0, 1.3, 0], [0, 1.6, 0], [0.1, 0.9, 0], [0.1, 0.05, 0],
                     [-0.1, 0.9, 0], [-0.1, 0.05, 0],
                     [0.1, 0.02, 0.12], [-0.1, 0.02, 0.12],
                     [0.1, 0.0, 0.18], [-0.1, 0.0, 0.18]], dtype=float)
    identity = np.tile(np.eye(3), (len(names), 1, 1))
    root = np.tile([0.0, 1.0, 0.0], (FRAMES, 1))
    return Motion(25.0, np.array(names), np.array([-1, 0, 1, 0, 3, 0, 5, 4, 6, 7, 8]), rest, identity,
                  np.tile(identity, (FRAMES, 1, 1, 1)), root)


def make_real_result(root: Path, name: str = "clip") -> Path:
    folder = root / name
    motion = _motion()
    camera = Camera(np.array([[500.0, 0, 320], [0, 500, 180], [0, 0, 1]]), np.diag([1.0, -1, -1]),
                    np.array([0.0, 1, 4]))
    keypoints = np.tile([320.0, 180.0, 1.0], (FRAMES, len(motion.joint_names), 1))
    evidence = Evidence(keypoints, np.tile(camera.rotation, (FRAMES, 1, 1)), np.tile(camera.position, (FRAMES, 1)))
    track = ActorTrack(np.tile([1.0, 1, 9, 9], (FRAMES, 1)), np.ones(FRAMES, bool))
    clip = Clip(folder / "work.avi", 640, 360, 25.0, FRAMES, folder / "video.mp4", 640, 360)
    raised = motion.root_positions[5:15] + [0.0, 0.5, 0.0]
    layer = SpanVersions(5, 15, [
        Version(motion.rotations[5:15], motion.root_positions[5:15], 40.0, "read", 0),
        Version(motion.rotations[5:15], raised, 60.0, "ai", 0),
    ], 1)
    made = project.create(folder, clip, PoseResult(motion, track, camera, None, evidence), layers=[layer])
    made.save()
    write_bvh(made.motion(), folder / "motion.bvh")
    preview.write_preview_json(made.motion(), camera, clip, folder / ".preview" / "preview.json")
    return folder


@pytest.fixture
def window(tmp_path):
    (tmp_path / "blender.exe").write_bytes(b"")

    def change(folder, args):
        return [sys.executable, "-c", NO_BLENDER, str(folder), *args, "--progress-json"]

    w = Window(tmp_path, change_cmd_builder=change, blender_finder=lambda: tmp_path / "blender.exe")
    w.state.repo_root = REPO  # the child imports camera_flux from here
    yield w
    w.close()


def _together(w, folder: Path) -> float:
    """The project, the .bvh files and the preview tell the same; returns the height of the root in the part."""
    loaded = project.Project.load(folder)
    assert not loaded.stale
    for name, motion, shown in (("motion", loaded.motion(), "preview.json"), ("motion_edited", loaded.edited(), "edited.json")):
        if motion is None:
            assert not (folder / f"{name}.bvh").exists() and w.raw("GET", f"/api/{shown}")[0] == 404
            continue
        written = read_bvh(folder / f"{name}.bvh")
        assert np.allclose(written.root_positions, motion.root_positions, atol=1e-3)
        page = json.loads(w.raw("GET", f"/api/{shown}")[1])
        assert len(page["frames"]) == len(motion.rotations)
        assert np.allclose([f[:3] for f in page["frames"]], motion.root_positions, atol=2e-3)
    return float(loaded.motion().root_positions[10, 1])


def test_open_choose_and_edit_a_real_result(window):
    w = window
    folder = make_real_result(w.root)
    assert w.get("/api/results")[0]["editable"] is True
    status, job = w.post("/api/result", {"id": "clip"})
    assert status == 200 and job["frames"] == FRAMES, job
    assert job["likeness"]["coverage"] == 1.0
    view = w.get("/api/project")
    assert view["layers"][0]["chosen"] == 1 and [v["kind"] for v in view["layers"][0]["versions"]] == ["read", "ai"]
    assert view["likeness"]["total"] >= 0 and len(view["likeness"]["error"]) == FRAMES and view["quality"] >= 0
    assert _together(w, folder) == pytest.approx(1.5)

    assert w.post("/api/project/choose", {"layer": 0, "version": 0})[0] == 200
    done = w.finished()
    assert done["state"] == "done", done['error'][-1500:]
    assert done["likeness"]["total"] == w.get("/api/project")["likeness"]["total"]
    assert w.get("/api/project")["layers"][0]["chosen"] == 0
    assert _together(w, folder) == pytest.approx(1.0)

    assert w.post("/api/project/edits", {"edits": [{"type": "trim", "start": 0, "end": 20}]})[0] == 200
    done = w.finished()
    assert done["state"] == "done", done['error'][-1500:]
    assert w.get("/api/project")["edits"] == [{"type": "trim", "start": 0, "end": 20}]
    assert "motion_edited.bvh" in [f["name"] for f in done["files"]]
    _together(w, folder)

    assert w.post("/api/project/edits", {"edits": []})[0] == 200
    assert w.finished()["state"] == "done"
    _together(w, folder)


def test_new_edits_round_trip_and_undo_restores_the_earlier_edits(window):
    w = window
    folder = make_real_result(w.root)
    assert w.post("/api/result", {"id": "clip"})[0] == 200
    assert w.get("/api/project")["undo_depth"] == 0

    edits = [
        {"type": "loop", "blend_frames": None},
        {"type": "in_place", "axes": "xz"},
        {"type": "style", "energy": 1.2, "lean": 0.1, "arm_spread": 0.05, "head_pitch": -0.05},
    ]
    assert w.post("/api/project/edits", {"edits": edits})[0] == 200
    done = w.finished()
    assert done["state"] == "done", done["error"][-1500:]
    view = w.get("/api/project")
    assert view["edits"] == edits and view["undo_depth"] == 1
    assert "motion_edited.bvh" in [f["name"] for f in done["files"]]
    _together(w, folder)

    assert w.post("/api/project/undo", {})[0] == 200
    done = w.finished()
    assert done["state"] == "done", done["error"][-1500:]
    view = w.get("/api/project")
    assert view["edits"] == [] and view["undo_depth"] == 0
    assert w.raw("GET", "/api/edited.json")[0] == 404
    _together(w, folder)

    assert w.post("/api/project/undo", {})[0] == 200
    done = w.finished()
    assert done["state"] == "failed" and "nothing to undo" in done["error"].lower()


def test_a_half_written_export_is_repaired_on_opening(window):
    w = window
    folder = make_real_result(w.root)
    changed = project.Project.load(folder)
    project.choose(changed, 0, 0)
    changed.save()  # the project is new, the files are old: what a kill in the middle leaves behind
    (folder / ".project" / "exporting").touch()
    assert w.post("/api/result", {"id": "clip"})[0] == 200
    assert _together(w, folder) == pytest.approx(1.0)


def test_a_change_that_stops_halfway_is_finished_before_the_job_ends(window):
    w = window
    folder = make_real_result(w.root)
    w.post("/api/result", {"id": "clip"})
    revision = w.get("/api/state")["job"]["revision"]
    half = (
        "import sys, pathlib; from camera_flux import project as p; "
        "made = p.Project.load(sys.argv[1]); p.choose(made, 0, 0); made.save(); "
        "(pathlib.Path(sys.argv[1]) / '.project' / 'exporting').touch(); sys.exit(1)"
    )
    real = w.state._change_cmd_builder
    w.state._change_cmd_builder = lambda f, args: (
        real(f, args) if args == ["show"] else [sys.executable, "-c", half, str(f)]
    )
    w.post("/api/project/choose", {"layer": 0, "version": 0})
    job = w.finished()
    assert job["state"] == "failed" and job["revision"] > revision
    assert _together(w, folder) == pytest.approx(1.0)


def test_a_cancelled_change_leaves_the_staging_of_others_alone(window):
    w = window
    folder = make_real_result(w.root)
    w.post("/api/result", {"id": "clip"})
    w.state.cancel_grace_s = 0.1
    w.state._change_cmd_builder = lambda f, args: [sys.executable, "-c", "import time; time.sleep(60)"]
    w.post("/api/project/choose", {"layer": 0, "version": 0})
    theirs = folder / ".project" / "stage-0" / "new"  # the command line, writing at the same time
    theirs.mkdir(parents=True)
    w.post("/api/cancel", {})
    assert w.finished()["state"] == "cancelled"
    assert theirs.is_dir()


def _make_stale(folder: Path) -> None:
    changed = project.Project.load(folder)
    project.choose(changed, 0, 0)
    changed.save()
    (folder / ".project" / "exporting").touch()


def test_a_read_only_stale_result_is_left_alone_and_says_so(window):
    w = window
    folder = make_real_result(w.root)
    _make_stale(folder)
    (folder / "motion.bvh").chmod(0o444)
    try:
        for _ in range(2):
            status, job = w.post("/api/result", {"id": "clip"})
            assert status == 200 and "read-only" in job["warnings"][0], job
        assert not list((folder / ".project").glob("stage-*"))
        status, answer = w.post("/api/project/choose", {"layer": 0, "version": 1})
        assert status == 409 and "read-only" in answer["error"]
        assert not list((folder / ".project").glob("stage-*"))
    finally:
        (folder / "motion.bvh").chmod(0o666)


def test_a_repair_that_fails_is_not_called_one(window):
    w = window
    folder = make_real_result(w.root)
    w.post("/api/result", {"id": "clip"})
    revision = w.get("/api/state")["job"]["revision"]
    half = (
        "import sys, pathlib; (pathlib.Path(sys.argv[1]) / '.project' / 'exporting').touch(); sys.exit(1)"
    )
    w.state._change_cmd_builder = lambda f, args: [sys.executable, "-c", "raise SystemExit(1)" if args == ["show"] else half, str(f)]
    w.post("/api/project/choose", {"layer": 0, "version": 0})
    job = w.finished()
    assert job["state"] == "failed" and job["revision"] == revision
    assert not any("written to match" in x for x in job["warnings"])
    assert "could not be written again" in job["warnings"][-1]
    status, job = w.post("/api/result", {"id": "clip"})
    assert status == 200 and "could not be written again" in job["warnings"][-1]


def test_nothing_changes_a_result_while_it_is_repaired(window, tmp_path):
    w = window
    folder = make_real_result(w.root)
    w.post("/api/result", {"id": "clip"})
    _make_stale(folder)
    gate = tmp_path / "go"
    wait = "import sys, time, pathlib\nwhile not pathlib.Path(sys.argv[1]).exists(): time.sleep(0.02)"
    started = []
    w.state._change_cmd_builder = lambda f, args: started.append(args) or [sys.executable, "-c", wait, str(gate)]
    opening = threading.Thread(target=w.post, args=("/api/result", {"id": "clip"}))
    opening.start()
    try:
        deadline = time.monotonic() + 5
        while not started and time.monotonic() < deadline:
            time.sleep(0.02)
        assert w.post("/api/project/choose", {"layer": 0, "version": 1})[0] == 409
        assert w.post("/api/result", {"id": "clip"})[0] == 409
        assert w.raw("PUT", "/api/character?name=a.fbx", b"x")[0] == 409
        assert started == [["show"]]
    finally:
        gate.write_text("")
        opening.join(timeout=10)
