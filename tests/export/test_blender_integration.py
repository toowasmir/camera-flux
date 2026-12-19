"""Integration tests that launch Blender in background mode (marked ``blender``)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from camera_flux.export import find_blender, write_bvh, write_fbx
from camera_flux.types import Camera, CameraFluxError, Motion, default_intrinsics, joint_positions
from tests.export.helpers import make_soma77_motion, rot_x, rot_y, rot_z

pytestmark = pytest.mark.blender

_WORLD_FROM_BLENDER = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=np.float64,
)

_INSPECT_SCRIPT = r"""
import json
import sys
from pathlib import Path
import bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene

def _key_range(obj):
    if not obj.animation_data or not obj.animation_data.action:
        return None
    act = obj.animation_data.action
    xs = []
    if hasattr(act, "layers"):
        for layer in act.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    for fc in bag.fcurves:
                        xs.extend(float(kp.co.x) for kp in fc.keyframe_points)
    elif hasattr(act, "fcurves"):
        for fc in act.fcurves:
            xs.extend(float(kp.co.x) for kp in fc.keyframe_points)
    return [min(xs), max(xs)] if xs else None

mode = cfg["mode"]
filepath = cfg["filepath"]
if mode == "bvh":
    bpy.ops.import_anim.bvh(filepath=filepath, use_fps_scale=False, update_scene_fps=True)
elif mode == "bvh_default":
    bpy.ops.import_anim.bvh(filepath=filepath)
elif mode == "import_scene.fbx":
    bpy.ops.import_scene.fbx(filepath=filepath)
elif mode == "wm.fbx_import":
    bpy.ops.wm.fbx_import(filepath=filepath)
else:
    raise ValueError(f"Unknown mode: {mode}")

arm = [o for o in scene.objects if o.type == "ARMATURE"][0]
joint_names = cfg["joint_names"]
frames = int(cfg["frames"])

# Rest pose positions in Blender world space (armature matrix_world @ bone.head_local).
rest = [list(arm.matrix_world @ arm.data.bones[name].head_local) for name in joint_names]

# Animated joint positions for frames 1..frames.
anim = []
for fr in range(1, frames + 1):
    scene.frame_set(fr)
    deps = bpy.context.evaluated_depsgraph_get()
    ev = arm.evaluated_get(deps)
    frame_pts = [list(ev.matrix_world @ ev.pose.bones[name].head) for name in joint_names]
    anim.append(frame_pts)

# Camera projection check if camera is present.
cam_info = None
cams = [o for o in scene.objects if o.type == "CAMERA"]
if cams and cfg.get("res_x") and cfg.get("res_y"):
    cam = cams[0]
    scene.camera = cam
    scene.render.resolution_x = int(cfg["res_x"])
    scene.render.resolution_y = int(cfg["res_y"])
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = 1.0
    scene.render.pixel_aspect_y = 1.0
    scene.frame_set(1)
    deps = bpy.context.evaluated_depsgraph_get()
    cam_ev = cam.evaluated_get(deps)
    projected = []
    for pt in cfg.get("world_points_blender", []):
        co = world_to_camera_view(scene, cam_ev, Vector(pt))
        u = co.x * scene.render.resolution_x
        v = (1.0 - co.y) * scene.render.resolution_y
        projected.append([u, v, co.z])
    cam_info = {
        "lens": float(cam.data.lens),
        "sensor_width": float(cam.data.sensor_width),
        "sensor_height": float(cam.data.sensor_height),
        "sensor_fit": cam.data.sensor_fit,
        "shift_x": float(cam.data.shift_x),
        "shift_y": float(cam.data.shift_y),
        "projected": projected,
    }

out = {
    "fps": int(scene.render.fps),
    "fps_base": float(scene.render.fps_base),
    "effective_fps": float(scene.render.fps) / float(scene.render.fps_base),
    "arm_key_range": _key_range(arm),
    "cam_key_range": _key_range(cams[0]) if cams else None,
    "rest": rest,
    "anim": anim,
    "camera": cam_info,
}
Path(cfg["out_json"]).write_text(json.dumps(out), encoding="utf-8")
"""


def _blender_exe() -> Path:
    exe = find_blender()
    assert exe is not None, "Blender 4.5+ is required for @pytest.mark.blender tests"
    return exe


def _inspect_in_blender(
    tmp_path: Path,
    blender: Path,
    mode: str,
    filepath: Path,
    joint_names: list[str],
    frames: int,
    *,
    res_x: int | None = None,
    res_y: int | None = None,
    world_points_canonical: np.ndarray | None = None,
) -> dict:
    script = tmp_path / "inspect.py"
    cfg_path = tmp_path / f"cfg_{mode.replace('.', '_')}.json"
    out_json = tmp_path / f"out_{mode.replace('.', '_')}.json"
    script.write_text(_INSPECT_SCRIPT, encoding="utf-8")

    pts_blender: list[list[float]] = []
    if world_points_canonical is not None:
        blender_from_world = _WORLD_FROM_BLENDER.T
        pts_blender = (world_points_canonical @ blender_from_world.T).tolist()

    cfg = {
        "mode": mode,
        "filepath": str(filepath),
        "out_json": str(out_json),
        "joint_names": joint_names,
        "frames": frames,
        "res_x": res_x,
        "res_y": res_y,
        "world_points_blender": pts_blender,
    }
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    proc = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script), "--", str(cfg_path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, f"Blender inspect failed ({mode}):\n{proc.stderr}\n{proc.stdout}"
    return json.loads(out_json.read_text(encoding="utf-8"))


def _make_camera(width: int = 1280, height: int = 720, *, cx: float | None = None, cy: float | None = None) -> Camera:
    # Place camera in front of the actor (world +Z side), rotated to look back toward origin with slight yaw/pitch.
    # In OpenCV cam coords, +Z looks forward. Rotating identity by rot_y(180) looks down world -Z.
    r_wc = rot_y(180.0 + 12.0) @ rot_x(-8.0) @ rot_z(4.0)
    pos = np.array([0.8, 1.35, 3.6], dtype=np.float64)
    intrinsics = default_intrinsics(width, height)
    if cx is not None:
        intrinsics[0, 2] = cx
    if cy is not None:
        intrinsics[1, 2] = cy
    return Camera(
        intrinsics=intrinsics,
        rotation=r_wc,
        position=pos,
    )


def _opencv_project(camera: Camera, points_world: np.ndarray) -> np.ndarray:
    cam_pts = (points_world - camera.position) @ camera.rotation
    uvw = cam_pts @ camera.intrinsics.T
    return uvw[:, :2] / uvw[:, 2:3]


def _measure_errors_mm(data: dict, motion: Motion) -> tuple[float, float]:
    rest_b = np.array(data["rest"], dtype=np.float64)
    rest_w = rest_b @ _WORLD_FROM_BLENDER.T
    rest_err_mm = float(np.linalg.norm(rest_w - motion.rest_positions, axis=-1).max()) * 1000.0

    anim_b = np.array(data["anim"], dtype=np.float64)
    anim_w = anim_b @ _WORLD_FROM_BLENDER.T
    expected = joint_positions(motion)
    motion_err_mm = float(np.linalg.norm(anim_w - expected, axis=-1).max()) * 1000.0
    return rest_err_mm, motion_err_mm


def test_blender_bvh_and_fbx_shared_motion(tmp_path: Path, motion: Motion) -> None:
    blender = _blender_exe()
    bvh_path = tmp_path / "shared.bvh"
    fbx_path = tmp_path / "shared.fbx"
    camera = _make_camera(1280, 720)

    write_bvh(motion, bvh_path)
    write_fbx(motion, camera, fbx_path, blender)

    bvh_data = _inspect_in_blender(
        tmp_path, blender, "bvh", bvh_path, motion.joint_names.tolist(), len(motion.rotations)
    )
    bvh_rest, bvh_motion = _measure_errors_mm(bvh_data, motion)
    print(f"\n[shared BVH] rest={bvh_rest:.4f} mm, motion={bvh_motion:.4f} mm, fps={bvh_data['effective_fps']:.6f}")
    assert bvh_rest < 1.0
    assert bvh_motion < 1.0
    assert abs(bvh_data["effective_fps"] - motion.fps) < 1e-4

    pts_world = joint_positions(motion)[0]
    expected_uv = _opencv_project(camera, pts_world)

    for importer in ("import_scene.fbx", "wm.fbx_import"):
        fbx_data = _inspect_in_blender(
            tmp_path,
            blender,
            importer,
            fbx_path,
            motion.joint_names.tolist(),
            len(motion.rotations),
            res_x=1280,
            res_y=720,
            world_points_canonical=pts_world,
        )
        fbx_rest, fbx_motion = _measure_errors_mm(fbx_data, motion)
        proj = np.array([p[:2] for p in fbx_data["camera"]["projected"]], dtype=np.float64)
        cam_err_px = float(np.linalg.norm(proj - expected_uv, axis=-1).max())
        print(
            f"[shared {importer}] rest={fbx_rest:.4f} mm, motion={fbx_motion:.4f} mm, "
            f"cam={cam_err_px:.4f} px, fps={fbx_data['effective_fps']:.6f}"
        )
        assert fbx_rest < 1.0
        assert fbx_motion < 1.0
        assert cam_err_px < 0.1
        assert abs(fbx_data["effective_fps"] - motion.fps) < 1e-4


def test_blender_bvh_and_fbx_77_joints(tmp_path: Path) -> None:
    blender = _blender_exe()
    motion = make_soma77_motion(fps=30.0, frames=20, seed=42)
    bvh_path = tmp_path / "soma77.bvh"
    fbx_path = tmp_path / "soma77.fbx"
    camera = _make_camera(1920, 1080)

    write_bvh(motion, bvh_path)
    write_fbx(motion, camera, fbx_path, blender)

    bvh_data = _inspect_in_blender(
        tmp_path, blender, "bvh", bvh_path, motion.joint_names.tolist(), len(motion.rotations)
    )
    bvh_rest, bvh_motion = _measure_errors_mm(bvh_data, motion)
    print(f"\n[77-joint BVH] rest={bvh_rest:.4f} mm, motion={bvh_motion:.4f} mm, fps={bvh_data['effective_fps']:.6f}")
    assert bvh_rest < 1.0
    assert bvh_motion < 1.0
    assert abs(bvh_data["effective_fps"] - 30.0) < 1e-4

    pts_world = joint_positions(motion)[0, [0, 7, 12, 37, 67, 76]]
    expected_uv = _opencv_project(camera, pts_world)

    for importer in ("import_scene.fbx", "wm.fbx_import"):
        fbx_data = _inspect_in_blender(
            tmp_path,
            blender,
            importer,
            fbx_path,
            motion.joint_names.tolist(),
            len(motion.rotations),
            res_x=1920,
            res_y=1080,
            world_points_canonical=pts_world,
        )
        fbx_rest, fbx_motion = _measure_errors_mm(fbx_data, motion)
        proj = np.array([p[:2] for p in fbx_data["camera"]["projected"]], dtype=np.float64)
        cam_err_px = float(np.linalg.norm(proj - expected_uv, axis=-1).max())
        print(
            f"[77-joint {importer}] rest={fbx_rest:.4f} mm, motion={fbx_motion:.4f} mm, "
            f"cam={cam_err_px:.4f} px, fps={fbx_data['effective_fps']:.6f}"
        )
        assert fbx_rest < 1.0
        assert fbx_motion < 1.0
        assert cam_err_px < 0.1


def test_blender_portrait_and_principal_point_camera(tmp_path: Path, motion: Motion) -> None:
    blender = _blender_exe()
    pts_world = joint_positions(motion)[0]

    for label, w, h, cx, cy in [
        ("portrait", 720, 1280, 360.0, 640.0),
        ("shifted_pp", 1241, 741, 620.3, 370.7),
    ]:
        fbx_path = tmp_path / f"{label}.fbx"
        camera = _make_camera(w, h, cx=cx, cy=cy)
        write_fbx(motion, camera, fbx_path, blender)

        expected_uv = _opencv_project(camera, pts_world)
        for importer in ("import_scene.fbx", "wm.fbx_import"):
            data = _inspect_in_blender(
                tmp_path,
                blender,
                importer,
                fbx_path,
                motion.joint_names.tolist(),
                len(motion.rotations),
                res_x=w,
                res_y=h,
                world_points_canonical=pts_world,
            )
            proj = np.array([p[:2] for p in data["camera"]["projected"]], dtype=np.float64)
            cam_err_px = float(np.linalg.norm(proj - expected_uv, axis=-1).max())
            print(
                f"\n[{label} {importer}] cam={cam_err_px:.4f} px "
                f"(shift_x={data['camera']['shift_x']:.6f}, shift_y={data['camera']['shift_y']:.6f})"
            )
            assert cam_err_px < 0.1


@pytest.mark.parametrize(
    "fps,expected_int,expected_base",
    [
        (23.976, 24, 1.001),
        (29.97, 30, 1.001),
        (59.94, 60, 1.001),
    ],
)
def test_blender_fbx_exact_ntsc_fps(
    tmp_path: Path,
    motion: Motion,
    fps: float,
    expected_int: int,
    expected_base: float,
) -> None:
    blender = _blender_exe()
    m = Motion(
        fps=fps,
        joint_names=motion.joint_names,
        parents=motion.parents,
        rest_positions=motion.rest_positions,
        rest_orientations=motion.rest_orientations,
        rotations=motion.rotations,
        root_positions=motion.root_positions,
    )
    fbx_path = tmp_path / f"ntsc_{fps}.fbx"
    write_fbx(m, _make_camera(), fbx_path, blender)

    data = _inspect_in_blender(
        tmp_path, blender, "import_scene.fbx", fbx_path, m.joint_names.tolist(), len(m.rotations)
    )
    expected_eff = expected_int / expected_base
    print(f"\n[NTSC {fps}] got fps={data['fps']} base={data['fps_base']:.6f} eff={data['effective_fps']:.6f}")
    assert abs(data["effective_fps"] - expected_eff) < 1e-3


def test_blender_turkish_and_space_path(tmp_path: Path, motion: Motion) -> None:
    blender = _blender_exe()
    turkish_dir = tmp_path / "Türkçe klasör şekli ığİ"
    fbx_path = turkish_dir / "çıktı sahne.fbx"
    camera = _make_camera()
    write_fbx(motion, camera, fbx_path, blender)
    assert fbx_path.is_file() and fbx_path.stat().st_size > 0

    data = _inspect_in_blender(
        tmp_path, blender, "import_scene.fbx", fbx_path, motion.joint_names.tolist(), len(motion.rotations)
    )
    rest_err, motion_err = _measure_errors_mm(data, motion)
    print(f"\n[Turkish path FBX] rest={rest_err:.4f} mm, motion={motion_err:.4f} mm")
    assert rest_err < 1.0
    assert motion_err < 1.0


def test_blender_failure_exit_zero_detected(tmp_path: Path, motion: Motion) -> None:
    """Verify write_fbx raises CameraFluxError even if Blender exits with code 0."""
    blender = _blender_exe()
    # Run real Blender with a failing script that prints an error and exits 0 (classic Blender trap).
    fake_wrapper = tmp_path / "fake_blender_exit0.cmd"
    fake_wrapper.write_text(
        "@echo off\r\n"
        "echo Simulated Blender internal script error\r\n"
        "exit /b 0\r\n",
        encoding="utf-8",
    )
    fbx_path = tmp_path / "should_not_exist.fbx"
    with pytest.raises(CameraFluxError, match="Simulated Blender internal script error"):
        write_fbx(motion, _make_camera(), fbx_path, fake_wrapper)
    assert not fbx_path.exists()

    # Also verify real Blender raises CameraFluxError when given an invalid zero-length bone motion.
    bad_motion = Motion(
        fps=30.0,
        joint_names=np.array(["Hips", "ZeroChild"]),
        parents=np.array([-1, 0]),
        rest_positions=np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
        rest_orientations=np.tile(np.eye(3), (2, 1, 1)),
        rotations=np.tile(np.eye(3), (2, 2, 1, 1)),
        root_positions=np.zeros((2, 3), dtype=np.float64),
    )
    with pytest.raises(CameraFluxError, match="zero-length"):
        write_fbx(bad_motion, _make_camera(), fbx_path, blender)
    assert not fbx_path.exists()


def test_blender_real_script_crash_detected(tmp_path: Path, motion: Motion, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run real Blender on a script that raises RuntimeError and verify CameraFluxError."""
    from camera_flux.export import blender_runner

    blender = _blender_exe()
    bad_script = tmp_path / "boom.py"
    bad_script.write_text('raise RuntimeError("REAL_BLENDER_CRASH_MARKER")\n', encoding="utf-8")
    monkeypatch.setattr(blender_runner, "_SCRIPT_PATH", bad_script)

    fbx_path = tmp_path / "crash.fbx"
    with pytest.raises(CameraFluxError, match="REAL_BLENDER_CRASH_MARKER"):
        write_fbx(motion, _make_camera(), fbx_path, blender)
    assert not fbx_path.exists()


def test_blender_default_import_frame_alignment(tmp_path: Path, motion: Motion) -> None:
    """With default import settings, BVH and FBX land on frames 1..N matching video frames 1..N."""
    blender = _blender_exe()
    frames = len(motion.rotations)
    bvh_path = tmp_path / "align.bvh"
    fbx_path = tmp_path / "align.fbx"
    write_bvh(motion, bvh_path)
    write_fbx(motion, _make_camera(1280, 720), fbx_path, blender)

    expected = joint_positions(motion)
    check_indices = [0, frames // 2, frames - 1]  # first, middle, last (0-based)

    for mode, fp in [
        ("bvh_default", bvh_path),
        ("wm.fbx_import", fbx_path),
        ("import_scene.fbx", fbx_path),
    ]:
        data = _inspect_in_blender(
            tmp_path, blender, mode, fp, motion.joint_names.tolist(), frames
        )
        assert data["arm_key_range"] == [1.0, float(frames)], f"{mode} arm keys: {data['arm_key_range']}"
        if mode != "bvh_default":
            assert data["cam_key_range"] == [1.0, float(frames)], f"{mode} cam keys: {data['cam_key_range']}"

        rest_w = np.array(data["rest"], dtype=np.float64) @ _WORLD_FROM_BLENDER.T
        rest_err_mm = float(np.linalg.norm(rest_w - motion.rest_positions, axis=-1).max()) * 1000.0
        assert rest_err_mm < 1.0, f"{mode} rest error: {rest_err_mm:.4f} mm"

        anim_w = np.array(data["anim"], dtype=np.float64) @ _WORLD_FROM_BLENDER.T
        errs = [
            float(np.linalg.norm(anim_w[i] - expected[i], axis=-1).max()) * 1000.0
            for i in check_indices
        ]
        print(
            f"\n[default {mode}] arm_keys={data['arm_key_range']} cam_keys={data['cam_key_range']} "
            f"rest={rest_err_mm:.4f} mm "
            f"f1={errs[0]:.4f} mm f{check_indices[1]+1}={errs[1]:.4f} mm f{frames}={errs[2]:.4f} mm"
        )
        assert all(err < 1.0 for err in errs), f"{mode} frame errors (mm): {errs}"


def test_blender_failed_fbx_preserves_existing_file(
    tmp_path: Path,
    motion: Motion,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failed FBX export must keep the existing motion.fbx and leave no temp files."""
    from camera_flux.export import blender_runner

    blender = _blender_exe()
    out_dir = tmp_path / "output"
    out_dir.mkdir()
    fbx_path = out_dir / "motion.fbx"
    original = b"EXISTING_USER_MOTION_FBX_CONTENT"
    fbx_path.write_bytes(original)

    bad_script = tmp_path / "fail_export.py"
    bad_script.write_text('raise RuntimeError("PRESERVE_OLD_FBX_MARKER")\n', encoding="utf-8")
    monkeypatch.setattr(blender_runner, "_SCRIPT_PATH", bad_script)

    with pytest.raises(CameraFluxError, match="PRESERVE_OLD_FBX_MARKER"):
        write_fbx(motion, _make_camera(), fbx_path, blender)

    assert fbx_path.read_bytes() == original
    assert list(out_dir.iterdir()) == [fbx_path]
