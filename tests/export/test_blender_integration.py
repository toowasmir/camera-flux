"""Integration tests that launch Blender in background mode (marked ``blender``)."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from camera_flux.export import find_blender, write_bvh, write_fbx
from camera_flux.types import Camera, CameraFluxError, Motion, default_intrinsics, joint_positions
from tests.export.helpers import geodesic_deg, make_soma77_motion, rot_x, rot_y, rot_z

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

def _key_counts(obj):
    if not obj.animation_data or not obj.animation_data.action:
        return []
    act = obj.animation_data.action
    counts = []
    if hasattr(act, "layers"):
        for layer in act.layers:
            for strip in layer.strips:
                for bag in strip.channelbags:
                    counts.extend(len(fc.keyframe_points) for fc in bag.fcurves)
    elif hasattr(act, "fcurves"):
        counts.extend(len(fc.keyframe_points) for fc in act.fcurves)
    return counts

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
cam_frames = []
if cams:
    cam = cams[0]
    for fr in range(1, frames + 1):
        scene.frame_set(fr)
        deps = bpy.context.evaluated_depsgraph_get()
        cam_ev = cam.evaluated_get(deps)
        mat = cam_ev.matrix_world
        cam_frames.append({
            "loc": [float(v) for v in mat.translation],
            "rot": [[float(v) for v in row] for row in mat.to_3x3()],
            "quat": [float(v) for v in mat.to_quaternion()],
            "keyed_quat": [float(v) for v in cam.rotation_quaternion] if cam.rotation_mode == "QUATERNION" else None,
            "rot_mode": cam.rotation_mode,
        })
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
    "arm_key_counts": _key_counts(arm),
    "cam_key_range": _key_range(cams[0]) if cams else None,
    "rest": rest,
    "anim": anim,
    "camera": cam_info,
    "cam_frames": cam_frames,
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


def _expected_blender_camera_pose(rot_wc: np.ndarray, pos_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    blender_from_world = _WORLD_FROM_BLENDER.T
    opencv_from_blender_cam = np.diag([1.0, -1.0, -1.0])
    rot_bl = blender_from_world @ rot_wc @ opencv_from_blender_cam
    pos_bl = blender_from_world @ pos_w
    return rot_bl, pos_bl


def _canonical_quat_wxyz(r: np.ndarray) -> np.ndarray:
    """Matrix -> quaternion with canonical w >= 0 (would flip sign crossing 180 deg)."""
    t = float(np.trace(r))
    if t > 0.0:
        s = 2.0 * np.sqrt(t + 1.0)
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    elif r[0, 0] >= r[1, 1] and r[0, 0] >= r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s, (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
    elif r[1, 1] >= r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s, 0.25 * s, (r[1, 2] + r[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s, (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    return -q if q[0] < 0.0 else q


def test_blender_moving_camera_fbx_poses_and_no_quaternion_flip(tmp_path: Path, motion: Motion) -> None:
    """write_fbx exports a moving camera: re-imported poses match every frame, no 180-deg flips."""
    blender = _blender_exe()
    frames = len(motion.rotations)
    rotations = np.empty((frames, 3, 3), dtype=np.float64)
    positions = np.empty((frames, 3), dtype=np.float64)
    for i in range(frames):
        # Sweep more than 180 degrees across the clip so raw quaternion signs would flip.
        angle = 130.0 + 10.0 * i
        rotations[i] = rot_y(angle) @ rot_x(-8.0 + 0.5 * i) @ rot_z(4.0)
        positions[i] = np.array([0.8 + 0.05 * i, 1.35 - 0.02 * i, 3.6 - 0.08 * i], dtype=np.float64)
    camera = Camera(
        intrinsics=default_intrinsics(1280, 720),
        rotation=rotations[0],
        position=positions[0],
        rotations=rotations,
        positions=positions,
    )
    fbx_path = tmp_path / "moving.fbx"
    write_fbx(motion, camera, fbx_path, blender)

    expected_rot = np.stack([_expected_blender_camera_pose(rotations[i], positions[i])[0] for i in range(frames)])
    expected_pos = np.stack([_expected_blender_camera_pose(rotations[i], positions[i])[1] for i in range(frames)])

    for importer in ("import_scene.fbx", "wm.fbx_import"):
        data = _inspect_in_blender(
            tmp_path, blender, importer, fbx_path, motion.joint_names.tolist(), frames
        )
        assert data["arm_key_range"] == [1.0, float(frames)]
        assert data["cam_key_range"] == [1.0, float(frames)], f"{importer} cam keys: {data['cam_key_range']}"
        assert len(data["cam_frames"]) == frames
        pos_err = 0.0
        rot_err = 0.0
        for i, got in enumerate(data["cam_frames"]):
            got_pos = np.array(got["loc"], dtype=np.float64)
            got_rot = np.array(got["rot"], dtype=np.float64)
            pos_err = max(pos_err, float(np.linalg.norm(got_pos - expected_pos[i])))
            rot_err = max(rot_err, geodesic_deg(got_rot, expected_rot[i]))
        # The camera really moved over the clip.
        span = float(np.linalg.norm(expected_pos[-1] - expected_pos[0]))
        assert span > 0.5
        print(
            f"\n[moving {importer}] pos_err={pos_err:.6f} m, rot_err={rot_err:.6f} deg "
            f"rot_mode={data['cam_frames'][0]['rot_mode']}"
        )
        assert pos_err < 1e-3, f"{importer} camera position error: {pos_err} m"
        assert rot_err < 0.05, f"{importer} camera rotation error: {rot_err} deg"

        # Consecutive keyed quaternions must stay in the same hemisphere (shortest path).
        keyed = [np.array(c["keyed_quat"]) for c in data["cam_frames"] if c["keyed_quat"] is not None]
        if len(keyed) == frames:
            dots = [float(np.dot(keyed[i], keyed[i + 1])) for i in range(frames - 1)]
            assert min(dots) > 0.0, f"{importer} quaternion sign flip: {dots}"

        # Confirm the trajectory really crosses the 180-degree boundary so the
        # canonical quaternions would flip sign without shortest-path continuity.
        canonical = [_canonical_quat_wxyz(r) for r in expected_rot]
        raw_dots = [float(np.dot(canonical[i], canonical[i + 1])) for i in range(frames - 1)]
        assert min(raw_dots) < 0.0, f"trajectory did not cross 180 deg: {raw_dots}"


_CAMERA_KEYS_SCRIPT = r"""
import json
import sys
from pathlib import Path

import bpy

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["blender_dir"])
import export_fbx

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
cam = export_fbx._create_camera(scene, cfg["camera"])
assert cam.rotation_mode == "QUATERNION"
expected = export_fbx._camera_matrix_blender(
    cfg["camera"]["rotations"][0], cfg["camera"]["positions"][0]
)
assert (cam.matrix_world.translation - expected.translation).length < 1e-5
assert (cam.matrix_world.to_quaternion().rotation_difference(expected.to_quaternion()).angle) < 1e-5
tracks = {}
for fcurve in export_fbx._iter_action_fcurves(cam.animation_data.action):
    tracks.setdefault(fcurve.data_path, {})[fcurve.array_index] = sorted(
        ([float(kp.co.x), float(kp.co.y)] for kp in fcurve.keyframe_points),
        key=lambda point: point[0],
    )
Path(cfg["out"]).write_text(json.dumps(tracks), encoding="utf-8")
"""


def test_blender_export_fbx_camera_keys_frame_minus_one_and_continuity(tmp_path: Path) -> None:
    blender = _blender_exe()
    import subprocess

    script = tmp_path / "camera_keys.py"
    script.write_text(_CAMERA_KEYS_SCRIPT, encoding="utf-8")
    frames = 4
    rotations = [rot_y(100.0 * i).tolist() for i in range(frames)]
    positions = [[0.1 * i, 1.2, -3.0] for i in range(frames)]
    camera_cfg = {
        "intrinsics": [[200.0, 0.0, 80.0], [0.0, 200.0, 60.0], [0.0, 0.0, 1.0]],
        "rotation": rotations[0],
        "position": positions[0],
        "moving": True,
        "rotations": rotations,
        "positions": positions,
    }
    out_json = tmp_path / "keys.json"
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text(
        json.dumps({
            "blender_dir": str(Path(__file__).resolve().parents[2] / "blender"),
            "camera": camera_cfg,
            "out": str(out_json),
        }),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--python-exit-code", "1",
         "--python", str(script), "--", str(cfg_path)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False,
    )
    assert proc.returncode == 0, f"{proc.stderr}\n{proc.stdout}"
    tracks = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(tracks) == {"location", "rotation_quaternion"}
    for path, axes in tracks.items():
        for axis, points in axes.items():
            xs = [p[0] for p in points]
            assert xs[0] == -1.0 and xs[1:] == [float(i) for i in range(frames)], (path, axis, xs)
            # Frame -1 holds frame 0's pose.
            assert abs(points[0][1] - points[1][1]) < 1e-5, (path, axis, points[:2])
    # Quaternion shortest-path: consecutive frames stay in the same hemisphere.
    by_axis = tracks["rotation_quaternion"]
    quats = []
    for i in range(1, frames + 1):
        q = [by_axis[str(axis)][i][1] for axis in range(4)]
        quats.append(np.array(q, dtype=np.float64))
    dots = [float(np.dot(quats[i], quats[i + 1])) for i in range(frames - 1)]
    assert min(dots) > 0.0, dots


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


def test_write_fbx_rejects_invalid_simplify(tmp_path: Path, motion: Motion) -> None:
    blender = tmp_path / "unused_blender.exe"
    for bad in (True, np.bool_(True), -0.1, 1.1, float("nan"), float("inf"), 10**400, "0.5", None):
        with pytest.raises(CameraFluxError, match="simplify"):
            write_fbx(motion, _make_camera(), tmp_path / "bad.fbx", blender, simplify=bad)


def test_blender_fbx_simplify_reduces_keys_and_preserves_motion(tmp_path: Path) -> None:
    from tests.test_edit import make_body_motion

    blender = _blender_exe()
    frames = 40
    motion = make_body_motion(frames=frames, amplitude=0.3)
    camera = _make_camera()
    names = motion.joint_names.tolist()
    expected = joint_positions(motion)

    default_fbx = tmp_path / "default.fbx"
    simple_fbx = tmp_path / "simple.fbx"
    write_fbx(motion, camera, default_fbx, blender)
    write_fbx(motion, camera, simple_fbx, blender, simplify=0.6)

    default_data = _inspect_in_blender(tmp_path, blender, "import_scene.fbx", default_fbx, names, frames)
    simple_data = _inspect_in_blender(tmp_path, blender, "import_scene.fbx", simple_fbx, names, frames)

    assert default_data["arm_key_range"] == [1.0, float(frames)]
    assert simple_data["arm_key_range"] == [1.0, float(frames)]
    assert default_data["arm_key_counts"] and min(default_data["arm_key_counts"]) == frames
    assert sum(simple_data["arm_key_counts"]) < 0.5 * sum(default_data["arm_key_counts"])

    anim_w = np.array(simple_data["anim"], dtype=np.float64) @ _WORLD_FROM_BLENDER.T
    max_err_m = float(np.linalg.norm(anim_w - expected, axis=-1).max())
    print(f"\n[simplify] default keys={sum(default_data['arm_key_counts'])} simplified keys={sum(simple_data['arm_key_counts'])} max_err={max_err_m * 1000:.2f} mm")
    assert max_err_m < 0.02


_ACTION_SIMPLIFY_SCRIPT = r"""
import json
import sys
from pathlib import Path

import bpy

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf-8"))
sys.path.insert(0, cfg["blender_dir"])
import export_fbx

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
arm_data = bpy.data.armatures.new("Arm")
arm = bpy.data.objects.new("Arm", arm_data)
scene.collection.objects.link(arm)
bpy.context.view_layer.objects.active = arm
bpy.ops.object.mode_set(mode="EDIT")
bone = arm_data.edit_bones.new("Bone")
bone.head = (0.0, 0.0, 0.0)
bone.tail = (0.0, 0.0, 1.0)
bpy.ops.object.mode_set(mode="OBJECT")
pbone = arm.pose.bones["Bone"]
pbone.rotation_mode = "QUATERNION"
import math
for frame in range(cfg["frames"]):
    angle = 0.9 * math.sin(frame * 0.25)
    pbone.rotation_quaternion = (math.cos(angle / 2.0), math.sin(angle / 2.0), 0.0, 0.0)
    pbone.keyframe_insert(data_path="rotation_quaternion", frame=frame)
act = arm.animation_data.action
before_counts = [len(fc.keyframe_points) for fc in export_fbx._iter_action_fcurves(act)]
before_eval = []
for frame in range(cfg["frames"]):
    before_eval.append([float(fc.evaluate(frame)) for fc in export_fbx._iter_action_fcurves(act)])
export_fbx._decimate_action(act, cfg["simplify"])
after_counts = [len(fc.keyframe_points) for fc in export_fbx._iter_action_fcurves(act)]
handles = set()
for fc in export_fbx._iter_action_fcurves(act):
    for kp in fc.keyframe_points:
        handles.add((kp.interpolation, kp.handle_left_type, kp.handle_right_type))
after_eval = []
for frame in range(cfg["frames"]):
    after_eval.append([float(fc.evaluate(frame)) for fc in export_fbx._iter_action_fcurves(act)])
max_dev = 0.0
for i in range(len(before_eval)):
    for j in range(len(before_eval[i])):
        max_dev = max(max_dev, abs(before_eval[i][j] - after_eval[i][j]))
Path(cfg["out"]).write_text(json.dumps({
    "before_counts": before_counts,
    "after_counts": after_counts,
    "handles": sorted(handles),
    "max_dev": max_dev,
}), encoding="utf-8")
"""


def test_blender_action_simplify_dp_handles_and_error_bound(tmp_path: Path) -> None:
    blender = _blender_exe()
    script = tmp_path / "action_simplify.py"
    script.write_text(_ACTION_SIMPLIFY_SCRIPT, encoding="utf-8")
    out = tmp_path / "action_simplify_out.json"
    cfg = tmp_path / "action_simplify_cfg.json"
    simplify = 0.5
    cfg.write_text(
        json.dumps({
            "blender_dir": str(Path(__file__).resolve().parents[2] / "blender"),
            "frames": 32,
            "simplify": simplify,
            "out": str(out),
        }),
        encoding="utf-8",
    )
    proc = subprocess.run(
        [str(blender), "--background", "--factory-startup", "--offline-mode", "--python-exit-code", "1",
         "--python", str(script), "--", str(cfg)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=120, check=False,
    )
    assert proc.returncode == 0, f"{proc.stderr}\n{proc.stdout}"
    data = json.loads(out.read_text(encoding="utf-8"))
    assert sum(data["before_counts"]) == 32 * 4
    assert sum(data["after_counts"]) < sum(data["before_counts"]) * 0.5
    assert data["handles"] == [["BEZIER", "AUTO_CLAMPED", "AUTO_CLAMPED"]]
    assert data["max_dev"] <= simplify * 0.005 + 1e-9
