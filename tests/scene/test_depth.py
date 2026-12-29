"""Tests for optional depth-based scene geometry (section 6H, pure CPU)."""

from __future__ import annotations

import copy
import json
import struct
import types
import weakref
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from camera_flux.scene import depth
from camera_flux.scene.io import scene_from_dict, scene_to_dict
from camera_flux.types import (
    Camera,
    CameraFluxError,
    Evidence,
    Motion,
    Scene,
    SceneContact,
    Surface,
)

W, H = 240, 180
FX = FY = 220.0
CX, CY = 120.0, 90.0
CAM_POS = np.array([0.0, 1.4, 3.5], dtype=np.float64)
CAM_ROT = np.diag([1.0, -1.0, -1.0])
INTRINSICS = np.array([[FX, 0.0, CX], [0.0, FY, CY], [0.0, 0.0, 1.0]], dtype=np.float64)

BENCH_X = (0.4, 1.7)
BENCH_Z = (-2.2, -0.5)
BENCH_Y = 0.6
WALL_Z = -2.5
WALL_TOP = 4.0
FLOOR_X = (-6.0, 6.0)

# Six actor joints lying on the synthetic floor (left of the bench).
FLOOR_JOINTS = np.array(
    [
        [-0.8, 0.0, -1.8],
        [-0.5, 0.0, -1.3],
        [-0.2, 0.0, -0.9],
        [-0.9, 0.0, -0.5],
        [-0.3, 0.0, -0.2],
        [-0.6, 0.0, 0.0],
    ],
    dtype=np.float64,
)


def synthetic_scene_depth(
    width: int = W,
    height: int = H,
    fx: float = FX,
    fy: float = FY,
    cx: float = CX,
    cy: float = CY,
    *,
    inv_scale: float = 2.5,
    inv_offset: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Ray-traced camera depth of a floor, a 0.6 m bench top, and a tall wall.

    Returns ``(depth_m, inv_depth_model)`` where
    ``inv_depth_model = inv_scale / depth_m + inv_offset``.
    """
    u, v = np.meshgrid(np.arange(width, dtype=np.float64), np.arange(height, dtype=np.float64))
    dx = (u - cx) / fx
    dy = (v - cy) / fy

    depth = np.full((height, width), np.inf, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Floor y = 0: 1.4 - dy * z = 0.
        z_floor = np.where(dy > 1e-9, 1.4 / dy, np.inf)
        x_floor = dx * z_floor
        zw_floor = 3.5 - z_floor
        floor_ok = (
            (z_floor > 0.0)
            & (x_floor >= FLOOR_X[0])
            & (x_floor <= FLOOR_X[1])
            & (zw_floor >= WALL_Z - 1e-6)
            & (zw_floor <= 3.5)
        )
        depth = np.where(floor_ok, np.minimum(depth, z_floor), depth)

        # Wall z_world = WALL_Z -> z_cam = 3.5 - WALL_Z.
        z_wall = 3.5 - WALL_Z
        y_wall = 1.4 - dy * z_wall
        x_wall = dx * z_wall
        wall_ok = (
            (y_wall >= 0.0)
            & (y_wall <= WALL_TOP)
            & (x_wall >= FLOOR_X[0])
            & (x_wall <= FLOOR_X[1])
        )
        depth = np.where(wall_ok, np.minimum(depth, z_wall), depth)

        # Bench top y = 0.6: 1.4 - dy * z = 0.6.
        z_bench = np.where(dy > 1e-9, (1.4 - BENCH_Y) / dy, np.inf)
        x_bench = dx * z_bench
        zw_bench = 3.5 - z_bench
        bench_ok = (
            (z_bench > 0.0)
            & (x_bench >= BENCH_X[0])
            & (x_bench <= BENCH_X[1])
            & (zw_bench >= BENCH_Z[0])
            & (zw_bench <= BENCH_Z[1])
        )
        depth = np.where(bench_ok, np.minimum(depth, z_bench), depth)

    depth = np.where(np.isfinite(depth), depth, 3.5 - WALL_Z)
    inv_model = inv_scale / depth + inv_offset
    return depth, inv_model


def world_to_camera(points_world: np.ndarray) -> np.ndarray:
    return (np.asarray(points_world, dtype=np.float64) - CAM_POS) @ CAM_ROT


def project_camera_points(points_cam: np.ndarray, intrinsics: np.ndarray = INTRINSICS) -> np.ndarray:
    z = points_cam[:, 2]
    u = intrinsics[0, 0] * points_cam[:, 0] / z + intrinsics[0, 2]
    v = intrinsics[1, 1] * points_cam[:, 1] / z + intrinsics[1, 2]
    return np.column_stack([u, v])


def make_motion(joints_world: np.ndarray, *, frames: int = 1) -> Motion:
    joints = np.asarray(joints_world, dtype=np.float64)
    count = len(joints)
    name_list = ["Hips"] + [f"Joint{i}" for i in range(1, count)]
    parents = np.array([-1] + [0] * (count - 1), dtype=np.int64)
    identity = np.tile(np.eye(3), (count, 1, 1))
    rotations = np.tile(np.eye(3), (frames, count, 1, 1))
    root_positions = np.tile(joints[0], (frames, 1))
    return Motion(
        fps=30.0,
        joint_names=np.array(name_list),
        parents=parents,
        rest_positions=joints,
        rest_orientations=identity,
        rotations=rotations,
        root_positions=root_positions,
    )


def make_camera_and_evidence(joints_world: np.ndarray, *, frames: int = 1) -> tuple[Camera, Evidence]:
    camera = Camera(
        intrinsics=INTRINSICS.copy(),
        rotation=CAM_ROT.copy(),
        position=CAM_POS.copy(),
    )
    joints_cam = world_to_camera(joints_world)
    uv = project_camera_points(joints_cam)
    keypoints = np.repeat(np.column_stack([uv, np.ones(len(uv))])[None, :, :], frames, axis=0)
    evidence = Evidence(
        keypoints=keypoints,
        camera_rotations=np.repeat(CAM_ROT[None, :, :], frames, axis=0),
        camera_positions=np.repeat(CAM_POS[None, :], frames, axis=0),
    )
    return camera, evidence


def vertical_rotation(normal: np.ndarray) -> np.ndarray:
    """Right-handed rotation with local +Z = horizontal outward normal."""
    z = np.asarray(normal, dtype=np.float64)
    z = z / np.linalg.norm(z)
    y = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    x = np.cross(y, z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return np.column_stack([x, y, z])


def assert_valid_surface(surface: Surface) -> None:
    assert surface.id and isinstance(surface.id, str)
    assert surface.kind in ("floor", "fence", "wall", "step", "prop")
    rot = np.asarray(surface.rotation)
    assert rot.shape == (3, 3)
    np.testing.assert_allclose(rot @ rot.T, np.eye(3), atol=1e-3)
    assert np.isclose(np.linalg.det(rot), 1.0, atol=1e-3)
    assert np.isclose(np.linalg.norm(surface.normal), 1.0, atol=1e-3)
    assert (np.asarray(surface.size) > 0).all()
    assert 0.0 <= surface.confidence <= 1.0
    # Must survive the strict scene.json round-trip.
    scene = Scene([surface], [])
    loaded = scene_from_dict(scene_to_dict(scene))
    assert loaded.surfaces[0].id == surface.id


def test_calibrate_metric_depth_recovers_synthetic_metric_scale() -> None:
    depth_true, inv_model = synthetic_scene_depth()
    joints_cam = world_to_camera(FLOOR_JOINTS)

    depth_m, confidence = depth.calibrate_metric_depth(inv_model, joints_cam, INTRINSICS)

    assert depth_m.shape == depth_true.shape
    assert np.isfinite(depth_m).all()
    assert depth_m.min() >= 0.2 - 1e-9
    assert depth_m.max() <= 30.0 + 1e-9
    np.testing.assert_allclose(depth_m, depth_true, rtol=1e-4, atol=1e-3)
    assert confidence > 0.99


def test_calibrate_metric_depth_handles_outlier_joints() -> None:
    depth_true, inv_model = synthetic_scene_depth()
    joints_world = np.vstack([FLOOR_JOINTS, [[0.6, 2.5, -1.0]]])
    joints_cam = world_to_camera(joints_world)

    depth_m, confidence = depth.calibrate_metric_depth(inv_model, joints_cam, INTRINSICS)
    np.testing.assert_allclose(depth_m, depth_true, rtol=1e-4, atol=1e-3)
    assert 0.5 < confidence <= 1.0


def test_calibrate_metric_depth_rejects_invalid_inputs() -> None:
    _, inv_model = synthetic_scene_depth()
    joints_cam = world_to_camera(FLOOR_JOINTS)

    bad_inv = inv_model.copy()
    bad_inv[0, 0] = np.nan
    with pytest.raises(CameraFluxError):
        depth.calibrate_metric_depth(bad_inv, joints_cam, INTRINSICS)

    bad_joints = joints_cam.copy()
    bad_joints[0, 0] = np.inf
    with pytest.raises(CameraFluxError):
        depth.calibrate_metric_depth(inv_model, bad_joints, INTRINSICS)

    behind = joints_cam.copy()
    behind[:, 2] = 0.1
    with pytest.raises(CameraFluxError):
        depth.calibrate_metric_depth(inv_model, behind, INTRINSICS)

    with pytest.raises(CameraFluxError):
        depth.calibrate_metric_depth(inv_model, joints_cam[:2], INTRINSICS, min_points=4)

    constant = np.full_like(inv_model, 0.5)
    with pytest.raises(CameraFluxError):
        depth.calibrate_metric_depth(constant, joints_cam, INTRINSICS)

    # Negative correlation between inverse depth and 1/Z must be rejected (a > 0 required).
    negative = -inv_model + 2.0
    with pytest.raises(CameraFluxError):
        depth.calibrate_metric_depth(negative, joints_cam, INTRINSICS)

    # min_points is strictly a non-bool integer >= 3.
    for bad_min_points in (True, False, 2, 0, -1, 3.0, 4.5, float("nan"), float("inf"), "4", None):
        with pytest.raises(CameraFluxError):
            depth.calibrate_metric_depth(
                inv_model, joints_cam, INTRINSICS, min_points=bad_min_points
            )
    depth_m, confidence = depth.calibrate_metric_depth(
        inv_model, joints_cam[:3], INTRINSICS, min_points=3
    )
    assert depth_m.shape == inv_model.shape
    assert confidence > 0.99


def test_backproject_background_excludes_actor_box_and_transforms_to_world() -> None:
    depth_m = np.full((20, 30), 4.0, dtype=np.float64)
    k = np.array([[10.0, 0.0, 15.0], [0.0, 10.0, 10.0], [0.0, 0.0, 1.0]])
    actor_box = [10.0, 5.0, 20.0, 15.0]

    points = depth.backproject_background(
        depth_m, k, np.eye(3), np.zeros(3), actor_box=actor_box, stride=1
    )
    # Expanded box: x in [8.5, 21.5], y in [3.5, 16.5] -> 13 x 13 = 169 excluded.
    assert points.shape == (30 * 20 - 13 * 13, 3)
    assert np.isfinite(points).all()

    # Project back and confirm no point falls inside the expanded actor box.
    u = points[:, 0] * 10.0 + 15.0
    v = points[:, 1] * 10.0 + 10.0
    assert np.isclose(points[:, 2] - 0.0, 4.0).all()
    inside = (u >= 8.5) & (u <= 21.5) & (v >= 3.5) & (v <= 16.5)
    assert not inside.any()
    # Pixel (0, 0) -> cam ((0-15)/10*4, (0-10)/10*4, 4).
    expected_corner = np.array([-6.0, -4.0, 4.0])
    assert float(np.linalg.norm(points - expected_corner, axis=1).min()) < 1e-9

    # No actor box: full strided grid, stride 4 -> 5 x 8 = 40 points.
    all_points = depth.backproject_background(depth_m, k, np.eye(3), np.zeros(3), stride=4)
    assert all_points.shape == (5 * 8, 3)

    # Rotation/translation: world = R @ p_cam + t.
    rotation = vertical_rotation([1.0, 0.0, 0.0])
    position = np.array([1.0, 2.0, 3.0])
    transformed = depth.backproject_background(
        depth_m, k, rotation, position, stride=5
    )
    expected_pixels_u = np.arange(0, 30, 5)
    expected_pixels_v = np.arange(0, 20, 5)
    assert transformed.shape == (len(expected_pixels_v) * len(expected_pixels_u), 3)
    cam_points = (transformed - position) @ rotation
    np.testing.assert_allclose(cam_points[:, 2], 4.0, atol=1e-9)


def test_extract_planes_ransac_recovers_floor_step_and_wall() -> None:
    depth_true, inv_model = synthetic_scene_depth()
    joints_cam = world_to_camera(FLOOR_JOINTS)
    depth_m, _ = depth.calibrate_metric_depth(inv_model, joints_cam, INTRINSICS)
    points = depth.backproject_background(depth_m, INTRINSICS, CAM_ROT, CAM_POS, stride=2)

    surfaces = depth.extract_planes_ransac(points, seed=0, max_planes=6, min_inliers=80)
    by_kind = {surface.kind: surface for surface in surfaces}
    assert {"floor", "step", "wall"} <= set(by_kind)
    assert len({surface.id for surface in surfaces}) == len(surfaces)
    for surface in surfaces:
        assert_valid_surface(surface)

    floor = by_kind["floor"]
    step = by_kind["step"]
    wall = by_kind["wall"]
    assert abs(float(floor.center[1])) < 0.06
    assert float(floor.normal @ np.array([0.0, 1.0, 0.0])) > 0.99
    assert abs(float(step.center[1]) - BENCH_Y) < 0.06
    assert float(step.normal @ np.array([0.0, 1.0, 0.0])) > 0.99
    assert abs(float(wall.center[2]) - WALL_Z) < 0.06
    assert abs(float(wall.normal[1])) < 0.25
    assert float(wall.normal @ np.array([0.0, 0.0, 1.0])) > 0.9
    assert wall.size[1] > 1.8  # tall wall, not a fence

    # Seeded extraction is deterministic.
    again = depth.extract_planes_ransac(points, seed=0, max_planes=6, min_inliers=80)
    assert [(s.id, s.kind) for s in again] == [(s.id, s.kind) for s in surfaces]
    for first, second in zip(surfaces, again):
        np.testing.assert_allclose(first.center, second.center)
        np.testing.assert_allclose(first.normal, second.normal)
        np.testing.assert_allclose(first.size, second.size)
        np.testing.assert_allclose(first.rotation, second.rotation)


def test_extract_planes_ransac_upper_step_boundary_and_tilted_normal() -> None:
    # A tilted plane whose inlier world Y median is exactly 1.8 m must still
    # classify as a step (raw mean of points @ normal would exceed 1.8).
    normal = np.array([0.1, 0.995, 0.0], dtype=np.float64)
    normal = normal / np.linalg.norm(normal)
    xs = np.linspace(0.0, 2.0, 25)
    zs = np.linspace(-1.0, 1.0, 25)
    xx, zz = np.meshgrid(xs, zs)
    yy = 1.8 - (normal[0] / normal[1]) * (xx - 1.0)
    points = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    assert float(np.median(points[:, 1])) == pytest.approx(1.8)

    surfaces = depth.extract_planes_ransac(points, seed=0, max_planes=1, min_inliers=80)
    assert len(surfaces) == 1
    assert surfaces[0].kind == "step"
    assert_valid_surface(surfaces[0])


def test_extract_planes_ransac_handles_empty_collinear_and_invalid_inputs() -> None:
    assert depth.extract_planes_ransac(np.zeros((0, 3), dtype=np.float64)) == []
    assert depth.extract_planes_ransac(np.zeros((2, 3), dtype=np.float64)) == []
    line = np.column_stack(
        [np.linspace(0.0, 2.0, 200), np.zeros(200), np.zeros(200)]
    )
    assert depth.extract_planes_ransac(line, seed=0, min_inliers=80) == []

    for bad_seed in (True, False, -1, 1.5, float("nan"), float("inf"), "0", None):
        with pytest.raises(CameraFluxError):
            depth.extract_planes_ransac(line, seed=bad_seed, min_inliers=80)
    with pytest.raises(CameraFluxError):
        depth.extract_planes_ransac(np.zeros((10, 2), dtype=np.float64))


def test_merge_depth_surfaces_keeps_base_dedups_filters_and_roundtrips() -> None:
    base_floor = Surface(
        "floor", "floor", np.array([0.0, -0.025, 0.0]), np.array([0.0, 1.0, 0.0]),
        np.array([4.0, 0.05, 4.0]), np.eye(3), 1.0,
    )
    base_step = Surface(
        "step_1", "step", np.array([0.0, 0.3, 0.0]), np.array([0.0, 1.0, 0.0]),
        np.array([1.2, 0.6, 1.0]), np.eye(3), 0.9,
    )
    base_wall = Surface(
        "wall_1", "wall", np.array([0.0, 1.0, -2.0]), np.array([0.0, 0.0, 1.0]),
        np.array([3.0, 2.0, 0.12]), np.eye(3), 0.85,
    )
    base_contacts = [
        SceneContact("LeftFoot", 0, 5, "step_1", np.array([0.0, 0.6, 0.0]),
                     np.array([0.0, 1.0, 0.0]), "auto"),
        SceneContact("RightFoot", 0, 5, "floor", np.array([0.0, 0.0, 0.0]),
                     np.array([0.0, 1.0, 0.0]), "auto"),
    ]
    base = Scene([base_floor, base_step, base_wall], base_contacts)
    base_before = copy.deepcopy(base)

    motion = make_motion(np.array([[0.0, 0.0, 0.0], [0.2, 1.7, 0.2], [-0.2, 0.1, -0.2]]))
    depth_surfaces = [
        # Duplicates of the contact-detected base surfaces.
        Surface("d_floor", "floor", np.array([0.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                np.array([4.0, 0.05, 4.0]), np.eye(3), 0.9),
        Surface("d_step_dup", "step", np.array([0.0, 0.6, 0.0]), np.array([0.0, 1.0, 0.0]),
                np.array([1.2, 0.05, 1.0]), np.eye(3), 0.9),
        Surface("d_wall_dup", "wall", np.array([0.0, 1.0, -2.0]), np.array([0.0, 0.0, 1.0]),
                np.array([3.0, 2.0, 0.12]), np.eye(3), 0.9),
        # New wall near the actor -> kept once, duplicate skipped.
        Surface("d_wall_new", "wall", np.array([-2.5, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]),
                np.array([2.0, 2.0, 0.12]), vertical_rotation([1.0, 0.0, 0.0]), 0.8),
        Surface("d_wall_new_again", "wall", np.array([-2.5, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]),
                np.array([2.0, 2.0, 0.12]), vertical_rotation([1.0, 0.0, 0.0]), 0.8),
        # Far wall -> filtered (> 4 m from actor trajectory).
        Surface("d_wall_far", "wall", np.array([-10.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]),
                np.array([2.0, 2.0, 0.12]), vertical_rotation([1.0, 0.0, 0.0]), 0.8),
        # Distinct elevated step -> kept.
        Surface("d_step_high", "step", np.array([0.0, 1.0, 0.0]), np.array([0.0, 1.0, 0.0]),
                np.array([1.2, 0.05, 1.0]), np.eye(3), 0.8),
    ]

    merged = depth.merge_depth_surfaces(base, depth_surfaces, motion=motion)

    assert [s.id for s in merged.surfaces] == [
        "floor", "step_1", "wall_1", "depth_wall_1", "depth_step_1",
    ]
    # Base surfaces and contacts are untouched.
    assert len(merged.contacts) == len(base_before.contacts)
    for left, right in zip(merged.contacts, base_before.contacts):
        assert (left.joint, left.start, left.end, left.surface_id, left.source) == (
            right.joint, right.start, right.end, right.surface_id, right.source)
        np.testing.assert_allclose(left.point, right.point)
        np.testing.assert_allclose(left.normal, right.normal)
    for left, right in zip(merged.surfaces[:3], base_before.surfaces):
        assert left.id == right.id
        np.testing.assert_allclose(left.center, right.center)
        np.testing.assert_allclose(left.size, right.size)
    for surface in merged.surfaces:
        assert_valid_surface(surface)

    roundtrip = scene_from_dict(scene_to_dict(merged))
    assert [s.id for s in roundtrip.surfaces] == [s.id for s in merged.surfaces]
    assert len(roundtrip.contacts) == len(merged.contacts)

    # No base scene: valid Scene with depth IDs only.
    only_depth = depth.merge_depth_surfaces(None, depth_surfaces[3:4], motion=motion)
    assert [s.id for s in only_depth.surfaces] == ["depth_wall_1"]
    assert scene_from_dict(scene_to_dict(only_depth)).surfaces[0].id == "depth_wall_1"


def _setup_fake_transformers(monkeypatch: pytest.MonkeyPatch, inv_map: np.ndarray) -> dict[str, Any]:
    import importlib
    import sys

    _ = importlib.import_module("transformers")

    calls: dict[str, Any] = {
        "processor_from_pretrained": [],
        "model_from_pretrained": [],
        "processor_call": [],
        "model_to": [],
        "model_eval": [],
        "model_forward": [],
    }

    class FakeProcessor:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> "FakeProcessor":
            calls["processor_from_pretrained"].append((path, dict(kwargs)))
            return cls()

        def __call__(self, *, images: Any = None, return_tensors: str | None = None) -> dict[str, Any]:
            calls["processor_call"].append((getattr(images, "shape", None), return_tensors))
            return {"pixel_values": np.zeros((1, 3, 14, 14), dtype=np.float32)}

    class FakeModel:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> "FakeModel":
            calls["model_from_pretrained"].append((path, dict(kwargs)))
            instance = cls()
            calls["model_weakref"] = weakref.ref(instance)
            return instance

        def to(self, device: Any) -> "FakeModel":
            calls["model_to"].append(device)
            return self

        def eval(self) -> "FakeModel":
            calls["model_eval"].append(True)
            return self

        def __call__(self, *, pixel_values: Any = None) -> types.SimpleNamespace:
            calls["model_forward"].append(getattr(pixel_values, "shape", None))
            return types.SimpleNamespace(predicted_depth=inv_map[None, :, :].astype(np.float32))

    # Patch the real class methods (transformers 5's lazy module replaces its
    # sys.modules entry on first attribute access, so patching the stale module
    # object's attributes would not be seen by fresh imports).
    transformers_module = sys.modules["transformers"]
    processor_cls = transformers_module.AutoImageProcessor
    transformers_module = sys.modules["transformers"]
    model_cls = transformers_module.DepthAnythingForDepthEstimation

    monkeypatch.setattr(
        processor_cls,
        "from_pretrained",
        classmethod(lambda cls, path, **kwargs: FakeProcessor.from_pretrained(path, **kwargs)),
    )
    monkeypatch.setattr(
        model_cls,
        "from_pretrained",
        classmethod(lambda cls, path, **kwargs: FakeModel.from_pretrained(path, **kwargs)),
    )
    return calls


def _write_fake_depth_weights(weights_dir: Path) -> Path:
    model_dir = weights_dir / depth.DEPTH_MODEL_DIR
    model_dir.mkdir(parents=True)
    for name in ("config.json", "preprocessor_config.json"):
        (model_dir / name).write_text("{}", encoding="utf-8")
    header = json.dumps({}).encode("utf-8")
    (model_dir / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header)
    return model_dir


def test_estimate_depth_surfaces_missing_weights_raises_actionable_error(tmp_path: Path) -> None:
    joints = FLOOR_JOINTS
    motion = make_motion(joints)
    camera, evidence = make_camera_and_evidence(joints)
    with pytest.raises(CameraFluxError) as caught:
        depth.estimate_depth_surfaces(
            tmp_path / "not_even_created.mp4",
            motion,
            camera,
            evidence,
            weights_dir=tmp_path / "weights",
        )
    message = str(caught.value)
    assert "depth-anything-v2-small" in message
    assert "missing" in message.lower()
    assert "Apache-2.0" in message


def test_estimate_depth_surfaces_offline_loading_and_cleanup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    width, height = 480, 360
    fx = fy = 440.0
    cx, cy = 240.0, 180.0
    _, inv_model = synthetic_scene_depth(width, height, fx, fy, cx, cy)
    model_dir = _write_fake_depth_weights(tmp_path / "weights")
    calls = _setup_fake_transformers(monkeypatch, inv_model)

    joints = FLOOR_JOINTS
    motion = make_motion(joints, frames=1)
    camera, evidence = make_camera_and_evidence(joints, frames=1)
    # Preserve this test's higher-resolution intrinsics in camera/evidence.
    k_hi = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])
    camera.intrinsics = k_hi
    joints_cam = world_to_camera(joints)
    uv = project_camera_points(joints_cam, k_hi)
    evidence.keypoints = np.column_stack([uv, np.ones(len(uv))])[None, :, :]

    frames = [np.zeros((height, width, 3), dtype=np.uint8)]
    monkeypatch.setattr(depth, "_read_sampled_rgb_frames", lambda path, indices: frames)

    release_calls: list[tuple[Any, Any]] = []
    original_release = depth._release_resources

    def wrapped_release(torch_module: Any, model: Any, processor: Any, device: Any) -> None:
        weak = calls.get("model_weakref")
        release_calls.append((model is None, processor is None, weak is not None and weak() is None))
        original_release(torch_module, model, processor, device)

    monkeypatch.setattr(depth, "_release_resources", wrapped_release)

    scene = depth.estimate_depth_surfaces(
        tmp_path / "clip.avi",
        motion,
        camera,
        evidence,
        weights_dir=tmp_path / "weights",
        base_scene=None,
        sample_count=1,
    )

    # Both transformers loads were offline-only and pointed at the local folder.
    assert len(calls["processor_from_pretrained"]) == 1
    assert len(calls["model_from_pretrained"]) == 1
    for path, kwargs in calls["processor_from_pretrained"] + calls["model_from_pretrained"]:
        assert Path(path) == model_dir
        assert kwargs.get("local_files_only") is True
    assert len(calls["model_to"]) == 1
    assert len(calls["model_eval"]) == 1
    assert len(calls["model_forward"]) == 1

    # Cleanup ran even on the success path, after caller-scope refs were dropped.
    assert release_calls == [(True, True, True)]

    assert scene.surfaces
    kinds = {surface.kind for surface in scene.surfaces}
    assert {"floor", "step", "wall"} <= kinds
    for surface in scene.surfaces:
        assert surface.id.startswith("depth_")
        assert_valid_surface(surface)
    roundtrip = scene_from_dict(scene_to_dict(scene))
    assert [s.id for s in roundtrip.surfaces] == [s.id for s in scene.surfaces]


@pytest.mark.parametrize("error_kind", ["runtime", "oom"])
def test_estimate_depth_surfaces_cleanup_on_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, error_kind: str
) -> None:
    import sys

    _write_fake_depth_weights(tmp_path / "weights")
    _setup_fake_transformers(monkeypatch, np.zeros((4, 4), dtype=np.float32))

    class BoomModel:
        def to(self, device: Any) -> "BoomModel":
            return self

        def eval(self) -> "BoomModel":
            return self

        def __call__(self, *, pixel_values: Any = None) -> Any:
            if error_kind == "oom":
                class OutOfMemoryError(RuntimeError):
                    pass

                raise OutOfMemoryError("CUDA out of memory")
            raise RuntimeError("inference exploded")

    model_cls = sys.modules["transformers"].DepthAnythingForDepthEstimation
    monkeypatch.setattr(
        model_cls,
        "from_pretrained",
        classmethod(lambda cls, path, **kwargs: BoomModel()),
    )
    monkeypatch.setattr(depth, "_read_sampled_rgb_frames", lambda path, indices: [np.zeros((H, W, 3), dtype=np.uint8)])

    joints = FLOOR_JOINTS
    motion = make_motion(joints)
    camera, evidence = make_camera_and_evidence(joints)

    release_calls: list[tuple[bool, bool]] = []
    original_release = depth._release_resources
    monkeypatch.setattr(
        depth,
        "_release_resources",
        lambda torch_module, model, processor, device: (
            release_calls.append((model is None, processor is None)),
            original_release(torch_module, model, processor, device),
        )[1],
    )

    if error_kind == "oom":
        with pytest.raises(CameraFluxError, match="memory"):
            depth.estimate_depth_surfaces(
                tmp_path / "clip.avi", motion, camera, evidence,
                weights_dir=tmp_path / "weights", sample_count=1,
            )
    else:
        with pytest.raises(RuntimeError, match="inference exploded"):
            depth.estimate_depth_surfaces(
                tmp_path / "clip.avi", motion, camera, evidence,
                weights_dir=tmp_path / "weights", sample_count=1,
            )
    assert release_calls == [(True, True)]


def test_release_resources_gc_before_cuda_cache_and_only_on_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class FakeCuda:
        def empty_cache(self) -> None:
            events.append("empty")

    fake_torch = types.SimpleNamespace(cuda=FakeCuda())
    monkeypatch.setattr(depth.gc, "collect", lambda: events.append("gc"))
    depth._release_resources(fake_torch, object(), object(), types.SimpleNamespace(type="cuda"))
    assert events == ["gc", "empty"]

    events.clear()
    depth._release_resources(fake_torch, object(), object(), types.SimpleNamespace(type="cpu"))
    assert events == ["gc"]

    # Must never raise even with missing/odd objects.
    depth._release_resources(None, None, None, None)
    depth._release_resources(fake_torch, object(), object(), None)


@pytest.mark.parametrize(
    ("broken_file", "payload"),
    [
        ("config.json", b""),
        ("config.json", b"{broken"),
        ("preprocessor_config.json", b"{broken"),
        ("model.safetensors", b""),
        ("model.safetensors", "truncated"),
        ("model.safetensors", b"garbage-not-a-safetensors-header"),
    ],
)
def test_damaged_depth_weights_raise_actionable_error_before_loading(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, broken_file: str, payload: bytes | str
) -> None:
    model_dir = _write_fake_depth_weights(tmp_path / "weights")
    target = model_dir / broken_file
    if payload == "truncated":
        raw = target.read_bytes()
        target.write_bytes(raw[:-1])
    else:
        assert isinstance(payload, bytes)
        target.write_bytes(payload)

    joints = FLOOR_JOINTS
    motion = make_motion(joints)
    camera, evidence = make_camera_and_evidence(joints)

    with pytest.raises(CameraFluxError) as caught:
        depth.estimate_depth_surfaces(
            tmp_path / "clip.avi",
            motion,
            camera,
            evidence,
            weights_dir=tmp_path / "weights",
            sample_count=1,
        )
    message = str(caught.value)
    assert "damaged" in message.lower()
    assert "Delete" in message
    assert str(target) in message
    assert "depth-anything" in message
    assert "re-download" in message


def _write_safetensors_header_text(path: Path, header_text: str) -> None:
    header = header_text.encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header)) + header)


@pytest.mark.parametrize(
    "header_text",
    [
        '{"w": {"dtype": "F32", "shape": [1], "data_offsets": []}}',
        '{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0]}}',
        '{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 1e400]}}',
        '{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, Infinity]}}',
        '{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, NaN]}}',
        '{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 1.0]}}',
        '{"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, true]}}',
        '{"a":' * 2000 + "1" + "}" * 2000,
    ],
)
def test_damaged_depth_safetensors_headers_raise_actionable_error(
    tmp_path: Path, header_text: str
) -> None:
    model_dir = _write_fake_depth_weights(tmp_path / "weights")
    target = model_dir / "model.safetensors"
    _write_safetensors_header_text(target, header_text)

    joints = FLOOR_JOINTS
    motion = make_motion(joints)
    camera, evidence = make_camera_and_evidence(joints)

    with pytest.raises(CameraFluxError) as caught:
        depth.estimate_depth_surfaces(
            tmp_path / "clip.avi",
            motion,
            camera,
            evidence,
            weights_dir=tmp_path / "weights",
            sample_count=1,
        )
    message = str(caught.value)
    assert "damaged" in message.lower()
    assert "Delete" in message
    assert str(target) in message


@pytest.mark.parametrize("payload", [b"[]", b'"x"', b"123", b"null", b"true"])
def test_damaged_depth_config_non_object_raises_actionable_error(
    tmp_path: Path, payload: bytes
) -> None:
    model_dir = _write_fake_depth_weights(tmp_path / "weights")
    target = model_dir / "config.json"
    target.write_bytes(payload)

    joints = FLOOR_JOINTS
    motion = make_motion(joints)
    camera, evidence = make_camera_and_evidence(joints)

    with pytest.raises(CameraFluxError) as caught:
        depth.estimate_depth_surfaces(
            tmp_path / "clip.avi",
            motion,
            camera,
            evidence,
            weights_dir=tmp_path / "weights",
            sample_count=1,
        )
    message = str(caught.value)
    assert "damaged" in message.lower()
    assert "Delete" in message
    assert str(target) in message


@pytest.mark.parametrize(
    "payload",
    [
        b'{"x": NaN}',
        b'{"x": Infinity}',
        b'{"x": -Infinity}',
        b'{"x": 1e400}',
    ],
)
def test_damaged_depth_config_nonfinite_json_raises_actionable_error(
    tmp_path: Path, payload: bytes
) -> None:
    model_dir = _write_fake_depth_weights(tmp_path / "weights")
    target = model_dir / "config.json"
    target.write_bytes(payload)

    joints = FLOOR_JOINTS
    motion = make_motion(joints)
    camera, evidence = make_camera_and_evidence(joints)

    with pytest.raises(CameraFluxError) as caught:
        depth.estimate_depth_surfaces(
            tmp_path / "clip.avi",
            motion,
            camera,
            evidence,
            weights_dir=tmp_path / "weights",
            sample_count=1,
        )
    message = str(caught.value)
    assert "damaged" in message.lower()
    assert "Delete" in message
    assert str(target) in message


@pytest.mark.parametrize(
    "exc_kind",
    [
        "os_error",
        "value_error",
        "runtime_error",
        "json_error",
        "safetensor_error",
        "type_error",
        "key_error",
        "index_error",
        "overflow_error",
        "recursion_error",
    ],
)
def test_depth_weight_load_errors_become_actionable_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, exc_kind: str
) -> None:
    import sys

    model_dir = _write_fake_depth_weights(tmp_path / "weights")
    _setup_fake_transformers(monkeypatch, np.zeros((4, 4), dtype=np.float32))

    class SafetensorError(RuntimeError):
        pass

    exc_map = {
        "os_error": OSError("cannot read weights"),
        "value_error": ValueError("invalid config"),
        "runtime_error": RuntimeError("corrupt model"),
        "json_error": json.JSONDecodeError("bad json", "{", 1),
        "safetensor_error": SafetensorError("bad tensor header"),
        "type_error": TypeError("bad header type"),
        "key_error": KeyError("data_offsets"),
        "index_error": IndexError("missing offset"),
        "overflow_error": OverflowError("number too large"),
        "recursion_error": RecursionError("maximum recursion depth exceeded"),
    }
    chosen = exc_map[exc_kind]
    model_cls = sys.modules["transformers"].DepthAnythingForDepthEstimation

    def boom(cls, path: str, **kwargs: Any) -> Any:
        raise chosen

    monkeypatch.setattr(model_cls, "from_pretrained", classmethod(boom))
    monkeypatch.setattr(
        depth, "_read_sampled_rgb_frames", lambda path, indices: [np.zeros((H, W, 3), dtype=np.uint8)]
    )

    joints = FLOOR_JOINTS
    motion = make_motion(joints)
    camera, evidence = make_camera_and_evidence(joints)

    release_calls: list[tuple[bool, bool]] = []
    original_release = depth._release_resources
    monkeypatch.setattr(
        depth,
        "_release_resources",
        lambda torch_module, model, processor, device: (
            release_calls.append((model is None, processor is None)),
            original_release(torch_module, model, processor, device),
        )[1],
    )

    with pytest.raises(CameraFluxError) as caught:
        depth.estimate_depth_surfaces(
            tmp_path / "clip.avi",
            motion,
            camera,
            evidence,
            weights_dir=tmp_path / "weights",
            sample_count=1,
        )
    message = str(caught.value)
    assert "damaged" in message.lower()
    assert "Delete" in message
    assert str(model_dir) in message
    assert "re-download" in message
    assert release_calls == [(True, True)]


def test_depth_weight_load_missing_dependency_passes_through(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys

    _write_fake_depth_weights(tmp_path / "weights")
    _setup_fake_transformers(monkeypatch, np.zeros((4, 4), dtype=np.float32))
    model_cls = sys.modules["transformers"].DepthAnythingForDepthEstimation

    def boom(cls, path: str, **kwargs: Any) -> Any:
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr(model_cls, "from_pretrained", classmethod(boom))

    joints = FLOOR_JOINTS
    motion = make_motion(joints)
    camera, evidence = make_camera_and_evidence(joints)
    with pytest.raises(ModuleNotFoundError, match="PIL"):
        depth.estimate_depth_surfaces(
            tmp_path / "clip.avi",
            motion,
            camera,
            evidence,
            weights_dir=tmp_path / "weights",
            sample_count=1,
        )


def test_depth_weight_load_oom_stays_memory_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import sys

    _write_fake_depth_weights(tmp_path / "weights")
    _setup_fake_transformers(monkeypatch, np.zeros((4, 4), dtype=np.float32))
    model_cls = sys.modules["transformers"].DepthAnythingForDepthEstimation

    def boom(cls, path: str, **kwargs: Any) -> Any:
        raise RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1024 bytes.")

    monkeypatch.setattr(model_cls, "from_pretrained", classmethod(boom))

    joints = FLOOR_JOINTS
    motion = make_motion(joints)
    camera, evidence = make_camera_and_evidence(joints)
    with pytest.raises(CameraFluxError) as caught:
        depth.estimate_depth_surfaces(
            tmp_path / "clip.avi",
            motion,
            camera,
            evidence,
            weights_dir=tmp_path / "weights",
            sample_count=1,
        )
    message = str(caught.value)
    assert "Not enough memory" in message
    assert "damaged" not in message.lower()
    assert "Delete" not in message


def test_read_sampled_rgb_frames_bad_video_and_release_on_raise(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    with pytest.raises(CameraFluxError, match="not found"):
        depth._read_sampled_rgb_frames(tmp_path / "missing.avi", [0])

    video = tmp_path / "fake.avi"
    video.write_bytes(b"not a real video")

    class IsOpenedRaisesCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            raise depth.cv2.error("isOpened decode failure")

        def release(self) -> None:
            self.released = True

    cap = IsOpenedRaisesCap()
    monkeypatch.setattr(depth.cv2, "VideoCapture", lambda *args, **kwargs: cap)
    with pytest.raises(CameraFluxError, match="decode|video"):
        depth._read_sampled_rgb_frames(video, [0])
    assert cap.released is True

    class IsOpenedFalseCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            self.released = True

    cap = IsOpenedFalseCap()
    monkeypatch.setattr(depth.cv2, "VideoCapture", lambda *args, **kwargs: cap)
    with pytest.raises(CameraFluxError, match="Cannot open"):
        depth._read_sampled_rgb_frames(video, [0])
    assert cap.released is True

    class ReadRaisesCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, Any]:
            raise depth.cv2.error("packet decode failure")

        def release(self) -> None:
            self.released = True

    cap = ReadRaisesCap()
    monkeypatch.setattr(depth.cv2, "VideoCapture", lambda *args, **kwargs: cap)
    with pytest.raises(CameraFluxError, match="decode"):
        depth._read_sampled_rgb_frames(video, [0])
    assert cap.released is True

    class ShortVideoCap:
        def __init__(self) -> None:
            self.released = False

        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, Any]:
            return False, None

        def release(self) -> None:
            self.released = True

    cap = ShortVideoCap()
    monkeypatch.setattr(depth.cv2, "VideoCapture", lambda *args, **kwargs: cap)
    with pytest.raises(CameraFluxError, match="ended early"):
        depth._read_sampled_rgb_frames(video, [0])
    assert cap.released is True

    class GoodCap:
        def __init__(self) -> None:
            self.released = False
            self._frames = [
                np.array([[[1, 2, 3]]], dtype=np.uint8),
                np.array([[[4, 5, 6]]], dtype=np.uint8),
            ]
            self._next = 0

        def isOpened(self) -> bool:
            return True

        def read(self) -> tuple[bool, Any]:
            if self._next >= len(self._frames):
                return False, None
            frame = self._frames[self._next]
            self._next += 1
            return True, frame

        def release(self) -> None:
            self.released = True

    cap = GoodCap()
    monkeypatch.setattr(depth.cv2, "VideoCapture", lambda *args, **kwargs: cap)
    frames = depth._read_sampled_rgb_frames(video, [1])
    assert cap.released is True
    assert len(frames) == 1
    np.testing.assert_array_equal(frames[0], np.array([[[6, 5, 4]]], dtype=np.uint8))


def test_depth_weights_manifest_is_optional_and_apache_2_0() -> None:
    manifest_path = Path(depth.__file__).parent / "weights.json"
    entries = json.loads(manifest_path.read_text(encoding="utf-8"))
    by_path = {entry["path"]: entry for entry in entries}
    assert set(by_path) == {
        "depth-anything-v2-small/config.json",
        "depth-anything-v2-small/preprocessor_config.json",
        "depth-anything-v2-small/model.safetensors",
    }
    for entry in entries:
        assert entry["licence"] == "Apache-2.0"
        assert entry["optional"] is True
        assert entry["url"].startswith("https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/")
        assert len(entry["sha256"]) == 64
        assert isinstance(entry["size"], int) and entry["size"] > 0
    assert by_path["depth-anything-v2-small/model.safetensors"]["size"] == 99_173_660
    assert by_path["depth-anything-v2-small/config.json"]["size"] == 950
    assert by_path["depth-anything-v2-small/preprocessor_config.json"]["size"] == 775
