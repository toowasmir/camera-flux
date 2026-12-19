"""Shared helpers for export tests (77-joint skeleton fixture, independent BVH parser)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from camera_flux.types import Motion


def random_rotations(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    q = rng.normal(size=shape + (4,))
    w, x, y, z = np.moveaxis(q / np.linalg.norm(q, axis=-1, keepdims=True), -1, 0)
    rows = [
        1 - 2 * (y * y + z * z),
        2 * (x * y - z * w),
        2 * (x * z + y * w),
        2 * (x * y + z * w),
        1 - 2 * (x * x + z * z),
        2 * (y * z - x * w),
        2 * (x * z - y * w),
        2 * (y * z + x * w),
        1 - 2 * (x * x + y * y),
    ]
    return np.stack(rows, axis=-1).reshape(shape + (3, 3))


def rot_x(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def rot_y(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def rot_z(deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def make_soma77_motion(fps: float = 30.0, frames: int = 20, seed: int = 42) -> Motion:
    """Build a synthetic 77-joint T-pose humanoid skeleton with full hands/fingers.

    Includes frame 0 = identity (T-pose), two gimbal lock frames (Y = +90 and -90 deg),
    and random rotations across all 77 joints with non-trivial rest_orientations.
    """
    names: list[str] = []
    parents: list[int] = []
    rest: list[list[float]] = []

    def add(name: str, parent_idx: int, pos: list[float]) -> int:
        idx = len(names)
        names.append(name)
        parents.append(parent_idx)
        rest.append(pos)
        return idx

    # Spine + head (9 joints: 0..8)
    hips = add("Hips", -1, [0.0, 1.0, 0.0])
    spine1 = add("Spine1", hips, [0.0, 1.12, 0.01])
    spine2 = add("Spine2", spine1, [0.0, 1.24, 0.015])
    chest = add("Chest", spine2, [0.0, 1.36, 0.01])
    upper_chest = add("UpperChest", chest, [0.0, 1.48, 0.0])
    neck1 = add("Neck1", upper_chest, [0.0, 1.56, 0.0])
    neck2 = add("Neck2", neck1, [0.0, 1.62, 0.01])
    head = add("Head", neck2, [0.0, 1.68, 0.02])
    add("HeadEnd", head, [0.0, 1.85, 0.02])

    # Arms + 5 fingers (5 joints each: meta, prox, mid, dist, tip = 25 per hand), legs added below (77 total).
    for side, s in (("Left", 1.0), ("Right", -1.0)):
        shoulder = add(f"{side}Shoulder", upper_chest, [0.06 * s, 1.46, 0.0])
        upper_arm = add(f"{side}Arm", shoulder, [0.18 * s, 1.45, 0.0])
        lower_arm = add(f"{side}ForeArm", upper_arm, [0.46 * s, 1.45, -0.02])
        hand = add(f"{side}Hand", lower_arm, [0.72 * s, 1.45, 0.0])

        finger_specs = [
            ("Thumb", [0.03 * s, -0.02, 0.04], [0.022 * s, -0.008, 0.02]),
            ("Index", [0.04 * s, 0.0, 0.03], [0.028 * s, 0.0, 0.0]),
            ("Middle", [0.04 * s, 0.0, 0.008], [0.031 * s, 0.0, 0.0]),
            ("Ring", [0.04 * s, 0.0, -0.014], [0.028 * s, 0.0, 0.0]),
            ("Pinky", [0.038 * s, -0.004, -0.034], [0.022 * s, 0.0, 0.0]),
        ]
        hand_pos = np.array(rest[hand], dtype=np.float64)
        for fname, start_off, step in finger_specs:
            cur_parent = hand
            cur_pos = hand_pos.copy()
            for k, seg_name in enumerate(("Meta", "Prox", "Mid", "Dist", "Tip")):
                off = np.array(start_off if k == 0 else step, dtype=np.float64)
                cur_pos = cur_pos + off
                cur_parent = add(f"{side}Hand{fname}{seg_name}", cur_parent, cur_pos.tolist())

    for side, s in (("Left", 1.0), ("Right", -1.0)):
        thigh = add(f"{side}UpLeg", hips, [0.1 * s, 0.94, 0.0])
        shin = add(f"{side}Leg", thigh, [0.1 * s, 0.52, -0.02])
        foot = add(f"{side}Foot", shin, [0.1 * s, 0.08, -0.03])
        ball = add(f"{side}ToeBase", foot, [0.1 * s, 0.02, 0.12])
        add(f"{side}ToeEnd", ball, [0.1 * s, 0.02, 0.21])

    assert len(names) == 77, f"Expected 77 joints, got {len(names)}"

    rng = np.random.default_rng(seed)
    rotations = random_rotations(rng, (frames, 77))
    # Frame 0: exact zero pose (T-pose)
    rotations[0] = np.eye(3)
    # Frame 1 & 2: gimbal lock on Hips and LeftArm
    if frames > 2:
        rotations[1, 0] = rot_z(35.0) @ rot_y(90.0) @ rot_x(20.0)
        rotations[2, 0] = rot_z(-42.0) @ rot_y(-90.0) @ rot_x(15.0)
        rotations[1, 10] = rot_z(12.0) @ rot_y(90.0) @ rot_x(-30.0)

    root_positions = np.array([0.0, 1.0, 0.0]) + rng.normal(scale=0.25, size=(frames, 3))
    root_positions[0] = np.array([0.0, 1.0, 0.0])

    return Motion(
        fps=fps,
        joint_names=np.array(names),
        parents=np.array(parents, dtype=np.int64),
        rest_positions=np.array(rest, dtype=np.float64),
        rest_orientations=random_rotations(rng, (77,)),
        rotations=rotations,
        root_positions=root_positions,
    )


@dataclass
class ParsedJoint:
    name: str
    parent: int
    offset: np.ndarray
    channels: list[str]
    end_site_offset: np.ndarray | None = None


@dataclass
class ParsedBVH:
    joints: list[ParsedJoint]
    frame_count: int
    frame_time_str: str
    frame_time: float
    motion_data: np.ndarray  # (T, total_channels)


def parse_bvh(path: Path) -> ParsedBVH:
    """Small independent BVH parser used to verify write_bvh without Blender."""
    text = Path(path).read_text(encoding="ascii")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines[0] != "HIERARCHY":
        raise ValueError(f"Expected HIERARCHY, got {lines[0]!r}")

    joints: list[ParsedJoint] = []
    stack: list[int] = []
    i = 1
    while i < len(lines) and lines[i] != "MOTION":
        tok = lines[i].split()
        if tok[0] in ("ROOT", "JOINT"):
            parent = stack[-1] if stack else -1
            assert lines[i + 1] == "{"
            joints.append(
                ParsedJoint(
                    name=tok[1],
                    parent=parent,
                    offset=np.zeros(3, dtype=np.float64),
                    channels=[],
                )
            )
            stack.append(len(joints) - 1)
            i += 2
        elif tok[0] == "End" and tok[1] == "Site":
            assert lines[i + 1] == "{"
            off_tok = lines[i + 2].split()
            assert off_tok[0] == "OFFSET"
            joints[stack[-1]].end_site_offset = np.array([float(v) for v in off_tok[1:4]], dtype=np.float64)
            assert lines[i + 3] == "}"
            i += 4
        elif tok[0] == "OFFSET":
            joints[stack[-1]].offset = np.array([float(v) for v in tok[1:4]], dtype=np.float64)
            i += 1
        elif tok[0] == "CHANNELS":
            count = int(tok[1])
            chans = tok[2:]
            assert len(chans) == count
            joints[stack[-1]].channels = chans
            i += 1
        elif tok[0] == "}":
            stack.pop()
            i += 1
        else:
            raise ValueError(f"Unexpected token in HIERARCHY: {lines[i]!r}")

    assert not stack
    assert lines[i] == "MOTION"
    frames_tok = lines[i + 1].split()
    assert frames_tok[0] == "Frames:"
    frame_count = int(frames_tok[1])

    ft_line = lines[i + 2]
    assert ft_line.startswith("Frame Time:")
    frame_time_str = ft_line.split(":", 1)[1].strip()
    frame_time = float(frame_time_str)

    data_rows = [[float(v) for v in ln.split()] for ln in lines[i + 3 :]]
    assert len(data_rows) == frame_count
    total_channels = sum(len(j.channels) for j in joints)
    assert all(len(row) == total_channels for row in data_rows)

    return ParsedBVH(
        joints=joints,
        frame_count=frame_count,
        frame_time_str=frame_time_str,
        frame_time=frame_time,
        motion_data=np.array(data_rows, dtype=np.float64),
    )


def bvh_fk(parsed: ParsedBVH) -> tuple[np.ndarray, np.ndarray]:
    """Compute world joint positions (T, J, 3) and rotations (T, J, 3, 3) from ParsedBVH."""
    frames = parsed.frame_count
    num_joints = len(parsed.joints)
    world_pos = np.zeros((frames, num_joints, 3), dtype=np.float64)
    world_rot = np.zeros((frames, num_joints, 3, 3), dtype=np.float64)

    col_start = 0
    axis_fn = {"Xrotation": rot_x, "Yrotation": rot_y, "Zrotation": rot_z}

    for j_idx, joint in enumerate(parsed.joints):
        n_ch = len(joint.channels)
        cols = parsed.motion_data[:, col_start : col_start + n_ch]
        col_start += n_ch

        for t in range(frames):
            pos = np.zeros(3, dtype=np.float64)
            has_pos = False
            rot = np.eye(3, dtype=np.float64)
            for c_idx, ch in enumerate(joint.channels):
                val = cols[t, c_idx]
                if ch == "Xposition":
                    pos[0] = val
                    has_pos = True
                elif ch == "Yposition":
                    pos[1] = val
                    has_pos = True
                elif ch == "Zposition":
                    pos[2] = val
                    has_pos = True
                else:
                    rot = rot @ axis_fn[ch](val)

            if joint.parent < 0:
                world_pos[t, j_idx] = pos if has_pos else joint.offset
                world_rot[t, j_idx] = rot
            else:
                p = joint.parent
                world_pos[t, j_idx] = world_pos[t, p] + world_rot[t, p] @ joint.offset
                world_rot[t, j_idx] = world_rot[t, p] @ rot

    return world_pos, world_rot


def geodesic_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    rel = np.swapaxes(r_a, -1, -2) @ r_b
    traces = np.trace(rel, axis1=-2, axis2=-1)
    cos_theta = np.clip((traces - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_theta)).max())
