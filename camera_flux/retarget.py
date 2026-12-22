"""Retarget a camera-flux motion (BVH) onto a user's character via headless Blender.

All bone recognition, hierarchy validation, rest-pose alignment, spine
distribution, scaling, and floor alignment run in pure Python + NumPy here so
they are fast and testable without Blender. ``blender/retarget.py`` only loads
the character, inserts the precomputed keyframes, and exports the FBX.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from camera_flux.export._io import atomic_write_text, cleanup_temp, create_exclusive_temp, ensure_parent_dir, replace_atomic
from camera_flux.export.blender_runner import find_blender, run_blender, validate_blender_exe, write_job_json
from camera_flux.types import CameraFluxError

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "blender" / "retarget.py"
_SUPPORTED_EXTENSIONS = {".fbx", ".glb", ".gltf", ".vrm", ".blend"}
_RETARGET_TIMEOUT_S = 300.0

# Canonical Y-up (+Y up, +Z forward, +X left) -> Blender Z-up (+Z up, -Y forward, +X left).
_BLENDER_FROM_WORLD = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# Canonical source slots mapped to SOMA names in motion.bvh.
_SLOT_TO_SOMA: dict[str, str] = {
    "hips": "Hips",
    "spine1": "Spine1",
    "spine2": "Spine2",
    "chest": "Chest",
    "neck1": "Neck1",
    "neck2": "Neck2",
    "head": "Head",
    "left_clavicle": "LeftShoulder",
    "left_upper_arm": "LeftArm",
    "left_forearm": "LeftForeArm",
    "left_hand": "LeftHand",
    "right_clavicle": "RightShoulder",
    "right_upper_arm": "RightArm",
    "right_forearm": "RightForeArm",
    "right_hand": "RightHand",
    "left_thigh": "LeftLeg",
    "left_shin": "LeftShin",
    "left_foot": "LeftFoot",
    "left_toe": "LeftToeBase",
    "right_thigh": "RightLeg",
    "right_shin": "RightShin",
    "right_foot": "RightFoot",
    "right_toe": "RightToeBase",
}

for _side_l, _side_u in (("left", "Left"), ("right", "Right")):
    for _k in (1, 2, 3):
        _SLOT_TO_SOMA[f"{_side_l}_thumb{_k}"] = f"{_side_u}HandThumb{_k}"
    for _fname in ("index", "middle", "ring", "pinky"):
        _fu = _fname.capitalize()
        _SLOT_TO_SOMA[f"{_side_l}_{_fname}_meta"] = f"{_side_u}Hand{_fu}1"
        _SLOT_TO_SOMA[f"{_side_l}_{_fname}1"] = f"{_side_u}Hand{_fu}2"
        _SLOT_TO_SOMA[f"{_side_l}_{_fname}2"] = f"{_side_u}Hand{_fu}3"
        _SLOT_TO_SOMA[f"{_side_l}_{_fname}3"] = f"{_side_u}Hand{_fu}4"

_SOMA_TO_SLOT: dict[str, str] = {v: k for k, v in _SLOT_TO_SOMA.items()}

_REQUIRED_SINGLE_SLOTS = (
    "hips",
    "left_upper_arm",
    "left_forearm",
    "left_hand",
    "right_upper_arm",
    "right_forearm",
    "right_hand",
    "left_thigh",
    "left_shin",
    "left_foot",
    "right_thigh",
    "right_shin",
    "right_foot",
)

# Bones whose rest-pose direction is aligned via shortest_arc(char_dir, src_dir) using child head.
_SWING_ALIGN_CHILD: dict[str, tuple[str, ...]] = {
    "left_upper_arm": ("left_forearm",),
    "left_forearm": ("left_hand",),
    "left_hand": ("left_middle1",),
    "right_upper_arm": ("right_forearm",),
    "right_forearm": ("right_hand",),
    "right_hand": ("right_middle1",),
    "left_thigh": ("left_shin",),
    "left_shin": ("left_foot",),
    "right_thigh": ("right_shin",),
    "right_shin": ("right_foot",),
}
for _side_l in ("left", "right"):
    _SWING_ALIGN_CHILD[f"{_side_l}_thumb1"] = (f"{_side_l}_thumb2",)
    _SWING_ALIGN_CHILD[f"{_side_l}_thumb2"] = (f"{_side_l}_thumb3",)
    for _fname in ("index", "middle", "ring", "pinky"):
        _SWING_ALIGN_CHILD[f"{_side_l}_{_fname}_meta"] = (f"{_side_l}_{_fname}1",)
        _SWING_ALIGN_CHILD[f"{_side_l}_{_fname}1"] = (f"{_side_l}_{_fname}2",)
        _SWING_ALIGN_CHILD[f"{_side_l}_{_fname}2"] = (f"{_side_l}_{_fname}3",)

# Skip twist/roll/helper/end/control bones during auto-mapping.
_SKIP_KEYWORDS = (
    "twist",
    "roll",
    "helper",
    "corrective",
    "topend",
    "headtop",
    "end",
    "ik",
    "mch",
    "org",
    "ctrl",
    "control",
    "target",
    "pole",
    "socket",
)

_PREFIX_RES = (
    re.compile(r"^[^:]+:"),  # namespace like mixamorig:, mixamorig1:, Armature:
    re.compile(r"^mixamorig\d*[_\-\s]*", re.IGNORECASE),
    re.compile(r"^bip\d*[_\-\s]+", re.IGNORECASE),
    re.compile(r"^cc[_\-\s]*base[_\-\s]+", re.IGNORECASE),
    re.compile(r"^valvebiped[_\-\s]+", re.IGNORECASE),
    re.compile(r"^def[_\-]+", re.IGNORECASE),
)

# Normalized base name -> semantic slot (side-independent names use "side" prefix placeholder).
_LIMB_BASE_ALIASES: dict[str, str] = {
    # Arms
    "shoulder": "clavicle",
    "clavicle": "clavicle",
    "collar": "clavicle",
    "collarbone": "clavicle",
    "arm": "upper_arm",
    "upperarm": "upper_arm",
    "uparm": "upper_arm",
    "forearm": "forearm",
    "lowerarm": "forearm",
    "lowarm": "forearm",
    "elbow": "forearm",
    "hand": "hand",
    "wrist": "hand",
    # Legs (Note: "leg" is disambiguated via hierarchy/sibling check!)
    "upleg": "thigh",
    "upperleg": "thigh",
    "thigh": "thigh",
    "hip": "thigh",
    "lowerleg": "shin",
    "lowleg": "shin",
    "shin": "shin",
    "calf": "shin",
    "knee": "shin",
    "foot": "foot",
    "ankle": "foot",
    "toe": "toe",
    "toes": "toe",
    "toe0": "toe",
    "toe00": "toe",
    "toebase": "toe",
    "ball": "toe",
    "foottoe": "toe",
}

_CENTER_BASE_ALIASES: dict[str, str] = {
    "hips": "hips",
    "pelvis": "hips",
    "root": "root_candidate",
    "cog": "hips",
    "waist": "spine1",
    "spine": "spine_auto",
    "spine0": "spine1",
    "spine00": "spine1",
    "spine1": "spine1",
    "spine01": "spine1",
    "spine2": "spine2",
    "spine02": "spine2",
    "spine3": "spine3",
    "spine03": "spine3",
    "spine4": "spine4",
    "spine04": "spine4",
    "spine5": "spine5",
    "spine05": "spine5",
    "abdomen": "spine1",
    "abdomenupper": "spine2",
    "chest": "chest",
    "upperchest": "upper_chest",
    "torso": "spine1",
    "neck": "neck1",
    "neck1": "neck1",
    "neck01": "neck1",
    "neck2": "neck2",
    "neck02": "neck2",
    "head": "head",
}

_FINGER_ALIASES: dict[str, str] = {
    "thumb": "thumb",
    "index": "index",
    "findex": "index",
    "middle": "middle",
    "fmiddle": "middle",
    "ring": "ring",
    "fring": "ring",
    "pinky": "pinky",
    "little": "pinky",
    "fpinky": "pinky",
}


@dataclass
class RetargetReport:
    """Summary returned by ``apply_to_character``."""

    pairs: list[tuple[str, str]]  # (source SOMA name, character bone name)
    unmapped: list[str]  # character bones left at rest pose relative to their parent
    scale: float
    warnings: list[str] = field(default_factory=list)
    floor_shift_m: float = 0.0
    armature_name: str = ""
    action_name: str = ""

    def format_short(self) -> str:
        lines = [
            f"Retargeted {len(self.pairs)} bones onto armature {self.armature_name!r} "
            f"(action {self.action_name!r}, scale={self.scale:.3f}, floor_shift={self.floor_shift_m:+.4f} m)."
        ]
        if self.unmapped:
            preview = ", ".join(self.unmapped[:8])
            suffix = f" (+{len(self.unmapped) - 8} more)" if len(self.unmapped) > 8 else ""
            lines.append(f"Left at rest ({len(self.unmapped)}): {preview}{suffix}")
        for w in self.warnings:
            lines.append(f"Warning: {w}")
        return "\n".join(lines)


@dataclass
class ParsedMotion:
    fps: float
    names: list[str]
    parents: list[int]
    rest_pos: np.ndarray  # (J, 3) Blender Z-up
    world_pos: np.ndarray  # (T, J, 3) Blender Z-up
    world_rot: np.ndarray  # (T, J, 3, 3) Blender Z-up


# ---------------------------------------------------------------------------
# Rotation & math helpers
# ---------------------------------------------------------------------------

def _rot_axis(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = float(np.cos(a)), float(np.sin(a))
    if axis == "X":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == "Y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _orthonormalize(mat: np.ndarray) -> np.ndarray:
    """Closest proper rotation matrix in SO(3) (strips scale and shear)."""
    u, _, vt = np.linalg.svd(np.asarray(mat, dtype=np.float64))
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    return r


def _shortest_arc(v_from: np.ndarray, v_to: np.ndarray) -> np.ndarray:
    """Minimum-angle rotation matrix mapping unit direction ``v_from`` to ``v_to``."""
    n1 = float(np.linalg.norm(v_from))
    n2 = float(np.linalg.norm(v_to))
    if n1 < 1e-8 or n2 < 1e-8:
        return np.eye(3, dtype=np.float64)
    a = v_from / n1
    b = v_to / n2
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if dot < -1.0 + 1e-10:
        # 180-degree rotation around any axis orthogonal to a.
        ref = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ref)
        axis /= np.linalg.norm(axis)
        return _rodrigues(axis * np.pi)
    v = np.cross(a, b)
    s = float(np.linalg.norm(v))
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - dot) / (s * s))


def _rodrigues(rotvec: np.ndarray) -> np.ndarray:
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-12:
        return np.eye(3, dtype=np.float64)
    k = rotvec / theta
    kx = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + np.sin(theta) * kx + (1.0 - np.cos(theta)) * (kx @ kx)


def _rot_to_rotvec(r: np.ndarray) -> np.ndarray:
    trace = float(np.trace(r))
    cos_t = float(np.clip((trace - 1.0) * 0.5, -1.0, 1.0))
    theta = float(np.arccos(cos_t))
    if theta < 1e-8:
        return 0.5 * np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64)
    if np.pi - theta < 1e-5:
        # Near pi: extract axis from largest diagonal of (R + I) / 2.
        diag = np.clip(0.5 * (np.diag(r) + 1.0), 0.0, 1.0)
        idx = int(np.argmax(diag))
        axis = np.zeros(3, dtype=np.float64)
        axis[idx] = np.sqrt(diag[idx])
        denom = max(2.0 * axis[idx], 1e-8)
        for j in range(3):
            if j != idx:
                axis[j] = 0.5 * (r[idx, j] + r[j, idx]) / denom
        norm = float(np.linalg.norm(axis))
        if norm > 1e-8:
            axis /= norm
        return axis * theta
    axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]], dtype=np.float64) / (2.0 * np.sin(theta))
    return axis * theta


def _rot_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to unit quaternion ``(w, x, y, z)``."""
    m = r
    t = m[0, 0] + m[1, 1] + m[2, 2]
    if t > 0.0:
        s = np.sqrt(t + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    norm = float(np.linalg.norm(q))
    return q / max(norm, 1e-12)


# ---------------------------------------------------------------------------
# BVH parser (canonical Y-up -> Blender Z-up)
# ---------------------------------------------------------------------------

def _snap_fps(raw_fps: float) -> float:
    for nominal in (24, 30, 48, 60, 120):
        ntsc = nominal * 1000.0 / 1001.0
        if abs(raw_fps - ntsc) < 5e-4:
            return ntsc
    nearest = round(raw_fps)
    if nearest >= 1 and abs(raw_fps - nearest) < 5e-4:
        return float(nearest)
    return float(raw_fps)


def parse_motion_bvh(path: Path) -> ParsedMotion:
    """Parse ``motion.bvh`` and return world-space poses in Blender Z-up coordinates."""
    bvh_path = Path(path)
    if not bvh_path.is_file():
        raise CameraFluxError(f"Motion file not found: {bvh_path}.")

    lines = [ln.strip() for ln in bvh_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
    if not lines or lines[0] != "HIERARCHY":
        raise CameraFluxError(f"Invalid BVH file (missing HIERARCHY header): {bvh_path}.")

    names: list[str] = []
    parents: list[int] = []
    offsets: list[np.ndarray] = []
    channels_list: list[list[str]] = []
    stack: list[int] = []
    i = 1
    while i < len(lines) and lines[i] != "MOTION":
        tok = lines[i].split()
        if tok[0] in ("ROOT", "JOINT"):
            names.append(tok[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(np.zeros(3, dtype=np.float64))
            channels_list.append([])
            stack.append(len(names) - 1)
            i += 2 if i + 1 < len(lines) and lines[i + 1] == "{" else 1
        elif tok[0] == "End" and len(tok) > 1 and tok[1] == "Site":
            # Skip End Site block.
            i += 1
            depth = 0
            while i < len(lines):
                if lines[i] == "{":
                    depth += 1
                elif lines[i] == "}":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
        elif tok[0] == "OFFSET":
            offsets[stack[-1]] = np.array([float(v) for v in tok[1:4]], dtype=np.float64)
            i += 1
        elif tok[0] == "CHANNELS":
            count = int(tok[1])
            channels_list[stack[-1]] = tok[2 : 2 + count]
            i += 1
        elif tok[0] == "}":
            stack.pop()
            i += 1
        else:
            i += 1

    if i >= len(lines) or lines[i] != "MOTION":
        raise CameraFluxError(f"Invalid BVH file (missing MOTION section): {bvh_path}.")
    frame_count = int(lines[i + 1].split()[1])
    frame_time = float(lines[i + 2].split(":", 1)[1].strip())
    if frame_count < 1 or frame_time <= 0.0:
        raise CameraFluxError(f"Invalid BVH timing in {bvh_path}: frames={frame_count}, frame_time={frame_time}.")

    fps = _snap_fps(1.0 / frame_time)
    data = np.array([[float(v) for v in ln.split()] for ln in lines[i + 3 : i + 3 + frame_count]], dtype=np.float64)
    if data.shape[0] != frame_count:
        raise CameraFluxError(f"BVH frame count mismatch in {bvh_path}: header={frame_count}, rows={data.shape[0]}.")

    num_joints = len(names)
    rest_canon = np.zeros((num_joints, 3), dtype=np.float64)
    for j in range(num_joints):
        p = parents[j]
        rest_canon[j] = offsets[j] if p < 0 else rest_canon[p] + offsets[j]

    world_pos_canon = np.zeros((frame_count, num_joints, 3), dtype=np.float64)
    world_rot_canon = np.zeros((frame_count, num_joints, 3, 3), dtype=np.float64)

    col = 0
    for j in range(num_joints):
        chans = channels_list[j]
        vals = data[:, col : col + len(chans)]
        col += len(chans)
        p = parents[j]
        off = offsets[j]
        has_pos = any(c.endswith("position") for c in chans)

        for t in range(frame_count):
            pos = np.zeros(3, dtype=np.float64)
            rot = np.eye(3, dtype=np.float64)
            for ci, ch in enumerate(chans):
                v = float(vals[t, ci])
                if ch == "Xposition":
                    pos[0] = v
                elif ch == "Yposition":
                    pos[1] = v
                elif ch == "Zposition":
                    pos[2] = v
                elif ch == "Xrotation":
                    rot = rot @ _rot_axis("X", v)
                elif ch == "Yrotation":
                    rot = rot @ _rot_axis("Y", v)
                elif ch == "Zrotation":
                    rot = rot @ _rot_axis("Z", v)
            if p < 0:
                world_pos_canon[t, j] = pos if has_pos else off
                world_rot_canon[t, j] = rot
            else:
                world_pos_canon[t, j] = world_pos_canon[t, p] + world_rot_canon[t, p] @ off
                world_rot_canon[t, j] = world_rot_canon[t, p] @ rot

    # Convert canonical Y-up poses into Blender Z-up coordinates.
    m = _BLENDER_FROM_WORLD
    rest_b = rest_canon @ m.T
    pos_b = world_pos_canon @ m.T
    rot_b = np.einsum("ij,tnjk,lk->tnil", m, world_rot_canon, m)

    return ParsedMotion(
        fps=fps,
        names=names,
        parents=parents,
        rest_pos=rest_b,
        world_pos=pos_b,
        world_rot=rot_b,
    )


# ---------------------------------------------------------------------------
# Bone-name normalization, auto-mapping, validation, template writer
# ---------------------------------------------------------------------------

def normalize_bone_name(name: str) -> tuple[str, str | None]:
    """Return ``(normalized_base, side)`` where ``side`` is ``'L'``, ``'R'``, or ``None``."""
    s = name.strip()
    side: str | None = None

    # VRM prefix carries side explicitly (J_Bip_L_*, J_Bip_R_*, J_Bip_C_*).
    m_vrm = re.match(r"^J_Bip_([LRC])_(.+)$", s, re.IGNORECASE)
    if m_vrm:
        sc = m_vrm.group(1).upper()
        side = sc if sc in ("L", "R") else None
        s = m_vrm.group(2)

    # Strip known rig/namespace prefixes.
    for rx in _PREFIX_RES:
        m = rx.match(s)
        if m:
            s = s[m.end() :]

    # Detect suffix side markers (.L, _l, -L, _left, .right, etc.).
    m_suf = re.match(r"^(.+?)[._\-\s]+(left|right|l|r)$", s, re.IGNORECASE)
    if m_suf and side is None:
        tok = m_suf.group(2).lower()
        side = "L" if tok.startswith("l") else "R"
        s = m_suf.group(1)

    # Detect prefix side markers (Left*, Right*, L_*, R_*).
    if side is None:
        m_pre_sep = re.match(r"^(left|right|l|r)[._\-\s]+(.+)$", s, re.IGNORECASE)
        if m_pre_sep:
            tok = m_pre_sep.group(1).lower()
            side = "L" if tok.startswith("l") else "R"
            s = m_pre_sep.group(2)
        else:
            m_pre_word = re.match(r"^(left|right)(.+)$", s, re.IGNORECASE)
            if m_pre_word and len(m_pre_word.group(2)) >= 2:
                tok = m_pre_word.group(1).lower()
                side = "L" if tok == "left" else "R"
                s = m_pre_word.group(2)

    # Compact alphanumeric key.
    base = re.sub(r"[._\-\s]+", "", s).lower()
    return base, side


def _is_skippable_bone(raw_name: str) -> bool:
    """Return True for twist, roll, helper, end, control, or Rigify-segment bones."""
    lower = raw_name.lower()
    # Skip Rigify non-deform control/mechanism/org bones explicitly.
    if lower.startswith(("org-", "mch-", "ctrl-", "ik-")):
        return True
    # Skip Rigify numbered limb twist segments like DEF-upper_arm.L.001 / DEF-thigh.R.001.
    if re.search(r"\.[lr]\.\d{3}$", lower):
        return True
    base = re.sub(r"[._\-\s]+", "", lower)
    if any(k in base for k in ("twist", "roll", "helper", "corrective", "headtop", "topend", "toeend", "footend", "handend")):
        return True
    if re.search(r"(?:^|[._\-\s])(end|ik|pole|target|socket)(?:$|[._\-\s])", lower):
        return True
    return False


def _match_finger_base(base: str) -> str | None:
    """Match normalized finger base strings across Mixamo, Unreal, Unity, VRM, Rigify, and 3ds Max Biped."""
    # 3ds Max Biped: Finger0/01/02 = thumb, Finger1/11/12 = index, ..., Finger4/41/42 = pinky.
    m_bip = re.match(r"^finger([0-4])([0-2]?)$", base)
    if m_bip:
        fname = ("thumb", "index", "middle", "ring", "pinky")[int(m_bip.group(1))]
        sub = m_bip.group(2)
        seg_idx = 1 if sub == "" else (int(sub) + 1)
        if 1 <= seg_idx <= 3:
            return f"{fname}{seg_idx}"
        return None

    # Strip optional leading "hand" (Mixamo: LeftHandIndex1 -> handindex1).
    b = base[4:] if base.startswith("hand") and len(base) > 4 else base
    # Skip fingertip leaf 4 on 4-bone Mixamo hands (no metacarpal).
    m_meta = re.match(r"^(index|findex|middle|fmiddle|ring|fring|pinky|little|fpinky)(?:metacarpal|meta|00?)$", b)
    if m_meta:
        return f"{_FINGER_ALIASES[m_meta.group(1)]}_meta"

    m_num = re.match(r"^(thumb|index|findex|middle|fmiddle|ring|fring|pinky|little|fpinky)0?([1-4])$", b)
    if m_num:
        fname = _FINGER_ALIASES[m_num.group(1)]
        idx = int(m_num.group(2))
        if fname == "thumb" and idx <= 3:
            return f"thumb{idx}"
        if fname != "thumb" and idx <= 3:
            return f"{fname}{idx}"
        return None

    m_word = re.match(r"^(thumb|index|middle|ring|pinky|little)(proximal|intermediate|distal|metacarpal)$", b)
    if m_word:
        fname = _FINGER_ALIASES[m_word.group(1)]
        seg = m_word.group(2)
        if seg == "metacarpal":
            return f"{fname}_meta" if fname != "thumb" else "thumb1"
        idx = {"proximal": 1, "intermediate": 2, "distal": 3}[seg]
        return f"{fname}{idx}"

    return None


def _build_bone_graph(bones: list[dict[str, Any]]) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
    by_name = {b["name"]: b for b in bones}
    children: dict[str, list[str]] = {b["name"]: [] for b in bones}
    for b in bones:
        p = b.get("parent")
        if p in children:
            children[p].append(b["name"])
    return by_name, children


def _is_descendant(by_name: dict[str, dict[str, Any]], child: str, ancestor: str) -> bool:
    cur = by_name[child].get("parent")
    seen: set[str] = set()
    while cur is not None and cur not in seen:
        if cur == ancestor:
            return True
        seen.add(cur)
        cur = by_name[cur].get("parent") if cur in by_name else None
    return False


def _depth_from_root(by_name: dict[str, dict[str, Any]], name: str) -> int:
    d = 0
    cur = by_name[name].get("parent")
    seen: set[str] = set()
    while cur is not None and cur not in seen:
        d += 1
        seen.add(cur)
        cur = by_name[cur].get("parent") if cur in by_name else None
    return d


def _is_ancestor_of_any(by_name: dict[str, dict[str, Any]], candidate: str, targets: list[str]) -> bool:
    return any(_is_descendant(by_name, t, candidate) for t in targets)


def auto_map_bones(bones: list[dict[str, Any]]) -> tuple[dict[str, str], list[str], list[str]]:
    """Auto-map character bones into semantic slots.

    Returns ``(mapping_slot_to_bone, spine_chain, neck_chain)``.
    """
    by_name, _children = _build_bone_graph(bones)
    mapping: dict[str, str] = {}
    spine_candidates: list[str] = []
    neck_candidates: list[str] = []
    ambiguous_legs: dict[str, str] = {}
    rigify_spine: list[str] = []

    # Check if this is a Rigify DEF-spine* rig (DEF-spine, DEF-spine.001..006).
    has_rigify_def = any(b["name"].lower().startswith("def-spine") for b in bones)
    if has_rigify_def:
        for b in bones:
            nm = b["name"]
            if nm.lower().startswith("def-spine") and not _is_skippable_bone(nm):
                rigify_spine.append(nm)
        rigify_spine.sort(key=lambda n: _depth_from_root(by_name, n))

    # First pass: collect unambiguous matches (side limbs, fingers, head, neck, hips, spine).
    has_explicit_thigh = {"L": False, "R": False}
    has_explicit_shin = {"L": False, "R": False}

    parsed: list[tuple[str, str, str | None]] = []
    for b in bones:
        nm = b["name"]
        if _is_skippable_bone(nm):
            continue
        base, side = normalize_bone_name(nm)
        parsed.append((nm, base, side))
        if side in ("L", "R"):
            alias = _LIMB_BASE_ALIASES.get(base)
            if alias == "thigh":
                has_explicit_thigh[side] = True
            elif alias == "shin":
                has_explicit_shin[side] = True

    def _put(slot: str, bone_name: str) -> None:
        if slot not in mapping and bone_name not in mapping.values():
            mapping[slot] = bone_name

    # Prefer DEF-* deform bones over non-DEF duplicates if Rigify is present.
    def _priority(nm: str) -> int:
        if nm.lower().startswith("def-"):
            return 0
        return 1

    parsed.sort(key=lambda item: (_priority(item[0]), item[0]))

    # Collect all parsed bones first, then apply a trailing-number fallback
    # (e.g. Hips_01 -> hips, Head_01 -> head) only when the match stays unique.
    def _direct_slot(nm: str, base: str, side: str | None) -> str | None:
        if side in ("L", "R"):
            sp = "left" if side == "L" else "right"
            if base == "leg":
                if has_explicit_thigh[side]:
                    return f"{sp}_shin"
                if has_explicit_shin[side]:
                    return f"{sp}_thigh"
                return None
            alias = _LIMB_BASE_ALIASES.get(base)
            if alias is not None:
                return f"{sp}_{alias}"
            fslot = _match_finger_base(base)
            if fslot is not None:
                return f"{sp}_{fslot}"
            return None
        alias = _CENTER_BASE_ALIASES.get(base)
        if alias in ("hips", "head"):
            return alias
        return None

    for nm, base, side in parsed:
        if has_rigify_def and not nm.lower().startswith("def-"):
            continue
        if side in ("L", "R"):
            side_prefix = "left" if side == "L" else "right"
            if base == "leg":
                if has_explicit_thigh[side]:
                    _put(f"{side_prefix}_shin", nm)
                elif has_explicit_shin[side]:
                    _put(f"{side_prefix}_thigh", nm)
                else:
                    ambiguous_legs[side] = nm
                continue
            alias = _LIMB_BASE_ALIASES.get(base)
            if alias is not None:
                _put(f"{side_prefix}_{alias}", nm)
                continue
            fslot = _match_finger_base(base)
            if fslot is not None:
                _put(f"{side_prefix}_{fslot}", nm)
                continue
        else:
            if nm in rigify_spine:
                continue
            alias = _CENTER_BASE_ALIASES.get(base)
            if alias == "hips":
                _put("hips", nm)
            elif alias == "head":
                _put("head", nm)
            elif alias in ("neck1", "neck2"):
                neck_candidates.append(nm)
            elif alias in ("spine_auto", "spine1", "spine2", "spine3", "spine4", "spine5", "chest", "upper_chest"):
                spine_candidates.append(nm)

    # Trailing-number fallback (e.g. Hips_01, Head_01, LeftArm_01) for unmatched slots,
    # accepted only when exactly one bone maps to that slot.
    fallback_candidates: dict[str, list[str]] = {}
    for nm, base, side in parsed:
        if has_rigify_def and not nm.lower().startswith("def-"):
            continue
        if nm in mapping.values() or nm in spine_candidates or nm in neck_candidates or nm in rigify_spine:
            continue
        if _direct_slot(nm, base, side) is not None:
            continue
        m_trail = re.match(r"^([a-z]+?)(?:0?\d+)$", base)
        if not m_trail:
            continue
        stripped = m_trail.group(1)
        if stripped in ("spine", "neck", "finger", "thumb", "index", "middle", "ring", "pinky", "little", "findex", "fmiddle", "fring", "fpinky"):
            continue
        slot = _direct_slot(nm, stripped, side)
        if slot is not None and slot not in mapping:
            fallback_candidates.setdefault(slot, []).append(nm)
    for slot, cands in fallback_candidates.items():
        if len(cands) == 1:
            _put(slot, cands[0])

    # Disambiguate rare "leg" without explicit thigh/shin by checking parent.
    for side, nm in ambiguous_legs.items():
        side_prefix = "left" if side == "L" else "right"
        if f"{side_prefix}_shin" not in mapping:
            _put(f"{side_prefix}_shin", nm)
        elif f"{side_prefix}_thigh" not in mapping:
            _put(f"{side_prefix}_thigh", nm)

    # Rigify spine chain splitting: hips -> spine -> (arms attach at chest) -> neck -> head.
    if rigify_spine:
        mapping["hips"] = rigify_spine[0]
        arm_parents = [
            by_name[mapping[s]].get("parent")
            for s in ("left_clavicle", "right_clavicle", "left_upper_arm", "right_upper_arm")
            if s in mapping
        ]
        chest_idx = len(rigify_spine) - 1
        for idx, nm in enumerate(rigify_spine):
            if any(p == nm or (p and _is_descendant(by_name, p, nm)) for p in arm_parents):
                chest_idx = idx
        spine_candidates = rigify_spine[1 : chest_idx + 1]
        tail = rigify_spine[chest_idx + 1 :]
        if tail:
            mapping["head"] = tail[-1]
            neck_candidates = tail[:-1]

    # Order spine & neck chains strictly bottom-to-top and ensure hips is an ancestor.
    if "hips" in mapping:
        hips_nm = mapping["hips"]
        spine_candidates = [s for s in spine_candidates if _is_descendant(by_name, s, hips_nm)]
        neck_candidates = [n for n in neck_candidates if _is_descendant(by_name, n, hips_nm)]
    spine_chain = sorted(dict.fromkeys(spine_candidates), key=lambda n: _depth_from_root(by_name, n))
    neck_chain = sorted(dict.fromkeys(neck_candidates), key=lambda n: _depth_from_root(by_name, n))

    # Populate representative slots for reporting / template compatibility.
    if spine_chain:
        mapping["spine1"] = spine_chain[0]
        if len(spine_chain) >= 2:
            mapping["chest"] = spine_chain[-1]
        if len(spine_chain) >= 3:
            mapping["spine2"] = spine_chain[len(spine_chain) // 2]
    if neck_chain:
        mapping["neck1"] = neck_chain[0]
        if len(neck_chain) >= 2:
            mapping["neck2"] = neck_chain[-1]

    return mapping, spine_chain, neck_chain


def _missing_required(mapping: dict[str, str], spine_chain: list[str]) -> list[str]:
    missing = [s for s in _REQUIRED_SINGLE_SLOTS if s not in mapping]
    if not spine_chain:
        missing.append("spine (at least one, e.g. Spine1 or Chest)")
    if "head" not in mapping and "neck1" not in mapping:
        missing.append("head or neck")
    return missing


def load_custom_bone_map(
    map_path: Path,
    bones: list[dict[str, Any]],
) -> tuple[dict[str, str], list[str], list[str]]:
    """Load user JSON ``{"Hips": "pelvis", ...}`` and extract spine/neck chains."""
    path = Path(map_path)
    if not path.is_file():
        raise CameraFluxError(f"Bone map file not found: {path}.")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CameraFluxError(f"Could not read bone map {path}: {exc}.") from exc
    if not isinstance(raw, dict):
        raise CameraFluxError(f"Bone map {path} must be a JSON object mapping our bone names to character bone names.")

    by_name, _ = _build_bone_graph(bones)
    mapping: dict[str, str] = {}
    spine_chain: list[str] = []
    neck_chain: list[str] = []

    for src_name, dst_name in raw.items():
        if str(src_name).startswith("_") or not dst_name:
            continue
        dst = str(dst_name)
        if dst not in by_name:
            raise CameraFluxError(
                f"Bone map {path} maps {src_name!r} -> {dst!r}, which does not exist in the character armature."
            )
        slot = _SOMA_TO_SLOT.get(str(src_name))
        if slot is None:
            raise CameraFluxError(
                f"Bone map {path} uses unknown source bone name {src_name!r}."
            )
        mapping[slot] = dst
        if slot in ("spine1", "spine2", "chest"):
            spine_chain.append(dst)
        elif slot in ("neck1", "neck2"):
            neck_chain.append(dst)

    spine_chain = sorted(dict.fromkeys(spine_chain), key=lambda n: _depth_from_root(by_name, n))
    neck_chain = sorted(dict.fromkeys(neck_chain), key=lambda n: _depth_from_root(by_name, n))
    return mapping, spine_chain, neck_chain


def write_bone_map_template(
    template_path: Path,
    mapping: dict[str, str],
    missing: list[str],
    bones: list[dict[str, Any]],
) -> None:
    """Write a starter ``bones.json`` template beside the output with found bones as a guide."""
    payload: dict[str, Any] = {
        "_help": "Fill in the empty character bone names below and re-run with --bones bones.json.",
        "_missing_required": missing,
        "_found_bones": [b["name"] for b in bones],
    }
    for slot, soma_name in _SLOT_TO_SOMA.items():
        val = mapping.get(slot, "")
        if val or slot in _REQUIRED_SINGLE_SLOTS or slot in ("spine1", "chest", "neck1", "head", "left_clavicle", "right_clavicle", "left_toe", "right_toe"):
            payload[soma_name] = val
    atomic_write_text(template_path, json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def validate_mapping(
    bones: list[dict[str, Any]],
    mapping: dict[str, str],
    spine_chain: list[str],
    neck_chain: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate hierarchy and left/right orientation; return character ``(left, forward, up)``."""
    by_name, _ = _build_bone_graph(bones)

    # Check duplicate target bones.
    seen_dst: dict[str, str] = {}
    for slot, dst in mapping.items():
        if dst in seen_dst:
            raise CameraFluxError(
                f"Invalid bone map: both {seen_dst[dst]!r} and {slot!r} map to character bone {dst!r}."
            )
        seen_dst[dst] = slot

    hips = mapping["hips"]
    top_spine = spine_chain[-1]

    # Hips must be a common ancestor of every mapped bone.
    for slot, dst in mapping.items():
        if dst == hips:
            continue
        if not _is_descendant(by_name, dst, hips):
            raise CameraFluxError(
                f"Bone hierarchy mismatch: {dst!r} (mapped to {slot}) is not a descendant of hips {hips!r}."
            )

    # Spine chain strictly ordered parent -> child.
    for i in range(1, len(spine_chain)):
        if not _is_descendant(by_name, spine_chain[i], spine_chain[i - 1]):
            raise CameraFluxError(
                f"Spine bone order mismatch: {spine_chain[i]!r} is not a descendant of {spine_chain[i - 1]!r}."
            )

    # Arm and leg chains.
    for side in ("left", "right"):
        if f"{side}_clavicle" in mapping:
            if not _is_descendant(by_name, mapping[f"{side}_upper_arm"], mapping[f"{side}_clavicle"]):
                raise CameraFluxError(
                    f"Hierarchy mismatch: {mapping[f'{side}_upper_arm']!r} is not under {mapping[f'{side}_clavicle']!r}."
                )
        for parent_slot, child_slot in (
            (f"{side}_upper_arm", f"{side}_forearm"),
            (f"{side}_forearm", f"{side}_hand"),
            (f"{side}_thigh", f"{side}_shin"),
            (f"{side}_shin", f"{side}_foot"),
        ):
            if not _is_descendant(by_name, mapping[child_slot], mapping[parent_slot]):
                raise CameraFluxError(
                    f"Hierarchy mismatch: {mapping[child_slot]!r} ({child_slot}) is not a descendant of "
                    f"{mapping[parent_slot]!r} ({parent_slot})."
                )
        if f"{side}_toe" in mapping:
            if not _is_descendant(by_name, mapping[f"{side}_toe"], mapping[f"{side}_foot"]):
                raise CameraFluxError(
                    f"Hierarchy mismatch: {mapping[f'{side}_toe']!r} is not a descendant of {mapping[f'{side}_foot']!r}."
                )

    for neck_or_head in list(neck_chain) + ([mapping["head"]] if "head" in mapping else []):
        if not _is_descendant(by_name, neck_or_head, top_spine):
            raise CameraFluxError(
                f"Hierarchy mismatch: {neck_or_head!r} is not a descendant of chest bone {top_spine!r}."
            )

    # Rest-pose left/right check in Blender world space (Z-up).
    def _head(slot: str) -> np.ndarray:
        return np.asarray(by_name[mapping[slot]]["head_world"], dtype=np.float64)

    arm_vec = _head("left_upper_arm") - _head("right_upper_arm")
    leg_vec = _head("left_thigh") - _head("right_thigh")
    arm_xy = np.array([arm_vec[0], arm_vec[1], 0.0], dtype=np.float64)
    leg_xy = np.array([leg_vec[0], leg_vec[1], 0.0], dtype=np.float64)

    if float(np.linalg.norm(arm_xy)) < 1e-4 and float(np.linalg.norm(leg_xy)) < 1e-4:
        raise CameraFluxError("Cannot determine character left/right direction: shoulders and hips overlap horizontally.")

    left_dir = arm_xy if float(np.linalg.norm(arm_xy)) >= float(np.linalg.norm(leg_xy)) else leg_xy
    left_dir /= float(np.linalg.norm(left_dir))

    if float(np.linalg.norm(arm_xy)) > 1e-4 and float(np.linalg.norm(leg_xy)) > 1e-4:
        if float(np.dot(arm_xy / np.linalg.norm(arm_xy), leg_xy / np.linalg.norm(leg_xy))) < 0.0:
            raise CameraFluxError(
                "Left and right bones appear swapped between arms and legs. "
                "Check the bone map and re-run with --bones."
            )

    up_dir = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    forward_dir = np.cross(left_dir, up_dir)
    forward_dir /= float(np.linalg.norm(forward_dir))

    # Forward cue check catches simultaneous swap of both arms and legs.
    toe_dots: list[float] = []
    for side in ("left", "right"):
        if f"{side}_toe" in mapping:
            tv = _head(f"{side}_toe") - _head(f"{side}_foot")
            tv_xy = np.array([tv[0], tv[1], 0.0], dtype=np.float64)
            tv_len = float(np.linalg.norm(tv_xy))
            if tv_len > 0.01:
                toe_dots.append(float(np.dot(tv_xy / tv_len, forward_dir)))
    if toe_dots and float(np.mean(toe_dots)) < -0.2:
        raise CameraFluxError(
            "Left and right bones appear swapped in the character rest pose (toes point backwards). "
            "Check the bone map and re-run with --bones."
        )

    if not toe_dots:
        knee_dots: list[float] = []
        for side in ("left", "right"):
            mid = 0.5 * (_head(f"{side}_thigh") + _head(f"{side}_foot"))
            bend = _head(f"{side}_shin") - mid
            bend_xy = np.array([bend[0], bend[1], 0.0], dtype=np.float64)
            bl = float(np.linalg.norm(bend_xy))
            if bl > 0.005:
                knee_dots.append(float(np.dot(bend_xy / bl, forward_dir)))
        if knee_dots and float(np.mean(knee_dots)) < -0.2:
            raise CameraFluxError(
                "Left and right bones appear swapped in the character rest pose (knees bend backwards). "
                "Check the bone map and re-run with --bones."
            )

    return left_dir, forward_dir, up_dir


def select_armature(
    armatures: list[dict[str, Any]],
    bone_map_path: Path | None,
) -> tuple[dict[str, Any], dict[str, str], list[str], list[str]]:
    """Choose the character armature or raise a clear ``CameraFluxError``."""
    if not armatures:
        raise CameraFluxError("No armature (skeleton) found in the character file.")

    if len(armatures) == 1:
        arm = armatures[0]
        if bone_map_path is not None:
            m, sp, nk = load_custom_bone_map(bone_map_path, arm["bones"])
        else:
            m, sp, nk = auto_map_bones(arm["bones"])
        return arm, m, sp, nk

    # Multiple armatures: prefer ones with a bound mesh AND all required bones.
    candidates: list[tuple[dict[str, Any], dict[str, str], list[str], list[str]]] = []
    for arm in armatures:
        if not arm.get("bound_meshes"):
            continue
        if bone_map_path is not None:
            try:
                m, sp, nk = load_custom_bone_map(bone_map_path, arm["bones"])
            except CameraFluxError:
                continue
        else:
            m, sp, nk = auto_map_bones(arm["bones"])
        if not _missing_required(m, sp):
            candidates.append((arm, m, sp, nk))

    if len(candidates) == 1:
        return candidates[0]

    summary = ", ".join(
        f"{a['name']!r} (meshes={a.get('bound_meshes', [])}, bones={len(a['bones'])})"
        for a in armatures
    )
    raise CameraFluxError(
        f"Found {len(armatures)} armatures and could not pick one unambiguously: {summary}. "
        "Keep only the character armature in the file."
    )


# ---------------------------------------------------------------------------
# Retargeting math (pure NumPy)
# ---------------------------------------------------------------------------

def _source_leg_length(src: ParsedMotion) -> float:
    idx = {n: i for i, n in enumerate(src.names)}
    lengths = []
    for side in ("Left", "Right"):
        thigh = src.rest_pos[idx[f"{side}Shin"]] - src.rest_pos[idx[f"{side}Leg"]]
        shin = src.rest_pos[idx[f"{side}Foot"]] - src.rest_pos[idx[f"{side}Shin"]]
        lengths.append(float(np.linalg.norm(thigh) + np.linalg.norm(shin)))
    return float(np.mean(lengths))


def _char_leg_length(by_name: dict[str, dict[str, Any]], mapping: dict[str, str]) -> float:
    def _h(slot: str) -> np.ndarray:
        return np.asarray(by_name[mapping[slot]]["head_world"], dtype=np.float64)

    lengths = []
    for side in ("left", "right"):
        thigh = _h(f"{side}_shin") - _h(f"{side}_thigh")
        shin = _h(f"{side}_foot") - _h(f"{side}_shin")
        lengths.append(float(np.linalg.norm(thigh) + np.linalg.norm(shin)))
    return float(np.mean(lengths))


def _unwrap_rotvec_sequence(rotvecs: np.ndarray) -> np.ndarray:
    """Keep rotation vectors continuous across +/- pi boundaries."""
    out = rotvecs.copy()
    for t in range(1, len(out)):
        norm = float(np.linalg.norm(out[t]))
        if norm < 1e-8:
            continue
        if float(np.dot(out[t], out[t - 1])) < 0.0:
            axis = out[t] / norm
            alt = axis * (norm - 2.0 * np.pi)
            if float(np.linalg.norm(alt - out[t - 1])) < float(np.linalg.norm(out[t] - out[t - 1])):
                out[t] = alt
    return out


def _compute_heading_alignment(
    src: ParsedMotion,
    left_dir: np.ndarray,
    forward_dir: np.ndarray,
    up_dir: np.ndarray,
    *,
    keep_heading: bool,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return ``(q_char, q_align, warnings)`` for heading alignment around world +Z.

    ``q_char`` maps canonical source T-pose axes onto the character's rest frame.
    When ``keep_heading=False``, ``q_align`` adds the vertical-axis yaw turn so
    the actor's hips in the first clear frame (derived from the line between the
    thighs and world up) face the character's own forward direction. If the actor
    starts sideways, that starting direction becomes "forward".
    """
    q_char = _orthonormalize(np.column_stack([left_dir, -forward_dir, up_dir]))
    if keep_heading:
        return q_char, q_char, []

    src_idx = {n: i for i, n in enumerate(src.names)}
    warnings: list[str] = []
    l_leg = src_idx.get("LeftLeg")
    r_leg = src_idx.get("RightLeg")
    hips = src_idx.get("Hips")
    chest = src_idx.get("Chest", src_idx.get("Spine1"))

    if l_leg is None or r_leg is None:
        warnings.append("Could not determine starting heading (missing leg joints); kept video heading.")
        return q_char, q_char, warnings

    rest_hip_width = float(np.linalg.norm(src.rest_pos[l_leg] - src.rest_pos[r_leg]))
    min_xy = max(0.01, 0.2 * rest_hip_width)
    frames = src.world_pos.shape[0]
    chosen_frame: int | None = None
    src_left_xy: np.ndarray | None = None

    for t in range(frames):
        # Skip lying-down or upside-down frames before trusting the thigh line.
        if hips is not None and chest is not None:
            torso = src.world_pos[t, chest] - src.world_pos[t, hips]
            torso_len = float(np.linalg.norm(torso))
            if torso_len > 1e-4 and float(torso[2]) / torso_len <= 0.3:
                continue
        hip_vec = src.world_pos[t, l_leg] - src.world_pos[t, r_leg]
        hip_xy = np.array([hip_vec[0], hip_vec[1], 0.0], dtype=np.float64)
        xy_len = float(np.linalg.norm(hip_xy))
        if xy_len >= min_xy:
            chosen_frame = t
            src_left_xy = hip_xy / xy_len
            break

    if chosen_frame is None or src_left_xy is None:
        warnings.append(
            "Could not determine a clear starting heading (body may be lying down or upside down); "
            "kept video heading."
        )
        return q_char, q_char, warnings

    if chosen_frame > 0:
        warnings.append(
            f"Heading in frame 1 was unclear (body lying down or upside down); "
            f"aligned forward direction using frame {chosen_frame + 1}."
        )

    src_fwd_xy = np.cross(src_left_xy, up_dir)
    src_fwd_xy /= float(np.linalg.norm(src_fwd_xy))
    q_src = _orthonormalize(np.column_stack([src_left_xy, -src_fwd_xy, up_dir]))
    q_align = _orthonormalize(q_char @ q_src.T)
    return q_char, q_align, warnings


def compute_retarget_data(
    src: ParsedMotion,
    armature: dict[str, Any],
    mapping: dict[str, str],
    spine_chain: list[str],
    neck_chain: list[str],
    left_dir: np.ndarray,
    forward_dir: np.ndarray,
    up_dir: np.ndarray,
    *,
    keep_heading: bool = False,
) -> tuple[list[str], str, np.ndarray, np.ndarray, float, float, list[tuple[str, str]], list[str], list[str], np.ndarray]:
    """Compute per-frame local bone quaternions (T, B, 4) and hips local positions (T, 3).

    When ``keep_heading=False``, the motion is rotated around world +Z so the
    character starts facing its own rest-pose forward direction in frame 1.
    If the actor starts sideways in the video, that starting direction becomes
    "forward".
    """
    bones = armature["bones"]
    by_name, _children = _build_bone_graph(bones)
    src_idx = {n: i for i, n in enumerate(src.names)}
    frames = src.world_pos.shape[0]

    q_char, q_align, heading_warnings = _compute_heading_alignment(
        src, left_dir, forward_dir, up_dir, keep_heading=keep_heading
    )

    # Rotate animated source positions by q_align (includes heading yaw turn);
    # keep rest T-pose in q_char (character rest facing) so shortest_arc never
    # injects a spurious yaw twist when the actor turns away in frame 1.
    src_pos_a = src.world_pos @ q_align.T
    src_rest_a = src.rest_pos @ q_char.T
    src_delta_a = np.einsum("ij,tnjk,lk->tnil", q_align, src.world_rot, q_char)

    # Character armature world matrix & orthonormal rotation.
    arm_mw = np.asarray(armature["matrix_world"], dtype=np.float64)
    arm_mw_inv = np.linalg.inv(arm_mw)
    r_arm_obj = _orthonormalize(arm_mw[:3, :3])

    # Precompute orthonormal rest matrices in armature and world space.
    m_local_rest: dict[str, np.ndarray] = {}
    r_local_rest: dict[str, np.ndarray] = {}
    r_world_rest: dict[str, np.ndarray] = {}
    h_world_rest: dict[str, np.ndarray] = {}
    for b in bones:
        nm = b["name"]
        ml = np.asarray(b["matrix_local"], dtype=np.float64)
        m_local_rest[nm] = ml
        r_local_rest[nm] = _orthonormalize(ml[:3, :3])
        r_world_rest[nm] = _orthonormalize(np.asarray(b["matrix_world_3x3"], dtype=np.float64))
        h_world_rest[nm] = np.asarray(b["head_world"], dtype=np.float64)

    # Build target-bone -> source delta rotation sequence (T, 3, 3) + rest swing correction C_b.
    target_deltas: dict[str, np.ndarray] = {}
    target_corr: dict[str, np.ndarray] = {}
    pairs: list[tuple[str, str]] = []

    hips_src_i = src_idx["Hips"]
    chest_src_i = src_idx["Chest"] if "Chest" in src_idx else src_idx["Spine1"]
    r_hips_d = src_delta_a[:, hips_src_i]
    r_chest_d = src_delta_a[:, chest_src_i]

    # Distribute total torso bend evenly across all mapped character spine bones.
    num_spine = len(spine_chain)
    torso_rel = np.einsum("tji,tjk->tik", r_hips_d, r_chest_d)
    torso_vecs = _unwrap_rotvec_sequence(np.array([_rot_to_rotvec(torso_rel[t]) for t in range(frames)]))
    for i, bname in enumerate(spine_chain):
        frac = float(i + 1) / float(num_spine)
        seq = np.array([r_hips_d[t] @ _rodrigues(torso_vecs[t] * frac) for t in range(frames)], dtype=np.float64)
        target_deltas[bname] = seq
        target_corr[bname] = np.eye(3, dtype=np.float64)
        soma_label = "Chest" if i == num_spine - 1 else f"Spine{i + 1}"
        pairs.append((soma_label, bname))

    # Distribute neck bend across mapped neck bones.
    if neck_chain:
        neck_top_src = src_idx.get("Head") or src_idx.get("Neck2") or src_idx.get("Neck1")
        if neck_top_src is not None:
            r_neck_top_d = src_delta_a[:, neck_top_src]
            # If head is mapped separately, distribute up to Neck2 (or fraction of head).
            end_src = src_idx.get("Neck2", neck_top_src) if "head" in mapping else neck_top_src
            neck_rel = np.einsum("tji,tjk->tik", r_chest_d, src_delta_a[:, end_src])
            neck_vecs = _unwrap_rotvec_sequence(np.array([_rot_to_rotvec(neck_rel[t]) for t in range(frames)]))
            n_neck = len(neck_chain)
            for i, bname in enumerate(neck_chain):
                frac = float(i + 1) / float(n_neck) if "head" in mapping else float(i + 1) / float(n_neck + 1)
                seq = np.array([r_chest_d[t] @ _rodrigues(neck_vecs[t] * frac) for t in range(frames)], dtype=np.float64)
                target_deltas[bname] = seq
                target_corr[bname] = np.eye(3, dtype=np.float64)
                pairs.append((f"Neck{i + 1}", bname))

    # Map all direct slots (hips, head, arms, legs, clavicles, toes, fingers).
    skip_direct = {"spine1", "spine2", "chest", "neck1", "neck2"}
    for slot, bname in mapping.items():
        if slot in skip_direct:
            continue
        soma_name = _SLOT_TO_SOMA[slot]
        if soma_name not in src_idx:
            continue
        si = src_idx[soma_name]
        target_deltas[bname] = src_delta_a[:, si]

        # Rest-pose limb direction alignment using child joint head positions (never bone tails).
        corr = np.eye(3, dtype=np.float64)
        child_slots = _SWING_ALIGN_CHILD.get(slot)
        if child_slots:
            for cs in child_slots:
                c_soma = _SLOT_TO_SOMA[cs]
                if cs in mapping and c_soma in src_idx:
                    d_char = h_world_rest[mapping[cs]] - h_world_rest[bname]
                    d_src = src_rest_a[src_idx[c_soma]] - src_rest_a[si]
                    corr = _shortest_arc(d_char, d_src)
                    break
        target_corr[bname] = corr
        pairs.append((soma_name, bname))

    # Order bones top-down (parent before child) so unmapped bones inherit their parent cleanly.
    topo_bones = sorted(bones, key=lambda b: _depth_from_root(by_name, b["name"]))
    hips_bone = mapping["hips"]

    # Track animated armature-space rotation (T, 3, 3) for every bone.
    r_arm_anim: dict[str, np.ndarray] = {}
    animated_bones = [b["name"] for b in topo_bones if b["name"] in target_deltas]
    local_quats = np.zeros((frames, len(animated_bones), 4), dtype=np.float64)
    anim_index = {nm: idx for idx, nm in enumerate(animated_bones)}

    for b in topo_bones:
        nm = b["name"]
        p = b.get("parent")
        if nm in target_deltas:
            delta = target_deltas[nm]
            corr = target_corr[nm]
            r_w_anim = np.einsum("tij,jk,kl->til", delta, corr, r_world_rest[nm])
            r_a_anim = np.einsum("ji,tjk->tik", r_arm_obj, r_w_anim)
            r_arm_anim[nm] = r_a_anim

            if p is None or p not in r_arm_anim:
                r_local = np.einsum("ji,tjk->tik", r_local_rest[nm], r_a_anim)
            else:
                r_rel_rest = r_local_rest[p].T @ r_local_rest[nm]
                r_parent_a = r_arm_anim[p]
                r_local = np.einsum("ji,tjk,tkl->til", r_rel_rest, np.swapaxes(r_parent_a, -1, -2), r_a_anim)

            bi = anim_index[nm]
            prev_q: np.ndarray | None = None
            for t in range(frames):
                q = _rot_to_quat_wxyz(r_local[t])
                if prev_q is not None and float(np.dot(q, prev_q)) < 0.0:
                    q = -q
                local_quats[t, bi] = q
                prev_q = q
        else:
            if p is None or p not in r_arm_anim:
                r_arm_anim[nm] = np.broadcast_to(r_local_rest[nm], (frames, 3, 3)).copy()
            else:
                r_rel_rest = r_local_rest[p].T @ r_local_rest[nm]
                r_arm_anim[nm] = np.einsum("tij,jk->tik", r_arm_anim[p], r_rel_rest)

    # Compute leg-length scale ratio and hips world path.
    src_leg_len = _source_leg_length(src)
    char_leg_len = _char_leg_length(by_name, mapping)
    if src_leg_len < 1e-4 or char_leg_len < 1e-4:
        raise CameraFluxError("Could not compute leg lengths for scaling (zero-length limb).")
    scale = char_leg_len / src_leg_len

    hips_rest_w = h_world_rest[hips_bone]
    src_hips_rest = src_rest_a[hips_src_i]
    src_hips_pos = src_pos_a[:, hips_src_i]

    # Start XY relative to frame 0 of the source scaled onto character hips XY, Z relative to rest.
    hips_world_raw = np.empty((frames, 3), dtype=np.float64)
    hips_world_raw[:, 0] = hips_rest_w[0] + scale * (src_hips_pos[:, 0] - src_hips_pos[0, 0])
    hips_world_raw[:, 1] = hips_rest_w[1] + scale * (src_hips_pos[:, 1] - src_hips_pos[0, 1])
    hips_world_raw[:, 2] = hips_rest_w[2] + scale * (src_hips_pos[:, 2] - src_hips_rest[2])

    # Compute exact constant floor offset so the character's lowest sole in contact sits at z = 0.
    floor_shift = _compute_floor_shift(
        src=src,
        src_pos_a=src_pos_a,
        by_name=by_name,
        armature=armature,
        mapping=mapping,
        r_arm_obj=r_arm_obj,
        r_arm_anim=r_arm_anim,
        r_world_rest=r_world_rest,
        h_world_rest=h_world_rest,
        hips_bone=hips_bone,
        hips_world_raw=hips_world_raw,
    )
    hips_world = hips_world_raw.copy()
    hips_world[:, 2] += floor_shift

    # Convert hips world positions -> hips pose bone local `location`.
    hips_parent = by_name[hips_bone].get("parent")
    hips_loc = np.zeros((frames, 3), dtype=np.float64)
    hips_rest_m = m_local_rest[hips_bone]
    hips_rest_m_inv_r = np.linalg.inv(hips_rest_m[:3, :3])
    hips_rest_t = hips_rest_m[:3, 3]

    if hips_parent is None:
        for t in range(frames):
            h_arm = (arm_mw_inv @ np.append(hips_world[t], 1.0))[:3]
            hips_loc[t] = hips_rest_m_inv_r @ (h_arm - hips_rest_t)
    else:
        # Compute animated armature-space head of hips_parent (follows parent's rest offset chain).
        parent_head_arm = _compute_bone_head_arm_seq(
            hips_parent, by_name, m_local_rest, r_local_rest, r_arm_anim, frames
        )
        for t in range(frames):
            h_arm = (arm_mw_inv @ np.append(hips_world[t], 1.0))[:3]
            p_rot = r_arm_anim[hips_parent][t]
            p_rel = r_local_rest[hips_parent].T @ (hips_rest_t - m_local_rest[hips_parent][:3, 3])
            p_mat = np.eye(4, dtype=np.float64)
            p_mat[:3, :3] = p_rot
            p_mat[:3, 3] = parent_head_arm[t]
            rest_in_parent = p_rot @ (r_local_rest[hips_parent].T @ hips_rest_m[:3, :3])
            expected_head = parent_head_arm[t] + p_rot @ p_rel
            hips_loc[t] = np.linalg.inv(rest_in_parent) @ (h_arm - expected_head)

    unmapped = [b["name"] for b in bones if b["name"] not in anim_index]
    return animated_bones, hips_bone, local_quats, hips_loc, scale, floor_shift, pairs, unmapped, heading_warnings, q_align


def _compute_bone_head_arm_seq(
    bone_name: str,
    by_name: dict[str, dict[str, Any]],
    m_local_rest: dict[str, np.ndarray],
    r_local_rest: dict[str, np.ndarray],
    r_arm_anim: dict[str, np.ndarray],
    frames: int,
) -> np.ndarray:
    """Compute armature-space head position sequence (T, 3) for a bone ancestor of hips."""
    chain: list[str] = []
    cur: str | None = bone_name
    while cur is not None:
        chain.append(cur)
        cur = by_name[cur].get("parent")
    chain.reverse()

    pos = np.broadcast_to(m_local_rest[chain[0]][:3, 3], (frames, 3)).copy()
    for i in range(1, len(chain)):
        p = chain[i - 1]
        c = chain[i]
        off_rest = m_local_rest[c][:3, 3] - m_local_rest[p][:3, 3]
        local_off = r_local_rest[p].T @ off_rest
        pos = pos + np.einsum("tij,j->ti", r_arm_anim[p], local_off)
    return pos


def _compute_floor_shift(
    *,
    src: ParsedMotion,
    src_pos_a: np.ndarray,
    by_name: dict[str, dict[str, Any]],
    armature: dict[str, Any],
    mapping: dict[str, str],
    r_arm_obj: np.ndarray,
    r_arm_anim: dict[str, np.ndarray],
    r_world_rest: dict[str, np.ndarray],
    h_world_rest: dict[str, np.ndarray],
    hips_bone: str,
    hips_world_raw: np.ndarray,
) -> float:
    """Compute one constant vertical shift so lowest contact sole rests at z = 0."""
    frames = src_pos_a.shape[0]
    src_idx = {n: i for i, n in enumerate(src.names)}

    # Identify source contact frames from lowest foot/toe joint height.
    src_foot_idxs = [
        src_idx[n]
        for n in ("LeftFoot", "LeftToeBase", "LeftToeEnd", "RightFoot", "RightToeBase", "RightToeEnd")
        if n in src_idx
    ]
    src_min_z = src_pos_a[:, src_foot_idxs, 2].min(axis=1)
    src_floor_est = float(np.percentile(src_min_z, 5))
    contact_mask = src_min_z <= src_floor_est + 0.03
    if not np.any(contact_mask):
        contact_mask = np.ones(frames, dtype=bool)

    # Forward-kinematics world head positions for character foot/toe bones.
    def _fk_bone_world(bname: str) -> np.ndarray:
        chain: list[str] = []
        cur: str | None = bname
        while cur is not None and cur != hips_bone:
            chain.append(cur)
            cur = by_name[cur].get("parent")
        chain.reverse()
        pos = hips_world_raw.copy()
        prev = hips_bone
        for c in chain:
            d_rest_w = h_world_rest[c] - h_world_rest[prev]
            r_prev_w = np.einsum("ij,tjk->tik", r_arm_obj, r_arm_anim[prev])
            d_local = r_world_rest[prev].T @ d_rest_w
            pos = pos + np.einsum("tij,j->ti", r_prev_w, d_local)
            prev = c
        return pos

    bone_low_verts: dict[str, list[list[float]]] = armature.get("bone_low_verts", {})
    mesh_z_bounds = armature.get("mesh_z_bounds", [])
    char_sole_samples: list[np.ndarray] = []

    for side in ("left", "right"):
        for slot in (f"{side}_foot", f"{side}_toe"):
            if slot not in mapping:
                continue
            bname = mapping[slot]
            head_w = _fk_bone_world(bname)
            low_pts = bone_low_verts.get(bname)
            if low_pts:
                r_b_w = np.einsum("ij,tjk->tik", r_arm_obj, r_arm_anim[bname])
                pts_arr = np.asarray(low_pts, dtype=np.float64)
                local_pts = (pts_arr - h_world_rest[bname]) @ r_world_rest[bname]
                # Z component of each transformed sample point: head_w_z + sum_j R[t, 2, j] * local_pt[k, j]
                zs = head_w[:, 2:3] + np.einsum("tj,kj->tk", r_b_w[:, 2, :], local_pts)
                char_sole_samples.append(zs.min(axis=1))
            elif mesh_z_bounds:
                # Fallback: constant rest gap from this bone head down to global mesh bottom.
                gap = max(0.0, float(h_world_rest[bname][2]) - float(mesh_z_bounds[0]))
                char_sole_samples.append(head_w[:, 2] - gap)
            else:
                char_sole_samples.append(head_w[:, 2])

    char_min_z = np.min(np.stack(char_sole_samples, axis=0), axis=0)
    contact_floor_z = float(np.percentile(char_min_z[contact_mask], 5))
    return -contact_floor_z


# ---------------------------------------------------------------------------
# Public API & CLI
# ---------------------------------------------------------------------------

_SLOT_LABELS: dict[str, str] = {
    "hips": "hips",
    "left_upper_arm": "left upper arm",
    "left_forearm": "left forearm",
    "left_hand": "left hand",
    "right_upper_arm": "right upper arm",
    "right_forearm": "right forearm",
    "right_hand": "right hand",
    "left_thigh": "left thigh",
    "left_shin": "left shin",
    "left_foot": "left foot",
    "right_thigh": "right thigh",
    "right_shin": "right shin",
    "right_foot": "right foot",
}


def _unique_file_path(path: Path) -> Path:
    """Return ``path`` if it does not exist, else ``stem (2).suffix``, ``(3)``, etc."""
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    counter = 2
    while True:
        candidate = parent / f"{stem} ({counter}){suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _is_same_file(a: Path, b: Path) -> bool:
    """Return True if ``a`` and ``b`` refer to the same file (case/links aware)."""
    try:
        if a.exists() and b.exists():
            return os.path.samefile(a, b)
    except OSError:
        pass
    try:
        ra = os.path.normcase(str(a.resolve()))
        rb = os.path.normcase(str(b.resolve()))
        return ra == rb
    except OSError:
        return False


def _format_missing_bones_error(
    armature_name: str,
    missing: list[str],
    bones: list[dict[str, Any]],
    template_path: Path,
) -> str:
    pretty_missing = [_SLOT_LABELS.get(m, m) for m in missing]
    found_names = [b["name"] for b in bones]
    preview = ", ".join(found_names[:20])
    if len(found_names) > 20:
        preview += f", ... ({len(found_names)} total)"
    return (
        f"Could not match these body parts on {armature_name!r}: {', '.join(pretty_missing)}. "
        f"Bones found in the file: {preview or 'none'}. "
        f"A template was saved to {template_path.name} next to the output; "
        f"fill in the missing bone names and pass it with --bones {template_path}."
    )


def _optional_bone_warnings(mapping: dict[str, str]) -> list[str]:
    out: list[str] = []
    if "left_clavicle" not in mapping or "right_clavicle" not in mapping:
        out.append("Shoulder (clavicle) bones were not found, so shoulders stay still.")
    if "left_toe" not in mapping or "right_toe" not in mapping:
        out.append("Toe bones were not found, so feet stay flat without toe bend.")
    has_fingers = any(
        f"{sd}_{fn}{k}" in mapping
        for sd in ("left", "right")
        for fn in ("thumb", "index", "middle", "ring", "pinky")
        for k in (1, 2, 3)
    )
    if not has_fingers:
        out.append("Finger bones were not found, so hands stay open.")
    return out


def apply_to_character(
    motion_bvh: Path,
    character: Path,
    out: Path,
    blender: Path,
    *,
    bone_map: Path | None = None,
    with_mesh: bool = True,
    keep_heading: bool = False,
) -> RetargetReport:
    """Apply ``motion_bvh`` to ``character`` and export the result as an FBX file.

    By default (``keep_heading=False``), the whole motion is turned around the
    vertical axis so that in the first clear frame the hips face the character's
    own rest-pose forward direction and start at its horizontal origin. If the
    person in the video starts sideways, that starting direction becomes
    "forward". Pass ``keep_heading=True`` to keep the video's heading.
    """
    bvh_path = Path(motion_bvh)
    char_path = Path(character)
    out_path = Path(out)
    blender_exe = validate_blender_exe(blender)

    if not bvh_path.is_file():
        raise CameraFluxError(f"Motion BVH file not found: {bvh_path}.")
    if not char_path.is_file():
        raise CameraFluxError(f"Character file not found: {char_path}.")
    if char_path.suffix.lower() not in _SUPPORTED_EXTENSIONS:
        raise CameraFluxError(
            f"Unsupported character format {char_path.suffix!r}. Use .fbx, .glb, .gltf, .vrm, or .blend."
        )
    if _is_same_file(out_path, char_path):
        raise CameraFluxError(
            "Output file and character file are the same. "
            "Choose a different output path so the original character is not overwritten."
        )
    if not _SCRIPT_PATH.is_file():
        raise CameraFluxError(f"Blender retarget script not found: {_SCRIPT_PATH}.")

    src = parse_motion_bvh(bvh_path)
    action_name = bvh_path.resolve().parent.name or "motion"

    ensure_parent_dir(out_path)

    with tempfile.TemporaryDirectory(prefix="camera_flux_retarget_") as work_str:
        work_dir = Path(work_str)
        inspect_job = work_dir / "inspect_job.json"
        inspect_out = work_dir / "inspect_out.json"
        inspect_ok = work_dir / "inspect_ok.txt"

        write_job_json(
            inspect_job,
            {
                "mode": "inspect",
                "character_path": str(char_path.resolve()),
                "out_json": str(inspect_out),
                "sentinel_path": str(inspect_ok),
            },
        )
        run_blender(
            blender_exe,
            _SCRIPT_PATH,
            inspect_job,
            sentinel_path=inspect_ok,
            output_path=inspect_out,
            timeout_s=_RETARGET_TIMEOUT_S,
            extra_flags=("--disable-autoexec",),
            label="Character inspection in Blender",
        )
        inspect_data = json.loads(inspect_out.read_text(encoding="utf-8"))

        armature, mapping, spine_chain, neck_chain = select_armature(
            inspect_data["armatures"], bone_map
        )
        missing = _missing_required(mapping, spine_chain)
        if missing:
            template_path = _unique_file_path(out_path.parent / "bones.json")
            write_bone_map_template(template_path, mapping, missing, armature["bones"])
            raise CameraFluxError(
                _format_missing_bones_error(armature["name"], missing, armature["bones"], template_path)
            )

        left_dir, forward_dir, up_dir = validate_mapping(armature["bones"], mapping, spine_chain, neck_chain)
        animated_bones, hips_bone, local_quats, hips_loc, scale, floor_shift, pairs, unmapped, heading_warnings, _ = (
            compute_retarget_data(
                src,
                armature,
                mapping,
                spine_chain,
                neck_chain,
                left_dir,
                forward_dir,
                up_dir,
                keep_heading=keep_heading,
            )
        )

        # Pack float32 binary: quats (T, B, 4) + hips_loc (T, 3).
        keys_path = work_dir / "keys.bin"
        packed = np.concatenate(
            [local_quats.astype(np.float32).ravel(), hips_loc.astype(np.float32).ravel()]
        )
        keys_path.write_bytes(packed.tobytes())

        apply_job = work_dir / "apply_job.json"
        apply_ok = work_dir / "apply_ok.txt"
        meta_json = work_dir / "meta.json"
        tmp_fbx: Path | None = create_exclusive_temp(out_path, suffix=".fbx")

        try:
            write_job_json(
                apply_job,
                {
                    "mode": "apply",
                    "character_path": str(char_path.resolve()),
                    "fbx_path": str(tmp_fbx),
                    "keys_path": str(keys_path),
                    "sentinel_path": str(apply_ok),
                    "meta_json": str(meta_json),
                    "armature_name": armature["name"],
                    "action_name": action_name,
                    "fps": float(src.fps),
                    "frame_count": int(src.world_pos.shape[0]),
                    "with_mesh": bool(with_mesh),
                    "animated_bones": animated_bones,
                    "hips_bone": hips_bone,
                },
            )
            run_blender(
                blender_exe,
                _SCRIPT_PATH,
                apply_job,
                sentinel_path=apply_ok,
                output_path=tmp_fbx,
                timeout_s=_RETARGET_TIMEOUT_S,
                extra_flags=("--disable-autoexec",),
                label="Character retargeting in Blender",
            )
            replace_atomic(tmp_fbx, out_path)
            tmp_fbx = None
        finally:
            cleanup_temp(tmp_fbx)

        warnings: list[str] = list(heading_warnings)
        warnings.extend(_optional_bone_warnings(mapping))
        if meta_json.is_file():
            meta = json.loads(meta_json.read_text(encoding="utf-8"))
            muted = meta.get("muted_constraints", [])
            if muted:
                warnings.append(
                    f"Switched off constraints on {len(muted)} bone(s) so the new motion drives them."
                )

    return RetargetReport(
        pairs=pairs,
        unmapped=unmapped,
        scale=scale,
        warnings=warnings,
        floor_shift_m=floor_shift,
        armature_name=armature["name"],
        action_name=action_name,
    )


def _resolve_motion_path(raw: str) -> Path:
    p = Path(raw)
    if p.is_dir():
        return p / "motion.bvh"
    return p


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m camera_flux.retarget",
        description="Apply a camera-flux motion.bvh to your own rigged character.",
    )
    parser.add_argument("motion", help="Path to output/<clip> folder or motion.bvh")
    parser.add_argument("character", help="Character file (.fbx, .glb, .gltf, .vrm, .blend)")
    parser.add_argument("-o", "--out", help="Output .fbx path (default: <motion dir>/<character>_motion.fbx)")
    parser.add_argument("--bones", help="Custom JSON bone map")
    parser.add_argument("--no-mesh", action="store_true", help="Export animation only (no mesh)")
    parser.add_argument(
        "--keep-heading",
        action="store_true",
        help="Keep the video's facing direction instead of turning frame 1 forward",
    )
    parser.add_argument("--blender", help="Explicit path to Blender 4.5+ executable")
    args = parser.parse_args(argv)

    try:
        motion_bvh = _resolve_motion_path(args.motion)
        character = Path(args.character)
        out_path = (
            Path(args.out)
            if args.out
            else _unique_file_path(motion_bvh.parent / f"{character.stem}_motion.fbx")
        )
        bone_map = Path(args.bones) if args.bones else None
        blender = find_blender(Path(args.blender) if args.blender else None)
        if blender is None:
            raise CameraFluxError(
                "Blender 4.5 or newer was not found. Install Blender or pass --blender <path>."
            )
        report = apply_to_character(
            motion_bvh,
            character,
            out_path,
            blender,
            bone_map=bone_map,
            with_mesh=not args.no_mesh,
            keep_heading=bool(args.keep_heading),
        )
        print(report.format_short())
        print(f"Saved: {out_path}")
        return 0
    except CameraFluxError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
