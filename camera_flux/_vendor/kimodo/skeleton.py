# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SOMA30 skeleton that the model is trained on.

Changed for camera-flux: only SOMA30, as plain functions, merged from skeleton/{definitions,base,
kinematics,transforms}.py and motion_rep/feature_utils.py. assets/somaskel30/joints.p is unchanged.
"""

from pathlib import Path

import torch

_PARENTS = (
    ("Hips", None), ("Spine1", "Hips"), ("Spine2", "Spine1"), ("Chest", "Spine2"), ("Neck1", "Chest"),
    ("Neck2", "Neck1"), ("Head", "Neck2"), ("Jaw", "Head"), ("LeftEye", "Head"), ("RightEye", "Head"),
    ("LeftShoulder", "Chest"), ("LeftArm", "LeftShoulder"), ("LeftForeArm", "LeftArm"),
    ("LeftHand", "LeftForeArm"), ("LeftHandThumbEnd", "LeftHand"), ("LeftHandMiddleEnd", "LeftHand"),
    ("RightShoulder", "Chest"), ("RightArm", "RightShoulder"), ("RightForeArm", "RightArm"),
    ("RightHand", "RightForeArm"), ("RightHandThumbEnd", "RightHand"), ("RightHandMiddleEnd", "RightHand"),
    ("LeftLeg", "Hips"), ("LeftShin", "LeftLeg"), ("LeftFoot", "LeftShin"), ("LeftToeBase", "LeftFoot"),
    ("RightLeg", "Hips"), ("RightShin", "RightLeg"), ("RightFoot", "RightShin"), ("RightToeBase", "RightFoot"),
)
NAMES = tuple(name for name, _ in _PARENTS)
PARENTS = tuple(-1 if parent is None else NAMES.index(parent) for _, parent in _PARENTS)
JOINTS = len(NAMES)


def neutral_joints() -> torch.Tensor:
    """(30, 3) T-pose joint positions, the root at the origin."""
    path = Path(__file__).parent / "assets" / "somaskel30" / "joints.p"
    return torch.load(path, weights_only=True).squeeze()


def fk(local_rotations: torch.Tensor, root_positions: torch.Tensor):
    """(T, 30, 3, 3) and (T, 3) to global rotations and global joint positions."""
    neutral = neutral_joints().to(local_rotations)
    rotations, positions = [local_rotations[:, 0]], [root_positions]
    for joint in range(1, JOINTS):
        parent = PARENTS[joint]
        positions.append(positions[parent] + rotations[parent] @ (neutral[joint] - neutral[parent]))
        rotations.append(rotations[parent] @ local_rotations[:, joint])
    return torch.stack(rotations, 1), torch.stack(positions, 1)


def global_to_local(global_rotations: torch.Tensor) -> torch.Tensor:
    parents = global_rotations[..., [max(p, 0) for p in PARENTS], :, :].clone()
    parents[..., 0, :, :] = torch.eye(3)
    return parents.transpose(-1, -2) @ global_rotations


def heading_angle(positions: torch.Tensor) -> torch.Tensor:
    """(..., 30, 3) joint positions to the angle that the hips face, radians."""
    across = positions[..., NAMES.index("RightLeg"), :] - positions[..., NAMES.index("LeftLeg"), :]
    return torch.atan2(across[..., 2], -across[..., 0])
