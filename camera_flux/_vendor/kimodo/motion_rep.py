# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Kimodo's motion features for SOMA30: statistics, constraints in, rotations and root out.

Per frame: smooth root position (3), root heading cos/sin (2), joint positions relative to the smooth
root on the ground (30x3), global joint rotations as 6D (30x6), joint velocities (30x3), foot contacts (4).

Changed for camera-flux: merged from motion_rep/reps/{base,kimodo_motionrep}.py, motion_rep/stats.py,
conditioning.py, feature_utils.py, constraints.py and geometry.py; only decoding and constraint writing
are kept, for unpadded batches.
"""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import skeleton

FPS = 30
_SIZES = (3, 2, skeleton.JOINTS * 3, skeleton.JOINTS * 6, skeleton.JOINTS * 3, 4)


class Stats(nn.Module):
    def __init__(self, folder: Path):
        super().__init__()
        mean, std = (torch.from_numpy(np.load(Path(folder) / f"{n}.npy")) for n in ("mean", "std"))
        self.register_buffer("mean", mean, persistent=False)
        self.register_buffer("std", torch.sqrt(std**2 + 1e-5), persistent=False)

    def normalize(self, data):
        return (data - self.mean.to(data.dtype)) / self.std.to(data.dtype)

    def unnormalize(self, data):
        return data * self.std.to(data.dtype) + self.mean.to(data.dtype)


def _repeat_last(velocity: torch.Tensor) -> torch.Tensor:
    return torch.cat([velocity, velocity[:, -1:]], 1)


def cont6d_to_matrix(cont6d: torch.Tensor) -> torch.Tensor:
    x = cont6d[..., :3]
    x = x / torch.norm(x, dim=-1, keepdim=True)
    z = torch.cross(x, cont6d[..., 3:], dim=-1)
    z = z / torch.norm(z, dim=-1, keepdim=True)
    y = torch.cross(z, x, dim=-1)
    return torch.stack([x, y, z], -1)


class MotionRep(nn.Module):
    dim = sum(_SIZES)
    root_dim = 5
    local_root_dim = 4

    def __init__(self, stats_dir: Path):
        super().__init__()
        self.global_root_stats = Stats(Path(stats_dir) / "global_root")
        self.local_root_stats = Stats(Path(stats_dir) / "local_root")
        self.body_stats = Stats(Path(stats_dir) / "body")

    def normalize(self, features):
        r = self.root_dim
        return torch.cat([self.global_root_stats.normalize(features[..., :r]),
                          self.body_stats.normalize(features[..., r:])], -1)

    def unnormalize(self, features):
        r = self.root_dim
        return torch.cat([self.global_root_stats.unnormalize(features[..., :r]),
                          self.body_stats.unnormalize(features[..., r:])], -1)

    def global_root_to_local_root(self, root: torch.Tensor) -> torch.Tensor:
        """Normalized (B, T, 5) to normalized turn speed, ground velocity and height (B, T, 4)."""
        root = self.global_root_stats.unnormalize(root)
        position, cos, sin = root[..., :3], root[..., 3], root[..., 4]
        angle = torch.arctan2(sin, cos)
        cos, sin = torch.cos(angle), torch.sin(angle)
        turn = FPS * torch.arctan2(sin[:, 1:] * cos[:, :-1] - cos[:, 1:] * sin[:, :-1],
                                   cos[:, 1:] * cos[:, :-1] + sin[:, 1:] * sin[:, :-1])
        velocity = FPS * (position[:, 1:] - position[:, :-1])
        local = torch.cat([_repeat_last(turn)[..., None], _repeat_last(velocity)[..., [0, 2]], position[..., 1:2]], -1)
        return self.local_root_stats.normalize(local)

    def constrain(self, observed, mask, frames, positions, smooth_root_2d, position_joints,
                  rotations=None, rotation_joints=()):
        """Writes constraints into ``observed`` and ``mask`` (T, dim), both in real units.

        ``positions`` (F, 30, 3) and ``rotations`` (F, 30, 3, 3) are global values on ``frames`` (F,);
        only the named joint indices are fixed. A full-body keyframe fixes all positions and no
        rotations; an end effector fixes the positions and the rotation of its joints.
        """
        def write(columns, values):
            rows = frames[:, None]
            observed[rows, columns] = values.reshape(len(frames), -1)
            mask[rows, columns] = True

        heading = skeleton.heading_angle(positions)
        offsets = np.cumsum((0,) + _SIZES)
        columns = lambda start, joints, width: torch.tensor(
            [start + j * width + i for j in joints for i in range(width)], device=observed.device)
        write(torch.tensor([0, 2], device=observed.device), smooth_root_2d)
        write(torch.tensor([1], device=observed.device), positions[:, 0, 1:2])
        write(torch.tensor([3, 4], device=observed.device), torch.stack([torch.cos(heading), torch.sin(heading)], -1))
        reference = torch.stack([smooth_root_2d[:, 0], 0 * smooth_root_2d[:, 0], smooth_root_2d[:, 1]], -1)
        local = positions - reference[:, None]
        write(columns(offsets[2], position_joints, 3), local[:, list(position_joints)])
        if len(rotation_joints):
            chosen = rotations[:, list(rotation_joints)]
            write(columns(offsets[3], rotation_joints, 6), torch.cat([chosen[..., 0], chosen[..., 1]], -1))

    def constrain_root_2d(self, observed, mask, frames, root_2d):
        """Writes smooth root XZ targets (columns 0 and 2) without locking the body pose."""
        device = observed.device
        frame_ids = torch.as_tensor(frames, dtype=torch.long, device=device).reshape(-1)
        if frame_ids.numel() == 0:
            return
        values = torch.as_tensor(root_2d, dtype=observed.dtype, device=device).reshape(frame_ids.numel(), 2)
        columns = torch.tensor([0, 2], dtype=torch.long, device=device)
        observed[frame_ids[:, None], columns] = values
        mask[frame_ids[:, None], columns] = True

    def decode(self, features: torch.Tensor):
        """Features (B, T, dim) to local rotations (B, T, 30, 3, 3) and root positions (B, T, 3)."""
        smooth, _, positions, rotations, _, _ = torch.split(features, _SIZES, -1)
        global_rotations = cont6d_to_matrix(rotations.reshape(*features.shape[:2], skeleton.JOINTS, 6))
        root = positions[..., :3].clone()
        root[..., 0] += smooth[..., 0]
        root[..., 2] += smooth[..., 2]
        return skeleton.global_to_local(global_rotations), root
