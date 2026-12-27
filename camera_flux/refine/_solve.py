"""The fit: gradient descent on a small change of the root and of the seen body joints."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from camera_flux.types import Evidence, Motion, Scene, joint_positions

from ._feet import (BRIDGE_S, SEEN, _blocked_feet, _bridge, _contact_gate, _contacts, _foot_seen, _gate,
                    _scene_targets, _side_of)

MIN_SEEN_JOINTS = 4  # fewer in a frame: nothing was seen there
# a keypoint this far (metres) from where the rest of its frame says it should be pulls less, then not at all
PLAUSIBLE, IMPLAUSIBLE = 0.25, 0.35
WINDOW, OVERLAP = 900, 60  # frames fitted at once
STEPS = 120

# joint whose rotation may change -> joints that must be seen for that (the joint itself too)
_TURNS = {"Hips": ("LeftLeg", "RightLeg"), "Spine1": ("LeftArm", "RightArm"), "Spine2": ("LeftArm", "RightArm"),
          "Chest": ("LeftArm", "RightArm"), "Neck1": ("Head",), "Neck2": ("Head",), "Head": ("HeadEnd",)}
for _side in ("Left", "Right"):
    for _joint, _child in (("Shoulder", "Arm"), ("Arm", "ForeArm"), ("ForeArm", "Hand"),
                           ("Leg", "Shin"), ("Shin", "Foot"), ("Foot", "ToeBase")):
        _TURNS[_side + _joint] = (_side + _joint, _side + _child)
# joints compared with the picture; fingers and face are never changed, so they say nothing
_FEET = tuple(side + part for side in ("Left", "Right") for part in ("Foot", "ToeBase", "ToeEnd"))
_OBSERVED = set(_TURNS) | {"HeadEnd", "LeftHand", "RightHand", "LeftToeBase", "RightToeBase"}

# typical sizes, in metres and radians: a change of this size costs one point
PIXEL = 0.02  # distance to a keypoint, measured at the depth of the joint
DEPTH = 0.04  # a joint moving towards or away from the camera
ROOT, TURN = 0.25, 0.25
ROOT_STEP, TURN_STEP, TURN_BEND = 0.01, 0.03, 0.04  # change of the correction per frame
JERK = 0.025  # third difference of the corrected joint positions
STILL, FLOOR = 0.004, 0.01  # a planted foot
UNDER = 0.004  # a foot below the floor
DEEPER = 0.02  # an unseen foot going further below it
CONTACT = 0.015  # a hand or foot held on a scene surface
CONTACT_PEN = 0.005  # going behind the plane of that surface
CONTACT_PEN_WEIGHT = 2.0


def _seen(motion: Motion, evidence: Evidence) -> np.ndarray:
    """(T, J) the body keypoints to compare with; all False in frames that show too little."""
    observed = np.array([str(n) in _OBSERVED for n in motion.joint_names])
    seen = (evidence.keypoints[..., 2] >= SEEN) & observed
    return seen & (seen.sum(1) >= MIN_SEEN_JOINTS)[:, None]


def _filter_contacts(contacts: list[tuple[int, np.ndarray]], names: list[str],
                     blocked: dict[str, np.ndarray]) -> list[tuple[int, np.ndarray]]:
    """Remove floor-contact frames where that foot rests on a non-floor scene surface."""
    out: list[tuple[int, np.ndarray]] = []
    for joint, frames in contacts:
        side = _side_of(names[joint])
        if side not in blocked:
            out.append((joint, frames))
            continue
        keep = frames[~blocked[side][frames]]
        if not len(keep):
            continue
        for run in np.split(keep, np.flatnonzero(np.diff(keep) > 1) + 1):
            if len(run):
                out.append((joint, run))
    return out


def _fit(original: Motion, current: Motion, evidence: Evidence, intrinsics: np.ndarray, seen: np.ndarray,
         strength: tuple, scene: Scene | None = None) -> Motion:
    """``original`` changed to fit the picture, starting from ``current``. Long clips go window by window."""
    names = [str(n) for n in original.joint_names]
    frames = len(original.rotations)
    turns = [j for j, n in enumerate(names) if n in _TURNS and all(c in names for c in _TURNS[n])]
    confidence = evidence.keypoints[..., 2]
    gap = round(BRIDGE_S * original.fps)
    anything = _bridge(seen.any(1), gap)
    root_gate = _gate(anything)
    turn_gate = np.stack([_gate(anything & _bridge(
        (confidence[:, [names.index(c) for c in _TURNS[names[j]]]] >= SEEN).all(1), gap)) for j in turns], 1)
    scene_targets = _scene_targets(original, scene)
    if scene_targets:
        # a hand or foot held on a scene surface keeps its limb free even where keypoints flicker
        arm_on = {"Left": np.zeros(frames, dtype=bool), "Right": np.zeros(frames, dtype=bool)}
        leg_on = {"Left": np.zeros(frames, dtype=bool), "Right": np.zeros(frames, dtype=bool)}
        for target in scene_targets:
            if target.side:
                (arm_on if target.hand else leg_on)[target.side][target.frames] = True
        for by_side, suffix in ((arm_on, ("Shoulder", "Arm", "ForeArm")),
                                (leg_on, ("Leg", "Shin", "Foot"))):
            for side, on in by_side.items():
                if not on.any():
                    continue
                smooth = _contact_gate(on)
                allowed = tuple(side + part for part in suffix)
                columns = [c for c, j in enumerate(turns) if names[j] in allowed]
                if columns:
                    turn_gate[:, columns] = np.maximum(turn_gate[:, columns], smooth[:, None])
    change = (np.swapaxes(original.rotations[:, turns], -1, -2) @ current.rotations[:, turns])
    start_turn = _log(change)
    start_root = current.root_positions - original.root_positions
    contacts = _contacts(current, joint_positions(current), evidence, intrinsics)
    blocked = _blocked_feet(original, scene, frames)
    if blocked is not None:
        contacts = _filter_contacts(contacts, names, blocked)
    # the floor may only move feet that were seen: never the seen body for the sake of guessed legs
    floor_gate = {side: _gate(_foot_seen(original, evidence, side)) for side in ("Left", "Right")}

    root = np.zeros((frames, 3))
    turn = np.zeros((frames, len(turns), 3))
    weight = np.zeros(frames)
    begin = 0
    while True:
        end = min(begin + WINDOW, frames)
        d_root, d_turn = _optimise(original, evidence, intrinsics, seen, turns, root_gate > 0, turn_gate > 0,
                                   start_root, start_turn, contacts, floor_gate, slice(begin, end), strength,
                                   scene_targets)
        fade = np.ones(end - begin)
        ramp = np.arange(1, OVERLAP + 1) / (OVERLAP + 1)
        if begin:
            fade[:OVERLAP] = ramp[:end - begin]
        if end < frames:
            fade[-OVERLAP:] = ramp[::-1]
        root[begin:end] += fade[:, None] * d_root
        turn[begin:end] += fade[:, None, None] * d_turn
        weight[begin:end] += fade
        if end == frames:
            break
        begin = end - OVERLAP
    # fade out towards unseen frames only now: inside the fit it would be compensated by a larger change
    root *= (root_gate / weight)[:, None]
    turn *= (turn_gate / weight[:, None])[..., None]

    rotations = original.rotations.copy()
    turned = original.rotations[:, turns] @ _exp_numpy(turn)
    rotations[:, turns] = np.where((turn_gate > 0)[..., None, None], turned, original.rotations[:, turns])
    positions = np.where(anything[:, None], original.root_positions + root, original.root_positions)
    return replace(original, rotations=rotations, root_positions=positions)


def _log(matrices: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec().reshape(matrices.shape[:-1])


def _exp_numpy(vectors: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_rotvec(vectors.reshape(-1, 3)).as_matrix().reshape(*vectors.shape, 3)


def _optimise(motion, evidence, intrinsics, seen, turns, root_free, turn_free, start_root, start_turn,
              contacts, floor_gate, window: slice, strength: tuple, scene_targets=()):
    """Gradient descent on the correction of the frames ``window``. Returns (root, turns) changes."""
    import torch

    hold, plant, loose = strength

    def tensor(a):
        return torch.tensor(np.asarray(a), dtype=torch.float32)

    names = [str(n) for n in motion.joint_names]
    parents = [int(p) for p in motion.parents]
    # only the joints that are compared or planted, and their parents
    needed = set()
    for j in (np.flatnonzero(seen.any(0)).tolist() + [j for j, _ in contacts]
              + [target.joint for target in scene_targets] + turns
              + [j for j, n in enumerate(names) if n in _FEET]):
        while j >= 0 and j not in needed:
            needed.add(j)
            j = parents[j]
    chain = sorted(needed)
    at = {j: i for i, j in enumerate(chain)}
    local = tensor(motion.rotations[window][:, chain])
    bones = tensor(motion.rest_positions - motion.rest_positions[np.maximum(motion.parents, 0)])
    root0 = tensor(motion.root_positions[window])
    cam_rotation = tensor(evidence.camera_rotations[window])
    cam_position = tensor(evidence.camera_positions[window])
    keypoints = tensor(evidence.keypoints[window][:, chain, :2])
    weight = tensor(np.where(seen, evidence.keypoints[..., 2], 0)[window][:, chain])
    focal = tensor([intrinsics[0, 0], intrinsics[1, 1]])
    centre = tensor(intrinsics[:2, 2])
    r_gate = tensor(root_free[window])[:, None]
    t_gate = tensor(turn_free[window])[..., None]
    count = len(root0)

    # joints of one depth are computed together
    depth = [0] * len(chain)
    for i, j in enumerate(chain[1:], 1):
        depth[i] = depth[at[parents[j]]] + 1
    levels = [[i for i in range(len(chain)) if depth[i] == d] for d in range(1, max(depth) + 1)]
    order = [0] + [i for level in levels for i in level]
    back = torch.tensor(np.argsort(order))
    steps, filled = [], {0: 0}  # per level: parents (place within the level above), bones, joints
    for level in levels:
        steps.append((torch.tensor([filled[at[parents[chain[i]]]] for i in level]),
                      bones[[chain[i] for i in level]][:, :, None], torch.tensor(level)))
        filled = {i: place for place, i in enumerate(level)}
    turned_at = torch.tensor([at[j] for j in turns], dtype=torch.long)

    def forward(d_root, d_turn):
        rot = local.index_copy(1, turned_at, local[:, turned_at] @ _exp(d_turn)) if turns else local
        world, position = rot[:, :1], (root0 + d_root)[:, None]
        out = [position]
        for above, bone, joints in steps:
            parent = world[:, above]
            position = position[:, above] + (parent @ bone)[..., 0]
            world = parent @ rot[:, joints]
            out.append(position)
        return torch.cat(out, 1)[:, back]

    def camera(positions):
        return torch.einsum("tji,tnj->tni", cam_rotation, positions - cam_position[:, None])

    with torch.no_grad():
        base = forward(torch.zeros(count, 3), torch.zeros(count, len(turns), 3))
        seen_depth = camera(base)[..., 2]
        depth0 = seen_depth.clamp(min=0.3)
        # how far each keypoint is off, apart from what the whole frame is off (the root's share)
        pixel = camera(base)
        pixel = pixel[..., :2] / pixel[..., 2:].clamp(min=0.3) * focal + centre
        off = ((keypoints - pixel) / focal * depth0[..., None]).numpy()
        shown = (weight > 0).numpy()
        common = np.nan_to_num(np.stack([np.median(o[s], axis=0) if s.any() else np.zeros(2)
                                         for o, s in zip(off, shown)]))
        far = np.linalg.norm(off - common[:, None], axis=2)
        weight = weight * tensor(np.clip((IMPLAUSIBLE - far) / (IMPLAUSIBLE - PLAUSIBLE), 0, 1))

    under = [at[j] for j, n in enumerate(names) if n in _FEET and j in at]
    under_y = tensor(motion.rest_positions[[chain[i] for i in under], 1] - motion.rest_positions[:, 1].min())
    under_gate = tensor(np.stack([floor_gate["Left" if names[chain[i]].startswith("Left") else "Right"][window]
                                  for i in under], 1))
    lowest = torch.minimum(base[:, under, 1], under_y)
    pairs = [[], []]  # (frame, joint in chain) planted in this frame and the next
    floors = [[], [], []]
    floor = float(motion.rest_positions[:, 1].min())
    for joint, frames in contacts:
        for t in frames:
            if window.start <= t < window.stop:
                floors[0].append(t - window.start)
                floors[1].append(at[joint])
                floors[2].append(float(motion.rest_positions[joint, 1]) - floor)
                if t + 1 <= frames[-1] and t + 1 < window.stop:
                    pairs[0].append(t - window.start)
                    pairs[1].append(at[joint])
    pair_t, pair_j = torch.tensor(pairs[0], dtype=torch.long), torch.tensor(pairs[1], dtype=torch.long)
    floor_t, floor_j = torch.tensor(floors[0], dtype=torch.long), torch.tensor(floors[1], dtype=torch.long)
    floor_y = tensor(floors[2])
    # only the lower of ankle and toe belongs on the floor: a heel may be up
    sole_is_toe = torch.tensor([names[chain[i]].endswith("ToeBase") for i in floors[1]], dtype=torch.bool)
    # non-floor scene contacts: attach the joint to the surface point, stay still, stay outside the surface
    st_frames, st_joints, st_targets, st_normals, st_plane = [], [], [], [], []
    st_slide_frames, st_slide_joints = [], []
    for entry in scene_targets:
        inside = entry.frames[(entry.frames >= window.start) & (entry.frames < window.stop)]
        for t in inside:
            st_frames.append(t - window.start)
            st_joints.append(at[entry.joint])
            st_targets.append(entry.target)
            st_normals.append(entry.normal)
            st_plane.append(entry.plane_only)
            last = entry.frames[-1]
            if t + 1 <= last and t + 1 < window.stop:
                st_slide_frames.append(t - window.start)
                st_slide_joints.append(at[entry.joint])
    scene_t = torch.tensor(st_frames, dtype=torch.long)
    scene_j = torch.tensor(st_joints, dtype=torch.long)
    scene_slide_t = torch.tensor(st_slide_frames, dtype=torch.long)
    scene_slide_j = torch.tensor(st_slide_joints, dtype=torch.long)
    scene_plane = torch.tensor(st_plane, dtype=torch.bool)
    scene_target = tensor(np.asarray(st_targets, dtype=np.float64).reshape(-1, 3))
    scene_normal = tensor(np.asarray(st_normals, dtype=np.float64).reshape(-1, 3))

    # knees bend with the foot going back, elbows with the hand going forward
    hinges = []
    for i, j in enumerate(turns):
        for part, child, sign in (("Shin", "Foot", 1.0), ("ForeArm", "Hand", -1.0)):
            if names[j] in ("Left" + part, "Right" + part):
                c = names.index(names[j].replace(part, child))
                z = (motion.rotations[window][:, j] @ (motion.rest_positions[c] - motion.rest_positions[j]))[:, 2]
                hinges.append((i, j, bones[c], sign, tensor(np.maximum(sign * z, 0.0))))

    raw_root = tensor(start_root[window]).requires_grad_()
    raw_turn = tensor(start_turn[window]).requires_grad_()
    optimiser = torch.optim.Adam([{"params": [raw_root], "lr": 0.008}, {"params": [raw_turn], "lr": 0.015}])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, STEPS, eta_min=1e-4)

    def square(x, size):
        return ((x / size) ** 2).sum()

    for _ in range(STEPS):
        d_root, d_turn = raw_root * r_gate, raw_turn * t_gate
        positions = forward(d_root, d_turn)
        points = camera(positions)
        z = points[..., 2].clamp(min=0.3)
        pixel = points[..., :2] / z[..., None] * focal + centre
        gap2 = ((pixel - keypoints) / focal * depth0[..., None]).pow(2).sum(-1)
        loss = (weight * torch.log1p(gap2 / PIXEL**2)).sum()
        loss = loss + hold * (square((points[..., 2] - seen_depth) * (weight > 0), DEPTH)
                              + square(d_root, ROOT) + square(d_turn, TURN))
        if count > 1:
            loss = loss + square(d_root.diff(dim=0), ROOT_STEP) + square(d_turn.diff(dim=0), TURN_STEP)
        if count > 2:
            loss = loss + square(d_turn.diff(n=2, dim=0), TURN_BEND)
        if count > 3:
            bend = positions.diff(n=3, dim=0) * r_gate[3:, None] / (JERK * loose)
            loss = loss + 2 * (torch.sqrt(1 + bend**2) - 1).sum()
        if len(pair_t):
            loss = loss + plant * square(positions[pair_t + 1, pair_j] - positions[pair_t, pair_j], STILL)
        if len(floor_t):
            height = positions[floor_t, floor_j, 1] - floor_y
            height = torch.where(sole_is_toe, height, height.clamp(max=0))
            loss = loss + plant * square(height, FLOOR)
        if len(scene_t):
            diff = positions[scene_t, scene_j] - scene_target
            along = (diff * scene_normal).sum(-1)
            attach = torch.where(scene_plane, along**2, (diff**2).sum(-1)) / CONTACT**2
            loss = loss + plant * attach.sum()
            into = torch.relu(-along)
            loss = loss + CONTACT_PEN_WEIGHT * square(into, CONTACT_PEN)
        if len(scene_slide_t):
            loss = loss + plant * square(positions[scene_slide_t + 1, scene_slide_j] - positions[scene_slide_t, scene_slide_j],
                                         STILL)
        loss = loss + square(torch.relu(under_y - positions[:, under, 1]) * under_gate, UNDER)
        # feet that were not seen are only kept from going further down: they never lift the seen body
        loss = loss + square(torch.relu(lowest - positions[:, under, 1]) * r_gate, DEEPER)
        for i, j, bone, sign, allowed in hinges:
            turned = local[:, at[j]] @ (_exp(d_turn[:, i]) @ bone)[..., None]
            loss = loss + square(torch.relu(sign * turned[:, 2, 0] - allowed), 0.005)
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()

    with torch.no_grad():
        return (raw_root * r_gate).numpy().astype(np.float64), (raw_turn * t_gate).numpy().astype(np.float64)


def _exp(vectors):
    """Rotation matrices of rotation vectors (torch, safe to differentiate at zero)."""
    import torch

    angle = torch.sqrt((vectors**2).sum(-1) + 1e-12)[..., None, None]
    x, y, z = vectors.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], -1).reshape(*vectors.shape, 3)
    return (torch.eye(3) + torch.sin(angle) / angle * skew
            + (1 - torch.cos(angle)) / angle**2 * (skew @ skew))
