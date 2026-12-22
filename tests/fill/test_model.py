"""Constraint writing and decoding of the model wrapper (CPU), and the real model (GPU)."""

import json
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from safetensors import SafetensorError  # noqa: E402

from camera_flux._vendor.kimodo import skeleton  # noqa: E402
from camera_flux._vendor.kimodo.model import Kimodo  # noqa: E402
from camera_flux._vendor.kimodo.motion_rep import MotionRep  # noqa: E402
from camera_flux.fill import _model, fill_hidden  # noqa: E402
from camera_flux.types import CameraFluxError, Motion  # noqa: E402

NAMES = list(skeleton.NAMES) + ["LeftHandIndex1"]


def rig(frames: int):
    rest = skeleton.neutral_joints().numpy()
    rest = np.concatenate([rest, rest[[NAMES.index("LeftHand")]] + 0.05]) * 1.1  # a taller actor
    rotations = np.tile(np.eye(3), (frames, len(NAMES), 1, 1))
    root = np.tile([2.0, 1.1, -3.0], (frames, 1))
    return rest, rotations, root


class FakeNetwork:
    def __init__(self, folder: Path):
        for part, size in (("global_root", 5), ("local_root", 4), ("body", MotionRep.dim - 5)):
            (folder / part).mkdir()
            np.save(folder / part / "mean.npy", np.zeros(size, np.float32))
            np.save(folder / part / "std.npy", np.ones(size, np.float32))
        self.motion_rep = MotionRep(folder)

    def generate(self, observed, mask, heading, *, generator):
        self.observed, self.mask = observed, mask
        noise = torch.randn(observed.shape, generator=generator)
        return torch.where(mask, observed, noise)


def test_skeleton_and_constraints(tmp_path):
    model = _model.Model.__new__(_model.Model)
    model.device, model.model = "cpu", FakeNetwork(tmp_path)
    rest, rotations, root = rig(20)
    rotations[:, -1] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]  # a finger
    target = np.array([2.4, 1.5, -2.8])
    out, new_root = model.generate(NAMES, rest, rotations, root, np.zeros(20, bool), [0, 19], {5: {"LeftHand": target}},
                                   seed=1, variants=2)
    assert out.shape == (2, 20, len(NAMES), 3, 3) and new_root.shape == (2, 20, 3)
    np.testing.assert_array_equal(out[:, :, -1], np.stack([rotations[:, -1]] * 2))
    np.testing.assert_allclose(out @ np.swapaxes(out, -1, -2), np.broadcast_to(np.eye(3), out.shape), atol=1e-6)
    np.testing.assert_allclose(new_root[:, 0], [root[0], root[0]], atol=1e-5)  # body size undone
    # the pinned hand is where it was asked, in the model's smaller body
    hand = skeleton.NAMES.index("LeftHand")
    features = model.model.observed[0, 5]
    local = features[5 + 3 * hand:8 + 3 * hand]
    assert model.model.mask[0, 5, 5 + 3 * hand:8 + 3 * hand].all()
    np.testing.assert_allclose(local.numpy(), (target - [2.0, 0.0, -3.0]) / 1.1, atol=1e-4)


def test_weights_file_lists_what_is_loaded():
    entries = json.loads((Path(_model.__file__).parent / "weights.json").read_text(encoding="utf-8"))
    assert len(entries) == 7 and all(e["path"].startswith("kimodo/") and len(e["sha256"]) == 64 for e in entries)


@pytest.mark.gpu
def test_real_model_is_deterministic_and_frees_memory():
    weights = Path(__file__).parents[2] / "weights"
    if not (weights / "kimodo").is_dir():
        pytest.skip("no weights")
    model = _model.load(weights)
    try:
        rest, rotations, root = rig(60)
        results = [model.generate(NAMES, rest, rotations, root, np.zeros(60, bool), [0, 8, 50, 59], {}, seed=4, variants=2)
                   for _ in range(2)]
    finally:
        model.close()
    np.testing.assert_allclose(results[0][0], results[1][0], atol=1e-4)
    assert np.isfinite(results[0][1]).all() and torch.cuda.memory_allocated() < 100e6


def _keyframe_constraints(monkeypatch, motion, conf, tmp_path):
    """The constraints on the full-body keyframes that reach the network."""
    model = _model.Model.__new__(_model.Model)
    folder = tmp_path / str(len(list(tmp_path.iterdir())))
    folder.mkdir()
    model.device, model.model = "cpu", FakeNetwork(folder)
    model.close = lambda: None
    monkeypatch.setattr(_model, "load", lambda weights_dir: model)
    fill_hidden(motion, conf, tmp_path, variants=1)
    observed, mask = model.model.observed[0], model.model.mask[0]
    full = mask[:, 5:5 + 3 * skeleton.JOINTS].all(1)
    return full.nonzero()[:, 0], (observed * mask)[full]


@pytest.mark.parametrize("fps", [24.0, 25.0, 50.0, 60.0])
@pytest.mark.parametrize("first_span", [0, 1])
def test_no_keyframe_carries_hidden_data(monkeypatch, tmp_path, fps, first_span):
    frames = int(9 * fps) + 1
    spans = [(0 if first_span == 0 else int(fps) + 1, int(2 * fps) + 4), (int(4 * fps) + 3, int(6 * fps) + 2)]
    rest, rotations, root = rig(frames)
    root[:, 0] += np.arange(frames) / fps  # walking
    conf = np.ones((frames, len(NAMES)))
    dirty_root, dirty_rotations = root.copy(), rotations.copy()
    for start, end in spans:
        conf[start:end, [NAMES.index(n) for n in NAMES if "Leg" in n or "Shin" in n or "Foot" in n]] = 0.1
        dirty_root[start:end] += [0.4, 0.3, 0.5]
        dirty_rotations[start:end, NAMES.index("LeftLeg")] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]

    def motion(r, p):
        identity = np.tile(np.eye(3), (len(NAMES), 1, 1))
        parents = np.array(list(skeleton.PARENTS) + [skeleton.NAMES.index("LeftHand")])
        return Motion(fps, np.array(NAMES), parents, rest, identity, r, p)

    clean_frames, clean = _keyframe_constraints(monkeypatch, motion(rotations, root), conf, tmp_path)
    dirty_frames, dirty = _keyframe_constraints(monkeypatch, motion(dirty_rotations, dirty_root), conf, tmp_path)
    assert len(clean_frames) > 5 and torch.equal(clean_frames, dirty_frames)
    # the model's origin is the first frame, hidden or not: take that shift out (body scale 1/1.1)
    dirty[:, [0, 2]] += torch.tensor((dirty_root[0] - root[0])[[0, 2]] / 1.1, dtype=dirty.dtype)
    np.testing.assert_allclose(dirty.numpy(), clean.numpy(), atol=1e-5)


def _faked_load(monkeypatch, load):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(Kimodo, "load", load)


def test_loading_leaves_the_global_random_state(monkeypatch, tmp_path):
    _faked_load(monkeypatch, lambda folder, device: torch.rand(100))
    before = torch.random.get_rng_state()
    _model.Model(tmp_path)
    assert torch.equal(torch.random.get_rng_state(), before)


@pytest.mark.parametrize("error", [SafetensorError("header"), RuntimeError("CUDA error: unknown"),
                                   ValueError("cannot reshape"), OSError("read")])
def test_loading_errors_say_what_to_do(monkeypatch, tmp_path, error):
    def load(folder, device):
        raise error

    _faked_load(monkeypatch, load)
    with pytest.raises(CameraFluxError, match="download it again|graphics"):
        _model.Model(tmp_path)


def _failing_network(tmp_path, error):
    model = _model.Model.__new__(_model.Model)
    model.device, model.model = "cpu", FakeNetwork(tmp_path)

    def generate(*args, **kwargs):
        raise error

    model.model.generate = generate
    return model


def test_cuda_errors_while_generating_say_what_to_do(tmp_path):
    model = _failing_network(tmp_path, RuntimeError("CUDA error: the launch timed out"))
    rest, rotations, root = rig(20)
    with pytest.raises(CameraFluxError, match="graphics"):
        model.generate(NAMES, rest, rotations, root, np.zeros(20, bool), [0], {}, seed=0, variants=1)


def test_other_errors_while_generating_stay_bugs(tmp_path):
    model = _failing_network(tmp_path, RuntimeError("shapes cannot be multiplied"))
    rest, rotations, root = rig(20)
    with pytest.raises(RuntimeError, match="shapes"):
        model.generate(NAMES, rest, rotations, root, np.zeros(20, bool), [0], {}, seed=0, variants=1)
