"""The benchmark: clip lists, the cache of pose results, covered legs and the table."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import benchmark  # noqa: E402

from camera_flux.types import ActorTrack, Camera, Evidence, Motion, PoseResult  # noqa: E402

NAMES = ["Hips", "Head", "LeftLeg", "LeftShin", "LeftFoot", "RightLeg", "RightShin", "RightFoot"]
PARENTS = [-1, 0, 0, 2, 3, 0, 5, 6]
REST = np.array([[0, 1, 0], [0, 1.6, 0], [.1, .95, 0], [.1, .5, 0], [.1, .05, 0],
                 [-.1, .95, 0], [-.1, .5, 0], [-.1, .05, 0]], float)


INFO = {"width": 640, "height": 480, "fps": 30.0, "frame_count": 30}


def _result(frames=30):
    motion = Motion(30, np.array(NAMES), np.array(PARENTS), REST, np.tile(np.eye(3), (8, 1, 1)),
                    np.tile(np.eye(3), (frames, 8, 1, 1)), np.tile([0.0, 1.0, 0.0], (frames, 1)))
    camera = Camera(np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]]), np.diag([1.0, -1, -1]),
                    np.array([0.0, 1.0, 4.0]))
    keypoints = np.ones((frames, 8, 3))
    keypoints[:, :, 0] = 320 + 500 * REST[:, 0] / 4
    keypoints[:, :, 1] = 240 - 500 * (REST[:, 1] - 1) / 4
    evidence = Evidence(keypoints, np.tile(camera.rotation, (frames, 1, 1)), np.tile(camera.position, (frames, 1)))
    track = ActorTrack(np.tile([200.0, 50, 440, 450], (frames, 1)), np.ones(frames, bool))
    return PoseResult(motion, track, camera, np.ones((frames, 8), np.float32), evidence)


def test_a_list_file_names_the_clips_and_their_part(tmp_path):
    listed = tmp_path / "clips.txt"
    listed.write_text('# comment\n\nfence "a b.ogv" 256.76 3.0\ndance sub/d.mp4\n', encoding="utf-8")
    fence, dance = benchmark.read_clips(listed)
    assert (fence.name, fence.path, fence.start, fence.duration) == ("fence", tmp_path / "a b.ogv", 256.76, 3.0)
    assert (dance.name, dance.path, dance.start, dance.duration) == ("dance", tmp_path / "sub/d.mp4", 0.0, None)


def test_a_folder_gives_its_videos(tmp_path):
    for name in ("b.mp4", "a.OGV", "notes.txt"):
        (tmp_path / name).touch()
    assert [c.name for c in benchmark.read_clips(tmp_path, duration=9)] == ["a", "b"]
    assert benchmark.read_clips(tmp_path, duration=9)[0].duration == 9


def test_a_saved_result_loads_complete(tmp_path):
    result = _result()
    benchmark.save_result(tmp_path / "c", result, {"width": 640, "height": 480, "fps": 30.0, "frame_count": 30})
    loaded, info = benchmark.load_result(tmp_path / "c")
    assert info["frame_count"] == 30
    assert np.array_equal(loaded.motion.rotations, result.motion.rotations)
    assert np.array_equal(loaded.evidence.keypoints, result.evidence.keypoints)
    assert np.array_equal(loaded.confidence, result.confidence)
    assert np.array_equal(loaded.track.boxes, result.track.boxes)
    assert np.array_equal(loaded.camera.position, result.camera.position)


def test_a_result_without_confidence_and_evidence_loads(tmp_path):
    result = _result()
    result.confidence = result.evidence = None
    benchmark.save_result(tmp_path, result, {})
    loaded, _ = benchmark.load_result(tmp_path)
    assert loaded.confidence is None and loaded.evidence is None


def test_covered_spans_stay_inside_the_clip():
    assert benchmark.cover_spans(30, 270) == [(60, 90), (135, 177), (216, 237)]
    assert benchmark.cover_spans(30, 90) == [(60, 90)]
    assert benchmark.cover_spans(30, 40) == []


def test_covering_greys_the_legs_on_the_spans_only():
    frames = [np.zeros((100, 50, 3), np.uint8) for _ in range(4)]
    boxes = np.tile([0.0, 0, 50, 100], (4, 1))
    out = list(benchmark.cover(frames, boxes, [(1, 3)]))
    assert not out[0].any() and not out[3].any()
    assert not out[1][:52].any() and out[1][52:].all()


def test_leg_error_is_measured_from_the_hips_on_the_covered_frames():
    truth, other = _result().motion, _result().motion
    other.root_positions = other.root_positions + [5.0, 0, 0]  # another origin does not count
    assert benchmark.leg_error(other, truth, [(0, 10)]) == pytest.approx(0)
    other.rest_positions = other.rest_positions.copy()
    other.rest_positions[[4, 7], 0] += 0.1  # both feet 10 cm aside, the knees are right
    assert benchmark.leg_error(other, truth, [(0, 10)]) == pytest.approx(10 * 2 / 4)
    assert benchmark.leg_error(other, truth, []) is None


def _cached(tmp_path):
    """A list with one clip whose result is in the cache."""
    (tmp_path / "clips.txt").write_text("one one.mp4\n", encoding="utf-8")
    (tmp_path / "one.mp4").write_bytes(b"video")
    (entry,) = benchmark.read_clips(tmp_path / "clips.txt")
    info = {**INFO, "fingerprint": benchmark.fingerprint(entry)}
    benchmark.save_result(tmp_path / "cache/one", _result(), info)
    return entry


def test_cached_clips_are_scored_without_a_pose_model(tmp_path, capsys):
    _cached(tmp_path)
    report = tmp_path / "report.json"
    assert benchmark.main([str(tmp_path / "clips.txt"), "--cache", str(tmp_path / "cache"),
                           "--no-cover", "--json", str(report)]) == 0
    (row,) = json.loads(report.read_text(encoding="utf-8"))
    assert row["clip"] == "one" and row["likeness"] > 95 and row["coverage"] == 1.0
    assert 0 <= row["quality"] <= 100 and row["leg_error_cm"] is None
    assert "one" in capsys.readouterr().out


def _main(tmp_path, *options):
    return benchmark.main([str(tmp_path / "clips.txt"), "--cache", str(tmp_path / "cache"), *options])


def _fake_runs(monkeypatch):
    """Records which clips are estimated again, without a pose model."""
    runs = []

    def run(entry, folder, weights):
        runs.append("plain")
        benchmark.save_result(folder, _result(), {**INFO, "fingerprint": benchmark.fingerprint(entry)})

    def run_covered(entry, folder, weights):
        runs.append("covered")
        info = {**INFO, "spans": [(0, 10)], "fingerprint": benchmark.covered_fingerprint(entry)}
        benchmark.save_result(folder / "covered", _result(), info)

    def fill(folder, weights, key):
        runs.append("filled")
        _result().motion.save(folder / "filled.npz")
        benchmark.note_filled(folder, key)

    monkeypatch.setattr(benchmark, "_run", run)
    monkeypatch.setattr(benchmark, "_run_covered", run_covered)
    monkeypatch.setattr(benchmark, "_fill", fill)
    return runs


def test_the_cache_holds_no_path(tmp_path):
    _cached(tmp_path)
    assert str(tmp_path.name) not in (tmp_path / "cache/one/clip.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("change", ["video", "part", "format"])
def test_a_changed_clip_is_run_again(tmp_path, monkeypatch, change):
    _cached(tmp_path)
    runs = _fake_runs(monkeypatch)
    assert _main(tmp_path, "--fill") == 0 and runs == ["covered", "filled"]
    runs.clear()
    assert _main(tmp_path, "--fill") == 0 and runs == []
    if change == "video":
        (tmp_path / "one.mp4").write_bytes(b"another video")
    elif change == "part":
        (tmp_path / "clips.txt").write_text("one one.mp4 1.0\n", encoding="utf-8")
    else:
        monkeypatch.setattr(benchmark, "CACHE_FORMAT", benchmark.CACHE_FORMAT + 1)
    assert _main(tmp_path, "--fill") == 0 and runs == ["plain", "covered", "filled"]


def test_other_cover_settings_run_the_covered_clip_again(tmp_path, monkeypatch):
    _cached(tmp_path)
    runs = _fake_runs(monkeypatch)
    assert _main(tmp_path, "--fill") == 0
    runs.clear()
    monkeypatch.setattr(benchmark, "LEG_TOP", 0.6)
    assert _main(tmp_path, "--fill") == 0 and runs == ["covered", "filled"]


def test_a_filling_from_other_code_is_not_reported(tmp_path, monkeypatch, capsys):
    _cached(tmp_path)
    runs = _fake_runs(monkeypatch)
    report = tmp_path / "report.json"
    assert _main(tmp_path, "--fill", "--json", str(report)) == 0
    assert json.loads(report.read_text(encoding="utf-8"))[0]["filled_leg_error_cm"] == 0
    monkeypatch.setattr(benchmark, "_fill_code", lambda: "changed")
    assert _main(tmp_path, "--json", str(report)) == 0
    assert json.loads(report.read_text(encoding="utf-8"))[0]["filled_leg_error_cm"] is None
    runs.clear()
    assert _main(tmp_path, "--fill") == 0 and runs == ["filled"]


def test_saving_again_leaves_nothing_of_the_old_run(tmp_path):
    for folder in (tmp_path, tmp_path / "covered"):
        benchmark.save_result(folder, _result(), INFO)
        _result().motion.save(folder / "filled.npz")
        (folder / "mine.txt").write_text("keep", encoding="utf-8")
    result = _result()
    result.confidence = result.evidence = None
    benchmark.save_result(tmp_path, result, INFO)
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_file()) == [
        "camera.npz", "clip.json", "mine.txt", "motion.npz", "track.npz"]
    assert [p.name for p in (tmp_path / "covered").iterdir()] == ["mine.txt"]
