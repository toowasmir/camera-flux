"""What the user is told: few warnings, plain words, each once; tracker notes only go to the log."""

from __future__ import annotations

import logging
import warnings
from unittest.mock import patch

import numpy as np

from camera_flux.pose import pipeline
from camera_flux.pose._detect import _stitch_lost_actor_tracks
from camera_flux.pose._limbs import warn_hidden_limbs


def _run(caplog, call):
    """Return the warning texts and the log records of ``call``."""
    caplog.set_level(logging.INFO, logger="camera_flux")
    caplog.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    # A logger warning beside warnings.warn would show the same text twice.
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    return [str(w.message) for w in caught], caplog.text


def _stitch(n, *tracks):
    """Each track is (ID, frames, left edge) of a 100 x 200 box."""
    per_sample = [[] for _ in range(n)]
    for tid, frames, x in tracks:
        for t in frames:
            per_sample[t].append((np.array([x, 100, x + 100, 300], np.float32), tid, 0.9))
    return lambda: _stitch_lost_actor_tracks(per_sample, list(range(n)), primary_id=1, fps=30.0)


def test_normal_tracking_is_only_logged(caplog):
    # A new ID after a short absence, and a second ID on the actor that fills a hole.
    warned, log = _run(
        caplog,
        _stitch(
            120,
            (1, [*range(0, 30), *range(40, 80)], 200),
            (2, range(10, 45), 200),
            (3, range(82, 120), 205),
        ),
    )
    assert warned == []
    assert "Re-acquired" in log and "second track" in log


def test_missing_actor_is_said_in_seconds(caplog):
    warned, log = _run(
        caplog, _stitch(150, (1, [*range(0, 60), *range(90, 150)], 200), (2, range(65, 85), 800))
    )
    assert warned == ["The actor was not found from 2.0 s to 3.0 s; the movement there is a guess."]
    assert "ID 2" in log


def test_possible_wrong_person_is_said(caplog):
    # ID 2 is joined while the actor is away; ID 3 then shows up where the actor left.
    warned, _ = _run(
        caplog,
        _stitch(140, (1, range(0, 50), 200), (2, range(60, 140), 205), (3, range(70, 96), 265)),
    )
    assert (
        "Another person may have been taken for the actor. Check the result from 2.3 s to 3.2 s."
        in warned
    )
    assert not any("ID" in text or "frame" in text for text in warned)


def test_legs_hidden_is_warned_once(caplog):
    confidence = np.ones((60, 77))
    confidence[:30, 67:77] = 0.0
    warned, _ = _run(caplog, lambda: warn_hidden_limbs(confidence, 30.0))
    assert warned == ["Legs were hidden from 0.0 s to 1.0 s; the movement there is a guess."]


def test_slow_detection_is_warned_once_and_not_printed(caplog, capsys):
    class _Ort:
        @staticmethod
        def get_available_providers():
            return ["CPUExecutionProvider"]

    with (
        patch.object(pipeline, "_preload_torch_cuda_dlls"),
        patch.object(pipeline, "_configure_onnxruntime", return_value=_Ort),
    ):
        warned, _ = _run(caplog, lambda: pipeline._detector_device("cuda"))
    assert warned == [pipeline.SLOW_DETECTION]
    assert capsys.readouterr().out == ""


def test_actor_cut_off_is_warned_in_plain_words(caplog):
    boxes = np.tile([0.0, 0.0, 50.0, 100.0], (10, 1))
    warned, _ = _run(
        caplog,
        lambda: pipeline._static_fit_frame_mask(
            boxes, np.ones((10, 77, 3)), np.ones(10, bool), 640, 480
        ),
    )
    assert warned == [
        "The actor is cut off or hard to see in most of the video, so their position may be inexact."
    ]


MIXUP = "Another person may have been taken for the actor. Check the result from "


def test_takeover_without_a_gap_is_said(caplog):
    # A bystander's track starts where the actor's ends, half a body further on.
    warned, _ = _run(caplog, _stitch(120, (1, range(0, 60), 200), (2, range(60, 120), 260)))
    assert warned == [MIXUP + "2.0 s to 4.0 s."]


def test_join_after_a_long_gap_is_said(caplog):
    warned, _ = _run(caplog, _stitch(180, (1, range(0, 60), 200), (2, range(120, 180), 210)))
    assert MIXUP + "4.0 s to 6.0 s." in warned
    assert len(warned) == 2  # and that the actor was not found before


def test_short_continuous_join_stays_silent(caplog):
    warned, _ = _run(caplog, _stitch(120, (1, range(0, 60), 200), (2, range(70, 120), 210)))
    assert warned == []


def test_second_track_followed_from_one_side_only_is_said(caplog):
    warned, _ = _run(caplog, _stitch(90, (1, range(0, 60), 200), (2, range(30, 90), 200)))
    assert warned == [MIXUP + "2.0 s to 3.0 s."]
