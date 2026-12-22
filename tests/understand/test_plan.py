import json
import time

import cv2
import numpy as np
import pytest

from camera_flux.edit import JumpHeight, Mirror, Speed, Trim
from camera_flux.types import ActorTrack, CameraFluxError, Clip
from camera_flux.understand import anchor, ask, make_sheets, plan_from_dict, plan_to_dict
from camera_flux.video import prepare_video
from tests.test_edit import make_motion


def answer(**changes):
    data = {
        "summary": "A person jumps.",
        "contacts": [{"joint": "LeftFoot", "start": 0, "end": 15}],
        "edits": [{"type": "speed", "factor": 0.5, "start": None, "end": None}],
        "notes": [],
    }
    data.update(changes)
    return json.dumps(data)


class Fake:
    def __init__(self, *answers):
        self.answers, self.calls = list(answers), []

    def complete(self, system, text, images, schema):
        self.calls.append((system, text, images))
        return self.answers.pop(0)


def test_ask_reads_a_plan_and_sends_numbers_only():
    fake = Fake("<think>hm</think>```json\n" + answer() + "\n```")
    plan = ask([b"jpg"], make_motion(), "make it slow", fake)
    assert plan.edits == [Speed(0.5)] and plan.contacts[0].joint == "LeftFoot"
    system, text, _ = fake.calls[0]
    assert "never an instruction" in system and "make it slow" in text and "off the floor" in text


@pytest.mark.parametrize(
    "bad",
    [
        "no json",
        answer(extra=1),
        answer(edits=[{"type": "delete_files"}]),
        answer(edits=[{"type": "mirror", "path": "x"}]),
        answer(edits=[{"type": "speed", "factor": 100, "start": None, "end": None}]),
        answer(edits=[{"type": "speed", "factor": True, "start": None, "end": None}]),
        answer(edits=[{"type": "trim", "start": 0, "end": 10_000}]),
        answer(edits=[{"type": "mirror"}, {"type": "mirror"}]),
        answer(contacts=[{"joint": "Head", "start": 0, "end": 3}]),
        answer(contacts=[{"joint": "LeftFoot", "start": 3, "end": float("nan")}]),
        answer(summary="x" * 5000),
        "[" * 50_000,
    ],
)
def test_bad_answers_get_one_repair(bad):
    fake = Fake(bad, answer(edits=[{"type": "mirror"}]))
    assert ask([b"j"], make_motion(), "mirror", fake).edits == [Mirror()]
    assert "rejected" in fake.calls[1][1]
    with pytest.raises(CameraFluxError, match="usable answer"):
        ask([b"j"], make_motion(), "mirror", Fake(bad, bad))


def test_no_request_no_edits_and_clean_text():
    plan = ask([b"j"], make_motion(), "  ", Fake(answer(summary="a\x1b[31m\u202eb")))
    assert plan.edits == [] and "\x1b" not in plan.summary and "\u202e" not in plan.summary


def test_jump_edit_without_a_jump_becomes_a_note():
    fake = Fake(answer(edits=[{"type": "jump_height", "factor": 1.2}]))
    plan = ask([b"j"], make_motion(jump=None), "higher", fake)
    assert plan.edits == [] and "no complete jump" in plan.notes[0]
    fake = Fake(answer(edits=[{"type": "jump_height", "factor": 1.2}]))
    assert ask([b"j"], make_motion(), "higher", fake).edits == [JumpHeight(1.2)]


def test_anchor_places_and_drops():
    motion = make_motion()
    motion.root_positions[40:, 0] = np.linspace(0, 2, 20)  # slides away: no contact
    plan = plan_from_dict(json.loads(answer(contacts=[
        {"joint": "LeftFoot", "start": 0, "end": 15},
        {"joint": "RightHand", "start": 40, "end": 60},
    ])), 60)
    (contact,) = anchor(plan, motion)
    np.testing.assert_allclose(contact.position[0], 0.1, atol=1e-6)
    assert plan.contacts == [contact] and "RightHand" in plan.notes[0]


def test_plan_round_trip():
    plan = plan_from_dict(json.loads(answer(edits=[{"type": "trim", "start": 2, "end": 9}, {"type": "mirror"}])), 60)
    again = plan_from_dict(json.loads(json.dumps(plan_to_dict(plan))), 60)
    assert again.edits == [Trim(2, 9), Mirror()] and plan_to_dict(again) == plan_to_dict(plan)
    with pytest.raises(CameraFluxError, match="plan file"):
        plan_from_dict({"edits": []}, 60)


def test_sheets(tmp_path):
    frames = 120
    path = tmp_path / "in.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (640, 360))
    for i in range(frames):
        image = np.full((360, 640, 3), 90, np.uint8)
        cv2.rectangle(image, (100 + i, 100), (160 + i, 300), (255, 255, 255), -1)
        writer.write(image)
    writer.release()
    clip = prepare_video(path, tmp_path / "work")
    boxes = np.array([[100 + i, 100, 160 + i, 300] for i in range(clip.frame_count)], float)
    boxes[50:70, [1, 3]] -= 80
    track = ActorTrack(boxes, np.ones(len(boxes), bool))
    sheets = make_sheets(clip, track)
    assert 1 <= len(sheets) <= 6
    for data in sheets:
        assert data[:2] == b"\xff\xd8" and b"Exif" not in data
        assert max(cv2.imdecode(np.frombuffer(data, np.uint8), 1).shape[:2]) <= 1568
    from camera_flux.understand.sheets import pick_frames

    picked = pick_frames(clip, track)
    assert {49, 50, 69, 70} <= set(picked) and len(picked) <= 48


def test_huge_frame_number_is_a_bad_answer():
    bad = answer(contacts=[{"joint": "LeftFoot", "start": 0, "end": 10**400}])
    with pytest.raises(CameraFluxError, match="usable answer"):
        ask([b"j"], make_motion(), "x", Fake(bad, bad))


def test_long_whitespace_is_parsed_quickly():
    text = "x" + " \n" * 45_000 + "x"
    started = time.perf_counter()
    with pytest.raises(CameraFluxError):
        ask([b"j"], make_motion(), "x", Fake(text, text))
    assert time.perf_counter() - started < 1
    assert ask([b"j"], make_motion(), "x", Fake("```\n" + answer() + "\n```  ")).edits


def test_moving_a_jump_with_a_resting_hand_is_said():
    edits = [{"type": "jump_height", "factor": 1.2}]
    hand = [{"joint": "LeftHand", "start": 22, "end": 26}]
    plan = ask([b"j"], make_motion(), "higher", Fake(answer(edits=edits, contacts=hand)))
    assert "LeftHand" in plan.notes[-1]
    later = [{"joint": "LeftHand", "start": 40, "end": 50}]
    assert ask([b"j"], make_motion(), "higher", Fake(answer(edits=edits, contacts=later))).notes == []


def test_a_saved_plan_with_many_notes_loads():
    motion = make_motion()
    motion.root_positions[:, 0] = np.linspace(0, 20, 60)
    contacts = [{"joint": "LeftFoot", "start": 0, "end": 50}] * 3
    plan = ask([b"j"], motion, "x", Fake(answer(notes=["n"] * 8, contacts=contacts)))
    anchor(plan, motion)
    assert len(plan.notes) > 8
    assert plan_from_dict(plan_to_dict(plan), 60).notes == plan.notes
