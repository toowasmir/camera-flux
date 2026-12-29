import json
import time

import cv2
import numpy as np
import pytest

from camera_flux.edit import InPlace, JumpHeight, Loop, Mirror, Smooth, Speed, Style, Trim
from camera_flux.types import ActorTrack, CameraFluxError, Clip
from camera_flux.understand import anchor, ask, make_sheets, plan_from_dict, plan_to_dict
from camera_flux.understand.plan import SCHEMA, SYSTEM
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


def test_plan_round_trip_extended_edits():
    edits = [
        {"type": "loop", "blend_frames": 8},
        {"type": "in_place", "axes": "xz"},
        {"type": "style", "energy": 1.2, "lean": 0.1, "arm_spread": -0.2, "head_pitch": 0.05},
    ]
    plan = plan_from_dict(json.loads(answer(edits=edits)), 60)
    assert plan.edits == [Loop(8), InPlace("xz"), Style(1.2, 0.1, -0.2, 0.05)]
    data = plan_to_dict(plan)
    assert [item["type"] for item in data["edits"]] == ["loop", "in_place", "style"]
    again = plan_from_dict(json.loads(json.dumps(data)), 60)
    assert again.edits == plan.edits and plan_to_dict(again) == data

    auto = plan_from_dict(json.loads(answer(edits=[{"type": "loop", "blend_frames": None}])), 60)
    assert auto.edits == [Loop(None)]
    assert plan_to_dict(auto)["edits"][0] == {"type": "loop", "blend_frames": None}

    schema_kinds = {
        item["properties"]["type"]["enum"][0]
        for item in SCHEMA["properties"]["edits"]["items"]["anyOf"]
    }
    assert {"loop", "in_place", "style"} <= schema_kinds
    assert "loop" in SYSTEM and "in_place" in SYSTEM and "style" in SYSTEM


@pytest.mark.parametrize(
    "bad_edit",
    [
        {"type": "loop", "blend_frames": 1},
        {"type": "loop", "blend_frames": True},
        {"type": "loop", "blend_frames": 31},
        {"type": "loop", "blend_frames": 2.5},
        {"type": "loop", "blend_frames": "8"},
        {"type": "loop", "blend_frames": 8, "extra": 1},
        {"type": "in_place", "axes": "xy"},
        {"type": "in_place", "axes": 1},
        {"type": "in_place", "axes": "xz", "extra": 1},
        {"type": "style", "energy": 0.4, "lean": 0.0, "arm_spread": 0.0, "head_pitch": 0.0},
        {"type": "style", "energy": 1.6, "lean": 0.0, "arm_spread": 0.0, "head_pitch": 0.0},
        {"type": "style", "energy": True, "lean": 0.0, "arm_spread": 0.0, "head_pitch": 0.0},
        {"type": "style", "energy": 1.0, "lean": 0.5, "arm_spread": 0.0, "head_pitch": 0.0},
        {"type": "style", "energy": 1.0, "lean": 0.0, "arm_spread": -0.5, "head_pitch": 0.0},
        {"type": "style", "energy": 1.0, "lean": 0.0, "arm_spread": 0.0, "head_pitch": 0.5},
        {"type": "style", "energy": 1.0, "lean": 0.0, "arm_spread": 0.0},
        {"type": "style", "energy": float("nan"), "lean": 0.0, "arm_spread": 0.0, "head_pitch": 0.0},
    ],
)
def test_bad_extended_edits_are_rejected(bad_edit):
    with pytest.raises(CameraFluxError, match="plan file"):
        plan_from_dict(json.loads(answer(edits=[bad_edit])), 60)


def test_extended_edit_uniqueness_and_short_loop_rejected():
    duplicate_edits = [
        [{"type": "loop", "blend_frames": 4}, {"type": "loop", "blend_frames": None}],
        [{"type": "in_place", "axes": "xz"}, {"type": "in_place", "axes": "z"}],
        [
            {"type": "style", "energy": 1.0, "lean": 0.0, "arm_spread": 0.0, "head_pitch": 0.0},
            {"type": "style", "energy": 1.2, "lean": 0.0, "arm_spread": 0.0, "head_pitch": 0.0},
        ],
    ]
    for edits in duplicate_edits:
        with pytest.raises(CameraFluxError, match="plan file"):
            plan_from_dict(json.loads(answer(edits=edits)), 60)
    with pytest.raises(CameraFluxError, match="plan file"):
        plan_from_dict(json.loads(answer(edits=[{"type": "loop", "blend_frames": None}])), 3)


def test_ask_accepts_the_new_edit_types():
    edits = [
        {"type": "loop", "blend_frames": None},
        {"type": "in_place", "axes": "z"},
        {"type": "style", "energy": 1.1, "lean": 0.0, "arm_spread": 0.1, "head_pitch": 0.0},
    ]
    plan = ask([b"j"], make_motion(), "make it loop and in place", Fake(answer(edits=edits)))
    assert plan.edits == [Loop(None), InPlace("z"), Style(1.1, 0.0, 0.1, 0.0)]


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


@pytest.mark.parametrize(
    "bad_edit",
    [
        {"type": "speed", "factor": 10**400, "start": None, "end": None},
        {"type": "jump_height", "factor": 10**400},
        {"type": "soft_landing", "amount": 10**400},
        {"type": "style", "energy": 10**400, "lean": 0.0, "arm_spread": 0.0, "head_pitch": 0.0},
        {"type": "style", "energy": 1.0, "lean": 10**400, "arm_spread": 0.0, "head_pitch": 0.0},
    ],
)
def test_huge_integers_in_plan_numbers_get_repaired(bad_edit):
    bad = answer(edits=[bad_edit])
    fake = Fake(bad, answer(edits=[{"type": "mirror"}]))
    assert ask([b"j"], make_motion(), "x", fake).edits == [Mirror()]
    assert "rejected" in fake.calls[1][1]
    with pytest.raises(CameraFluxError, match="usable answer"):
        ask([b"j"], make_motion(), "x", Fake(bad, bad))
    with pytest.raises(CameraFluxError, match="plan file"):
        plan_from_dict(json.loads(bad), 60)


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


def test_plan_hardening_edge_cases_and_numpy_scalar_serialization():
    from camera_flux.understand.plan import Plan, describe

    # 1-frame motion describe does not crash on empty diff.
    one = make_motion(frames=1, jump=None)
    desc = describe(one, "")
    assert "Frames: 1 (0 to 0)" in desc and "0.0 m" in desc

    # Invalid frames count in plan_from_dict is rejected cleanly.
    valid_payload = json.loads(answer(edits=[]))
    for bad_frames in (0, -5, True, "60"):
        with pytest.raises(CameraFluxError, match="plan file"):
            plan_from_dict(valid_payload, bad_frames)

    # Non-finite, huge, boolean, and malformed extended edit fields are rejected cleanly.
    more_bad_edits = [
        {"type": "loop", "blend_frames": float("nan")},
        {"type": "loop", "blend_frames": float("inf")},
        {"type": "loop", "blend_frames": 1e100},
        {"type": "loop", "blend_frames": []},
        {"type": "in_place", "axes": None},
        {"type": "in_place", "axes": True},
        {"type": "in_place", "axes": ""},
        {"type": "style", "energy": 1.0, "lean": float("-inf"), "arm_spread": 0.0, "head_pitch": 0.0},
        {"type": "style", "energy": 1.0, "lean": False, "arm_spread": 0.0, "head_pitch": 0.0},
        {"type": "style", "energy": 1.0, "lean": 0.0, "arm_spread": None, "head_pitch": 0.0},
        {"type": "style", "energy": 1.0, "lean": 0.0, "arm_spread": 0.0, "head_pitch": "0.1"},
    ]
    for bad_edit in more_bad_edits:
        data = json.loads(answer(edits=[]))
        data["edits"] = [bad_edit]
        with pytest.raises(CameraFluxError, match="plan file"):
            plan_from_dict(data, 60)

    # NumPy scalar attributes serialize cleanly through json.dumps(plan_to_dict(...)).
    np_plan = Plan(
        summary="clean",
        contacts=[],
        edits=[
            Loop(np.int64(6)),
            Style(np.float64(1.1), np.float32(0.1), np.float64(-0.1), np.float64(0.0)),
        ],
        notes=["ok"],
    )
    encoded = json.dumps(plan_to_dict(np_plan))
    restored = plan_from_dict(json.loads(encoded), 60)
    assert restored.edits[0] == Loop(6)
    assert restored.edits[1].energy == pytest.approx(1.1)



def test_smooth_plan_round_trip_and_defaults():
    plan = plan_from_dict(
        json.loads(answer(edits=[{"type": "smooth", "amount": 0.6, "preserve_contacts": False}])), 60
    )
    assert plan.edits == [Smooth(0.6, False)]
    data = plan_to_dict(plan)
    assert data["edits"][0] == {"type": "smooth", "amount": 0.6, "preserve_contacts": False}
    again = plan_from_dict(json.loads(json.dumps(data)), 60)
    assert again.edits == plan.edits and plan_to_dict(again) == data

    default = plan_from_dict(json.loads(answer(edits=[{"type": "smooth"}])), 60)
    assert default.edits == [Smooth(0.5, True)]
    assert plan_to_dict(default)["edits"][0] == {"type": "smooth", "amount": 0.5, "preserve_contacts": True}
    only_preserve = plan_from_dict(
        json.loads(answer(edits=[{"type": "smooth", "preserve_contacts": False}])), 60
    )
    assert only_preserve.edits == [Smooth(0.5, False)]

    assert "smooth" in SYSTEM and "preserve_contacts" in SYSTEM
    schema_kinds = {
        item["properties"]["type"]["enum"][0]
        for item in SCHEMA["properties"]["edits"]["items"]["anyOf"]
    }
    assert "smooth" in schema_kinds


@pytest.mark.parametrize(
    "bad_edit",
    [
        {"type": "smooth", "amount": 1.1},
        {"type": "smooth", "amount": -0.1},
        {"type": "smooth", "amount": True},
        {"type": "smooth", "amount": float("nan")},
        {"type": "smooth", "amount": float("inf")},
        {"type": "smooth", "amount": 10**400},
        {"type": "smooth", "amount": "0.5"},
        {"type": "smooth", "amount": 0.5, "preserve_contacts": 1},
        {"type": "smooth", "amount": 0.5, "preserve_contacts": "true"},
        {"type": "smooth", "amount": 0.5, "preserve_contacts": None},
        {"type": "smooth", "amount": 0.5, "preserve_contacts": True, "extra": 1},
    ],
)
def test_bad_smooth_edits_are_rejected(bad_edit):
    with pytest.raises(CameraFluxError, match="plan file"):
        plan_from_dict(json.loads(answer(edits=[bad_edit])), 60)


def test_duplicate_smooth_edit_is_rejected():
    with pytest.raises(CameraFluxError, match="plan file"):
        plan_from_dict(
            json.loads(answer(edits=[{"type": "smooth", "amount": 0.3}, {"type": "smooth", "amount": 0.7}])),
            60,
        )


def test_ask_accepts_smooth_edit():
    plan = ask(
        [b"j"], make_motion(), "make it smooth",
        Fake(answer(edits=[{"type": "smooth", "amount": 0.7, "preserve_contacts": True}])),
    )
    assert plan.edits == [Smooth(0.7, True)]
