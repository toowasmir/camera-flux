"""Several videos one after the other in the window."""

from __future__ import annotations

import sys

import pytest

from window_fakes import Window, fake_project_modules


@pytest.fixture
def w(tmp_path, monkeypatch):
    fake_project_modules(monkeypatch)
    window = Window(tmp_path, cancel_grace_s=0.2)
    yield window
    window.close()


def _idle(state):
    return state["job"]["state"] != "running"


def test_start_while_a_job_runs_waits_and_then_runs_with_its_own_settings(w):
    first = w.upload("slow1.mp4")
    assert w.start(first)[0] == 200
    second = w.upload("second.mp4")  # does not disturb the running job
    state = w.get("/api/state")
    assert state["video"]["name"] == "slow1.mp4" and state["queue"] == [] and state["queue_failed"] == []
    status, job = w.start(second, camera="still", start=0.5)
    assert status == 200 and job["state"] == "running"
    assert [q["name"] for q in w.get("/api/state")["queue"]] == ["second.mp4"]
    w.upload("third.mp4")  # the waiting copy must stay
    w.gate.write_text("")
    state = w.wait(lambda s: s["queue"] == [] and _idle(s) and s["video"]["name"] == "second.mp4")
    assert state["job"]["state"] == "done" and state["job"]["kind"] == "make"
    assert state["job"]["likeness"] == {"total": 70.5, "coverage": 0.9}
    assert state["trim"] == [0.5, 2.0]
    assert w.commands[1]["camera"] == "still" and w.commands[1]["ai"] is None
    assert [r["id"] for r in w.get("/api/results")] == ["second", "slow1"]


def test_failures_in_the_queue_are_told_and_do_not_stop_it(w):
    w.start(w.upload("slow1.mp4"))
    for name in ("fail2.mp4", "ok3.mp4"):
        assert w.start(w.upload(name))[0] == 200
    w.gate.write_text("")
    state = w.wait(lambda s: s["queue"] == [] and _idle(s))
    assert state["job"]["state"] == "done"
    assert state["queue_failed"] == [{"name": "fail2.mp4", "error": "Nobody in fail2.mp4"}]
    w.start(w.upload("next.mp4"))  # the user starts something: the list is new
    assert w.get("/api/state")["queue_failed"] == []


def _cancelled_with_one_waiting(w):
    w.start(w.upload("slow1.mp4"))
    w.start(w.upload("ok2.mp4"))
    w.post("/api/cancel", {})
    state = w.wait(_idle)
    assert state["job"]["state"] == "cancelled" and [q["name"] for q in state["queue"]] == ["ok2.mp4"]


def test_cancel_stops_the_queue_until_the_user_resumes(w):
    _cancelled_with_one_waiting(w)
    w.upload("other.mp4")  # choosing a video is no start
    assert len(w.get("/api/state")["queue"]) == 1 and len(w.commands) == 1
    status, job = w.post("/api/start", {"resume": True})
    assert status == 200, job
    state = w.wait(lambda s: s["queue"] == [] and _idle(s))
    assert state["job"]["state"] == "done" and state["video"]["name"] == "ok2.mp4"
    assert w.post("/api/start", {"resume": True})[0] == 409


def test_a_direct_start_after_cancel_lets_the_queue_go_on(w):
    _cancelled_with_one_waiting(w)
    assert w.start(w.upload("direct.mp4"))[0] == 200
    state = w.wait(lambda s: s["queue"] == [] and _idle(s))
    assert [c["name"] for c in w.commands] == ["slow1.mp4", "direct.mp4", "ok2.mp4"]
    assert state["job"]["state"] == "done"


def test_remove_and_limit(w):
    video = w.upload("slow1.mp4")
    w.start(video)
    for _ in range(50):
        assert w.start(video)[0] == 200
    assert w.start(video)[0] == 409
    queue = w.get("/api/state")["queue"]
    assert len({q["id"] for q in queue}) == 50
    assert w.post("/api/queue/remove", {"id": queue[3]["id"]})[0] == 200
    assert queue[3]["id"] not in [q["id"] for q in w.get("/api/state")["queue"]]
    for body in ({"id": "nothing"}, {"id": 4}, {}):
        assert w.post("/api/queue/remove", body)[0] == 404


def test_a_waiting_video_cannot_use_an_ai_and_needs_accepted_licences(w):
    w.state.ai.status = lambda: {"providers": {"openai": True}}
    w.start(w.upload("slow1.mp4"))
    other = w.upload("b.mp4")
    status, answer = w.start(other, ai="openai")
    assert status == 400 and "AI" in answer["error"]
    w.state._setup_cache = [{"name": "Model", "optional": False}]
    status, answer = w.start(other)
    assert status == 409 and "licence" in answer["error"]
    assert w.start(other, accept_licences=True)[0] == 200
    assert w.start(other)[0] == 200  # accepted before


def test_the_server_stays_while_the_queue_works_and_shutdown_starts_nothing(w):
    now = [0.0]
    w.state._clock = lambda: now[0]
    w.start(w.upload("slow1.mp4"))
    w.start(w.upload("slow2.mp4"))
    now[0] = 10_000.0
    assert not w.state.is_idle_expired()
    w.post("/api/cancel", {})
    w.wait(_idle)
    now[0] += 10_000.0
    assert w.state.is_idle_expired()  # a stopped queue does not keep it
    w.post("/api/start", {"resume": True})
    w.start(w.upload("slow3.mp4"))
    started = len(w.commands)
    proc = w.state._proc
    w.state.shutdown()
    proc.wait(timeout=10)
    import time

    time.sleep(0.3)
    assert len(w.commands) == started and w.state._proc in (None, proc)


def test_a_change_is_also_waited_for(w, tmp_path):
    from window_fakes import make_result

    make_result(w.root, "clip")
    w.post("/api/result", {"id": "clip"})
    w.change_mode = "slow"
    w.post("/api/project/choose", {"layer": 0, "version": 0})
    assert w.start(w.upload("ok.mp4"))[0] == 200
    assert len(w.get("/api/state")["queue"]) == 1
    w.gate.write_text("")
    state = w.wait(lambda s: s["queue"] == [] and s["job"]["kind"] == "make" and _idle(s))
    assert state["job"]["state"] == "done"


def _add(w, video, **extra):
    return w.post("/api/start", {"queue": True, "id": video, "start": 0, "duration": 2, **extra})


def test_queue_true_takes_the_settings_of_the_last_normal_start(w):
    w.state.ai.status = lambda: {"providers": {"openai": True}}
    w.state._setup_cache = [{"name": "Model", "optional": False}]
    w.start(w.upload("slow1.mp4"), camera="still", fill=False, ai="openai", request="x", accept_licences=True)
    status, job = _add(w, w.upload("two.mp4"), start=0.5, camera="moving", ai="openai")
    assert status == 200 and job["state"] == "running", job
    assert [q["name"] for q in w.get("/api/state")["queue"]] == ["two.mp4"]
    w.gate.write_text("")
    w.wait(lambda s: s["queue"] == [] and _idle(s))
    second = w.commands[1]
    assert (second["camera"], second["fill"], second["ai"], second["request"]) == ("still", False, None, "")
    assert second["start"] == 0.5 and second["pass_yes"] is True


def test_queue_true_starts_at_once_when_nothing_runs(w):
    status, job = _add(w, w.upload("one.mp4"))
    assert status == 200, job
    state = w.wait(lambda s: s["queue"] == [] and _idle(s))
    assert state["job"]["state"] == "done" and len(w.commands) == 1


def test_cancel_with_an_empty_queue_keeps_a_video_added_meanwhile_waiting(w):
    w.state.cancel_grace_s = 1.0
    w.start(w.upload("slow1.mp4"))
    late = w.upload("late.mp4")
    w.post("/api/cancel", {})
    assert _add(w, late)[0] == 200  # the child may still be ending
    w.wait(_idle)
    assert _add(w, late)[0] == 200  # nor does this one start the stopped queue
    state = w.get("/api/state")
    assert [q["name"] for q in state["queue"]] == ["late.mp4", "late.mp4"] and len(w.commands) == 1
    for entry in state["queue"]:
        w.post("/api/queue/remove", {"id": entry["id"]})
    assert _add(w, late)[0] == 200 and len(w.commands) == 1  # still stopped
    assert w.post("/api/start", {"resume": True})[0] == 200
    w.wait(lambda s: s["queue"] == [] and _idle(s))
    assert len(w.commands) == 2


def test_the_end_of_a_replaced_job_stays_in_last(w):
    from window_fakes import make_result

    make_result(w.root, "clip")
    w.post("/api/result", {"id": "clip"})
    assert w.get("/api/state")["last"] is None
    w.change_mode = "fail"
    w.post("/api/project/choose", {"layer": 0, "version": 0})
    video = w.upload("slow2.mp4")
    assert _add(w, video)[0] == 200
    state = w.wait(lambda s: s["job"]["kind"] == "make")
    assert state["last"] == {"kind": "change", "state": "failed", "error": "That did not work.", "name": "clip"}
    _add(w, w.upload("ok3.mp4"))
    assert w.get("/api/state")["last"]["kind"] == "change"  # waiting is no start by the user
    w.post("/api/start", {"resume": True})
    w.gate.write_text("")
    state = w.wait(lambda s: s["queue"] == [] and _idle(s))
    assert state["last"] == {"kind": "make", "state": "done", "error": None, "name": "slow2.mp4"}
    w.start(w.upload("new.mp4"))
    assert w.get("/api/state")["last"] is None
