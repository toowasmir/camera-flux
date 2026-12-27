import json
import time

import pytest

from camera_flux.ui._system import _pid_alive
from tests.addon.helpers import make_fake_camera_flux


@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    return make_fake_camera_flux(tmp_path_factory.mktemp("camera flux"))


def start(addon, fake, name):
    video = fake / f"{name}.mp4"
    video.write_bytes(b"x")
    return addon("job").Job(fake, video)


def wait(job, until=lambda job: job.state != "running"):
    end = time.monotonic() + 30
    while time.monotonic() < end:
        job.poll()
        if until(job):
            return
        time.sleep(0.05)
    job.cancel()
    pytest.fail(f"timed out, state {job.state}")


def test_done(addon, fake):
    job = start(addon, fake, "ok")
    wait(job)
    assert (job.state, job.warnings, job.error) == ("done", ["fake warning"], "")
    assert (job.output / "motion.bvh").is_file()
    args = json.loads((fake / "args.json").read_text())
    assert "--progress-json" in args and "--preview" in args and "--yes" not in args


def test_licences_are_left_to_the_user(addon, fake):
    job = start(addon, fake, "licence")
    wait(job)
    assert job.state == "failed" and "Start camera-flux once" in job.error


def test_crash_without_an_error_event(addon, fake):
    job = start(addon, fake, "crash")
    wait(job)
    assert (job.state, job.error) == ("failed", "something broke")


def test_cancel_stops_the_whole_tree(addon, fake):
    (fake / "child.pid").unlink(missing_ok=True)
    job = start(addon, fake, "slow")
    wait(job, lambda j: (fake / "child.pid").is_file() and (fake / "child.pid").read_text())
    pid = int((fake / "child.pid").read_text())
    assert _pid_alive(pid)
    job.cancel()
    time.sleep(0.5)
    assert job.state == "cancelled" and job.process.poll() is not None and not _pid_alive(pid)


@pytest.mark.parametrize("folder, video, message", [("", "a", "preferences"), ("empty", "a", "not an installed"),
                                                    (None, "", "Choose a video")])
def test_setup_errors(addon, fake, tmp_path, folder, video, message):
    module = addon("job")
    root = fake if folder is None else folder and tmp_path / folder
    with pytest.raises(module.CameraFluxError, match=message):
        module.Job(root, video)


def test_an_earlier_result_is_not_overwritten(addon, fake):
    first = start(addon, fake, "twice")
    wait(first)
    second = start(addon, fake, "twice")
    wait(second)
    assert (first.output.name, second.output.name) == ("twice", "twice (2)")
    assert second.state == "done" and (second.output / "motion.bvh").is_file()
