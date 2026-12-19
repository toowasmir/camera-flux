import os
from pathlib import Path

import numpy as np
import pytest

from camera_flux.pose import estimate_motion
from camera_flux.types import joint_positions
from camera_flux.video import prepare_video


@pytest.mark.gpu
def test_estimate_motion_gpu_end_to_end(tmp_path: Path):
    video_env = os.environ.get("CAMERA_FLUX_TEST_VIDEO")
    weights_env = os.environ.get("CAMERA_FLUX_WEIGHTS_DIR")
    if not video_env or not weights_env:
        pytest.skip("Set CAMERA_FLUX_TEST_VIDEO and CAMERA_FLUX_WEIGHTS_DIR to run the GPU test")

    clip = prepare_video(Path(video_env), tmp_path / "work", max_side=1920, duration=10.0)
    result = estimate_motion(clip, tmp_path / "pose", Path(weights_env), camera_mode="static")
    assert result.motion.rotations.shape == (clip.frame_count, 77, 3, 3)
    assert result.motion.root_positions.shape == (clip.frame_count, 3)
    assert result.track.boxes.shape == (clip.frame_count, 4)
    assert result.track.visible.shape == (clip.frame_count,)
    assert np.isfinite(joint_positions(result.motion)).all()
    assert result.camera.intrinsics.shape == (3, 3)
