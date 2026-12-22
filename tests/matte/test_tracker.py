"""CPU unit tests for the bounded streaming SAM 2.1 tracker using tiny random weights."""

import numpy as np
import pytest
import torch
from transformers import Sam2ImageProcessorFast, Sam2VideoConfig, Sam2VideoModel, Sam2VideoProcessor
from transformers.models.sam2_video.video_processing_sam2_video import Sam2VideoVideoProcessor

from camera_flux.matte.tracker import MAX_COND_MEMORY, MAX_NON_COND_MEMORY, Sam2Tracker, clamp_box, mask_bbox_iou
from camera_flux.types import CameraFluxError


def _tiny_sam2():
    """Build a tiny randomly initialized Sam2VideoModel + processor for fast CPU testing."""
    torch.manual_seed(0)
    img_size = 64
    cfg = Sam2VideoConfig(
        vision_config={
            "backbone_config": {
                "hidden_size": 16,
                "num_attention_heads": 1,
                "num_channels": 3,
                "image_size": [img_size, img_size],
                "patch_kernel_size": [7, 7],
                "patch_stride": [4, 4],
                "patch_padding": [3, 3],
                "query_stride": [2, 2],
                "window_positional_embedding_background_size": [4, 4],
                "num_query_pool_stages": 3,
                "blocks_per_stage": [1, 1, 1, 1],
                "embed_dim_per_stage": [16, 32, 64, 128],
                "num_attention_heads_per_stage": [1, 2, 2, 4],
                "window_size_per_stage": [4, 4, 2, 2],
                "global_attention_blocks": [],
                "hidden_act": "gelu",
            },
            "backbone_channel_list": [128, 64, 32, 16],
            "fpn_hidden_size": 128,
            "fpn_kernel_size": 1,
            "fpn_stride": 1,
            "fpn_padding": 0,
            "fpn_top_down_levels": [2, 3],
            "num_feature_levels": 3,
            "backbone_feature_sizes": [[16, 16], [8, 8], [4, 4]],
        },
        prompt_encoder_config={
            "hidden_size": 128,
            "image_size": img_size,
            "patch_size": 16,
            "mask_input_channels": 16,
            "num_point_embeddings": 4,
            "hidden_act": "gelu",
        },
        mask_decoder_config={
            "hidden_size": 128,
            "mlp_dim": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "attention_downsample_rate": 2,
            "num_multimask_outputs": 3,
            "iou_head_depth": 2,
            "iou_head_hidden_dim": 32,
            "dynamic_multimask_via_stability": False,
        },
        image_size=img_size,
        num_maskmem=7,
        max_object_pointers_in_encoder=16,
        memory_attention_hidden_size=128,
        memory_attention_num_layers=1,
        memory_attention_num_attention_heads=1,
        memory_attention_feed_forward_hidden_size=64,
        memory_attention_dropout=0.0,
        memory_attention_rope_feat_sizes=[4, 4],
        memory_attention_rope_dropout=0.0,
        memory_encoder_hidden_size=128,
        memory_encoder_output_channels=64,
        mask_downsampler_embed_dim=128,
        memory_fuser_num_layers=1,
        memory_fuser_embed_dim=128,
        memory_fuser_intermediate_dim=64,
        memory_fuser_kernel_size=3,
        memory_fuser_padding=1,
    )
    model = Sam2VideoModel(cfg).eval()
    img_proc = Sam2ImageProcessorFast(size={"height": img_size, "width": img_size})
    vid_proc = Sam2VideoVideoProcessor(size={"height": img_size, "width": img_size})
    processor = Sam2VideoProcessor(image_processor=img_proc, video_processor=vid_proc)
    return model, processor


def test_bounded_loop_matches_unbounded_and_caps_memory():
    model, processor = _tiny_sam2()
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8) for _ in range(30)]
    box = np.array([10.0, 10.0, 54.0, 54.0], dtype=np.float32)

    bounded = Sam2Tracker(
        model,
        processor,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_non_cond=MAX_NON_COND_MEMORY,
        reprompt_iou_threshold=0.0,  # disable random-weight drift re-prompt to compare pure loop
        bounded=True,
    )
    unbounded = Sam2Tracker(
        model,
        processor,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_non_cond=MAX_NON_COND_MEMORY,
        reprompt_iou_threshold=0.0,
        bounded=False,
    )

    try:
        for t, rgb in enumerate(frames):
            frame_box = box if t == 0 else None
            m_b = bounded.step(t, rgb, visible=True, box=frame_box)
            m_u = unbounded.step(t, rgb, visible=True, box=frame_box)
            assert np.array_equal(m_b, m_u), f"Mismatch at frame {t}"

            # Bounded loop must drop processed frames and cap non_cond memory at 20.
            assert bounded._session is not None
            assert len(bounded._session.processed_frames) == 0
            out_dict = bounded._session.output_dict_per_obj[0]
            assert len(out_dict["non_cond_frame_outputs"]) <= MAX_NON_COND_MEMORY
            assert len(out_dict["cond_frame_outputs"]) == 1

        # Unbounded loop kept all 30 frames.
        assert len(unbounded._session.processed_frames) == 30
    finally:
        bounded.close()
        unbounded.close()


def test_late_entry_disappearance_and_reappearance(monkeypatch):
    model, processor = _tiny_sam2()
    rng = np.random.default_rng(1)
    frames = [rng.integers(0, 255, size=(64, 64, 3), dtype=np.uint8) for _ in range(8)]
    visible = [False, False, True, True, False, False, True, True]
    box = np.array([12.0, 12.0, 52.0, 52.0], dtype=np.float32)

    # Simulate a real disappearance: obj_score <= 0 during the middle invisible gap.
    scores = {2: 5.0, 3: 5.0, 4: -2.0, 6: 5.0, 7: 5.0}
    monkeypatch.setattr("camera_flux.matte.tracker._object_score", lambda _out: scores.get(cur_t[0], -1.0))
    cur_t = [0]

    tracker = Sam2Tracker(
        model,
        processor,
        device=torch.device("cpu"),
        dtype=torch.float32,
        reprompt_iou_threshold=0.0,
        bounded=True,
    )
    try:
        masks = []
        for t, rgb in enumerate(frames):
            cur_t[0] = t
            masks.append(tracker.step(t, rgb, visible=visible[t], box=box if t in (2, 6) else None))
        # Leading invisible frames must emit zeros and not create a session.
        assert not masks[0].any() and not masks[1].any()
        # Middle invisible frames where SAM 2 reports absence must emit zeros.
        assert not masks[4].any() and not masks[5].any()
        # Re-prompt happened on frame 2 (initial) and frame 6 (reappearance).
        assert sorted(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"].keys()) == [2, 6]
        assert len(tracker._session.processed_frames) == 0
    finally:
        tracker.close()


def test_box_and_iou_helpers():
    assert clamp_box(np.array([-5, -5, 10, 20]), 100, 100) == [0.0, 0.0, 10.0, 20.0]
    assert clamp_box(np.array([50, 50, 50, 80]), 100, 100) is None

    mask = np.zeros((50, 50), dtype=np.uint8)
    mask[10:30, 10:30] = 1
    assert mask_bbox_iou(mask, [10, 10, 30, 30]) == 1.0
    assert mask_bbox_iou(mask, [35, 35, 45, 45]) == 0.0
    assert mask_bbox_iou(np.zeros((50, 50), dtype=np.uint8), [10, 10, 30, 30]) == 0.0


def test_reprompt_rule_good_empty_and_low_iou(monkeypatch):
    """Verify good IoU does nothing, empty mask re-prompts keeping cond, low IoU re-prompts clearing cond."""
    model, processor = _tiny_sam2()
    box = np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)

    good_mask = np.zeros((64, 64), dtype=np.uint8)
    good_mask[10:50, 10:50] = 1
    empty_mask = np.zeros((64, 64), dtype=np.uint8)
    shifted_mask = np.zeros((64, 64), dtype=np.uint8)
    shifted_mask[0:8, 0:8] = 1  # IoU = 0 with [10, 10, 50, 50]

    seq: list[np.ndarray] = []
    calls = 0
    orig_forward = model.forward

    def counting_forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_forward(*args, **kwargs)

    def stub_decode(_proc, _pred_masks, _h, _w):
        return seq.pop(0)

    monkeypatch.setattr(model, "forward", counting_forward)
    monkeypatch.setattr("camera_flux.matte.tracker._decode_mask", stub_decode)

    tracker = Sam2Tracker(
        model,
        processor,
        device=torch.device("cpu"),
        dtype=torch.float32,
        reprompt_iou_threshold=0.15,
        bounded=True,
    )
    try:
        # Frame 0: initial prompt (1 forward, no second re-prompt even if mask is empty).
        calls = 0
        seq[:] = [good_mask]
        tracker.step(0, rgb, visible=True, box=box)
        assert calls == 1
        assert sorted(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"].keys()) == [0]

        # Frame 1: good IoU -> single forward, no re-prompt, cond stays [0].
        calls = 0
        seq[:] = [good_mask]
        out = tracker.step(1, rgb, visible=True, box=box)
        assert calls == 1
        assert np.array_equal(out, good_mask)
        assert sorted(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"].keys()) == [0]

        # Frame 2: empty mask -> re-prompts (2 forwards) and KEEPS prior cond frame [0].
        calls = 0
        seq[:] = [empty_mask, good_mask]
        out = tracker.step(2, rgb, visible=True, box=box)
        assert calls == 2
        assert np.array_equal(out, good_mask)
        assert sorted(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"].keys()) == [0, 2]

        # Frame 3: low IoU -> re-prompts (2 forwards) and CLEARS prior cond frames ([0, 2] -> [3]).
        calls = 0
        seq[:] = [shifted_mask, good_mask]
        out = tracker.step(3, rgb, visible=True, box=box)
        assert calls == 2
        assert np.array_equal(out, good_mask)
        assert sorted(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"].keys()) == [3]
    finally:
        tracker.close()


def test_cond_memory_cap_after_many_prompts(monkeypatch):
    """More than MAX_COND_MEMORY prompts must keep cond and point entries capped at 4."""
    model, processor = _tiny_sam2()
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    box = np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    monkeypatch.setattr("camera_flux.matte.tracker._object_score", lambda _out: -1.0)

    tracker = Sam2Tracker(
        model,
        processor,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_cond=MAX_COND_MEMORY,
        reprompt_iou_threshold=0.0,
        bounded=True,
    )
    try:
        frame_idx = 0
        # 6 visible prompt frames separated by invisible frames -> 6 conditioning prompts.
        for _ in range(6):
            tracker.step(frame_idx, rgb, visible=True, box=box)
            frame_idx += 1
            out_dict = tracker._session.output_dict_per_obj[0]
            assert len(out_dict["cond_frame_outputs"]) <= MAX_COND_MEMORY
            assert len(tracker._session.point_inputs_per_obj[0]) <= MAX_COND_MEMORY
            assert len(tracker._session.mask_inputs_per_obj[0]) <= MAX_COND_MEMORY
            tracker.step(frame_idx, rgb, visible=False, box=None)
            frame_idx += 1
        assert len(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"]) == MAX_COND_MEMORY
        assert len(tracker._session.point_inputs_per_obj[0]) == MAX_COND_MEMORY
    finally:
        tracker.close()


def _write_minimal_safetensors(path, *, truncate_by: int = 0) -> None:
    import json
    import struct

    header = json.dumps({"w": {"dtype": "F32", "shape": [4], "data_offsets": [0, 16]}}).encode("utf-8")
    payload = b"\x00" * 16
    raw = struct.pack("<Q", len(header)) + header + payload
    if truncate_by > 0:
        raw = raw[:-truncate_by]
    path.write_bytes(raw)


def _make_valid_sam2_dir(tmp_path):
    model, processor = _tiny_sam2()
    sam_dir = tmp_path / "sam2.1-hiera-base-plus"
    sam_dir.mkdir(parents=True)
    model.config.save_pretrained(sam_dir)
    processor.save_pretrained(sam_dir)
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        target = sam_dir / name
        if not target.exists():
            target.write_text((sam_dir / "processor_config.json").read_text(encoding="utf-8"), encoding="utf-8")
    _write_minimal_safetensors(sam_dir / "model.safetensors")
    return sam_dir


@pytest.mark.parametrize(
    "broken_file,payload",
    [
        ("model.safetensors", b""),
        ("model.safetensors", "truncated"),
        ("config.json", b"{broken"),
        ("preprocessor_config.json", b"{broken"),
        ("processor_config.json", b"{broken"),
        ("video_preprocessor_config.json", b"{broken"),
    ],
)
def test_damaged_sam2_weights_name_exact_full_path(tmp_path, broken_file, payload):
    from camera_flux.matte.tracker import SAM2_REQUIRED_FILES

    sam_dir = _make_valid_sam2_dir(tmp_path)
    target = sam_dir / broken_file
    if payload == "truncated":
        _write_minimal_safetensors(target, truncate_by=1)
    else:
        target.write_bytes(payload)

    with pytest.raises(CameraFluxError) as exc_info:
        Sam2Tracker.from_weights(tmp_path)
    msg = str(exc_info.value)
    assert str(target) in msg
    assert f"Delete {target}" in msg
    for other in SAM2_REQUIRED_FILES:
        if other != broken_file:
            assert str(sam_dir / other) not in msg


@pytest.mark.parametrize(
    "exc",
    [
        MemoryError("out of host RAM"),
        torch.OutOfMemoryError("CUDA out of memory"),
        RuntimeError("DefaultCPUAllocator: not enough memory: you tried to allocate 1024 bytes."),
        OSError(12, "The paging file is too small for this operation to complete", None, 1455),
        OSError("Bu işlemin tamamlanması için disk belleği dosyası çok küçük. (os error 1455)"),
        RuntimeError("Bu işlemin tamamlanması için disk belleği dosyası çok küçük. (os error 1455)"),
        RuntimeError("Safetensor error: error code: <1455>"),
        OSError("Safetensor error: error code: <1455>"),
    ],
)
def test_sam2_load_oom_becomes_memory_error_without_delete(tmp_path, monkeypatch, caplog, exc):
    import logging
    from transformers import Sam2VideoModel

    _make_valid_sam2_dir(tmp_path)

    def boom(*args, **kwargs):
        raise exc

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(Sam2VideoModel, "from_pretrained", boom)
    with caplog.at_level(logging.WARNING, logger="camera_flux.matte.tracker"):
        with pytest.raises(CameraFluxError) as exc_info:
            Sam2Tracker.from_weights(tmp_path)
    msg = str(exc_info.value)
    assert "Not enough memory" in msg
    assert "Close other programs" in msg
    assert "delete" not in msg.lower()
    assert "damaged" not in msg.lower()
    assert any("CPU" in rec.message for rec in caplog.records)


def test_sam2_load_other_os_error_passes_through(tmp_path, monkeypatch):
    from transformers import Sam2VideoModel

    _make_valid_sam2_dir(tmp_path)

    def boom(*args, **kwargs):
        raise OSError("File is used by another process (os error 32)")

    monkeypatch.setattr(Sam2VideoModel, "from_pretrained", boom)
    with pytest.raises(OSError, match="os error 32"):
        Sam2Tracker.from_weights(tmp_path)


def test_validate_model_files_permission_error_has_no_delete_advice(tmp_path, monkeypatch):
    from pathlib import Path

    from camera_flux.matte.tracker import SAM2_REQUIRED_FILES, validate_model_files

    sam_dir = _make_valid_sam2_dir(tmp_path)

    # PermissionError reading a JSON config file.
    orig_read_text = Path.read_text

    def deny_config(self, *args, **kwargs):
        if self == sam_dir / "config.json":
            raise PermissionError("access denied")
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny_config)
    with pytest.raises(CameraFluxError) as exc_info:
        validate_model_files(sam_dir, SAM2_REQUIRED_FILES, "SAM 2.1 Base+")
    msg = str(exc_info.value)
    assert str(sam_dir / "config.json") in msg
    assert "cannot read" in msg.lower()
    assert "delete" not in msg.lower()
    assert "damaged" not in msg.lower()
    assert "download" not in msg.lower()

    # PermissionError reading model.safetensors.
    monkeypatch.setattr(Path, "read_text", orig_read_text)
    orig_open = Path.open

    def deny_safetensors(self, *args, **kwargs):
        if self == sam_dir / "model.safetensors":
            raise PermissionError("file is locked by another process")
        return orig_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_safetensors)
    with pytest.raises(CameraFluxError) as exc_info:
        validate_model_files(sam_dir, SAM2_REQUIRED_FILES, "SAM 2.1 Base+")
    msg = str(exc_info.value)
    assert str(sam_dir / "model.safetensors") in msg
    assert "cannot read" in msg.lower()
    assert "delete" not in msg.lower()
    assert "damaged" not in msg.lower()
    assert "download" not in msg.lower()


def test_sam2_load_missing_package_passes_through(tmp_path, monkeypatch):
    from transformers import Sam2VideoModel

    _make_valid_sam2_dir(tmp_path)

    def boom(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'PIL'")

    monkeypatch.setattr(Sam2VideoModel, "from_pretrained", boom)
    with pytest.raises(ModuleNotFoundError, match="PIL"):
        Sam2Tracker.from_weights(tmp_path)


def test_partial_occlusion_gap_keeps_tracking_without_box_or_reprompt(monkeypatch):
    """During visible=False (e.g. behind a fence), keep SAM 2's mask while object_score > 0."""
    model, processor = _tiny_sam2()
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    box = np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    garbage_box = np.array([0.0, 0.0, 2.0, 2.0], dtype=np.float32)

    actor_mask = np.zeros((64, 64), dtype=np.uint8)
    actor_mask[10:35, 12:48] = 1  # upper body above fence

    calls = 0
    orig_forward = model.forward

    def counting_forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward", counting_forward)
    monkeypatch.setattr("camera_flux.matte.tracker._decode_mask", lambda *_a: actor_mask.copy())
    monkeypatch.setattr("camera_flux.matte.tracker._object_score", lambda _out: 9.0)

    tracker = Sam2Tracker(model, processor, device=torch.device("cpu"), dtype=torch.float32)
    try:
        m0 = tracker.step(0, rgb, visible=True, box=box)
        assert m0.any() and calls == 1

        # Unobserved frames with garbage boxes must NOT read box and must keep tracking.
        for t in (1, 2, 3):
            calls = 0
            mt = tracker.step(t, rgb, visible=False, box=garbage_box)
            assert calls == 1
            assert np.array_equal(mt, actor_mask)

        # Return to visible=True with good IoU -> still single forward, no re-prompt flicker.
        calls = 0
        m4 = tracker.step(4, rgb, visible=True, box=box)
        assert calls == 1
        assert np.array_equal(m4, actor_mask)
        assert sorted(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"].keys()) == [0]
    finally:
        tracker.close()


def test_really_hidden_person_emits_zeros_and_skips_later_inference(monkeypatch):
    """When SAM 2 reports object_score <= 0 during visible=False, emit zeros and wait for return."""
    model, processor = _tiny_sam2()
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    box = np.array([10.0, 10.0, 50.0, 50.0], dtype=np.float32)
    actor_mask = np.zeros((64, 64), dtype=np.uint8)
    actor_mask[10:50, 10:50] = 1

    calls = 0
    score = [8.0]
    orig_forward = model.forward

    def counting_forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward", counting_forward)
    monkeypatch.setattr("camera_flux.matte.tracker._decode_mask", lambda *_a: actor_mask.copy())
    monkeypatch.setattr("camera_flux.matte.tracker._object_score", lambda _out: score[0])

    tracker = Sam2Tracker(model, processor, device=torch.device("cpu"), dtype=torch.float32)
    try:
        tracker.step(0, rgb, visible=True, box=box)
        assert calls == 1

        # Person actually leaves / hides -> object_score drops negative.
        calls = 0
        score[0] = -3.0
        assert not tracker.step(1, rgb, visible=False, box=None).any()
        assert calls == 1

        # Subsequent invisible frames skip SAM inference completely.
        calls = 0
        assert not tracker.step(2, rgb, visible=False, box=None).any()
        assert calls == 0

        # Return to visible=True re-prompts cleanly.
        calls = 0
        score[0] = 8.0
        m3 = tracker.step(3, rgb, visible=True, box=box)
        assert calls == 1 and m3.any()
        assert sorted(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"].keys()) == [0, 3]
    finally:
        tracker.close()


def test_second_person_nearby_and_too_small_mask_recover_to_track_box(monkeypatch):
    """If SAM 2 drifts to a nearby second person or shrinks to a speck, recover using the track box."""
    model, processor = _tiny_sam2()
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    actor_box = np.array([4.0, 10.0, 30.0, 50.0], dtype=np.float32)

    actor_mask = np.zeros((64, 64), dtype=np.uint8)
    actor_mask[10:50, 4:30] = 1
    other_person = np.zeros((64, 64), dtype=np.uint8)
    other_person[10:50, 36:60] = 1  # second person nearby, IoU 0 with actor_box
    tiny_speck = np.zeros((64, 64), dtype=np.uint8)
    tiny_speck[12:14, 6:8] = 1      # 4 px inside 26x40=1040 px box -> 0.4% < 5%
    tiny_speck[46:48, 26:28] = 1    # two corner specks give high bbox IoU but tiny area!

    seq: list[np.ndarray] = []
    calls = 0
    orig_forward = model.forward

    def counting_forward(*args, **kwargs):
        nonlocal calls
        calls += 1
        return orig_forward(*args, **kwargs)

    monkeypatch.setattr(model, "forward", counting_forward)
    monkeypatch.setattr("camera_flux.matte.tracker._decode_mask", lambda *_a: seq.pop(0))

    tracker = Sam2Tracker(model, processor, device=torch.device("cpu"), dtype=torch.float32)
    try:
        seq[:] = [actor_mask]
        tracker.step(0, rgb, visible=True, box=actor_box)

        # Normal frame with no loss -> single forward, no change.
        calls = 0
        seq[:] = [actor_mask]
        assert np.array_equal(tracker.step(1, rgb, visible=True, box=actor_box), actor_mask)
        assert calls == 1

        # Drifts to second person nearby -> re-prompts, clears stale cond, recovers actor_mask.
        calls = 0
        seq[:] = [other_person, actor_mask]
        assert np.array_equal(tracker.step(2, rgb, visible=True, box=actor_box), actor_mask)
        assert calls == 2
        assert sorted(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"].keys()) == [2]

        # Sparse specks inside box (high bbox IoU, <5% area) -> re-prompts and recovers actor_mask.
        calls = 0
        seq[:] = [tiny_speck, actor_mask]
        assert np.array_equal(tracker.step(3, rgb, visible=True, box=actor_box), actor_mask)
        assert calls == 2
        assert sorted(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"].keys()) == [3]

        # If re-prompt returns empty while original wasn't empty, keep the non-empty original.
        calls = 0
        seq[:] = [tiny_speck, np.zeros((64, 64), dtype=np.uint8)]
        assert np.array_equal(tracker.step(4, rgb, visible=True, box=actor_box), tiny_speck)
        assert calls == 2
    finally:
        tracker.close()


def _faked_tracker(monkeypatch, seq, **kwargs):
    """Tracker whose decoded masks come from ``seq`` and whose object score is always high."""
    model, processor = _tiny_sam2()
    monkeypatch.setattr("camera_flux.matte.tracker._decode_mask", lambda *_a: seq.pop(0))
    monkeypatch.setattr("camera_flux.matte.tracker._object_score", lambda _out: 9.0)
    return Sam2Tracker(model, processor, device=torch.device("cpu"), dtype=torch.float32, **kwargs)


def _rect(x0, x1, y0=10, y1=50):
    mask = np.zeros((64, 64), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 1
    return mask


def test_low_iou_with_empty_reprompt_emits_empty_and_prompts_again(monkeypatch):
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    box = np.array([4.0, 10.0, 30.0, 50.0], dtype=np.float32)
    actor, other, empty = _rect(4, 30), _rect(36, 60), _rect(0, 0)
    seq = [actor, other, empty, actor]
    tracker = _faked_tracker(monkeypatch, seq)
    try:
        tracker.step(0, rgb, visible=True, box=box)
        assert not tracker.step(1, rgb, visible=True, box=box).any()
        assert np.array_equal(tracker.step(2, rgb, visible=True, box=box), actor)
        assert not seq
        assert sorted(tracker._session.output_dict_per_obj[0]["cond_frame_outputs"].keys()) == [2]
    finally:
        tracker.close()


def test_gap_ends_when_mask_jumps_to_someone_else(monkeypatch):
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    box = np.array([4.0, 10.0, 30.0, 50.0], dtype=np.float32)
    seq = [_rect(4, 30), _rect(6, 32), _rect(36, 60)]
    tracker = _faked_tracker(monkeypatch, seq)
    try:
        tracker.step(0, rgb, visible=True, box=box)
        assert tracker.step(1, rgb, visible=False, box=None).any()
        assert not tracker.step(2, rgb, visible=False, box=None).any()
        assert not tracker.step(3, rgb, visible=False, box=None).any()  # no inference any more
    finally:
        tracker.close()


def test_gap_keeps_fragments_but_is_capped(monkeypatch):
    """Pieces seen through a fence lie inside the previous mask; a very long gap still ends."""
    rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    box = np.array([4.0, 10.0, 30.0, 50.0], dtype=np.float32)
    fragments = _rect(4, 8) | _rect(20, 24)
    seq = [_rect(4, 30), fragments, fragments, _rect(4, 30), fragments, fragments]
    tracker = _faked_tracker(monkeypatch, seq, max_gap=2)
    try:
        tracker.step(0, rgb, visible=True, box=box)
        assert tracker.step(1, rgb, visible=False, box=None).any()
        assert tracker.step(2, rgb, visible=False, box=None).any()
        assert not tracker.step(3, rgb, visible=False, box=None).any()
        # A visible frame starts over with a full gap allowance.
        tracker.step(4, rgb, visible=True, box=box)
        assert tracker.step(5, rgb, visible=False, box=None).any()
    finally:
        tracker.close()
