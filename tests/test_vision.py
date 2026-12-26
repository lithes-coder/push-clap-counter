"""Unit tests for src/pushup_clap/vision/."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

# Ensure src/ is importable when running pytest directly
_ROOT = Path(__file__).resolve().parents[1]
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from pushup_clap.biomech.types import (  # noqa: E402
    BiomechMetrics,
    FormStatus,
    Phase,
    PoseFrame,
    RepMode,
    RepRecord,
)
from pushup_clap.vision.capture import CapturedFrame, VideoCaptureThread  # noqa: E402
from pushup_clap.vision.landmarker import DEFAULT_MODEL_PATH, PoseLandmarkerWrapper  # noqa: E402
from pushup_clap.vision.overlay import (  # noqa: E402
    draw_camera_guide,
    draw_countdown_overlay,
    draw_hud,
    draw_timeout_banner,
)
from pushup_clap.vision.recorder import SetClipRecorder  # noqa: E402
from pushup_clap.vision.sprites import HARRY_BROOM_SPRITES_RGBA, SNITCH_SPRITES_RGBA  # noqa: E402


def _make_pose_frame(timestamp_ms: int = 100) -> PoseFrame:
    world = np.zeros((33, 3), dtype=np.float64)
    image = np.full((33, 3), 0.5, dtype=np.float64)
    # Place key joints in normalized image coordinates for a visible push-up silhouette
    image[11] = [0.35, 0.40, 0.0]  # left shoulder
    image[12] = [0.38, 0.42, 0.0]  # right shoulder
    image[13] = [0.33, 0.55, 0.0]  # left elbow
    image[14] = [0.40, 0.56, 0.0]  # right elbow
    image[15] = [0.36, 0.72, 0.0]  # left wrist
    image[16] = [0.41, 0.72, 0.0]  # right wrist
    image[23] = [0.58, 0.46, 0.0]  # left hip
    image[24] = [0.60, 0.47, 0.0]  # right hip
    image[25] = [0.74, 0.53, 0.0]  # left knee
    image[26] = [0.75, 0.54, 0.0]  # right knee
    image[27] = [0.88, 0.62, 0.0]  # left ankle
    image[28] = [0.89, 0.63, 0.0]  # right ankle
    vis = np.ones((33,), dtype=np.float64) * 0.95
    return PoseFrame(
        timestamp_ms=timestamp_ms,
        world_landmarks=world,
        image_landmarks=image,
        visibility=vis,
    )


def _make_metrics(
    phase: Phase = Phase.ASCENDING,
    form_status: FormStatus = FormStatus.GOOD_PLANK,
    clap_detected: bool = False,
    rep_just_completed: RepRecord | None = None,
) -> BiomechMetrics:
    return BiomechMetrics(
        timestamp_ms=100,
        phase=phase,
        form_status=form_status,
        mode=RepMode.AUTO,
        elbow_angle=112.5,
        left_elbow_angle=110.0,
        right_elbow_angle=115.0,
        elbow_angular_velocity=180.0,
        plank_angle=174.0,
        d_clap=0.52 if clap_detected else 1.15,
        d_clap_rate=-1.2,
        wrist_lift=0.18,
        clap_confidence=0.88 if clap_detected else 0.12,
        clap_detected=clap_detected,
        clap_reps=2,
        standard_reps=1,
        total_reps=3,
        left_visibility=0.95,
        right_visibility=0.94,
        is_prone=True,
        rep_just_completed=rep_just_completed,
    )


def test_draw_hud_renders_on_blank_frame_without_mutating_input() -> None:
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    pose = _make_pose_frame()
    metrics = _make_metrics(phase=Phase.CLAP_PEAK, clap_detected=True)

    rendered = draw_hud(blank, metrics, pose)

    assert rendered.shape == blank.shape
    assert rendered.dtype == np.uint8
    assert np.all(blank == 0), "draw_hud should not mutate the input frame"
    assert np.any(rendered > 0), "draw_hud should draw visible overlay pixels"


@pytest.mark.parametrize(
    "status",
    [FormStatus.GOOD_PLANK, FormStatus.HIP_SAG, FormStatus.PIKE, FormStatus.LOW_CONFIDENCE],
)
def test_draw_hud_handles_all_form_statuses_and_rep_flash(status: FormStatus) -> None:
    blank = np.zeros((360, 640, 3), dtype=np.uint8)
    pose = _make_pose_frame()
    rep = RepRecord(
        rep_index=1,
        rep_type="clap",
        start_ms=0,
        end_ms=900,
        duration_s=0.9,
        min_elbow_angle=78.0,
        max_elbow_velocity=320.0,
        min_clap_distance=0.35,
        max_wrist_lift=0.25,
        clap_confidence=0.92,
        clap_detected=True,
        form_status=status,
        min_plank_angle=168.0,
    )
    metrics = _make_metrics(form_status=status, clap_detected=True, rep_just_completed=rep)
    rendered = draw_hud(blank, metrics, pose)
    assert rendered.shape == blank.shape
    assert np.any(rendered > 0)


def test_draw_hud_handles_none_inputs() -> None:
    blank = np.full((240, 320, 3), 15, dtype=np.uint8)
    rendered = draw_hud(blank, None, None)
    assert np.array_equal(rendered, blank)
    assert rendered is not blank


def test_pose_landmarker_wrapper_missing_model_raises() -> None:
    missing = _ROOT / "models" / "does_not_exist_12345.task"
    with pytest.raises(FileNotFoundError):
        PoseLandmarkerWrapper(model_path=missing, auto_download=False)


def test_pose_landmarker_wrapper_init_and_blank_frame() -> None:
    model_path = _ROOT / DEFAULT_MODEL_PATH
    if not model_path.exists():
        pytest.skip(f"Model not yet present at {model_path}")

    with PoseLandmarkerWrapper(model_path=model_path, auto_download=False) as wrapper:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        result = wrapper.detect(blank, timestamp_ms=33)
        assert result is None
        wrapper.reset()
        result2 = wrapper.detect(blank, timestamp_ms=0)
        assert result2 is None


def test_pose_landmarker_result_conversion() -> None:
    fake_img = [SimpleNamespace(x=0.1 * (i % 5), y=0.2, z=0.0, visibility=0.9) for i in range(33)]
    fake_wld = [SimpleNamespace(x=0.01 * i, y=-0.02, z=0.03, visibility=0.9) for i in range(33)]
    fake_res = SimpleNamespace(pose_landmarks=[fake_img], pose_world_landmarks=[fake_wld])

    pose = PoseLandmarkerWrapper._result_to_pose_frame(fake_res, timestamp_ms=500)
    assert pose is not None
    assert pose.timestamp_ms == 500
    assert pose.world_landmarks.shape == (33, 3)
    assert pose.image_landmarks.shape == (33, 3)
    assert pose.visibility.shape == (33,)
    assert np.allclose(pose.visibility, 0.9)


def test_video_capture_thread_queue_drops_stale_frames() -> None:
    cap = VideoCaptureThread(source=0, mirror=True, queue_size=2)
    assert cap.mirror is True
    cap.set_mirror(False)
    assert cap.mirror is False

    for ts in (10, 20, 30, 40):
        cap._push_latest(CapturedFrame(timestamp_ms=ts, frame_bgr=np.zeros((4, 4, 3), dtype=np.uint8)))

    latest = cap.get_latest()
    assert latest is not None
    assert latest.timestamp_ms == 40
    assert cap.get_latest() is None


def test_video_capture_thread_invalid_source_raises() -> None:
    cap = VideoCaptureThread(source="nonexistent_video_file_xyz.mp4")
    with pytest.raises(RuntimeError):
        cap.start()


def test_draw_countdown_overlay_and_camera_guide() -> None:
    blank = np.zeros((480, 640, 3), dtype=np.uint8)

    countdown = draw_countdown_overlay(blank, seconds_left=3)
    assert countdown.shape == blank.shape
    assert countdown.dtype == np.uint8
    assert np.all(blank == 0)
    assert np.any(countdown > 0)

    start_cd = draw_countdown_overlay(blank, seconds_left=0)
    assert start_cd.shape == blank.shape
    assert np.any(start_cd > 0)
    assert not np.array_equal(countdown, start_cd)

    guide = draw_camera_guide(blank)
    assert guide.shape == blank.shape
    assert guide.dtype == np.uint8
    assert np.all(blank == 0)
    assert np.any(guide > 0)


def test_set_clip_recorder_writes_nonempty_mp4(tmp_path: Path) -> None:
    recorder = SetClipRecorder(output_dir=tmp_path, fps=30.0)
    assert recorder.is_recording is False
    assert recorder.stop() is None

    out_path = recorder.start(width=320, height=240)
    assert recorder.is_recording is True
    assert out_path.parent == tmp_path
    assert out_path.suffix == ".mp4"
    assert out_path.name.startswith("set_")

    for i in range(10):
        frame = np.full((240, 320, 3), i * 20, dtype=np.uint8)
        recorder.write_frame(frame)

    saved = recorder.stop()
    assert recorder.is_recording is False
    assert saved == out_path
    assert saved.exists()
    assert saved.stat().st_size > 0


@pytest.mark.parametrize("remaining", [12.5, 4.2, 1.4, 0.0])
def test_draw_hud_with_time_remaining_and_clap_banner(remaining: float) -> None:
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    pose = _make_pose_frame()
    rep = RepRecord(
        rep_index=1,
        rep_type="clap",
        start_ms=0,
        end_ms=900,
        duration_s=0.9,
        min_elbow_angle=78.0,
        max_elbow_velocity=320.0,
        min_clap_distance=0.35,
        max_wrist_lift=0.25,
        clap_confidence=0.91,
        clap_detected=True,
        form_status=FormStatus.GOOD_PLANK,
        min_plank_angle=170.0,
    )
    metrics = _make_metrics(phase=Phase.LOCKOUT_TOP, clap_detected=True, rep_just_completed=rep)

    rendered = draw_hud(blank, metrics, pose, time_remaining_s=remaining)
    assert rendered.shape == blank.shape
    assert rendered.dtype == np.uint8
    assert np.all(blank == 0)
    assert np.any(rendered > 0)

    # Timer pill alone (metrics=None, pose_frame=None) also renders cleanly
    timer_only = draw_hud(blank, None, None, time_remaining_s=remaining)
    assert np.any(timer_only > 0)


def test_harry_potter_sprites_and_timeout_banner() -> None:
    assert len(HARRY_BROOM_SPRITES_RGBA) == 2
    assert len(SNITCH_SPRITES_RGBA) == 2
    for spr in HARRY_BROOM_SPRITES_RGBA:
        assert spr.shape == (48, 48, 4) and spr.dtype == np.uint8
    for spr in SNITCH_SPRITES_RGBA:
        assert spr.shape == (32, 32, 4) and spr.dtype == np.uint8

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    r1 = draw_timeout_banner(blank, "0 POINTS TO GRYFFINDOR!", elapsed_s=0.5)
    r2 = draw_timeout_banner(blank, "0 POINTS TO GRYFFINDOR!", elapsed_s=2.5)
    assert r1.shape == blank.shape and r1.dtype == np.uint8
    assert r2.shape == blank.shape and r2.dtype == np.uint8
    assert np.all(blank == 0)
    assert np.any(r1 > 0) and np.any(r2 > 0)
    assert not np.array_equal(r1, r2), "Harry & Snitch chase should animate across elapsed_s"
    # Banner box must stay inside [10, w - 10] with clean margins on 640x480
    assert np.all(r1[:, :10] == 0) or np.any(r1[0:60, :10] == 0)
    assert np.all(r1[150:260, :10] == 0) and np.all(r1[150:260, -10:] == 0)


def test_hud_timer_and_clap_flash_no_overlap_640x480() -> None:
    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    rep = RepRecord(
        rep_index=1,
        rep_type="clap",
        start_ms=0,
        end_ms=900,
        duration_s=0.9,
        min_elbow_angle=78.0,
        max_elbow_velocity=320.0,
        min_clap_distance=0.35,
        max_wrist_lift=0.25,
        clap_confidence=0.91,
        clap_detected=True,
        form_status=FormStatus.GOOD_PLANK,
        min_plank_angle=170.0,
    )
    metrics = _make_metrics(phase=Phase.LOCKOUT_TOP, clap_detected=True, rep_just_completed=rep)
    rendered = draw_hud(blank, metrics, None, time_remaining_s=15.0)
    # Timer pill sits around y=12..50; clap flash pill sits at flash_y=88 (top >= 68).
    # Verify a clean untouched horizontal gap between them on the right half.
    gap_band = rendered[54:64, 320:640]
    assert np.all(gap_band == 0), "Timer pill and clap flash banner must not overlap"

