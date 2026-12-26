"""Comprehensive pytest suite for pushup_clap.biomech."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from pushup_clap.biomech import (
    FormStatus,
    LandmarkSmoother,
    OneEuroFilter,
    Phase,
    PoseFrame,
    PushUpAnalyzer,
    RepMode,
    angle_3d,
    compute_clap_confidence,
    compute_d_clap,
    compute_elbow_angles,
    compute_plank_alignment,
    fuse_elbow_angle,
    is_prone_posture,
)
from pushup_clap.biomech.angles import (
    LEFT_ANKLE,
    LEFT_ELBOW,
    LEFT_HIP,
    LEFT_KNEE,
    LEFT_SHOULDER,
    LEFT_WRIST,
    RIGHT_ANKLE,
    RIGHT_ELBOW,
    RIGHT_HIP,
    RIGHT_KNEE,
    RIGHT_SHOULDER,
    RIGHT_WRIST,
)


def _rotate_y(pts: np.ndarray, deg: float) -> np.ndarray:
    """Rotate (N, 3) points around the vertical Y axis by ``deg`` degrees."""
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return pts @ rot.T


def _make_plank_frame(
    ts_ms: int,
    elbow_deg: float = 170.0,
    d_clap: float = 1.1,
    wrist_lift: float = 0.0,
    hip_offset_y: float = 0.0,
    yaw_deg: float = 0.0,
    vis_left: float = 0.95,
    vis_right: float = 0.95,
    ankle_vis: float = 0.95,
) -> PoseFrame:
    """Build a biomechanically consistent prone push-up PoseFrame.

    World coordinates (meters, +y is downward gravity, +z is forward along body):
      - Hips at origin (0, 0, 0)
      - Shoulders forward at z = +0.50, y = -0.15 (slight plank incline)
      - Ankles backward at z = -0.90, y = +0.27 (collinear with S-H when hip_offset_y=0)
      - Upper arm + forearm lengths = 0.30m each, bent at ``elbow_deg``.
    """
    world = np.zeros((33, 3), dtype=np.float64)
    image = np.full((33, 3), 0.5, dtype=np.float64)
    vis = np.full(33, 0.95, dtype=np.float64)

    shoulder_half_w = 0.20  # shoulder width = 0.40 m
    wrist_half_w = 0.5 * d_clap * (2.0 * shoulder_half_w)

    # Core body in world 3D (+y down)
    s_y, s_z = -0.15, 0.50
    h_y, h_z = hip_offset_y, 0.0
    k_y, k_z = 0.135, -0.45
    a_y, a_z = 0.27, -0.90

    world[LEFT_SHOULDER] = [-shoulder_half_w, s_y, s_z]
    world[RIGHT_SHOULDER] = [shoulder_half_w, s_y, s_z]
    world[LEFT_HIP] = [-0.12, h_y, h_z]
    world[RIGHT_HIP] = [0.12, h_y, h_z]
    world[LEFT_KNEE] = [-0.10, k_y, k_z]
    world[RIGHT_KNEE] = [0.10, k_y, k_z]
    world[LEFT_ANKLE] = [-0.10, a_y, a_z]
    world[RIGHT_ANKLE] = [0.10, a_y, a_z]

    # Exact 3D elbow geometry: upper arm L1=0.30, forearm L2=0.30
    # Wrists stay on the floor (wy = floor_y - wrist_lift * 0.50); shoulders descend as elbow bends.
    half_angle = math.radians(elbow_deg / 2.0)
    seg = 0.30
    sw_dist = max(0.05, 2.0 * seg * math.sin(half_angle))
    elbow_back = seg * math.cos(half_angle)
    floor_y = 0.45

    # Shift body vertically so shoulders are at (floor_y - sw_dist)
    body_shift_y = (floor_y - sw_dist) - s_y
    world[LEFT_SHOULDER, 1] += body_shift_y
    world[RIGHT_SHOULDER, 1] += body_shift_y
    world[LEFT_HIP, 1] += body_shift_y
    world[RIGHT_HIP, 1] += body_shift_y
    world[LEFT_KNEE, 1] += body_shift_y
    world[RIGHT_KNEE, 1] += body_shift_y
    world[LEFT_ANKLE, 1] += body_shift_y
    world[RIGHT_ANKLE, 1] += body_shift_y

    for side_sign, s_idx, e_idx, w_idx in (
        (-1.0, LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST),
        (1.0, RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST),
    ):
        sx, sy, sz = world[s_idx]
        wx = side_sign * wrist_half_w
        wy = floor_y - wrist_lift * 0.50
        wz = sz
        world[w_idx] = [wx, wy, wz]

        mid = 0.5 * (world[s_idx] + world[w_idx])
        # Push elbow backward (-z) perpendicular to S-W in y-z plane
        sw_vec = world[w_idx] - world[s_idx]
        sw_norm = np.linalg.norm(sw_vec)
        if sw_norm > 1e-6:
            # Direction in y-z plane perpendicular to sw_vec, pointing -z
            perp = np.array([0.0, sw_vec[2], -sw_vec[1]], dtype=np.float64)
            pn = np.linalg.norm(perp)
            if pn < 1e-6:
                perp = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            else:
                perp /= pn
            if perp[2] > 0:
                perp = -perp
        else:
            perp = np.array([0.0, 0.0, -1.0], dtype=np.float64)
        world[e_idx] = mid + elbow_back * perp

    if yaw_deg != 0.0:
        world = _rotate_y(world, yaw_deg)

    # Project to 2D image coordinates [0, 1] (+y down):
    # Side/oblique projection with torso length ~ 0.25 in image space
    scale = 0.50
    image[:, 0] = np.clip(0.5 + world[:, 0] * scale + world[:, 2] * 0.25, 0.05, 0.95)
    image[:, 1] = np.clip(0.45 + world[:, 1] * scale, 0.05, 0.95)
    image[:, 2] = world[:, 2]

    vis[[LEFT_SHOULDER, LEFT_ELBOW, LEFT_WRIST]] = vis_left
    vis[[RIGHT_SHOULDER, RIGHT_ELBOW, RIGHT_WRIST]] = vis_right
    vis[[LEFT_ANKLE, RIGHT_ANKLE]] = ankle_vis

    return PoseFrame(
        timestamp_ms=ts_ms,
        world_landmarks=world,
        image_landmarks=image,
        visibility=vis,
    )


def _make_standing_frame(ts_ms: int, d_clap: float = 0.25) -> PoseFrame:
    """Build an upright standing pose (hands clapping in front of chest)."""
    world = np.zeros((33, 3), dtype=np.float64)
    image = np.full((33, 3), 0.5, dtype=np.float64)
    vis = np.full(33, 0.95, dtype=np.float64)

    world[LEFT_SHOULDER] = [-0.20, -0.50, 0.0]
    world[RIGHT_SHOULDER] = [0.20, -0.50, 0.0]
    world[LEFT_HIP] = [-0.12, 0.0, 0.0]
    world[RIGHT_HIP] = [0.12, 0.0, 0.0]
    world[LEFT_KNEE] = [-0.12, 0.45, 0.0]
    world[RIGHT_KNEE] = [0.12, 0.45, 0.0]
    world[LEFT_ANKLE] = [-0.12, 0.90, 0.0]
    world[RIGHT_ANKLE] = [0.12, 0.90, 0.0]

    wh = 0.5 * d_clap * 0.40
    world[LEFT_ELBOW] = [-0.22, -0.25, 0.15]
    world[RIGHT_ELBOW] = [0.22, -0.25, 0.15]
    world[LEFT_WRIST] = [-wh, -0.45, 0.30]
    world[RIGHT_WRIST] = [wh, -0.45, 0.30]

    image[:, 0] = 0.5 + world[:, 0] * 0.4
    image[:, 1] = 0.5 + world[:, 1] * 0.4
    return PoseFrame(
        timestamp_ms=ts_ms,
        world_landmarks=world,
        image_landmarks=image,
        visibility=vis,
    )


def _run_sequence(analyzer: PushUpAnalyzer, frames: list[PoseFrame]):
    return [analyzer.process(f) for f in frames]


def _generate_standard_rep(start_ms: int = 0, dt_ms: int = 33, yaw_deg: float = 0.0, hip_offset_y: float = 0.0) -> list[PoseFrame]:
    """Generate a smooth ~1.2s standard push-up rep."""
    frames: list[PoseFrame] = []
    t = start_ms
    # 5 lockout frames
    for _ in range(5):
        frames.append(_make_plank_frame(t, elbow_deg=170.0, yaw_deg=yaw_deg, hip_offset_y=hip_offset_y))
        t += dt_ms
    # Descend 170 -> 82 over 12 frames (~400ms)
    for deg in np.linspace(170.0, 82.0, 12):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg), yaw_deg=yaw_deg, hip_offset_y=hip_offset_y))
        t += dt_ms
    # Dwell at bottom 3 frames (~100ms)
    for _ in range(3):
        frames.append(_make_plank_frame(t, elbow_deg=82.0, yaw_deg=yaw_deg, hip_offset_y=hip_offset_y))
        t += dt_ms
    # Ascend 82 -> 170 over 12 frames (~400ms)
    for deg in np.linspace(82.0, 170.0, 12):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg), yaw_deg=yaw_deg, hip_offset_y=hip_offset_y))
        t += dt_ms
    # Settle at lockout
    for _ in range(4):
        frames.append(_make_plank_frame(t, elbow_deg=170.0, yaw_deg=yaw_deg, hip_offset_y=hip_offset_y))
        t += dt_ms
    return frames


def _generate_clap_rep(start_ms: int = 0, dt_ms: int = 33, yaw_deg: float = 0.0) -> list[PoseFrame]:
    """Generate a smooth ~1.3s plyometric clap push-up rep."""
    frames: list[PoseFrame] = []
    t = start_ms
    # Lockout
    for _ in range(5):
        frames.append(_make_plank_frame(t, elbow_deg=170.0, d_clap=1.1, wrist_lift=0.0, yaw_deg=yaw_deg))
        t += dt_ms
    # Descend
    for deg in np.linspace(170.0, 75.0, 10):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg), d_clap=1.1, wrist_lift=0.0, yaw_deg=yaw_deg))
        t += dt_ms
    # Bottom dwell (4 frames ~132ms)
    for _ in range(4):
        frames.append(_make_plank_frame(t, elbow_deg=75.0, d_clap=1.1, wrist_lift=0.0, yaw_deg=yaw_deg))
        t += dt_ms
    # Explosive ascent (fast elbow extension + wrist lift)
    for deg, lift in zip(np.linspace(82.0, 165.0, 6), np.linspace(0.0, 0.14, 6)):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg), d_clap=1.0, wrist_lift=float(lift), yaw_deg=yaw_deg))
        t += dt_ms
    # Airborne -> Clap peak (hands close in and clap over ~260ms, well inside [0.08s, 0.85s])
    for d in [0.70, 0.45, 0.22, 0.15, 0.15, 0.20, 0.40, 0.70, 0.95]:
        frames.append(_make_plank_frame(t, elbow_deg=162.0, d_clap=d, wrist_lift=0.18, yaw_deg=yaw_deg))
        t += dt_ms
    # Landing & lockout stabilization
    for _ in range(6):
        frames.append(_make_plank_frame(t, elbow_deg=168.0, d_clap=1.1, wrist_lift=0.0, yaw_deg=yaw_deg))
        t += dt_ms
    return frames


def test_one_euro_filter_and_smoother():
    filt = OneEuroFilter(min_cutoff=1.2, beta=0.08, d_cutoff=1.0)
    rng = np.random.default_rng(42)
    noisy = 10.0 + rng.normal(0.0, 0.5, size=60)
    outputs = [filt(float(x), 1.0 / 30.0) for x in noisy]
    assert np.std(outputs[10:]) < np.std(noisy[10:])

    smoother = LandmarkSmoother()
    f1 = _make_plank_frame(1000)
    f2 = _make_plank_frame(1000)  # duplicate timestamp
    f3 = _make_plank_frame(2000)  # >0.5s gap triggers clean reset
    s1 = smoother.smooth(f1)
    s2 = smoother.smooth(f2)
    s3 = smoother.smooth(f3)
    assert np.allclose(s1.world_landmarks, s2.world_landmarks)
    assert s3.timestamp_ms == 2000


def test_angles_oblique_invariance_and_plank_classification():
    f_front = _make_plank_frame(0, elbow_deg=90.0, d_clap=1.0, yaw_deg=0.0)
    f_oblique = _make_plank_frame(0, elbow_deg=90.0, d_clap=1.0, yaw_deg=45.0)

    el_l1, el_r1 = compute_elbow_angles(f_front.world_landmarks)
    el_l2, el_r2 = compute_elbow_angles(f_oblique.world_landmarks)
    assert el_l1 == pytest.approx(90.0, abs=1.0)
    assert el_r1 == pytest.approx(90.0, abs=1.0)
    assert el_l2 == pytest.approx(el_l1, abs=1e-4)
    assert compute_d_clap(f_oblique.world_landmarks) == pytest.approx(1.0, abs=1e-4)
    assert is_prone_posture(f_oblique)

    plank_good, status_good = compute_plank_alignment(f_oblique)
    assert plank_good >= 165.0
    assert status_good == FormStatus.GOOD_PLANK

    # Hip sag (hip drops downward, +y in world/image)
    f_sag = _make_plank_frame(0, hip_offset_y=0.35)
    plank_sag, status_sag = compute_plank_alignment(f_sag)
    assert plank_sag < 155.0
    assert status_sag == FormStatus.HIP_SAG

    # Pike (hip rises upward, -y in world/image)
    f_pike = _make_plank_frame(0, hip_offset_y=-0.35)
    plank_pike, status_pike = compute_plank_alignment(f_pike)
    assert plank_pike < 155.0
    assert status_pike == FormStatus.PIKE

    # Knee fallback when ankles are occluded
    f_knee_fb = _make_plank_frame(0, ankle_vis=0.1)
    plank_fb, status_fb = compute_plank_alignment(f_knee_fb)
    assert plank_fb >= 165.0
    assert status_fb == FormStatus.GOOD_PLANK


def test_bilateral_visibility_gating():
    assert fuse_elbow_angle(90.0, 120.0, 0.90, 0.20, RepMode.STANDARD) == 90.0
    assert fuse_elbow_angle(90.0, 120.0, 0.90, 0.20, RepMode.CLAP) is None
    assert fuse_elbow_angle(90.0, 120.0, 0.80, 0.80, RepMode.CLAP) == 105.0
    assert fuse_elbow_angle(90.0, 120.0, 0.30, 0.30, RepMode.AUTO) is None


def test_standard_pushup_rep_auto_and_standard_modes():
    frames = _generate_standard_rep()
    for mode in (RepMode.AUTO, RepMode.STANDARD):
        analyzer = PushUpAnalyzer(mode=mode)
        metrics = _run_sequence(analyzer, frames)
        assert analyzer.standard_reps == 1
        assert analyzer.clap_reps == 0
        assert analyzer.total_reps == 1
        assert any(m.rep_just_completed is not None for m in metrics)


def test_clap_pushup_rep_front_and_oblique():
    for yaw in (0.0, 45.0):
        analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
        frames = _generate_clap_rep(yaw_deg=yaw)
        metrics = _run_sequence(analyzer, frames)
        assert analyzer.clap_reps == 1
        assert analyzer.standard_reps == 0
        assert analyzer.records[0].clap_detected is True
        assert analyzer.records[0].clap_confidence >= 0.55
        assert any(m.phase == Phase.CLAP_PEAK for m in metrics)


def test_standing_clap_rejected():
    analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
    frames = [_make_standing_frame(t * 33, d_clap=0.25 if 10 <= t <= 15 else 1.0) for t in range(30)]
    metrics = _run_sequence(analyzer, frames)
    assert analyzer.total_reps == 0
    assert all(m.phase == Phase.IDLE for m in metrics)


def test_partial_rep_rejected():
    analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
    t = 0
    frames = []
    for _ in range(5):
        frames.append(_make_plank_frame(t, elbow_deg=170.0))
        t += 33
    # Only descends to 118 deg (never reaches <= 92 deg)
    for deg in np.linspace(170.0, 118.0, 8):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg)))
        t += 33
    for deg in np.linspace(118.0, 170.0, 8):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg)))
        t += 33
    _run_sequence(analyzer, frames)
    assert analyzer.total_reps == 0


def test_bottom_bounce_no_double_count():
    analyzer = PushUpAnalyzer(mode=RepMode.STANDARD)
    t = 0
    frames = []
    for _ in range(5):
        frames.append(_make_plank_frame(t, elbow_deg=170.0))
        t += 33
    for deg in np.linspace(170.0, 80.0, 10):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg)))
        t += 33
    # Bounce at bottom between 80 and 95 deg
    for deg in [85.0, 94.0, 82.0, 93.0, 80.0]:
        frames.append(_make_plank_frame(t, elbow_deg=deg))
        t += 33
    for deg in np.linspace(82.0, 170.0, 10):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg)))
        t += 33
    for _ in range(4):
        frames.append(_make_plank_frame(t, elbow_deg=170.0))
        t += 33
    _run_sequence(analyzer, frames)
    assert analyzer.standard_reps == 1


def test_airborne_without_clap_rejected_in_clap_mode():
    analyzer = PushUpAnalyzer(mode=RepMode.CLAP)
    t = 0
    frames = []
    for _ in range(5):
        frames.append(_make_plank_frame(t, elbow_deg=170.0, d_clap=1.1))
        t += 33
    for deg in np.linspace(170.0, 80.0, 10):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg), d_clap=1.1))
        t += 33
    for _ in range(3):
        frames.append(_make_plank_frame(t, elbow_deg=80.0, d_clap=1.1))
        t += 33
    # Explosive lift without bringing hands together (d_clap stays 1.1)
    for deg, lift in zip(np.linspace(85.0, 165.0, 6), np.linspace(0.0, 0.14, 6)):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg), d_clap=1.1, wrist_lift=float(lift)))
        t += 33
    for _ in range(10):
        frames.append(_make_plank_frame(t, elbow_deg=168.0, d_clap=1.1, wrist_lift=0.0))
        t += 33
    _run_sequence(analyzer, frames)
    assert analyzer.clap_reps == 0


def test_low_confidence_grace_and_reset():
    analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
    frames = _generate_standard_rep(start_ms=0)[:15]  # stop mid-rep
    _run_sequence(analyzer, frames)
    last_ts = frames[-1].timestamp_ms
    # 200ms (< 0.4s) low visibility should preserve phase
    m_short = analyzer.process(_make_plank_frame(last_ts + 200, vis_left=0.1, vis_right=0.1))
    assert m_short.form_status == FormStatus.LOW_CONFIDENCE
    assert m_short.phase != Phase.IDLE

    # >400ms low visibility should reset to IDLE
    m_long = analyzer.process(_make_plank_frame(last_ts + 650, vis_left=0.1, vis_right=0.1))
    assert m_long.phase == Phase.IDLE


def test_csv_export_and_reset(tmp_path: Path):
    analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
    _run_sequence(analyzer, _generate_standard_rep(start_ms=0, hip_offset_y=0.35))
    _run_sequence(analyzer, _generate_clap_rep(start_ms=2000))
    assert analyzer.total_reps == 2

    csv_path = analyzer.export_csv(tmp_path / "reps.csv")
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["rep_type"] == "standard"
    assert rows[0]["form_status"] == FormStatus.HIP_SAG.value
    assert rows[1]["rep_type"] == "clap"
    assert rows[1]["clap_detected"] == "True"

    analyzer.reset()
    assert analyzer.total_reps == 0
    assert analyzer.records == []


def test_clap_confidence_monotonicity():
    low = compute_clap_confidence(0.9, 0.0, 50.0, 0.0, None)
    high = compute_clap_confidence(0.22, -4.0, 320.0, 0.14, 0.25)
    assert low < 0.2
    assert high > 0.9


def test_process_none_frame_graceful():
    analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
    m0 = analyzer.process(None)
    assert m0.form_status == FormStatus.LOW_CONFIDENCE
    assert m0.phase == Phase.IDLE
    assert m0.total_reps == 0

    frames = _generate_standard_rep(start_ms=0)[:15]
    _run_sequence(analyzer, frames)
    last_ts = frames[-1].timestamp_ms
    m_none_short = analyzer.process(None, timestamp_ms=last_ts + 100)
    assert m_none_short.form_status == FormStatus.LOW_CONFIDENCE
    assert m_none_short.phase != Phase.IDLE

    m_none_long = analyzer.process(None, timestamp_ms=last_ts + 600)
    assert m_none_long.phase == Phase.IDLE


def test_fast_clap_pushup_low_fps():
    """Fast plyometric clap push-up at ~18 FPS (dt=55ms, 104 deg dip, d_clap=0.45, ~0.55s cycle)."""
    analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
    dt_ms = 55  # ~18.2 FPS
    t = 0
    frames: list[PoseFrame] = []
    # Lockout
    for _ in range(3):
        frames.append(_make_plank_frame(t, elbow_deg=155.0, d_clap=1.1, wrist_lift=0.0))
        t += dt_ms
    # Fast descent to 104 deg (~220ms)
    for deg in [132.0, 114.0, 104.0, 104.0]:
        frames.append(_make_plank_frame(t, elbow_deg=deg, d_clap=1.1, wrist_lift=0.0))
        t += dt_ms
    # Fast explosive ascent + clap peak (d_clap=0.45) + landing (~330ms)
    frames.append(_make_plank_frame(t, elbow_deg=124.0, d_clap=0.95, wrist_lift=0.05))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=148.0, d_clap=0.45, wrist_lift=0.10))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=150.0, d_clap=0.45, wrist_lift=0.08))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=152.0, d_clap=0.80, wrist_lift=0.02))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=155.0, d_clap=1.05, wrist_lift=0.0))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=155.0, d_clap=1.10, wrist_lift=0.0))
    t += dt_ms

    metrics = _run_sequence(analyzer, frames)
    assert analyzer.clap_reps == 1
    assert analyzer.standard_reps == 0
    assert any(m.phase == Phase.CLAP_PEAK for m in metrics)


def test_super_fast_clap_at_lockout():
    """Super-fast clap (d_clap=0.60, elbow=150 deg on clap frame) counts as clap, while standard rep stays standard."""
    analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
    dt_ms = 50
    t = 0
    frames: list[PoseFrame] = []
    for _ in range(3):
        frames.append(_make_plank_frame(t, elbow_deg=155.0, d_clap=1.1, wrist_lift=0.0))
        t += dt_ms
    for deg in [125.0, 102.0, 102.0]:
        frames.append(_make_plank_frame(t, elbow_deg=deg, d_clap=1.1, wrist_lift=0.0))
        t += dt_ms
    # Explosive ascent straight to 150 deg with d_clap=0.60 on the clap frames
    frames.append(_make_plank_frame(t, elbow_deg=126.0, d_clap=0.95, wrist_lift=0.03))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=150.0, d_clap=0.60, wrist_lift=0.05))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=152.0, d_clap=0.60, wrist_lift=0.05))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=153.0, d_clap=0.60, wrist_lift=0.05))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=155.0, d_clap=1.05, wrist_lift=0.0))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=155.0, d_clap=1.10, wrist_lift=0.0))
    t += dt_ms
    frames.append(_make_plank_frame(t, elbow_deg=155.0, d_clap=1.10, wrist_lift=0.0))
    t += dt_ms

    _run_sequence(analyzer, frames)
    assert analyzer.clap_reps == 1
    assert analyzer.standard_reps == 0

    # Verify standard rep still counts as standard_reps == 1, clap_reps == 0
    std_analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
    _run_sequence(std_analyzer, _generate_standard_rep())
    assert std_analyzer.standard_reps == 1
    assert std_analyzer.clap_reps == 0


def test_continuous_multi_rep_clap_pushups():
    """3 back-to-back fast clap push-ups where landing absorbs at ~135 deg straight into next descent."""
    analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
    dt_ms = 45
    t = 0
    frames: list[PoseFrame] = []

    # Initial lockout
    for _ in range(3):
        frames.append(_make_plank_frame(t, elbow_deg=155.0, d_clap=1.1, wrist_lift=0.0))
        t += dt_ms

    for rep in range(3):
        # Descend to bottom
        for deg in [128.0, 104.0, 96.0, 96.0]:
            frames.append(_make_plank_frame(t, elbow_deg=deg, d_clap=1.1, wrist_lift=0.0))
            t += dt_ms
        # Explosive launch + clap peak
        for deg, d, lift in [
            (118.0, 0.90, 0.04),
            (138.0, 0.40, 0.12),
            (145.0, 0.30, 0.14),
            (144.0, 0.50, 0.10),
        ]:
            frames.append(_make_plank_frame(t, elbow_deg=deg, d_clap=d, wrist_lift=lift))
            t += dt_ms
        # Absorb landing around 135 deg (or drop straight into next descent)
        frames.append(_make_plank_frame(t, elbow_deg=135.0, d_clap=0.95, wrist_lift=0.0))
        t += dt_ms
        if rep == 2:
            # Final lockout after rep 3
            for _ in range(3):
                frames.append(_make_plank_frame(t, elbow_deg=150.0, d_clap=1.1, wrist_lift=0.0))
                t += dt_ms

    _run_sequence(analyzer, frames)
    assert analyzer.clap_reps == 3
    assert analyzer.total_reps == 3


def test_low_confidence_dropout_and_single_frame_lockout_no_phantom_rep():
    """Repeated low-confidence dropouts and 1-frame lockout spikes must not count phantom reps."""
    analyzer = PushUpAnalyzer(mode=RepMode.AUTO)
    t = 0
    frames: list[PoseFrame] = []
    # Lockout baseline
    for _ in range(5):
        frames.append(_make_plank_frame(t, elbow_deg=165.0))
        t += 33
    # Descend and enter bottom
    for deg in np.linspace(165.0, 95.0, 8):
        frames.append(_make_plank_frame(t, elbow_deg=float(deg)))
        t += 33
    # Ascend partially, then suffer 6 low-confidence dropout frames (occluded body)
    frames.append(_make_plank_frame(t, elbow_deg=125.0))
    t += 33
    for _ in range(6):
        frames.append(_make_plank_frame(t, elbow_deg=125.0, vis_left=0.1, vis_right=0.1))
        t += 33
    # Single-frame lockout spike followed immediately by drop back down
    frames.append(_make_plank_frame(t, elbow_deg=155.0))
    t += 33
    frames.append(_make_plank_frame(t, elbow_deg=115.0))
    t += 33

    _run_sequence(analyzer, frames)
    assert analyzer.total_reps == 0
