"""3D/2D biomechanics angle, distance, visibility, and posture calculations."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np

from .types import FormStatus, PoseFrame, RepMode

# MediaPipe Pose landmark indices
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28


def angle_3d(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute interior angle ABC at vertex ``b`` in degrees [0, 180]."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 0.0
    cos_theta = float(np.dot(v1, v2) / (n1 * n2))
    cos_theta = max(-1.0, min(1.0, cos_theta))
    return math.degrees(math.acos(cos_theta))


def compute_elbow_angles(world_landmarks: np.ndarray) -> Tuple[float, float]:
    """Return (left_elbow_deg, right_elbow_deg) from 3D world landmarks."""
    left = angle_3d(
        world_landmarks[LEFT_SHOULDER],
        world_landmarks[LEFT_ELBOW],
        world_landmarks[LEFT_WRIST],
    )
    right = angle_3d(
        world_landmarks[RIGHT_SHOULDER],
        world_landmarks[RIGHT_ELBOW],
        world_landmarks[RIGHT_WRIST],
    )
    return left, right


def compute_side_visibilities(visibility: np.ndarray) -> Tuple[float, float]:
    """Return (left_arm_visibility, right_arm_visibility) as min over shoulder/elbow/wrist."""
    v_left = float(
        min(visibility[LEFT_SHOULDER], visibility[LEFT_ELBOW], visibility[LEFT_WRIST])
    )
    v_right = float(
        min(visibility[RIGHT_SHOULDER], visibility[RIGHT_ELBOW], visibility[RIGHT_WRIST])
    )
    return v_left, v_right


def fuse_elbow_angle(
    left_angle: float,
    right_angle: float,
    v_left: float,
    v_right: float,
    mode: RepMode,
    standard_thresh: float = 0.60,
    clap_thresh: float = 0.55,
) -> Optional[float]:
    """Fuse left/right elbow angles with mode-dependent bilateral visibility gating.

    In ``RepMode.CLAP``, both sides must meet ``clap_thresh``.
    In ``RepMode.STANDARD`` or ``RepMode.AUTO``, averages visible sides (>= ``standard_thresh``),
    falling back to a single visible side in side-view.
    """
    if mode == RepMode.CLAP:
        if v_left >= clap_thresh and v_right >= clap_thresh:
            return 0.5 * (left_angle + right_angle)
        return None

    left_ok = v_left >= standard_thresh
    right_ok = v_right >= standard_thresh
    if left_ok and right_ok:
        return 0.5 * (left_angle + right_angle)
    if left_ok:
        return left_angle
    if right_ok:
        return right_angle
    return None


def _visible_midpoint(
    pts: np.ndarray,
    vis: np.ndarray,
    idx_l: int,
    idx_r: int,
    thresh: float = 0.55,
) -> Optional[np.ndarray]:
    """Return midpoint of left/right landmarks if both visible, or whichever is visible."""
    ok_l = vis[idx_l] >= thresh
    ok_r = vis[idx_r] >= thresh
    if ok_l and ok_r:
        return 0.5 * (pts[idx_l] + pts[idx_r])
    if ok_l:
        return pts[idx_l]
    if ok_r:
        return pts[idx_r]
    return None


def compute_plank_alignment(
    frame: PoseFrame,
    vis_thresh: float = 0.55,
    good_thresh_deg: float = 155.0,
) -> Tuple[float, FormStatus]:
    """Compute 3D shoulder-hip-ankle (with knee fallback) plank angle and form status."""
    w = frame.world_landmarks
    img = frame.image_landmarks
    v = frame.visibility

    s_3d = _visible_midpoint(w, v, LEFT_SHOULDER, RIGHT_SHOULDER, vis_thresh)
    h_3d = _visible_midpoint(w, v, LEFT_HIP, RIGHT_HIP, vis_thresh)
    d_3d = _visible_midpoint(w, v, LEFT_ANKLE, RIGHT_ANKLE, vis_thresh)

    s_2d = _visible_midpoint(img, v, LEFT_SHOULDER, RIGHT_SHOULDER, vis_thresh)
    h_2d = _visible_midpoint(img, v, LEFT_HIP, RIGHT_HIP, vis_thresh)
    d_2d = _visible_midpoint(img, v, LEFT_ANKLE, RIGHT_ANKLE, vis_thresh)

    if d_3d is None or d_2d is None:
        # Fallback to knees if ankles are occluded
        d_3d = _visible_midpoint(w, v, LEFT_KNEE, RIGHT_KNEE, vis_thresh)
        d_2d = _visible_midpoint(img, v, LEFT_KNEE, RIGHT_KNEE, vis_thresh)

    if s_3d is None or h_3d is None or d_3d is None or s_2d is None or h_2d is None or d_2d is None:
        return 0.0, FormStatus.LOW_CONFIDENCE

    plank_deg = angle_3d(s_3d, h_3d, d_3d)
    if plank_deg >= good_thresh_deg:
        return plank_deg, FormStatus.GOOD_PLANK

    # Distinguish HIP_SAG (hip drops below shoulder-distal line, larger image y)
    # from PIKE (hip rises above shoulder-distal line, smaller image y).
    sd = d_2d[:2] - s_2d[:2]
    sd_len_sq = float(np.dot(sd, sd))
    if sd_len_sq < 1e-8:
        return plank_deg, FormStatus.HIP_SAG

    t = float(np.dot(h_2d[:2] - s_2d[:2], sd) / sd_len_sq)
    t = max(0.0, min(1.0, t))
    expected_y = float(s_2d[1] + t * sd[1])
    if float(h_2d[1]) > expected_y:
        return plank_deg, FormStatus.HIP_SAG
    return plank_deg, FormStatus.PIKE


def compute_d_clap(world_landmarks: np.ndarray) -> float:
    """Compute 3D shoulder-width-normalized wrist-to-wrist distance."""
    shoulder_width = float(
        np.linalg.norm(world_landmarks[LEFT_SHOULDER] - world_landmarks[RIGHT_SHOULDER])
    )
    if shoulder_width < 1e-6:
        return 1.0
    wrist_dist = float(
        np.linalg.norm(world_landmarks[LEFT_WRIST] - world_landmarks[RIGHT_WRIST])
    )
    return wrist_dist / shoulder_width


def compute_torso_length_2d(
    image_landmarks: np.ndarray,
    visibility: np.ndarray,
    vis_thresh: float = 0.55,
) -> Optional[float]:
    """Compute 2D normalized torso length ||S - H||_2D."""
    s_2d = _visible_midpoint(image_landmarks, visibility, LEFT_SHOULDER, RIGHT_SHOULDER, vis_thresh)
    h_2d = _visible_midpoint(image_landmarks, visibility, LEFT_HIP, RIGHT_HIP, vis_thresh)
    if s_2d is None or h_2d is None:
        return None
    length = float(np.linalg.norm(s_2d[:2] - h_2d[:2]))
    return length if length > 1e-5 else None


def compute_wrist_y_2d(
    image_landmarks: np.ndarray,
    visibility: np.ndarray,
    vis_thresh: float = 0.55,
) -> Optional[float]:
    """Return average 2D image y of visible wrists (smaller y = higher in frame)."""
    w_2d = _visible_midpoint(image_landmarks, visibility, LEFT_WRIST, RIGHT_WRIST, vis_thresh)
    if w_2d is None:
        return None
    return float(w_2d[1])


def is_prone_posture(
    frame: PoseFrame,
    vis_thresh: float = 0.55,
    max_torso_pitch_deg: float = 60.0,
) -> bool:
    """Verify prone/plank posture (horizontal/oblique torso, wrists below shoulders in 2D).

    Rejects upright standing postures (e.g., standing claps or waving).
    """
    w = frame.world_landmarks
    img = frame.image_landmarks
    v = frame.visibility

    s_3d = _visible_midpoint(w, v, LEFT_SHOULDER, RIGHT_SHOULDER, vis_thresh)
    h_3d = _visible_midpoint(w, v, LEFT_HIP, RIGHT_HIP, vis_thresh)
    s_2d = _visible_midpoint(img, v, LEFT_SHOULDER, RIGHT_SHOULDER, vis_thresh)
    w_2d = _visible_midpoint(img, v, LEFT_WRIST, RIGHT_WRIST, vis_thresh)

    if s_3d is None or h_3d is None or s_2d is None or w_2d is None:
        return False

    torso_3d = s_3d - h_3d
    horiz = math.hypot(float(torso_3d[0]), float(torso_3d[2]))
    vert = abs(float(torso_3d[1]))
    pitch_deg = math.degrees(math.atan2(vert, horiz))
    if pitch_deg > max_torso_pitch_deg:
        return False

    # In image space (+y downward), wrists must be below shoulders in plank stance.
    # Allow a tiny tolerance for camera tilt, but reject hands raised at/above chest.
    torso_2d = compute_torso_length_2d(img, v, vis_thresh)
    tol = 0.05 * torso_2d if torso_2d is not None else 0.01
    if float(w_2d[1]) <= float(s_2d[1]) + tol:
        return False

    return True
