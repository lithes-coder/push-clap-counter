"""OpenCV HUD and biomechanics overlay renderer."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import cv2
import numpy as np

from ..biomech.types import BiomechMetrics, FormStatus, Phase, PoseFrame
from .sprites import HARRY_BROOM_SPRITES_RGBA, SNITCH_SPRITES_RGBA, alpha_blend_rgba

# Standard MediaPipe Pose connections for push-up visualization (excluding face clutter)
_SKELETON_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (11, 12),  # shoulders
    (11, 23),  # left torso
    (12, 24),  # right torso
    (23, 24),  # hips
    (11, 13),  # left upper arm
    (13, 15),  # left forearm
    (12, 14),  # right upper arm
    (14, 16),  # right forearm
    (23, 25),  # left thigh
    (25, 27),  # left shin
    (24, 26),  # right thigh
    (26, 28),  # right shin
)

_JOINTS: Tuple[int, ...] = (11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28)

_COLOR_BG_DARK = (24, 24, 30)
_COLOR_WHITE = (245, 245, 248)
_COLOR_MUTED = (170, 175, 185)
_COLOR_SKELETON = (220, 225, 235)
_COLOR_GREEN = (85, 215, 110)
_COLOR_AMBER = (0, 195, 255)
_COLOR_RED = (70, 75, 245)
_COLOR_CYAN = (240, 200, 60)
_COLOR_GOLD = (60, 215, 255)

_VIS_THRESH = 0.35


def _to_px(landmark: np.ndarray, width: int, height: int) -> Tuple[int, int]:
    x = int(np.clip(landmark[0], 0.0, 1.0) * (width - 1))
    y = int(np.clip(landmark[1], 0.0, 1.0) * (height - 1))
    return x, y


def _form_color(status: FormStatus) -> Tuple[int, int, int]:
    if status == FormStatus.GOOD_PLANK:
        return _COLOR_GREEN
    if status == FormStatus.LOW_CONFIDENCE:
        return _COLOR_AMBER
    return _COLOR_RED


def _draw_text_pill(
    img: np.ndarray,
    text: str,
    org: Tuple[int, int],
    bg_color: Tuple[int, int, int] = _COLOR_BG_DARK,
    text_color: Tuple[int, int, int] = _COLOR_WHITE,
    font_scale: float = 0.55,
    thickness: int = 1,
    alpha: float = 0.72,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x, pad_y = 8, 5
    x, y = org
    x1 = max(0, x)
    y1 = max(0, y - th - pad_y)
    x2 = min(img.shape[1] - 1, x + tw + 2 * pad_x)
    y2 = min(img.shape[0] - 1, y + baseline + pad_y)
    if x2 <= x1 or y2 <= y1:
        return

    roi = img[y1:y2, x1:x2]
    overlay = np.full_like(roi, bg_color)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)
    cv2.putText(
        img,
        text,
        (x1 + pad_x, y2 - baseline - pad_y + 1),
        font,
        font_scale,
        text_color,
        thickness,
        cv2.LINE_AA,
    )


def _draw_elbow_arc(
    img: np.ndarray,
    shoulder_px: Tuple[int, int],
    elbow_px: Tuple[int, int],
    wrist_px: Tuple[int, int],
    angle_deg: float,
    color: Tuple[int, int, int],
) -> None:
    a1 = math.degrees(math.atan2(shoulder_px[1] - elbow_px[1], shoulder_px[0] - elbow_px[0]))
    a2 = math.degrees(math.atan2(wrist_px[1] - elbow_px[1], wrist_px[0] - elbow_px[0]))

    diff = (a2 - a1) % 360.0
    if diff <= 180.0:
        start, end = a1, a1 + diff
    else:
        start, end = a2, a2 + (360.0 - diff)

    radius = max(14, min(28, int(min(img.shape[0], img.shape[1]) * 0.045)))
    cv2.ellipse(img, elbow_px, (radius, radius), 0.0, start, end, color, 2, cv2.LINE_AA)

    label = f"{int(round(angle_deg))}deg"
    _draw_text_pill(
        img,
        label,
        (elbow_px[0] + 10, max(24, elbow_px[1] - 10)),
        text_color=color,
        font_scale=0.48,
        thickness=1,
    )


def _draw_plank_line(
    img: np.ndarray,
    pose: PoseFrame,
    status: FormStatus,
    width: int,
    height: int,
) -> None:
    lms = pose.image_landmarks
    vis = pose.visibility

    if vis[11] < _VIS_THRESH and vis[12] < _VIS_THRESH:
        return
    if vis[23] < _VIS_THRESH and vis[24] < _VIS_THRESH:
        return

    def _mid(i: int, j: int) -> Optional[Tuple[int, int]]:
        vi, vj = vis[i] >= _VIS_THRESH, vis[j] >= _VIS_THRESH
        if vi and vj:
            return _to_px(0.5 * (lms[i] + lms[j]), width, height)
        if vi:
            return _to_px(lms[i], width, height)
        if vj:
            return _to_px(lms[j], width, height)
        return None

    shoulder_mid = _mid(11, 12)
    hip_mid = _mid(23, 24)
    lower_mid = _mid(27, 28) or _mid(25, 26)
    if shoulder_mid is None or hip_mid is None or lower_mid is None:
        return

    color = _form_color(status)
    cv2.line(img, shoulder_mid, hip_mid, color, 4, cv2.LINE_AA)
    cv2.line(img, hip_mid, lower_mid, color, 4, cv2.LINE_AA)
    for pt in (shoulder_mid, hip_mid, lower_mid):
        cv2.circle(img, pt, 5, color, -1, cv2.LINE_AA)
        cv2.circle(img, pt, 6, _COLOR_BG_DARK, 1, cv2.LINE_AA)


def _draw_clap_line(
    img: np.ndarray,
    pose: PoseFrame,
    metrics: Optional[BiomechMetrics],
    width: int,
    height: int,
) -> None:
    vis = pose.visibility
    if vis[15] < _VIS_THRESH or vis[16] < _VIS_THRESH:
        return

    lw = _to_px(pose.image_landmarks[15], width, height)
    rw = _to_px(pose.image_landmarks[16], width, height)

    is_clap = bool(metrics and (metrics.clap_detected or metrics.phase == Phase.CLAP_PEAK))
    close = bool(metrics and metrics.d_clap < 0.75)
    color = _COLOR_GOLD if is_clap else (_COLOR_CYAN if close else _COLOR_MUTED)
    thickness = 3 if (is_clap or close) else 2
    cv2.line(img, lw, rw, color, thickness, cv2.LINE_AA)

    if metrics is not None:
        mid_x = (lw[0] + rw[0]) // 2
        mid_y = max(24, (lw[1] + rw[1]) // 2 - 10)
        _draw_text_pill(
            img,
            f"d_clap {metrics.d_clap:.2f}",
            (max(8, mid_x - 45), mid_y),
            text_color=color,
            font_scale=0.45,
            thickness=1,
        )


def _draw_hud_banners(
    img: np.ndarray,
    metrics: BiomechMetrics,
    *,
    has_timer: bool = False,
) -> None:
    h, w = img.shape[:2]

    # Top-left phase & form status pill
    phase_text = f"{metrics.phase.value}  |  {metrics.form_status.label}"
    _draw_text_pill(
        img,
        phase_text,
        (12, 28),
        text_color=_form_color(metrics.form_status),
        font_scale=0.50,
        thickness=2,
    )

    # Bottom-left compact clap proximity bar
    bar_w = min(200, max(110, w // 4))
    bar_h = 10
    bx, by = 12, h - 22
    cv2.rectangle(img, (bx, by), (bx + bar_w, by + bar_h), (45, 48, 56), -1)
    # Closer wrists => fuller bar (d_clap from 2.0 down to 0.25)
    closeness = float(np.clip((2.0 - metrics.d_clap) / 1.75, 0.0, 1.0))
    fill_w = int(bar_w * closeness)
    bar_color = _COLOR_GOLD if metrics.clap_detected else _COLOR_CYAN
    if fill_w > 0:
        cv2.rectangle(img, (bx, by), (bx + fill_w, by + bar_h), bar_color, -1)
    cv2.rectangle(img, (bx, by), (bx + bar_w, by + bar_h), _COLOR_MUTED, 1)
    cv2.putText(
        img,
        f"CLAP PROX  ({metrics.clap_confidence:.0%})",
        (bx, by - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        _COLOR_WHITE,
        1,
        cv2.LINE_AA,
    )

    # Subtle clap / rep flash banner at top-right (or top-center below timer)
    flash_text: Optional[str] = None
    flash_color = _COLOR_GOLD
    last_event = str(getattr(metrics, "last_event", "")).upper()
    if metrics.rep_just_completed is not None:
        rep = metrics.rep_just_completed
        if rep.rep_type == "clap":
            flash_text = (
                f"CLAP DETECTED! Count: {metrics.total_reps} | "
                f"Clap: {metrics.clap_reps}x ({int(metrics.clap_confidence * 100)}% ML)"
            )
            flash_color = _COLOR_GOLD
        else:
            flash_text = f"STANDARD REP | Count: {metrics.total_reps}"
            flash_color = _COLOR_GREEN
    elif "CLAP" in last_event or metrics.clap_detected or metrics.phase == Phase.CLAP_PEAK:
        flash_text = (
            f"CLAP DETECTED! Count: {metrics.total_reps} | "
            f"Clap: {metrics.clap_reps}x ({int(metrics.clap_confidence * 100)}% ML)"
        )
        flash_color = _COLOR_GOLD
    elif metrics.phase == Phase.AIRBORNE:
        flash_text = "AIRBORNE"
        flash_color = _COLOR_CYAN

    if flash_text:
        flash_scale = 0.52 if len(flash_text) > 20 else 0.62
        (tw, _), _ = cv2.getTextSize(flash_text, cv2.FONT_HERSHEY_SIMPLEX, flash_scale, 2)
        flash_y = 88 if (has_timer or w < 900) else 32
        _draw_text_pill(
            img,
            flash_text,
            (max(12, w - tw - 24), flash_y),
            bg_color=(35, 35, 48),
            text_color=flash_color,
            font_scale=flash_scale,
            thickness=2,
            alpha=0.84,
        )


def _draw_timer_pill(img: np.ndarray, time_remaining_s: float) -> None:
    _, w = img.shape[:2]
    rem = max(0.0, float(time_remaining_s))
    text = f"{rem:.1f}s"
    if rem < 2.0:
        color = _COLOR_RED
    elif rem < 5.0:
        color = _COLOR_AMBER
    else:
        color = _COLOR_WHITE

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.68
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    icon_r = 9
    icon_gap = 10
    pad_x = 14
    pad_y = 8
    pill_w = pad_x * 2 + icon_r * 2 + icon_gap + tw
    pill_h = max(icon_r * 2 + 16, th + baseline + pad_y * 2)

    x2 = min(w - 14, max(pill_w + 8, w - 14))
    x1 = max(8, x2 - pill_w)
    y1 = 12
    y2 = min(img.shape[0] - 8, y1 + pill_h)
    if x2 <= x1 or y2 <= y1:
        return

    roi = img[y1:y2, x1:x2]
    backdrop = np.full_like(roi, (20, 25, 36))
    cv2.addWeighted(backdrop, 0.86, roi, 0.14, 0, roi)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)

    # Crisp stopwatch icon
    cx = x1 + pad_x + icon_r
    cy = (y1 + y2) // 2 + 2
    cv2.circle(img, (cx, cy), icon_r, color, 2, cv2.LINE_AA)
    cv2.line(img, (cx - 3, cy - icon_r - 3), (cx + 3, cy - icon_r - 3), color, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy), (cx, cy - icon_r + 3), color, 2, cv2.LINE_AA)
    cv2.line(img, (cx, cy), (cx + 4, cy + 2), color, 2, cv2.LINE_AA)

    tx = cx + icon_r + icon_gap
    ty = (y1 + y2 + th) // 2 - 1
    cv2.putText(img, text, (tx, ty), font, scale, color, thickness, cv2.LINE_AA)


def draw_hud(
    frame_bgr: np.ndarray,
    metrics: Optional[BiomechMetrics],
    pose_frame: Optional[PoseFrame],
    *,
    time_remaining_s: Optional[float] = None,
) -> np.ndarray:
    """Draw skeleton, plank alignment line, elbow angle arcs, clap bar, and HUD banners."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]

    if pose_frame is not None:
        lms = pose_frame.image_landmarks
        vis = pose_frame.visibility

        # 1. MediaPipe skeleton
        for i, j in _SKELETON_CONNECTIONS:
            if vis[i] >= _VIS_THRESH and vis[j] >= _VIS_THRESH:
                p1 = _to_px(lms[i], w, h)
                p2 = _to_px(lms[j], w, h)
                cv2.line(out, p1, p2, _COLOR_SKELETON, 2, cv2.LINE_AA)

        for idx in _JOINTS:
            if vis[idx] >= _VIS_THRESH:
                pt = _to_px(lms[idx], w, h)
                cv2.circle(out, pt, 4, _COLOR_WHITE, -1, cv2.LINE_AA)
                cv2.circle(out, pt, 5, _COLOR_BG_DARK, 1, cv2.LINE_AA)

        # 2. Color-coded plank line
        status = metrics.form_status if metrics is not None else FormStatus.GOOD_PLANK
        _draw_plank_line(out, pose_frame, status, w, h)

        # 3. Elbow angle arcs + degree labels
        if metrics is not None:
            arc_color = _COLOR_CYAN if metrics.elbow_angle < 105.0 else _COLOR_WHITE
            if vis[11] >= _VIS_THRESH and vis[13] >= _VIS_THRESH and vis[15] >= _VIS_THRESH:
                _draw_elbow_arc(
                    out,
                    _to_px(lms[11], w, h),
                    _to_px(lms[13], w, h),
                    _to_px(lms[15], w, h),
                    metrics.left_elbow_angle,
                    arc_color,
                )
            if vis[12] >= _VIS_THRESH and vis[14] >= _VIS_THRESH and vis[16] >= _VIS_THRESH:
                _draw_elbow_arc(
                    out,
                    _to_px(lms[12], w, h),
                    _to_px(lms[14], w, h),
                    _to_px(lms[16], w, h),
                    metrics.right_elbow_angle,
                    arc_color,
                )

        # 4. Wrist-to-wrist clap proximity line
        _draw_clap_line(out, pose_frame, metrics, w, h)

    # 5. Phase / clap / rep HUD banners & optional countdown timer
    if metrics is not None:
        _draw_hud_banners(out, metrics, has_timer=(time_remaining_s is not None))
    if time_remaining_s is not None:
        _draw_timer_pill(out, time_remaining_s)

    return out


def draw_countdown_overlay(frame_bgr: np.ndarray, seconds_left: int) -> np.ndarray:
    """Draw a centered translucent countdown badge and plank-readiness prompt."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]

    box_w = min(360, max(220, int(w * 0.52)))
    box_h = min(170, max(120, int(h * 0.34)))
    x1 = max(0, (w - box_w) // 2)
    y1 = max(0, (h - box_h) // 2)
    x2 = min(w - 1, x1 + box_w)
    y2 = min(h - 1, y1 + box_h)

    roi = out[y1:y2, x1:x2]
    backdrop = np.full_like(roi, (14, 18, 28))
    cv2.addWeighted(backdrop, 0.78, roi, 0.22, 0, roi)
    cv2.rectangle(out, (x1, y1), (x2, y2), _COLOR_CYAN, 2, cv2.LINE_AA)

    num_text = str(max(0, int(seconds_left))) if seconds_left > 0 else "START!"
    font = cv2.FONT_HERSHEY_SIMPLEX
    num_scale = max(1.6, min(2.8, box_h / 55.0))
    (nw, nh), _ = cv2.getTextSize(num_text, font, num_scale, 4)
    while nw > box_w - 24 and num_scale > 0.8:
        num_scale = round(num_scale - 0.1, 2)
        (nw, nh), _ = cv2.getTextSize(num_text, font, num_scale, 4)
    nx = max(x1 + 8, (w - nw) // 2)
    ny = y1 + int(box_h * 0.54) + nh // 4
    cv2.putText(out, num_text, (nx, ny), font, num_scale, _COLOR_GOLD, 4, cv2.LINE_AA)

    sub_text = "Get into plank position"
    sub_scale = 0.55
    (sw, _), _ = cv2.getTextSize(sub_text, font, sub_scale, 1)
    sx = max(x1 + 8, (w - sw) // 2)
    sy = y2 - 18
    cv2.putText(out, sub_text, (sx, sy), font, sub_scale, _COLOR_WHITE, 1, cv2.LINE_AA)

    return out


def draw_camera_guide(frame_bgr: np.ndarray) -> np.ndarray:
    """Draw a subtle bottom-center translucent camera placement guide."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]
    guide = "Front-45 deg oblique angle | 1.5-2m away | Full body visible"
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48 if w >= 520 else 0.38
    (tw, _), _ = cv2.getTextSize(guide, font, scale, 1)
    x = max(10, (w - tw) // 2 - 8)
    y = max(24, h - 18)
    _draw_text_pill(
        out,
        guide,
        (x, y),
        bg_color=(16, 20, 30),
        text_color=_COLOR_MUTED,
        font_scale=scale,
        thickness=1,
        alpha=0.72,
    )
    return out


def draw_timeout_banner(
    frame_bgr: np.ndarray,
    text: str = "0 POINTS TO GRYFFINDOR!",
    elapsed_s: float = 0.0,
) -> np.ndarray:
    """Draw a Gryffindor crimson/gold timeout banner with Harry chasing Golden Snitches."""
    if frame_bgr is None or frame_bgr.size == 0:
        return frame_bgr

    out = frame_bgr.copy()
    h, w = out.shape[:2]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.72, min(1.35, w / 520.0))
    thickness = 3
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    while tw > w - 64 and scale > 0.35:
        scale = round(scale - 0.05, 2)
        thickness = 2 if scale < 0.75 else 3
        (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)

    pad_x = 24
    pad_y = 20
    box_w = min(w - 20, tw + 2 * pad_x)
    box_h = min(h - 20, th + baseline + 2 * pad_y)
    x1 = max(10, (w - box_w) // 2)
    y1 = max(10, (h - box_h) // 2 - 28)
    x2 = min(w - 10, x1 + box_w)
    y2 = min(h - 10, y1 + box_h)

    roi = out[y1:y2, x1:x2]
    # Gryffindor crimson backdrop (BGR)
    backdrop = np.full_like(roi, (28, 20, 108))
    cv2.addWeighted(backdrop, 0.86, roi, 0.14, 0, roi)
    cv2.rectangle(out, (x1, y1), (x2, y2), _COLOR_GOLD, 3, cv2.LINE_AA)

    tx = max(x1 + 10, (w - tw) // 2)
    ty = y1 + (box_h + th) // 2 - baseline // 2
    cv2.putText(out, text, (tx + 2, ty + 2), font, scale, (14, 10, 20), thickness + 1, cv2.LINE_AA)
    cv2.putText(out, text, (tx, ty), font, scale, _COLOR_GOLD, thickness, cv2.LINE_AA)

    # Golden Snitches darting ahead with Harrys on Nimbus 2000 chasing them
    num_pairs = 4
    harry_w = HARRY_BROOM_SPRITES_RGBA[0].shape[1]
    harry_h = HARRY_BROOM_SPRITES_RGBA[0].shape[0]
    snitch_h = SNITCH_SPRITES_RGBA[0].shape[0]
    span = w + harry_w + 80
    spacing = span / num_pairs
    speed_px_s = 155.0
    base_y = max(y2 + 8, min(h - harry_h - 14, y2 + 18))
    t = max(0.0, float(elapsed_s))

    for i in range(num_pairs):
        harry_x = int((i * spacing + t * speed_px_s) % span) - harry_w
        raw_hy = base_y + int(math.sin(t * 4.5 + i * 1.1) * 8)
        harry_y = max(y2 + 8, min(h - harry_h - 6, raw_hy))
        harry_frame = int(t * 6.0 + i) % 2
        alpha_blend_rgba(out, HARRY_BROOM_SPRITES_RGBA[harry_frame], harry_x, harry_y)

        snitch_x = int((harry_x + harry_w + 18 + harry_w) % span) - harry_w
        raw_sy = base_y + (harry_h - snitch_h) // 2 + int(math.sin(t * 8.5 + i * 1.7) * 12)
        snitch_y = max(y2 + 8, min(h - snitch_h - 6, raw_sy))
        snitch_frame = int(t * 14.0 + i) % 2
        alpha_blend_rgba(out, SNITCH_SPRITES_RGBA[snitch_frame], snitch_x, snitch_y)

    return out
