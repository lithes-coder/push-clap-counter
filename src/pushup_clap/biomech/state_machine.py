"""Unified push-up and plyometric clap state machine with calibrated clap scoring."""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import List, Optional, Union

from .angles import (
    LEFT_SHOULDER,
    RIGHT_SHOULDER,
    _visible_midpoint,
    compute_d_clap,
    compute_elbow_angles,
    compute_plank_alignment,
    compute_side_visibilities,
    compute_torso_length_2d,
    compute_wrist_y_2d,
    fuse_elbow_angle,
    is_prone_posture,
)
from .filters import LandmarkSmoother
from .types import BiomechMetrics, FormStatus, Phase, PoseFrame, RepMode, RepRecord


def _sigmoid(z: float) -> float:
    """Numerically stable logistic sigmoid."""
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def compute_clap_confidence(
    min_d_clap: float,
    min_d_clap_rate: float,
    max_elbow_velocity: float,
    max_wrist_lift: float,
    flight_time_s: Optional[float],
) -> float:
    """Compute calibrated multi-feature ML-style clap confidence score in [0, 1].

    Combines 5 normalized biomechanical features:
      1. Normalized 3D wrist proximity (``min_d_clap``)
      2. Peak inward wrist closure rate (``-min_d_clap_rate``)
      3. Peak explosive elbow angular velocity (``max_elbow_velocity``)
      4. Peak 2D torso-normalized wrist lift (``max_wrist_lift``)
      5. Flight-window timing validity ([0.08s, 0.85s])
    """
    f_dclap = max(0.0, min(1.0, (0.75 - min_d_clap) / 0.50))
    f_closure = max(0.0, min(1.0, (-min_d_clap_rate) / 4.0))
    f_elbow_vel = max(0.0, min(1.0, max_elbow_velocity / 300.0))
    f_wrist_lift = max(0.0, min(1.0, max_wrist_lift / 0.12))

    if flight_time_s is not None and 0.08 <= flight_time_s <= 0.85:
        f_flight = 1.0
    elif flight_time_s is not None and 0.04 <= flight_time_s < 0.08:
        f_flight = (flight_time_s - 0.04) / 0.04
    else:
        f_flight = 0.0

    z = (
        -3.2
        + 2.8 * f_dclap
        + 1.2 * f_closure
        + 1.2 * f_elbow_vel
        + 1.3 * f_wrist_lift
        + 1.5 * f_flight
    )
    return _sigmoid(z)


class PushUpAnalyzer:
    """Stateful biomechanics analyzer for standard and clap push-ups."""

    # Threshold constants (tuned for 15-30 FPS webcams & fast plyometric claps)
    LOCKOUT_ENTER_DEG = 148.0
    LOCKOUT_LANDING_DEG = 132.0
    IDLE_LOCKOUT_DEG = 135.0
    LOCKOUT_EXIT_DEG = 138.0
    LOCKOUT_EXIT_VEL = -15.0  # deg/s
    BOTTOM_ENTER_DEG = 108.0
    BOTTOM_DWELL_S = 0.020
    BOTTOM_EXIT_DEG = 116.0
    BOTTOM_EXIT_VEL = 20.0  # deg/s

    AIRBORNE_ELBOW_VEL = 120.0  # deg/s
    AIRBORNE_WRIST_LIFT = 0.025
    AIRBORNE_D_CLAP = 0.90
    AIRBORNE_CLOSURE_RATE = -0.5  # 1/s

    CLAP_PEAK_D_CLAP = 0.65
    CLAP_SEPARATE_D_CLAP = 0.68
    FLIGHT_MIN_S = 0.02
    FLIGHT_MAX_S = 1.00
    CLAP_CONF_THRESH = 0.35

    MIN_STANDARD_REP_S = 0.30
    MIN_CLAP_REP_S = 0.22
    BILATERAL_VIS_THRESH = 0.35
    SIDE_VIEW_EXPLOSIVE_VEL = 150.0  # deg/s
    SIDE_VIEW_WRIST_LIFT = 0.46
    LOW_CONF_GRACE_S = 0.40
    MAX_LOW_CONF_FRAMES_IN_REP = 6

    def __init__(
        self,
        mode: Union[RepMode, str] = RepMode.AUTO,
        smoother: Optional[LandmarkSmoother] = None,
    ) -> None:
        self._mode = RepMode(mode)
        self._smoother = smoother if smoother is not None else LandmarkSmoother()
        self._records: List[RepRecord] = []
        self.reset()

    @property
    def mode(self) -> RepMode:
        return self._mode

    @property
    def records(self) -> List[RepRecord]:
        return list(self._records)

    @property
    def clap_reps(self) -> int:
        return self._clap_reps

    @property
    def standard_reps(self) -> int:
        return self._standard_reps

    @property
    def total_reps(self) -> int:
        return self._clap_reps + self._standard_reps

    def set_mode(self, mode: Union[RepMode, str]) -> None:
        """Switch counting mode (auto, clap, standard)."""
        self._mode = RepMode(mode)

    def reset(self) -> None:
        """Reset all counters, state-machine phase, and filter history."""
        self._smoother.reset()
        self._phase = Phase.IDLE
        self._clap_reps = 0
        self._standard_reps = 0
        self._records.clear()

        self._prev_ts_ms: Optional[int] = None
        self._prev_elbow: Optional[float] = None
        self._prev_d_clap: Optional[float] = None
        self._low_conf_start_ms: Optional[int] = None

        self._y_stance: Optional[float] = None
        self._rep_start_ms: Optional[int] = None
        self._last_rep_end_ms: Optional[int] = None
        self._bottom_enter_ms: Optional[int] = None
        self._airborne_start_ms: Optional[int] = None
        self._clap_flight_time_s: Optional[float] = None

        self._reset_rep_accumulators()

    def _reset_rep_accumulators(self) -> None:
        self._min_elbow_angle = 180.0
        self._max_elbow_vel = 0.0
        self._min_d_clap = 2.0
        self._min_d_clap_rate = 0.0
        self._max_wrist_lift = 0.0
        self._min_plank_angle = 180.0
        self._rep_form_status = FormStatus.GOOD_PLANK
        self._clap_detected_in_rep = False
        self._bottom_enter_ms = None
        self._airborne_start_ms = None
        self._clap_flight_time_s = None
        self._floor_wrist_y: Optional[float] = None
        self._lockout_shoulder_y: Optional[float] = None
        self._bottom_shoulder_y: Optional[float] = None
        self._lockout_confirm_count = 0
        self._low_conf_frames_in_rep = 0

    def export_csv(self, path: Union[str, Path]) -> Path:
        """Export completed rep records to a CSV file and return its Path."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "rep_index",
            "rep_type",
            "start_ms",
            "end_ms",
            "duration_s",
            "min_elbow_angle",
            "max_elbow_velocity",
            "min_clap_distance",
            "max_wrist_lift",
            "clap_confidence",
            "clap_detected",
            "form_status",
            "min_plank_angle",
            "notes",
        ]
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rec in self._records:
                writer.writerow(
                    {
                        "rep_index": rec.rep_index,
                        "rep_type": rec.rep_type,
                        "start_ms": rec.start_ms,
                        "end_ms": rec.end_ms,
                        "duration_s": f"{rec.duration_s:.3f}",
                        "min_elbow_angle": f"{rec.min_elbow_angle:.1f}",
                        "max_elbow_velocity": f"{rec.max_elbow_velocity:.1f}",
                        "min_clap_distance": f"{rec.min_clap_distance:.3f}",
                        "max_wrist_lift": f"{rec.max_wrist_lift:.3f}",
                        "clap_confidence": f"{rec.clap_confidence:.3f}",
                        "clap_detected": rec.clap_detected,
                        "form_status": rec.form_status.value,
                        "min_plank_angle": f"{rec.min_plank_angle:.1f}",
                        "notes": rec.notes,
                    }
                )
        return out_path

    def _handle_low_confidence(
        self,
        ts_ms: int,
        elbow: Optional[float],
        left_elbow: float,
        right_elbow: float,
        plank_angle: float,
        d_clap: float,
        v_left: float,
        v_right: float,
        prone: bool,
    ) -> BiomechMetrics:
        if self._phase in (
            Phase.DESCENDING,
            Phase.BOTTOM,
            Phase.ASCENDING,
            Phase.AIRBORNE,
            Phase.CLAP_PEAK,
            Phase.LANDING,
        ):
            self._low_conf_frames_in_rep += 1
        if self._low_conf_start_ms is None:
            self._low_conf_start_ms = ts_ms
        if (
            (ts_ms - self._low_conf_start_ms) / 1000.0 > self.LOW_CONF_GRACE_S
            or self._low_conf_frames_in_rep >= self.MAX_LOW_CONF_FRAMES_IN_REP
        ):
            self._phase = Phase.IDLE
            self._reset_rep_accumulators()
            self._rep_start_ms = None
            self._y_stance = None

        self._prev_ts_ms = ts_ms
        self._prev_elbow = None
        self._prev_d_clap = None
        self._lockout_confirm_count = 0
        return BiomechMetrics(
            timestamp_ms=ts_ms,
            phase=self._phase,
            form_status=FormStatus.LOW_CONFIDENCE,
            mode=self._mode,
            elbow_angle=0.0 if elbow is None else elbow,
            left_elbow_angle=left_elbow,
            right_elbow_angle=right_elbow,
            elbow_angular_velocity=0.0,
            plank_angle=plank_angle,
            d_clap=d_clap,
            d_clap_rate=0.0,
            wrist_lift=0.0,
            clap_confidence=0.0,
            clap_detected=False,
            clap_reps=self._clap_reps,
            standard_reps=self._standard_reps,
            total_reps=self.total_reps,
            left_visibility=v_left,
            right_visibility=v_right,
            is_prone=prone,
            status_message="Low visibility",
        )

    def process(
        self,
        raw_frame: Optional[PoseFrame],
        timestamp_ms: Optional[int] = None,
    ) -> BiomechMetrics:
        """Process a single PoseFrame (or None when no pose is detected) and return BiomechMetrics."""
        if raw_frame is None:
            ts_ms = (
                int(timestamp_ms)
                if timestamp_ms is not None
                else (self._prev_ts_ms + 33 if self._prev_ts_ms is not None else 0)
            )
            return self._handle_low_confidence(
                ts_ms=ts_ms,
                elbow=None,
                left_elbow=0.0,
                right_elbow=0.0,
                plank_angle=0.0,
                d_clap=1.0,
                v_left=0.0,
                v_right=0.0,
                prone=False,
            )

        frame = self._smoother.smooth(raw_frame)
        ts_ms = frame.timestamp_ms

        dt = (
            (ts_ms - self._prev_ts_ms) / 1000.0
            if self._prev_ts_ms is not None and ts_ms > self._prev_ts_ms
            else 0.0
        )

        v_left, v_right = compute_side_visibilities(frame.visibility)
        left_elbow, right_elbow = compute_elbow_angles(frame.world_landmarks)
        elbow = fuse_elbow_angle(
            left_elbow,
            right_elbow,
            v_left,
            v_right,
            self._mode,
            clap_thresh=self.BILATERAL_VIS_THRESH,
        )
        plank_angle, form_status = compute_plank_alignment(frame)
        d_clap = compute_d_clap(frame.world_landmarks)
        prone = is_prone_posture(frame)

        torso_2d = compute_torso_length_2d(frame.image_landmarks, frame.visibility)
        wrist_y = compute_wrist_y_2d(frame.image_landmarks, frame.visibility)
        s_2d = _visible_midpoint(
            frame.image_landmarks, frame.visibility, LEFT_SHOULDER, RIGHT_SHOULDER, 0.45
        )
        shoulder_y = float(s_2d[1]) if s_2d is not None else None

        # Gate low-confidence frames with 0.4s grace window
        if elbow is None or form_status == FormStatus.LOW_CONFIDENCE:
            return self._handle_low_confidence(
                ts_ms=ts_ms,
                elbow=elbow,
                left_elbow=left_elbow,
                right_elbow=right_elbow,
                plank_angle=plank_angle,
                d_clap=d_clap,
                v_left=v_left,
                v_right=v_right,
                prone=prone,
            )

        self._low_conf_start_ms = None

        elbow_vel = (
            (elbow - self._prev_elbow) / dt
            if dt > 0.0 and self._prev_elbow is not None
            else 0.0
        )
        d_clap_rate = (
            (d_clap - self._prev_d_clap) / dt
            if dt > 0.0 and self._prev_d_clap is not None
            else 0.0
        )

        if self._phase in (Phase.DESCENDING, Phase.BOTTOM) and wrist_y is not None:
            self._floor_wrist_y = (
                wrist_y
                if self._floor_wrist_y is None
                else max(self._floor_wrist_y, wrist_y)
            )
        if self._phase in (Phase.DESCENDING, Phase.BOTTOM) and shoulder_y is not None:
            self._bottom_shoulder_y = (
                shoulder_y
                if self._bottom_shoulder_y is None
                else max(self._bottom_shoulder_y, shoulder_y)
            )

        wrist_lift = 0.0
        baseline_y = self._y_stance
        if self._floor_wrist_y is not None:
            baseline_y = (
                self._floor_wrist_y
                if baseline_y is None
                else max(baseline_y, self._floor_wrist_y)
            )
        if baseline_y is not None and wrist_y is not None and torso_2d is not None:
            wrist_lift = (baseline_y - wrist_y) / torso_2d

        rep_just_completed: Optional[RepRecord] = None
        status_msg = ""

        # Track in-rep peak/minima during active rep phases
        if self._phase in (
            Phase.DESCENDING,
            Phase.BOTTOM,
            Phase.ASCENDING,
            Phase.AIRBORNE,
            Phase.CLAP_PEAK,
            Phase.LANDING,
        ):
            self._min_elbow_angle = min(self._min_elbow_angle, elbow)
            self._max_elbow_vel = max(self._max_elbow_vel, elbow_vel)
            self._min_d_clap = min(self._min_d_clap, d_clap)
            self._min_d_clap_rate = min(self._min_d_clap_rate, d_clap_rate)
            self._max_wrist_lift = max(self._max_wrist_lift, wrist_lift)
            if plank_angle > 0.0:
                self._min_plank_angle = min(self._min_plank_angle, plank_angle)
            if form_status in (FormStatus.HIP_SAG, FormStatus.PIKE):
                self._rep_form_status = form_status

        # State machine transitions
        if self._phase == Phase.IDLE:
            if prone and elbow >= self.IDLE_LOCKOUT_DEG:
                self._phase = Phase.LOCKOUT_TOP
                if wrist_y is not None:
                    self._y_stance = wrist_y
                if shoulder_y is not None:
                    self._lockout_shoulder_y = shoulder_y

        elif self._phase == Phase.LOCKOUT_TOP:
            if not prone:
                self._phase = Phase.IDLE
                self._y_stance = None
            elif elbow < self.LOCKOUT_EXIT_DEG and elbow_vel < self.LOCKOUT_EXIT_VEL:
                self._phase = Phase.DESCENDING
                self._rep_start_ms = ts_ms
                self._reset_rep_accumulators()
                self._min_elbow_angle = elbow
                self._min_plank_angle = plank_angle if plank_angle > 0.0 else 180.0
                if elbow <= self.BOTTOM_ENTER_DEG:
                    self._bottom_enter_ms = ts_ms
                if wrist_y is not None:
                    self._floor_wrist_y = wrist_y
                if shoulder_y is not None:
                    self._lockout_shoulder_y = shoulder_y
                    self._bottom_shoulder_y = shoulder_y
            elif wrist_y is not None and elbow >= self.LOCKOUT_ENTER_DEG:
                # Track floor baseline without letting airborne/landing frames pull it upward
                if self._y_stance is None:
                    self._y_stance = wrist_y
                elif wrist_y > self._y_stance:
                    self._y_stance = 0.7 * self._y_stance + 0.3 * wrist_y
                else:
                    self._y_stance = 0.98 * self._y_stance + 0.02 * wrist_y
                if shoulder_y is not None:
                    self._lockout_shoulder_y = (
                        shoulder_y
                        if self._lockout_shoulder_y is None
                        else 0.8 * self._lockout_shoulder_y + 0.2 * shoulder_y
                    )

        elif self._phase == Phase.DESCENDING:
            if elbow <= self.BOTTOM_ENTER_DEG:
                if self._bottom_enter_ms is None:
                    self._bottom_enter_ms = ts_ms
                dwell_s = (ts_ms - self._bottom_enter_ms) / 1000.0
                if dwell_s >= self.BOTTOM_DWELL_S or elbow_vel >= 0.0:
                    self._phase = Phase.BOTTOM
            elif self._bottom_enter_ms is not None and elbow_vel >= 0.0 and elbow < self.LOCKOUT_ENTER_DEG:
                # Turned the corner right after dipping <= BOTTOM_ENTER_DEG
                if elbow > self.BOTTOM_EXIT_DEG and elbow_vel > self.BOTTOM_EXIT_VEL:
                    self._phase = Phase.ASCENDING
                else:
                    self._phase = Phase.BOTTOM
            else:
                self._bottom_enter_ms = None
                # Aborted partial rep returning to top without reaching depth
                if elbow >= self.LOCKOUT_ENTER_DEG:
                    self._phase = Phase.LOCKOUT_TOP
                    self._reset_rep_accumulators()
                    self._rep_start_ms = None
                    status_msg = "Partial rep ignored"

        elif self._phase == Phase.BOTTOM:
            if elbow > self.BOTTOM_EXIT_DEG and elbow_vel > self.BOTTOM_EXIT_VEL:
                self._phase = Phase.ASCENDING

        elif self._phase == Phase.ASCENDING:
            bilateral_ok = (
                v_left >= self.BILATERAL_VIS_THRESH
                and v_right >= self.BILATERAL_VIS_THRESH
            )
            single_side_ok = (
                v_left >= 0.55 or v_right >= 0.55
            ) and not bilateral_ok
            can_clap = self._mode in (RepMode.AUTO, RepMode.CLAP)

            explosive_launch = (
                elbow_vel > self.AIRBORNE_ELBOW_VEL
                and wrist_lift > self.AIRBORNE_WRIST_LIFT
            )
            rapid_closure = (
                d_clap < self.AIRBORNE_D_CLAP
                and d_clap_rate < self.AIRBORNE_CLOSURE_RATE
            )

            if (
                can_clap
                and bilateral_ok
                and d_clap <= self.CLAP_PEAK_D_CLAP
                and d_clap_rate < self.AIRBORNE_CLOSURE_RATE
            ):
                # Fast clap caught in a single frame during explosive ascent
                self._clap_detected_in_rep = True
                self._airborne_start_ms = ts_ms
                self._clap_flight_time_s = 0.08
                self._phase = Phase.CLAP_PEAK
            elif can_clap and bilateral_ok and (explosive_launch or rapid_closure):
                self._phase = Phase.AIRBORNE
                self._airborne_start_ms = ts_ms
            elif (
                can_clap
                and single_side_ok
                and elbow_vel >= self.SIDE_VIEW_EXPLOSIVE_VEL
                and wrist_lift >= self.SIDE_VIEW_WRIST_LIFT
            ):
                # Side-view plyometric clap: far wrist occluded so d_clap is unavailable
                self._clap_detected_in_rep = True
                self._airborne_start_ms = ts_ms
                self._clap_flight_time_s = 0.12
                self._phase = Phase.LANDING
            elif elbow >= self.LOCKOUT_ENTER_DEG:
                rise_ok = True
                if (
                    shoulder_y is not None
                    and self._lockout_shoulder_y is not None
                    and self._bottom_shoulder_y is not None
                ):
                    drop = self._bottom_shoulder_y - self._lockout_shoulder_y
                    if drop > 0.04 and shoulder_y > self._bottom_shoulder_y - 0.25 * drop:
                        rise_ok = False

                if rise_ok:
                    self._lockout_confirm_count += 1
                    if self._lockout_confirm_count >= 2:
                        side_clap_ok = (
                            single_side_ok
                            and self._max_elbow_vel >= self.SIDE_VIEW_EXPLOSIVE_VEL
                            and self._max_wrist_lift >= self.SIDE_VIEW_WRIST_LIFT
                        )
                        bi_clap_ok = bilateral_ok and (
                            self._min_d_clap <= self.CLAP_PEAK_D_CLAP
                            or (
                                self._max_elbow_vel >= 150.0
                                and self._max_wrist_lift >= 0.028
                            )
                        )
                        if can_clap and (bi_clap_ok or side_clap_ok):
                            self._clap_detected_in_rep = True
                            if self._clap_flight_time_s is None:
                                self._clap_flight_time_s = 0.08
                            rep_just_completed = self._try_complete_clap_rep(ts_ms)
                        else:
                            rep_just_completed = self._try_complete_standard_rep(ts_ms)
                            if rep_just_completed is None and self._mode == RepMode.CLAP:
                                status_msg = "Standard rep ignored in Clap mode"
                        self._phase = Phase.LOCKOUT_TOP
                        self._reset_rep_accumulators()
                else:
                    self._lockout_confirm_count = 0
                    status_msg = "Stay on floor ignored"
            else:
                self._lockout_confirm_count = 0

        elif self._phase == Phase.AIRBORNE:
            flight_s = (
                (ts_ms - self._airborne_start_ms) / 1000.0
                if self._airborne_start_ms is not None
                else 0.0
            )
            bilateral_ok = (
                v_left >= self.BILATERAL_VIS_THRESH
                and v_right >= self.BILATERAL_VIS_THRESH
            )
            live_conf = compute_clap_confidence(
                self._min_d_clap,
                self._min_d_clap_rate,
                self._max_elbow_vel,
                self._max_wrist_lift,
                flight_s,
            )
            if (
                bilateral_ok
                and d_clap <= self.CLAP_PEAK_D_CLAP
                and self.FLIGHT_MIN_S <= flight_s <= self.FLIGHT_MAX_S
                and live_conf >= self.CLAP_CONF_THRESH
            ):
                self._clap_detected_in_rep = True
                self._clap_flight_time_s = flight_s
                self._phase = Phase.CLAP_PEAK
            elif flight_s > self.FLIGHT_MAX_S or (
                elbow >= self.LOCKOUT_LANDING_DEG
                and d_clap > self.CLAP_SEPARATE_D_CLAP
                and wrist_lift <= self.AIRBORNE_WRIST_LIFT
                and flight_s > 0.15
            ):
                self._phase = Phase.LANDING
                status_msg = "No clap detected"

        elif self._phase == Phase.CLAP_PEAK:
            flight_s = (
                (ts_ms - self._airborne_start_ms) / 1000.0
                if self._airborne_start_ms is not None
                else 0.0
            )
            if d_clap > self.CLAP_SEPARATE_D_CLAP or flight_s > 1.2:
                self._phase = Phase.LANDING

        elif self._phase == Phase.LANDING:
            bilateral_ok = (
                v_left >= self.BILATERAL_VIS_THRESH
                and v_right >= self.BILATERAL_VIS_THRESH
            )
            wrists_separated = (not bilateral_ok) or (d_clap > self.CLAP_SEPARATE_D_CLAP)
            if elbow >= self.LOCKOUT_LANDING_DEG and wrists_separated:
                if self._clap_detected_in_rep:
                    rep_just_completed = self._try_complete_clap_rep(ts_ms)
                else:
                    status_msg = "No clap detected"
                    if self._mode == RepMode.AUTO:
                        rep_just_completed = self._try_complete_standard_rep(
                            ts_ms, notes="No clap detected"
                        )
                self._phase = Phase.LOCKOUT_TOP
                self._reset_rep_accumulators()
            elif wrists_separated and elbow < self.LOCKOUT_LANDING_DEG and elbow_vel < -20.0:
                # Absorbing landing directly into next rep's descent without pausing at lockout
                if self._clap_detected_in_rep:
                    rep_just_completed = self._try_complete_clap_rep(ts_ms)
                else:
                    status_msg = "No clap detected"
                    if self._mode == RepMode.AUTO:
                        rep_just_completed = self._try_complete_standard_rep(
                            ts_ms, notes="No clap detected"
                        )
                self._reset_rep_accumulators()
                self._rep_start_ms = ts_ms
                self._min_elbow_angle = elbow
                self._min_plank_angle = plank_angle if plank_angle > 0.0 else 180.0
                self._phase = Phase.DESCENDING

        clap_conf = compute_clap_confidence(
            self._min_d_clap,
            self._min_d_clap_rate,
            self._max_elbow_vel,
            self._max_wrist_lift,
            self._clap_flight_time_s,
        )

        self._prev_ts_ms = ts_ms
        self._prev_elbow = elbow
        self._prev_d_clap = d_clap

        return BiomechMetrics(
            timestamp_ms=ts_ms,
            phase=self._phase,
            form_status=form_status,
            mode=self._mode,
            elbow_angle=elbow,
            left_elbow_angle=left_elbow,
            right_elbow_angle=right_elbow,
            elbow_angular_velocity=elbow_vel,
            plank_angle=plank_angle,
            d_clap=d_clap,
            d_clap_rate=d_clap_rate,
            wrist_lift=wrist_lift,
            clap_confidence=clap_conf,
            clap_detected=self._clap_detected_in_rep
            or (rep_just_completed is not None and rep_just_completed.clap_detected),
            clap_reps=self._clap_reps,
            standard_reps=self._standard_reps,
            total_reps=self.total_reps,
            left_visibility=v_left,
            right_visibility=v_right,
            is_prone=prone,
            rep_just_completed=rep_just_completed,
            status_message=status_msg,
        )

    def _cycle_ok(self, ts_ms: int, min_duration_s: float) -> bool:
        if self._rep_start_ms is None:
            return False
        dur = (ts_ms - self._rep_start_ms) / 1000.0
        if dur < min_duration_s:
            return False
        if self._last_rep_end_ms is not None:
            if (ts_ms - self._last_rep_end_ms) / 1000.0 < min_duration_s:
                return False
        return True

    def _try_complete_standard_rep(
        self, ts_ms: int, notes: str = ""
    ) -> Optional[RepRecord]:
        if self._mode == RepMode.CLAP:
            return None
        if not self._cycle_ok(ts_ms, self.MIN_STANDARD_REP_S):
            return None
        assert self._rep_start_ms is not None
        dur = (ts_ms - self._rep_start_ms) / 1000.0
        self._standard_reps += 1
        self._last_rep_end_ms = ts_ms
        rec = RepRecord(
            rep_index=self.total_reps,
            rep_type="standard",
            start_ms=self._rep_start_ms,
            end_ms=ts_ms,
            duration_s=dur,
            min_elbow_angle=self._min_elbow_angle,
            max_elbow_velocity=self._max_elbow_vel,
            min_clap_distance=self._min_d_clap,
            max_wrist_lift=self._max_wrist_lift,
            clap_confidence=compute_clap_confidence(
                self._min_d_clap,
                self._min_d_clap_rate,
                self._max_elbow_vel,
                self._max_wrist_lift,
                None,
            ),
            clap_detected=False,
            form_status=self._rep_form_status,
            min_plank_angle=self._min_plank_angle,
            notes=notes,
        )
        self._records.append(rec)
        return rec

    def _try_complete_clap_rep(self, ts_ms: int) -> Optional[RepRecord]:
        if self._mode == RepMode.STANDARD:
            return None
        if not self._cycle_ok(ts_ms, self.MIN_CLAP_REP_S):
            return None
        assert self._rep_start_ms is not None
        dur = (ts_ms - self._rep_start_ms) / 1000.0
        conf = compute_clap_confidence(
            self._min_d_clap,
            self._min_d_clap_rate,
            self._max_elbow_vel,
            self._max_wrist_lift,
            self._clap_flight_time_s,
        )
        self._clap_reps += 1
        self._last_rep_end_ms = ts_ms
        rec = RepRecord(
            rep_index=self.total_reps,
            rep_type="clap",
            start_ms=self._rep_start_ms,
            end_ms=ts_ms,
            duration_s=dur,
            min_elbow_angle=self._min_elbow_angle,
            max_elbow_velocity=self._max_elbow_vel,
            min_clap_distance=self._min_d_clap,
            max_wrist_lift=self._max_wrist_lift,
            clap_confidence=conf,
            clap_detected=True,
            form_status=self._rep_form_status,
            min_plank_angle=self._min_plank_angle,
            notes="",
        )
        self._records.append(rec)
        return rec
