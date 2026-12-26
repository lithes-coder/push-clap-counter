"""Core data types and enums for push-up & clap biomechanics."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np


class Phase(str, Enum):
    """Push-up and plyometric clap state-machine phases."""

    IDLE = "IDLE"
    LOCKOUT_TOP = "LOCKOUT_TOP"
    DESCENDING = "DESCENDING"
    BOTTOM = "BOTTOM"
    ASCENDING = "ASCENDING"
    AIRBORNE = "AIRBORNE"
    CLAP_PEAK = "CLAP_PEAK"
    LANDING = "LANDING"


class FormStatus(str, Enum):
    """Plank alignment and tracking confidence status."""

    GOOD_PLANK = "GOOD_PLANK"
    HIP_SAG = "HIP_SAG"
    PIKE = "PIKE"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"

    @property
    def label(self) -> str:
        """Human-readable label for UI display."""
        return {
            FormStatus.GOOD_PLANK: "Good Plank",
            FormStatus.HIP_SAG: "Hip Sag",
            FormStatus.PIKE: "Pike",
            FormStatus.LOW_CONFIDENCE: "Low Confidence",
        }[self]


class RepMode(str, Enum):
    """Repetition counting mode."""

    AUTO = "auto"
    CLAP = "clap"
    STANDARD = "standard"


@dataclass
class PoseFrame:
    """Single frame of MediaPipe pose landmarks in world 3D and image 2D coordinates.

    Attributes:
        timestamp_ms: Monotonic frame timestamp in milliseconds.
        world_landmarks: Shape (33, 3) array of 3D world coordinates in meters (hip-centered).
        image_landmarks: Shape (33, 3) array of normalized image coordinates [0, 1].
        visibility: Shape (33,) array of per-landmark visibility scores in [0, 1].
    """

    timestamp_ms: int
    world_landmarks: np.ndarray
    image_landmarks: np.ndarray
    visibility: np.ndarray

    def __post_init__(self) -> None:
        self.timestamp_ms = int(self.timestamp_ms)
        self.world_landmarks = np.asarray(self.world_landmarks, dtype=np.float64)
        self.image_landmarks = np.asarray(self.image_landmarks, dtype=np.float64)
        self.visibility = np.asarray(self.visibility, dtype=np.float64)
        if self.world_landmarks.shape != (33, 3):
            raise ValueError(
                f"world_landmarks must have shape (33, 3), got {self.world_landmarks.shape}"
            )
        if self.image_landmarks.shape != (33, 3):
            raise ValueError(
                f"image_landmarks must have shape (33, 3), got {self.image_landmarks.shape}"
            )
        if self.visibility.shape != (33,):
            raise ValueError(
                f"visibility must have shape (33,), got {self.visibility.shape}"
            )


@dataclass
class RepRecord:
    """Summary record for a single completed push-up repetition."""

    rep_index: int
    rep_type: str  # "clap" or "standard"
    start_ms: int
    end_ms: int
    duration_s: float
    min_elbow_angle: float
    max_elbow_velocity: float
    min_clap_distance: float
    max_wrist_lift: float
    clap_confidence: float
    clap_detected: bool
    form_status: FormStatus
    min_plank_angle: float
    notes: str = ""


@dataclass
class BiomechMetrics:
    """Per-frame biomechanics output consumed by vision overlay and UI."""

    timestamp_ms: int
    phase: Phase
    form_status: FormStatus
    mode: RepMode
    elbow_angle: float
    left_elbow_angle: float
    right_elbow_angle: float
    elbow_angular_velocity: float
    plank_angle: float
    d_clap: float
    d_clap_rate: float
    wrist_lift: float
    clap_confidence: float
    clap_detected: bool
    clap_reps: int
    standard_reps: int
    total_reps: int
    left_visibility: float
    right_visibility: float
    is_prone: bool
    rep_just_completed: Optional[RepRecord] = field(default=None)
    status_message: str = ""
