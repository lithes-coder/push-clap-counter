"""Biomechanics package for standard and plyometric clap push-up analysis."""

from .angles import (
    angle_3d,
    compute_d_clap,
    compute_elbow_angles,
    compute_plank_alignment,
    compute_side_visibilities,
    compute_torso_length_2d,
    compute_wrist_y_2d,
    fuse_elbow_angle,
    is_prone_posture,
)
from .filters import LandmarkSmoother, OneEuroFilter
from .state_machine import PushUpAnalyzer, compute_clap_confidence
from .types import BiomechMetrics, FormStatus, Phase, PoseFrame, RepMode, RepRecord

__all__ = [
    "BiomechMetrics",
    "FormStatus",
    "LandmarkSmoother",
    "OneEuroFilter",
    "Phase",
    "PoseFrame",
    "PushUpAnalyzer",
    "RepMode",
    "RepRecord",
    "angle_3d",
    "compute_clap_confidence",
    "compute_d_clap",
    "compute_elbow_angles",
    "compute_plank_alignment",
    "compute_side_visibilities",
    "compute_torso_length_2d",
    "compute_wrist_y_2d",
    "fuse_elbow_angle",
    "is_prone_posture",
]
