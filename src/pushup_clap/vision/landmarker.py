"""MediaPipe PoseLandmarker wrapper producing biomech.types.PoseFrame."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Optional, Union

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from ..biomech.types import PoseFrame

logger = logging.getLogger(__name__)

DEFAULT_MODEL_PATH = Path("models/pose_landmarker_full.task")
DEFAULT_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task"
)


def ensure_model_file(
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
    model_url: str = DEFAULT_MODEL_URL,
) -> Path:
    """Return an existing model Path, downloading it from Google's GCS bucket if missing."""
    path = Path(model_path)
    if path.exists() and path.stat().st_size > 0:
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    logger.info("Downloading MediaPipe PoseLandmarker model to %s ...", path)
    try:
        urllib.request.urlretrieve(model_url, tmp_path)
        if not tmp_path.exists() or tmp_path.stat().st_size == 0:
            raise RuntimeError(f"Downloaded model file is empty: {tmp_path}")
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return path


class PoseLandmarkerWrapper:
    """Wrapper around ``mediapipe.tasks.python.vision.PoseLandmarker`` in VIDEO mode."""

    def __init__(
        self,
        model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
        min_pose_detection_confidence: float = 0.25,
        min_pose_presence_confidence: float = 0.25,
        min_tracking_confidence: float = 0.25,
        auto_download: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        self.min_pose_detection_confidence = float(min_pose_detection_confidence)
        self.min_pose_presence_confidence = float(min_pose_presence_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)

        if auto_download:
            ensure_model_file(self.model_path)
        elif not self.model_path.exists():
            raise FileNotFoundError(f"PoseLandmarker model not found: {self.model_path}")

        self._last_timestamp_ms: int = -1
        self._landmarker = self._create_landmarker()

    def _create_landmarker(self) -> vision.PoseLandmarker:
        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(self.model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=self.min_pose_detection_confidence,
            min_pose_presence_confidence=self.min_pose_presence_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
            output_segmentation_masks=False,
        )
        return vision.PoseLandmarker.create_from_options(options)

    def reset(self, recreate: bool = False) -> None:
        """Reset stream tracking state.

        By default (``recreate=False``), keeps the existing MediaPipe
        ``PoseLandmarker`` alive so ``Start`` clicks do not stall the UI thread
        re-initializing LiteRT/XNNPACK; ``detect()`` keeps timestamps monotonic.
        Pass ``recreate=True`` to tear down and re-create the landmarker.
        """
        if recreate:
            self.close()
            self._last_timestamp_ms = -1
            self._landmarker = self._create_landmarker()

    def close(self) -> None:
        """Release underlying MediaPipe resources."""
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None  # type: ignore[assignment]

    def __enter__(self) -> "PoseLandmarkerWrapper":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> Optional[PoseFrame]:
        """Run pose landmark detection on a BGR frame and return a ``PoseFrame``."""
        if self._landmarker is None:
            raise RuntimeError("PoseLandmarkerWrapper has been closed.")
        if frame_bgr is None or frame_bgr.size == 0:
            return None

        ts = max(self._last_timestamp_ms + 1, int(timestamp_ms))
        self._last_timestamp_ms = ts

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        if not rgb.flags["C_CONTIGUOUS"]:
            rgb = np.ascontiguousarray(rgb, dtype=np.uint8)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, ts)
        return self._result_to_pose_frame(result, ts)

    @staticmethod
    def _result_to_pose_frame(result: object, timestamp_ms: int) -> Optional[PoseFrame]:
        pose_lms = getattr(result, "pose_landmarks", None)
        world_lms = getattr(result, "pose_world_landmarks", None)
        if not pose_lms or not world_lms:
            return None

        img_list = pose_lms[0]
        wld_list = world_lms[0]
        if len(img_list) < 33 or len(wld_list) < 33:
            return None

        image_arr = np.array(
            [[lm.x, lm.y, lm.z] for lm in img_list[:33]],
            dtype=np.float64,
        )
        world_arr = np.array(
            [[lm.x, lm.y, lm.z] for lm in wld_list[:33]],
            dtype=np.float64,
        )
        vis_arr = np.array(
            [float(lm.visibility) if lm.visibility is not None else 0.0 for lm in img_list[:33]],
            dtype=np.float64,
        )
        return PoseFrame(
            timestamp_ms=timestamp_ms,
            world_landmarks=world_arr,
            image_landmarks=image_arr,
            visibility=vis_arr,
        )
