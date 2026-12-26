"""MP4 set clip recorder using OpenCV VideoWriter."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np


class SetClipRecorder:
    """Records annotated BGR frames for a push-up set to a timestamped MP4 file."""

    def __init__(
        self,
        output_dir: Union[str, Path] = "recordings",
        fps: float = 30.0,
    ) -> None:
        if fps <= 0.0:
            raise ValueError("fps must be > 0")
        self.output_dir = Path(output_dir)
        self.fps = float(fps)
        self._writer: Optional[cv2.VideoWriter] = None
        self._current_path: Optional[Path] = None
        self._frame_size: Optional[Tuple[int, int]] = None

    @property
    def is_recording(self) -> bool:
        return self._writer is not None

    @property
    def current_path(self) -> Optional[Path]:
        return self._current_path

    def start(self, width: int, height: int) -> Path:
        """Start recording to a new timestamped ``set_YYYYMMDD_HHMMSS.mp4`` file."""
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid frame dimensions: {width}x{height}")

        if self.is_recording:
            self.stop()

        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.output_dir / f"set_{stamp}.mp4"
        counter = 1
        while path.exists():
            path = self.output_dir / f"set_{stamp}_{counter}.mp4"
            counter += 1

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(path), fourcc, self.fps, (int(width), int(height)))
        if not writer.isOpened():
            writer.release()
            raise RuntimeError(f"Failed to open VideoWriter for {path}")

        self._writer = writer
        self._current_path = path
        self._frame_size = (int(width), int(height))
        return path

    def write_frame(self, frame_bgr: np.ndarray) -> None:
        """Write a single BGR frame if recording is active."""
        if self._writer is None or frame_bgr is None or frame_bgr.size == 0:
            return

        assert self._frame_size is not None
        target_w, target_h = self._frame_size
        h, w = frame_bgr.shape[:2]
        if (w, h) != (target_w, target_h):
            frame_bgr = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)

        self._writer.write(frame_bgr)

    def stop(self) -> Optional[Path]:
        """Finalize and close the current MP4 file, returning its path if active."""
        if self._writer is None:
            return None
        path = self._current_path
        self._writer.release()
        self._writer = None
        self._current_path = None
        self._frame_size = None
        return path
