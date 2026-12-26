"""One-Euro signal filter and timestamp-driven landmark smoother."""

from __future__ import annotations

import math
from typing import Optional, Union

import numpy as np

from .types import PoseFrame

ArrayLike = Union[float, np.ndarray]


def _smoothing_factor(dt: float, cutoff: float) -> float:
    """Compute exponential smoothing factor alpha from sample period dt and cutoff Hz."""
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


class OneEuroFilter:
    """Adaptive low-pass filter (Casiez et al., 2012) for scalar or ndarray signals.

    Args:
        min_cutoff: Minimum cutoff frequency in Hz (lower = smoother at rest).
        beta: Speed coefficient (higher = less lag during rapid movement).
        d_cutoff: Cutoff frequency in Hz for the derivative estimate.
    """

    def __init__(
        self,
        min_cutoff: float = 1.8,
        beta: float = 0.20,
        d_cutoff: float = 1.2,
    ) -> None:
        if min_cutoff <= 0.0:
            raise ValueError("min_cutoff must be positive")
        if beta < 0.0:
            raise ValueError("beta must be non-negative")
        if d_cutoff <= 0.0:
            raise ValueError("d_cutoff must be positive")
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[Union[float, np.ndarray]] = None
        self._dx_prev: Optional[Union[float, np.ndarray]] = None

    def reset(self) -> None:
        """Clear internal filter state."""
        self._x_prev = None
        self._dx_prev = None

    def __call__(self, x: ArrayLike, dt: float) -> ArrayLike:
        """Filter a new sample ``x`` with elapsed time ``dt`` in seconds."""
        is_array = isinstance(x, np.ndarray)
        val = np.asarray(x, dtype=np.float64).copy() if is_array else float(x)

        if self._x_prev is None or dt <= 0.0:
            self._x_prev = val.copy() if is_array else val
            self._dx_prev = np.zeros_like(val) if is_array else 0.0
            return val.copy() if is_array else val

        dx = (val - self._x_prev) / dt
        alpha_d = _smoothing_factor(dt, self.d_cutoff)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        if is_array:
            r = 2.0 * math.pi * cutoff * dt
            alpha = r / (r + 1.0)
        else:
            alpha = _smoothing_factor(dt, float(cutoff))

        x_hat = alpha * val + (1.0 - alpha) * self._x_prev
        self._x_prev = x_hat.copy() if is_array else float(x_hat)
        self._dx_prev = dx_hat.copy() if is_array else float(dx_hat)
        return x_hat


class LandmarkSmoother:
    """Applies vectorized One-Euro filtering to 3D world and 2D image landmarks."""

    def __init__(
        self,
        min_cutoff: float = 1.8,
        beta: float = 6.0,
        d_cutoff: float = 1.2,
        max_gap_s: float = 0.5,
    ) -> None:
        self._world_filter = OneEuroFilter(
            min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff
        )
        self._image_filter = OneEuroFilter(
            min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff
        )
        self._max_gap_s = float(max_gap_s)
        self._prev_ts_ms: Optional[int] = None
        self._last_frame: Optional[PoseFrame] = None

    def reset(self) -> None:
        """Reset smoother state and timestamp history."""
        self._world_filter.reset()
        self._image_filter.reset()
        self._prev_ts_ms = None
        self._last_frame = None

    def smooth(self, frame: PoseFrame) -> PoseFrame:
        """Return a smoothed copy of ``frame`` using real ``dt`` from ``timestamp_ms``."""
        if self._prev_ts_ms is None:
            dt = 0.0
        else:
            dt = (frame.timestamp_ms - self._prev_ts_ms) / 1000.0
            if dt <= 0.0:
                if self._last_frame is not None:
                    return PoseFrame(
                        timestamp_ms=frame.timestamp_ms,
                        world_landmarks=self._last_frame.world_landmarks.copy(),
                        image_landmarks=self._last_frame.image_landmarks.copy(),
                        visibility=frame.visibility.copy(),
                    )
                dt = 0.0
            elif dt > self._max_gap_s:
                self._world_filter.reset()
                self._image_filter.reset()
                dt = 0.0

        world_s = self._world_filter(frame.world_landmarks, dt)
        image_s = self._image_filter(frame.image_landmarks, dt)
        self._prev_ts_ms = frame.timestamp_ms
        smoothed = PoseFrame(
            timestamp_ms=frame.timestamp_ms,
            world_landmarks=np.asarray(world_s, dtype=np.float64),
            image_landmarks=np.asarray(image_s, dtype=np.float64),
            visibility=frame.visibility.copy(),
        )
        self._last_frame = smoothed
        return smoothed
