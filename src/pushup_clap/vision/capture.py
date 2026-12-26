"""Threaded OpenCV video capture with latest-frame-only queue semantics."""

from __future__ import annotations

import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Optional, Union

import cv2
import numpy as np


@dataclass(frozen=True)
class CapturedFrame:
    """A single captured BGR frame paired with a strictly monotonic timestamp."""

    timestamp_ms: int
    frame_bgr: np.ndarray


class VideoCaptureThread:
    """Background capture thread for webcam indices or video files.

    Maintains a bounded ``queue.Queue(maxsize=2)`` that drops stale frames
    whenever the consumer falls behind so inference always sees the latest frame.
    """

    def __init__(
        self,
        source: Union[int, str] = 0,
        mirror: bool = False,
        loop_video: bool = False,
        queue_size: int = 2,
    ) -> None:
        if queue_size < 1:
            raise ValueError("queue_size must be >= 1")
        self.source: Union[int, str] = source
        self.loop_video = loop_video
        self.frame_queue: queue.Queue[CapturedFrame] = queue.Queue(maxsize=queue_size)

        self._mirror = mirror
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()  # set => paused
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._eof = False
        self._last_ts_ms = -1

    @property
    def mirror(self) -> bool:
        with self._lock:
            return self._mirror

    def set_mirror(self, enabled: bool) -> None:
        with self._lock:
            self._mirror = bool(enabled)

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set()

    @property
    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    @property
    def eof(self) -> bool:
        with self._lock:
            return self._eof

    def start(self) -> None:
        """Open the video source and start the capture thread."""
        if self.is_running:
            return

        self._stop_event.clear()
        self._pause_event.clear()
        with self._lock:
            self._eof = False
            self._last_ts_ms = -1

        self._cap = self._open_capture(self.source)
        if not self._cap.isOpened():
            self._cap.release()
            self._cap = None
            raise RuntimeError(f"Unable to open video source: {self.source!r}")

        self._thread = threading.Thread(target=self._run, name="VideoCaptureThread", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 0.25) -> None:
        """Signal the capture thread to stop without blocking the caller."""
        self._stop_event.set()
        self._pause_event.clear()
        thread = self._thread
        self._thread = None
        cap = self._cap
        self._cap = None

        if thread is not None:
            thread.join(timeout=timeout)
            if thread.is_alive():
                # Thread is still blocked in cap.read(); release in background once it exits.
                def _deferred_cleanup() -> None:
                    thread.join(timeout=2.0)
                    if cap is not None:
                        try:
                            cap.release()
                        except Exception:
                            pass

                threading.Thread(
                    target=_deferred_cleanup,
                    name="VideoCaptureCleanup",
                    daemon=True,
                ).start()
                self._drain_queue()
                return

        if cap is not None:
            try:
                cap.release()
            except Exception:
                pass
        self._drain_queue()

    def pause(self) -> None:
        """Pause frame grabbing without releasing the video source."""
        self._pause_event.set()

    def resume(self) -> None:
        """Resume frame grabbing after a pause."""
        self._pause_event.clear()

    def set_paused(self, paused: bool) -> None:
        if paused:
            self.pause()
        else:
            self.resume()

    def get_latest(self, timeout: float = 0.0) -> Optional[CapturedFrame]:
        """Return the newest available frame, discarding any older queued frames."""
        try:
            if timeout > 0:
                latest = self.frame_queue.get(timeout=timeout)
            else:
                latest = self.frame_queue.get_nowait()
        except queue.Empty:
            return None

        while True:
            try:
                latest = self.frame_queue.get_nowait()
            except queue.Empty:
                break
        return latest

    @staticmethod
    def _open_capture(source: Union[int, str]) -> cv2.VideoCapture:
        if isinstance(source, int) and sys.platform.startswith("win"):
            cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
            if cap.isOpened():
                return cap
            cap.release()
        return cv2.VideoCapture(source)

    def _drain_queue(self) -> None:
        while True:
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break

    def _push_latest(self, item: CapturedFrame) -> None:
        while self.frame_queue.full():
            try:
                self.frame_queue.get_nowait()
            except queue.Empty:
                break
        try:
            self.frame_queue.put_nowait(item)
        except queue.Full:
            pass

    def _next_timestamp_ms(self, raw_ms: Optional[float] = None) -> int:
        now_ms = int(time.monotonic() * 1000) if raw_ms is None else int(raw_ms)
        with self._lock:
            ts = max(self._last_ts_ms + 1, now_ms)
            self._last_ts_ms = ts
            return ts

    def _run(self) -> None:
        cap = self._cap
        if cap is None:
            return
        is_file = isinstance(self.source, str)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_interval = (1.0 / fps) if (is_file and 1.0 <= fps <= 120.0) else 0.0

        try:
            while not self._stop_event.is_set():
                if self._pause_event.is_set():
                    time.sleep(0.02)
                    continue

                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok or frame is None:
                    if is_file and self.loop_video and not self._stop_event.is_set():
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    with self._lock:
                        self._eof = True
                    break

                if self.mirror:
                    frame = cv2.flip(frame, 1)

                ts_ms = self._next_timestamp_ms()
                self._push_latest(CapturedFrame(timestamp_ms=ts_ms, frame_bgr=frame))

                if frame_interval > 0.0:
                    elapsed = time.monotonic() - t0
                    remaining = frame_interval - elapsed
                    if remaining > 0.001:
                        time.sleep(remaining)
        finally:
            try:
                cap.release()
            except Exception:
                pass
            with self._lock:
                if self._cap is cap:
                    self._cap = None
