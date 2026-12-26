"""Modern dark athletic CustomTkinter desktop UI for Clap Push-Up & Biomechanics Counter."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from pathlib import Path
from tkinter import filedialog
from typing import Deque, Optional, Union

import customtkinter as ctk
import cv2
import numpy as np
from PIL import Image

from ..biomech import BiomechMetrics, FormStatus, Phase, PushUpAnalyzer, RepMode, RepRecord
from ..vision import (
    PoseLandmarkerWrapper,
    SetClipRecorder,
    VideoCaptureThread,
    draw_camera_guide,
    draw_countdown_overlay,
    draw_hud,
    draw_timeout_banner,
)
from .voice import VoiceCoach

try:
    import winsound  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None  # type: ignore[assignment]


_POLL_INTERVAL_MS = 16  # ~60 Hz UI polling
_COUNTDOWN_SECONDS = 4.0

# Gryffindor Crimson & Gold on dark midnight-castle slate
_BG_CANVAS = "#0B0F17"
_BG_CARD = "#131A26"
_BG_INNER = "#0E1420"
_BORDER_SUBTLE = "#7F1D1D"
_TEXT_PRIMARY = "#F1F5F9"
_TEXT_MUTED = "#94A3B8"
_ACCENT_CYAN = "#F59E0B"
_ACCENT_BLUE = "#DC2626"
_ACCENT_EMERALD = "#FBBF24"
_GRYFFINDOR_CRIMSON = "#991B1B"
_GRYFFINDOR_GOLD = "#F59E0B"

_PHASE_COLORS: dict[Phase, tuple[str, str]] = {
    Phase.IDLE: ("#1E293B", "#CBD5E1"),
    Phase.LOCKOUT_TOP: ("#1E3A8A", "#BFDBFE"),
    Phase.DESCENDING: ("#78350F", "#FDE68A"),
    Phase.BOTTOM: ("#7C2D12", "#FED7AA"),
    Phase.ASCENDING: ("#065F46", "#A7F3D0"),
    Phase.AIRBORNE: ("#0E7490", "#A5F3FC"),
    Phase.CLAP_PEAK: ("#5B21B6", "#EDE9FE"),
    Phase.LANDING: ("#0F766E", "#99F6E4"),
}

_FORM_COLORS: dict[FormStatus, tuple[str, str]] = {
    FormStatus.GOOD_PLANK: ("#14532D", "#86EFAC"),
    FormStatus.HIP_SAG: ("#78350F", "#FCD34D"),
    FormStatus.PIKE: ("#7F1D1D", "#FCA5A5"),
    FormStatus.LOW_CONFIDENCE: ("#1E293B", "#94A3B8"),
}


def play_rep_chime(is_clap: bool) -> None:
    """Play a brief non-blocking audio chime on rep completion (wand sparkle for clap)."""
    if winsound is None:
        return

    def _beep() -> None:
        try:
            if is_clap:
                # Quick wand-sparkle ascending chime
                winsound.Beep(1047, 55)
                winsound.Beep(1319, 55)
                winsound.Beep(1568, 85)
            else:
                winsound.Beep(660, 75)
        except Exception:
            pass

    threading.Thread(target=_beep, name="RepChime", daemon=True).start()


class ClapPushUpApp(ctk.CTk):
    """Desktop application wiring capture, MediaPipe pose, biomech analyzer, recorder, and VoiceCoach."""

    def __init__(
        self,
        analyzer: Optional[PushUpAnalyzer] = None,
        landmarker: Optional[PoseLandmarkerWrapper] = None,
        voice_coach: Optional[VoiceCoach] = None,
        recorder: Optional[SetClipRecorder] = None,
    ) -> None:
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        super().__init__()

        self.title("Clap Push-Up & Biomechanics Counter")
        self.geometry("1380x850")
        self.minsize(1120, 700)
        self.configure(fg_color=_BG_CANVAS)

        self.analyzer: PushUpAnalyzer = analyzer if analyzer is not None else PushUpAnalyzer()
        self.landmarker: Optional[PoseLandmarkerWrapper] = landmarker
        self.voice_coach: VoiceCoach = (
            voice_coach if voice_coach is not None else VoiceCoach(enabled=True)
        )
        self.recorder: SetClipRecorder = (
            recorder if recorder is not None else SetClipRecorder(output_dir="recordings", fps=30.0)
        )

        self._capture: Optional[VideoCaptureThread] = None
        self._video_source: Union[int, str] = 0
        self._poll_job: Optional[str] = None
        self._is_running = False
        self._is_paused = False

        self._infer_lock = threading.Lock()
        self._infer_stop_event = threading.Event()
        self._first_frame_seen = threading.Event()
        self._infer_thread: Optional[threading.Thread] = None
        self._latest_result: Optional[tuple[np.ndarray, Optional[BiomechMetrics], bool]] = None
        self._stream_error: Optional[str] = None
        self._stream_eof = False

        self._pending_countdown_s: Optional[float] = None
        self._countdown_end_wall: Optional[float] = None
        self._last_countdown_sec: Optional[int] = None
        self._timer_duration_s: Optional[float] = None
        self._set_start_wall: Optional[float] = None
        self._set_end_wall: Optional[float] = None
        self._pause_started_wall: Optional[float] = None
        self._timeout_banner_start: Optional[float] = None
        self._timeout_banner_until: Optional[float] = None
        self._timeout_anim_job: Optional[str] = None
        self._summary_delay_job: Optional[str] = None
        self._last_frame_bgr: Optional[np.ndarray] = None
        self._summary_popup: Optional[ctk.CTkToplevel] = None

        self._fps_ema: float = 0.0
        self._last_frame_wall: Optional[float] = None
        self._current_ctk_image: Optional[ctk.CTkImage] = None
        self._recent_reps: Deque[RepRecord] = deque(maxlen=5)

        self._build_layout()
        self.protocol("WM_DELETE_WINDOW", self.on_closing)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_layout(self) -> None:
        self.grid_columnconfigure(0, weight=7, uniform="main")
        self.grid_columnconfigure(1, weight=3, uniform="main")
        self.grid_rowconfigure(0, weight=1)

        self._build_video_pane()
        self._build_sidebar()

    def _build_video_pane(self) -> None:
        self.video_container = ctk.CTkFrame(
            self,
            fg_color=_BG_CARD,
            corner_radius=14,
            border_width=1,
            border_color=_BORDER_SUBTLE,
        )
        self.video_container.grid(row=0, column=0, padx=(16, 8), pady=16, sticky="nsew")
        self.video_container.grid_rowconfigure(1, weight=1)
        self.video_container.grid_columnconfigure(0, weight=1)

        top_bar = ctk.CTkFrame(self.video_container, fg_color="transparent")
        top_bar.grid(row=0, column=0, padx=16, pady=(12, 6), sticky="ew")
        top_bar.grid_columnconfigure(0, weight=1)

        self.source_label = ctk.CTkLabel(
            top_bar,
            text="SOURCE: IDLE",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=_TEXT_MUTED,
            anchor="w",
        )
        self.source_label.grid(row=0, column=0, sticky="w")

        badges_box = ctk.CTkFrame(top_bar, fg_color="transparent")
        badges_box.grid(row=0, column=1, sticky="e")

        self.rec_badge = ctk.CTkLabel(
            badges_box,
            text="REC OFF",
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="#1E293B",
            text_color=_TEXT_MUTED,
            corner_radius=8,
            padx=9,
            pady=3,
        )
        self.rec_badge.pack(side="left", padx=(0, 8))

        self.fps_badge = ctk.CTkLabel(
            badges_box,
            text="FPS: 0.0",
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="#1E293B",
            text_color=_ACCENT_CYAN,
            corner_radius=8,
            padx=10,
            pady=3,
        )
        self.fps_badge.pack(side="left")

        self.video_label = ctk.CTkLabel(
            self.video_container,
            text="Select Webcam or Video File and press Start\nFront-45 deg oblique angle | 1.5-2m away",
            font=ctk.CTkFont(size=15),
            text_color="#64748B",
            fg_color="#070A10",
            corner_radius=10,
        )
        self.video_label.grid(row=1, column=0, padx=12, pady=(4, 12), sticky="nsew")

    def _build_sidebar(self) -> None:
        self.right_pane = ctk.CTkFrame(self, fg_color="transparent")
        self.right_pane.grid(row=0, column=1, padx=(8, 16), pady=16, sticky="nsew")
        self.right_pane.grid_rowconfigure(1, weight=1)
        self.right_pane.grid_columnconfigure(0, weight=1)

        # Pinned Top-Right Timer Header Card (always visible above scrollable sidebar)
        self.timer_header_card = ctk.CTkFrame(
            self.right_pane,
            fg_color=_BG_CARD,
            corner_radius=14,
            border_width=1,
            border_color=_BORDER_SUBTLE,
        )
        self.timer_header_card.grid(row=0, column=0, pady=(0, 8), sticky="ew")
        self.timer_header_card.grid_columnconfigure(1, weight=1)

        self.timer_badge_pill = ctk.CTkLabel(
            self.timer_header_card,
            text="TIMER",
            font=ctk.CTkFont(size=12, weight="bold"),
            fg_color=_GRYFFINDOR_CRIMSON,
            text_color="#FEF3C7",
            corner_radius=8,
            padx=12,
            pady=6,
        )
        self.timer_badge_pill.grid(row=0, column=0, padx=(12, 8), pady=8, sticky="w")

        self.timer_top_label = ctk.CTkLabel(
            self.timer_header_card,
            text="FREE",
            font=ctk.CTkFont(size=20, weight="bold"),
            text_color=_TEXT_PRIMARY,
            anchor="e",
        )
        self.timer_top_label.grid(row=0, column=1, padx=(4, 12), pady=8, sticky="e")

        self.sidebar = ctk.CTkScrollableFrame(
            self.right_pane,
            fg_color=_BG_CARD,
            corner_radius=14,
            border_width=1,
            border_color=_BORDER_SUBTLE,
        )
        self.sidebar.grid(row=1, column=0, sticky="nsew")
        self.sidebar.grid_columnconfigure(0, weight=1)

        self._build_counters_card()
        self._build_mode_status_card()
        self._build_metrics_card()
        self._build_recent_reps_card()
        self._build_controls_card()

    def _build_counters_card(self) -> None:
        card = ctk.CTkFrame(
            self.sidebar,
            fg_color=_BG_INNER,
            corner_radius=12,
            border_width=1,
            border_color=_BORDER_SUBTLE,
        )
        card.grid(row=0, column=0, padx=8, pady=(8, 6), sticky="ew")
        card.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            card,
            text="REP COUNTERS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=_TEXT_MUTED,
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 6), sticky="w")

        clap_box = ctk.CTkFrame(card, fg_color=_BG_CARD, corner_radius=10)
        clap_box.grid(row=1, column=0, padx=(12, 5), pady=(0, 8), sticky="ew")
        ctk.CTkLabel(
            clap_box,
            text="CLAP",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=_ACCENT_CYAN,
        ).pack(pady=(8, 0))
        self.clap_count_label = ctk.CTkLabel(
            clap_box,
            text="0",
            font=ctk.CTkFont(size=34, weight="bold"),
            text_color=_TEXT_PRIMARY,
        )
        self.clap_count_label.pack(pady=(0, 8))

        std_box = ctk.CTkFrame(card, fg_color=_BG_CARD, corner_radius=10)
        std_box.grid(row=1, column=1, padx=(5, 12), pady=(0, 8), sticky="ew")
        ctk.CTkLabel(
            std_box,
            text="STANDARD",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=_ACCENT_BLUE,
        ).pack(pady=(8, 0))
        self.standard_count_label = ctk.CTkLabel(
            std_box,
            text="0",
            font=ctk.CTkFont(size=34, weight="bold"),
            text_color=_TEXT_PRIMARY,
        )
        self.standard_count_label.pack(pady=(0, 8))

        total_box = ctk.CTkFrame(card, fg_color=_BG_CARD, corner_radius=10)
        total_box.grid(row=2, column=0, columnspan=2, padx=12, pady=(0, 12), sticky="ew")
        total_box.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            total_box,
            text="Total Reps",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#CBD5E1",
        ).grid(row=0, column=0, padx=12, pady=7, sticky="w")
        self.total_count_label = ctk.CTkLabel(
            total_box,
            text="0",
            font=ctk.CTkFont(size=22, weight="bold"),
            text_color=_ACCENT_EMERALD,
        )
        self.total_count_label.grid(row=0, column=1, padx=12, pady=7, sticky="e")

        self.ml_toast_label = ctk.CTkLabel(
            card,
            text="ML Classified: Waiting for first rep...",
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="#0F172A",
            text_color=_ACCENT_CYAN,
            corner_radius=8,
            padx=10,
            pady=6,
            wraplength=280,
            justify="left",
        )
        self.ml_toast_label.grid(row=3, column=0, columnspan=2, padx=12, pady=(0, 12), sticky="ew")

    def _build_mode_status_card(self) -> None:
        card = ctk.CTkFrame(
            self.sidebar,
            fg_color=_BG_INNER,
            corner_radius=12,
            border_width=1,
            border_color=_BORDER_SUBTLE,
        )
        card.grid(row=1, column=0, padx=8, pady=6, sticky="ew")
        card.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            card,
            text="MODE & STATUS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=_TEXT_MUTED,
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 6), sticky="w")

        self.mode_selector = ctk.CTkSegmentedButton(
            card,
            values=["Auto", "Clap", "Standard"],
            command=self._on_mode_change,
            selected_color=_GRYFFINDOR_CRIMSON,
            selected_hover_color="#7F1D1D",
        )
        self.mode_selector.set("Auto")
        self.mode_selector.grid(row=1, column=0, columnspan=2, padx=12, pady=(0, 10), sticky="ew")

        ctk.CTkLabel(card, text="Phase", font=ctk.CTkFont(size=11), text_color=_TEXT_MUTED).grid(
            row=2, column=0, padx=12, sticky="w"
        )
        ctk.CTkLabel(card, text="Form", font=ctk.CTkFont(size=11), text_color=_TEXT_MUTED).grid(
            row=2, column=1, padx=12, sticky="w"
        )

        self.phase_pill = ctk.CTkLabel(
            card,
            text="IDLE",
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="#1E293B",
            text_color="#CBD5E1",
            corner_radius=10,
            padx=8,
            pady=6,
        )
        self.phase_pill.grid(row=3, column=0, padx=(12, 5), pady=(4, 12), sticky="ew")

        self.form_badge = ctk.CTkLabel(
            card,
            text="Low Confidence",
            font=ctk.CTkFont(size=11, weight="bold"),
            fg_color="#1E293B",
            text_color=_TEXT_MUTED,
            corner_radius=10,
            padx=8,
            pady=6,
        )
        self.form_badge.grid(row=3, column=1, padx=(5, 12), pady=(4, 10), sticky="ew")

        timer_hdr = ctk.CTkFrame(card, fg_color="transparent")
        timer_hdr.grid(row=4, column=0, columnspan=2, padx=12, sticky="ew")
        timer_hdr.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            timer_hdr,
            text="Set Timer",
            font=ctk.CTkFont(size=11),
            text_color=_TEXT_MUTED,
        ).grid(row=0, column=0, sticky="w")
        self.timer_remaining_label = ctk.CTkLabel(
            timer_hdr,
            text="Timer: --",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color="#F8FAFC",
        )
        self.timer_remaining_label.grid(row=0, column=1, sticky="e")

        self.timer_selector = ctk.CTkSegmentedButton(
            card,
            values=["Free", "15s", "30s", "60s"],
            command=self._on_timer_change,
            selected_color="#B45309",
            selected_hover_color="#92400E",
        )
        self.timer_selector.set("Free")
        self.timer_selector.grid(row=5, column=0, columnspan=2, padx=12, pady=(4, 12), sticky="ew")

    def _build_metrics_card(self) -> None:
        card = ctk.CTkFrame(
            self.sidebar,
            fg_color=_BG_INNER,
            corner_radius=12,
            border_width=1,
            border_color=_BORDER_SUBTLE,
        )
        card.grid(row=2, column=0, padx=8, pady=6, sticky="ew")
        card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card,
            text="LIVE BIOMECHANICS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=_TEXT_MUTED,
        ).grid(row=0, column=0, padx=12, pady=(10, 6), sticky="w")

        elbow_hdr = ctk.CTkFrame(card, fg_color="transparent")
        elbow_hdr.grid(row=1, column=0, padx=12, sticky="ew")
        elbow_hdr.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            elbow_hdr,
            text="Elbow Angle",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=_TEXT_PRIMARY,
        ).grid(row=0, column=0, sticky="w")
        self.elbow_value_label = ctk.CTkLabel(
            elbow_hdr,
            text="---°",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color="#38BDF8",
        )
        self.elbow_value_label.grid(row=0, column=1, sticky="e")

        self.elbow_progress = ctk.CTkProgressBar(card, height=9, progress_color="#38BDF8")
        self.elbow_progress.set(0.0)
        self.elbow_progress.grid(row=2, column=0, padx=12, pady=(4, 2), sticky="ew")

        self.elbow_lr_label = ctk.CTkLabel(
            card,
            text="L: ---°  |  R: ---°  |  Plank: ---°",
            font=ctk.CTkFont(size=11),
            text_color=_TEXT_MUTED,
        )
        self.elbow_lr_label.grid(row=3, column=0, padx=12, pady=(0, 10), sticky="w")

        clap_hdr = ctk.CTkFrame(card, fg_color="transparent")
        clap_hdr.grid(row=4, column=0, padx=12, sticky="ew")
        clap_hdr.grid_columnconfigure(0, weight=1)
        ctk.CTkLabel(
            clap_hdr,
            text="Clap Proximity (d_clap)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=_TEXT_PRIMARY,
        ).grid(row=0, column=0, sticky="w")
        self.clap_dist_label = ctk.CTkLabel(
            clap_hdr,
            text="---",
            font=ctk.CTkFont(size=13, weight="bold"),
            text_color=_ACCENT_CYAN,
        )
        self.clap_dist_label.grid(row=0, column=1, sticky="e")

        self.clap_progress = ctk.CTkProgressBar(card, height=9, progress_color=_ACCENT_CYAN)
        self.clap_progress.set(0.0)
        self.clap_progress.grid(row=5, column=0, padx=12, pady=(4, 2), sticky="ew")

        self.clap_conf_label = ctk.CTkLabel(
            card,
            text="Clap Confidence: 0%",
            font=ctk.CTkFont(size=11),
            text_color=_TEXT_MUTED,
        )
        self.clap_conf_label.grid(row=6, column=0, padx=12, pady=(0, 12), sticky="w")

    def _build_recent_reps_card(self) -> None:
        card = ctk.CTkFrame(
            self.sidebar,
            fg_color=_BG_INNER,
            corner_radius=12,
            border_width=1,
            border_color=_BORDER_SUBTLE,
        )
        card.grid(row=3, column=0, padx=8, pady=6, sticky="ew")
        card.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(
            card,
            text="RECENT REPS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=_TEXT_MUTED,
        ).grid(row=0, column=0, padx=12, pady=(10, 4), sticky="w")

        self.recent_reps_label = ctk.CTkLabel(
            card,
            text="No reps completed yet.",
            font=ctk.CTkFont(size=11),
            text_color="#64748B",
            justify="left",
            anchor="w",
        )
        self.recent_reps_label.grid(row=1, column=0, padx=12, pady=(0, 10), sticky="ew")

    def _build_controls_card(self) -> None:
        card = ctk.CTkFrame(
            self.sidebar,
            fg_color=_BG_INNER,
            corner_radius=12,
            border_width=1,
            border_color=_BORDER_SUBTLE,
        )
        card.grid(row=4, column=0, padx=8, pady=(6, 8), sticky="ew")
        card.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            card,
            text="CONTROLS",
            font=ctk.CTkFont(size=11, weight="bold"),
            text_color=_TEXT_MUTED,
        ).grid(row=0, column=0, columnspan=2, padx=12, pady=(10, 6), sticky="w")

        self.start_btn = ctk.CTkButton(
            card,
            text="Start",
            command=self.toggle_start_stop,
            fg_color="#16A34A",
            hover_color="#15803D",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.start_btn.grid(row=1, column=0, padx=(12, 5), pady=4, sticky="ew")

        self.pause_btn = ctk.CTkButton(
            card,
            text="Pause",
            command=self.toggle_pause,
            fg_color="#D97706",
            hover_color="#B45309",
            state="disabled",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.pause_btn.grid(row=1, column=1, padx=(5, 12), pady=4, sticky="ew")

        cam_frame = ctk.CTkFrame(card, fg_color="transparent")
        cam_frame.grid(row=2, column=0, padx=(12, 5), pady=6, sticky="ew")
        ctk.CTkLabel(
            cam_frame,
            text="Cam:",
            font=ctk.CTkFont(size=12),
            text_color="#CBD5E1",
        ).pack(side="left", padx=(0, 6))
        self.cam_index_var = ctk.StringVar(value="0")
        self.cam_index_menu = ctk.CTkOptionMenu(
            cam_frame,
            values=["0", "1", "2", "3"],
            variable=self.cam_index_var,
            command=self._on_webcam_index_change,
            width=66,
        )
        self.cam_index_menu.pack(side="left")

        self.mirror_var = ctk.BooleanVar(value=True)
        self.mirror_switch = ctk.CTkSwitch(
            card,
            text="Mirror",
            variable=self.mirror_var,
            command=self._on_mirror_toggle,
            font=ctk.CTkFont(size=12),
        )
        self.mirror_switch.grid(row=2, column=1, padx=(5, 12), pady=6, sticky="w")

        self.open_video_btn = ctk.CTkButton(
            card,
            text="Open Video File...",
            command=self.open_video_file,
            fg_color="#1E293B",
            hover_color="#334155",
        )
        self.open_video_btn.grid(row=3, column=0, columnspan=2, padx=12, pady=4, sticky="ew")

        self.record_var = ctk.BooleanVar(value=False)
        self.record_switch = ctk.CTkSwitch(
            card,
            text="Record Set Clips (.mp4)",
            variable=self.record_var,
            command=self._on_record_toggle,
            font=ctk.CTkFont(size=12),
        )
        self.record_switch.grid(row=4, column=0, columnspan=2, padx=12, pady=(6, 3), sticky="w")

        self.voice_var = ctk.BooleanVar(value=True)
        self.voice_switch = ctk.CTkSwitch(
            card,
            text="Voice Coach (TTS)",
            variable=self.voice_var,
            command=self._on_voice_toggle,
            font=ctk.CTkFont(size=12),
        )
        self.voice_switch.grid(row=5, column=0, columnspan=2, padx=12, pady=3, sticky="w")

        self.chime_var = ctk.BooleanVar(value=True)
        self.chime_switch = ctk.CTkSwitch(
            card,
            text="Audio Chime",
            variable=self.chime_var,
            font=ctk.CTkFont(size=12),
        )
        self.chime_switch.grid(row=6, column=0, columnspan=2, padx=12, pady=(3, 6), sticky="w")

        self.reset_btn = ctk.CTkButton(
            card,
            text="Reset",
            command=self.reset_session,
            fg_color="#334155",
            hover_color="#475569",
        )
        self.reset_btn.grid(row=7, column=0, padx=(12, 5), pady=(4, 10), sticky="ew")

        self.export_btn = ctk.CTkButton(
            card,
            text="Export CSV",
            command=self.export_csv_dialog,
            fg_color="#2563EB",
            hover_color="#1D4ED8",
        )
        self.export_btn.grid(row=7, column=1, padx=(5, 12), pady=(4, 6), sticky="ew")

        self.exit_btn = ctk.CTkButton(
            card,
            text="Power Off / Exit App",
            command=self.on_closing,
            fg_color="#7F1D1D",
            hover_color="#991B1B",
            border_width=1,
            border_color="#EF4444",
            text_color="#FEE2E2",
            font=ctk.CTkFont(size=13, weight="bold"),
        )
        self.exit_btn.grid(row=8, column=0, columnspan=2, padx=12, pady=(2, 10), sticky="ew")

        self.status_label = ctk.CTkLabel(
            card,
            text="Ready.",
            font=ctk.CTkFont(size=11),
            text_color=_TEXT_MUTED,
            wraplength=290,
            justify="left",
        )
        self.status_label.grid(row=9, column=0, columnspan=2, padx=12, pady=(0, 10), sticky="w")

    # ------------------------------------------------------------------
    # Stream & Pipeline Control
    # ------------------------------------------------------------------
    def _ensure_landmarker(self) -> PoseLandmarkerWrapper:
        if self.landmarker is None:
            self.landmarker = PoseLandmarkerWrapper()
        return self.landmarker

    def toggle_start_stop(self) -> None:
        if self._is_running:
            self.stop_stream()
        else:
            self.start_stream(self._video_source)

    def start_stream(self, source: Union[int, str], countdown_s: float = _COUNTDOWN_SECONDS) -> None:
        """Start capturing frames, run optional 4s countdown, then begin rep counting."""
        self._cancel_summary_delay()
        self.stop_stream()

        mirror = bool(self.mirror_var.get()) if isinstance(source, int) else False
        capture = VideoCaptureThread(source=source, mirror=mirror, loop_video=False)

        self._capture = capture
        self._video_source = source
        self._is_running = True
        self._is_paused = False
        self._fps_ema = 0.0
        self._last_frame_wall = None
        self._stream_error = None
        self._stream_eof = False
        with self._infer_lock:
            self._latest_result = None
        self._infer_stop_event.clear()
        self._first_frame_seen.clear()

        if countdown_s > 0.0:
            self._pending_countdown_s = countdown_s
            self._countdown_end_wall = None
            self._last_countdown_sec = None
            self._set_start_wall = None
            self._set_end_wall = None
            if self._timer_duration_s is not None:
                self.timer_top_label.configure(
                    text=f"READY • {self._timer_duration_s:.1f}s",
                    text_color=_GRYFFINDOR_GOLD,
                )
            else:
                self.timer_top_label.configure(
                    text="READY • FREE",
                    text_color=_GRYFFINDOR_GOLD,
                )
        else:
            self._pending_countdown_s = None
            self._countdown_end_wall = None
            self._last_countdown_sec = None
            now = time.monotonic()
            self._set_start_wall = now
            self._set_end_wall = (
                (now + self._timer_duration_s) if self._timer_duration_s is not None else None
            )
            self._update_timer_label(self._timer_duration_s)

        src_text = f"Webcam {source}" if isinstance(source, int) else Path(source).name
        self.source_label.configure(text=f"LIVE: {src_text.upper()}")
        self.start_btn.configure(text="Stop", fg_color="#DC2626", hover_color="#B91C1C")
        self.pause_btn.configure(text="Pause", state="normal")
        self.status_label.configure(text=f"Starting {src_text}...")

        self._infer_thread = threading.Thread(
            target=self._inference_worker,
            args=(capture,),
            name="InferenceWorker",
            daemon=True,
        )
        self._infer_thread.start()
        self._schedule_poll()

    def stop_stream(self) -> None:
        """Stop active video capture & inference thread without blocking the Tk main thread."""
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None

        if self._timeout_anim_job is not None:
            try:
                self.after_cancel(self._timeout_anim_job)
            except Exception:
                pass
            self._timeout_anim_job = None

        self._infer_stop_event.set()
        if self._infer_thread is not None:
            self._infer_thread.join(timeout=0.2)
            self._infer_thread = None

        if self._capture is not None:
            self._capture.stop(timeout=0.2)
            self._capture = None

        saved_clip = self._stop_recorder()

        self._is_running = False
        self._is_paused = False
        self._pending_countdown_s = None
        self._countdown_end_wall = None
        self._last_countdown_sec = None
        self._set_start_wall = None
        self._set_end_wall = None
        self._pause_started_wall = None
        self._timeout_banner_start = None
        self._timeout_banner_until = None
        with self._infer_lock:
            self._latest_result = None
        self.start_btn.configure(text="Start", fg_color="#16A34A", hover_color="#15803D")
        self.pause_btn.configure(text="Pause", state="disabled")
        self.source_label.configure(text="SOURCE: IDLE")
        self.fps_badge.configure(text="FPS: 0.0")
        self._update_timer_label(self._timer_duration_s)
        if saved_clip is not None:
            self.status_label.configure(text=f"Saved clip: {saved_clip}")

    def _stop_recorder(self) -> Optional[Path]:
        if self.recorder.is_recording:
            saved = self.recorder.stop()
            self.rec_badge.configure(text="REC OFF", fg_color="#1E293B", text_color=_TEXT_MUTED)
            return saved
        return None

    def toggle_pause(self) -> None:
        if not self._is_running or self._capture is None:
            return
        self._is_paused = not self._is_paused
        self._capture.set_paused(self._is_paused)
        now = time.monotonic()
        if self._is_paused:
            self._pause_started_wall = now
            self.pause_btn.configure(text="Resume")
            self.source_label.configure(text="SOURCE: PAUSED")
            self.status_label.configure(text="Paused.")
            if self._set_end_wall is not None:
                rem = max(0.0, self._set_end_wall - now)
                self.timer_top_label.configure(
                    text=f"PAUSED • {rem:.1f}s",
                    text_color="#FBBF24",
                )
            elif self._timer_duration_s is not None:
                self.timer_top_label.configure(
                    text=f"PAUSED • {self._timer_duration_s:.1f}s",
                    text_color="#FBBF24",
                )
            else:
                self.timer_top_label.configure(text="PAUSED", text_color="#FBBF24")
        else:
            if self._pause_started_wall is not None:
                paused_delta = now - self._pause_started_wall
                if self._countdown_end_wall is not None:
                    self._countdown_end_wall += paused_delta
                if self._set_end_wall is not None:
                    self._set_end_wall += paused_delta
                if self._set_start_wall is not None:
                    self._set_start_wall += paused_delta
                self._pause_started_wall = None
            self.pause_btn.configure(text="Pause")
            src_text = (
                f"Webcam {self._video_source}"
                if isinstance(self._video_source, int)
                else Path(str(self._video_source)).name
            )
            self.source_label.configure(text=f"LIVE: {src_text.upper()}")
            self.status_label.configure(text="Resumed.")

    def _on_webcam_index_change(self, value: str) -> None:
        try:
            cam_idx = int(value)
        except ValueError:
            return
        self._video_source = cam_idx
        if self._is_running:
            self.start_stream(cam_idx)

    def _on_mirror_toggle(self) -> None:
        if self._capture is not None:
            self._capture.set_mirror(bool(self.mirror_var.get()))

    def _on_record_toggle(self) -> None:
        if not self.record_var.get():
            saved = self._stop_recorder()
            if saved is not None:
                self.status_label.configure(text=f"Saved clip: {saved}")

    def _on_voice_toggle(self) -> None:
        self.voice_coach.set_enabled(bool(self.voice_var.get()))

    def open_video_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Open Push-Up Video File",
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.webm"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        self._video_source = path
        self.mirror_var.set(False)
        self.start_stream(path)

    def _on_mode_change(self, label: str) -> None:
        mode = RepMode(label.lower())
        self.analyzer.set_mode(mode)
        self.status_label.configure(text=f"Mode set to {label}.")

    def _on_timer_change(self, label: str) -> None:
        if label == "Free":
            self._timer_duration_s = None
        else:
            self._timer_duration_s = float(label.rstrip("s"))
        if self._is_running and self._countdown_end_wall is None:
            now = time.monotonic()
            self._set_start_wall = now
            self._set_end_wall = (
                (now + self._timer_duration_s) if self._timer_duration_s is not None else None
            )
        self._update_timer_label(self._timer_duration_s)
        self.status_label.configure(text=f"Set timer: {label}.")

    def _update_timer_label(self, remaining_s: Optional[float]) -> None:
        if remaining_s is None:
            self.timer_remaining_label.configure(text="Timer: --", text_color="#F8FAFC")
            self.timer_top_label.configure(text="FREE", text_color=_TEXT_PRIMARY)
            return
        if remaining_s < 2.0:
            color = "#F87171"
        elif remaining_s < 5.0:
            color = "#FBBF24"
        else:
            color = "#38BDF8"
        self.timer_remaining_label.configure(text=f"Timer: {remaining_s:.1f}s", text_color=color)
        self.timer_top_label.configure(text=f"{remaining_s:.1f}s", text_color=color)

    def reset_session(self) -> None:
        self.analyzer.reset()
        self._recent_reps.clear()
        self.clap_count_label.configure(text="0")
        self.standard_count_label.configure(text="0")
        self.total_count_label.configure(text="0")
        self._set_phase_pill(Phase.IDLE)
        self._set_form_badge(FormStatus.LOW_CONFIDENCE)
        self.elbow_value_label.configure(text="---°")
        self.elbow_progress.set(0.0)
        self.elbow_lr_label.configure(text="L: ---°  |  R: ---°  |  Plank: ---°")
        self.clap_dist_label.configure(text="---")
        self.clap_progress.set(0.0)
        self.clap_conf_label.configure(text="Clap Confidence: 0%")
        self.recent_reps_label.configure(text="No reps completed yet.", text_color="#64748B")
        self.ml_toast_label.configure(
            text="ML Classified: Waiting for first rep...",
            text_color=_ACCENT_CYAN,
        )
        self._update_timer_label(self._timer_duration_s)
        self.status_label.configure(text="Counters and state reset.")

    def export_csv_dialog(self) -> None:
        path = filedialog.asksaveasfilename(
            title="Export Rep Log to CSV",
            defaultextension=".csv",
            initialfile="pushup_reps.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not path:
            return
        out = self.analyzer.export_csv(path)
        self.status_label.configure(
            text=f"Exported {len(self.analyzer.records)} reps to {out.name}."
        )

    # ------------------------------------------------------------------
    # Frame Polling & Processing (~60 Hz)
    # ------------------------------------------------------------------
    def _schedule_poll(self) -> None:
        if self._is_running:
            self._poll_job = self.after(_POLL_INTERVAL_MS, self._poll_frame)

    def _inference_worker(self, capture: VideoCaptureThread) -> None:
        """Background worker: opens capture, runs PoseLandmarker + PushUpAnalyzer + draw_hud."""
        try:
            landmarker = self._ensure_landmarker()
            landmarker.reset()
            capture.start()
        except Exception as exc:
            self._stream_error = str(exc)
            return

        while not self._infer_stop_event.is_set():
            if self._is_paused:
                time.sleep(0.02)
                continue

            captured = capture.get_latest(timeout=0.03)
            if captured is None:
                if capture.eof:
                    self._stream_eof = True
                    break
                continue

            self._first_frame_seen.set()

            cd_end = self._countdown_end_wall
            if cd_end is not None or self._pending_countdown_s is not None:
                rem = (cd_end - time.monotonic()) if cd_end is not None else 4.0
                sec = max(0, min(3, int(math.ceil(rem)) - 1))
                annotated = draw_countdown_overlay(draw_camera_guide(captured.frame_bgr), sec)
                with self._infer_lock:
                    self._latest_result = (annotated, None, False)
                continue

            pose_frame = landmarker.detect(captured.frame_bgr, captured.timestamp_ms)
            metrics: Optional[BiomechMetrics] = None
            end_wall = self._set_end_wall
            time_remaining_s = (
                max(0.0, end_wall - time.monotonic()) if end_wall is not None else None
            )

            if pose_frame is not None:
                metrics = self.analyzer.process(pose_frame)
                annotated = draw_hud(
                    captured.frame_bgr,
                    metrics,
                    pose_frame,
                    time_remaining_s=time_remaining_s,
                )
            else:
                annotated = draw_hud(
                    captured.frame_bgr,
                    None,
                    None,
                    time_remaining_s=time_remaining_s,
                )
                annotated = draw_camera_guide(annotated)

            if self.record_var.get():
                if not self.recorder.is_recording:
                    h, w = annotated.shape[:2]
                    self.recorder.start(w, h)
                self.recorder.write_frame(annotated)

            with self._infer_lock:
                self._latest_result = (annotated, metrics, pose_frame is not None)

    def _poll_frame(self) -> None:
        self._poll_job = None
        if not self._is_running:
            return

        if self._stream_error is not None:
            err = self._stream_error
            self._stream_error = None
            self.stop_stream()
            self.status_label.configure(text=f"Stream error: {err}")
            return

        if not self._is_paused:
            if self._first_frame_seen.is_set() and self._pending_countdown_s is not None:
                self._countdown_end_wall = time.monotonic() + self._pending_countdown_s
                self._pending_countdown_s = None
                self._last_countdown_sec = None

            timed_out = self._advance_timer_state()
            if timed_out:
                return

            with self._infer_lock:
                latest = self._latest_result
                self._latest_result = None

            if latest is not None:
                annotated, metrics, _ = latest
                self._last_frame_bgr = annotated
                if metrics is not None:
                    self._update_metrics_ui(metrics)
                    self._dispatch_audio_cues(metrics)
                if self.recorder.is_recording:
                    self.rec_badge.configure(
                        text="REC ●", fg_color="#7F1D1D", text_color="#FCA5A5"
                    )
                self._render_frame(annotated)
                self._update_fps()
            elif self._stream_eof:
                self.stop_stream()
                if not self.status_label.cget("text").startswith("Saved clip:"):
                    self.status_label.configure(text="Video playback finished.")
                return

        self._schedule_poll()

    def _advance_timer_state(self) -> bool:
        """Advance 1.0x monotonic pre-start countdown or active set timer. Returns True if set ended."""
        if self._pending_countdown_s is not None:
            return False

        now = time.monotonic()
        if self._countdown_end_wall is not None:
            remaining = self._countdown_end_wall - now
            if remaining > 0.0:
                sec = max(0, min(3, int(math.ceil(remaining)) - 1))
                if sec != self._last_countdown_sec:
                    self._last_countdown_sec = sec
                    if sec > 0:
                        if self.chime_var.get() or self.voice_var.get():
                            self.voice_coach.play_countdown_cue(str(sec))
                        self.status_label.configure(text=f"Get ready... {sec}")
                    else:
                        if self.chime_var.get() or self.voice_var.get():
                            self.voice_coach.play_countdown_cue("Go")
                        self.status_label.configure(text="START!")
                if sec > 0:
                    self.timer_top_label.configure(
                        text=f"COUNTDOWN: {sec}",
                        text_color=_GRYFFINDOR_GOLD,
                    )
                else:
                    self.timer_top_label.configure(
                        text="START!",
                        text_color="#34D399",
                    )
                return False

            # Full 4s (3, 2, 1, START!) finished -> start active timer at full duration
            self._countdown_end_wall = None
            self._last_countdown_sec = None
            self._set_start_wall = now
            self._set_end_wall = (
                (now + self._timer_duration_s) if self._timer_duration_s is not None else None
            )
            self._update_timer_label(self._timer_duration_s)
            self.status_label.configure(text="Set active!")
            return False

        if self._set_end_wall is not None:
            rem = max(0.0, self._set_end_wall - now)
            self._update_timer_label(rem)
            if rem <= 0.0:
                duration_s = (
                    self._timer_duration_s
                    if self._timer_duration_s is not None
                    else (now - (self._set_start_wall or now))
                )
                self._complete_timed_set(duration_s)
                return True

        return False

    def _handle_captured_frame(self, frame_bgr: np.ndarray, timestamp_ms: int) -> np.ndarray:
        if self._countdown_end_wall is not None:
            remaining = self._countdown_end_wall - time.monotonic()
            if remaining > 0.0:
                sec = max(0, min(3, int(math.ceil(remaining)) - 1))
                guided = draw_camera_guide(frame_bgr)
                return draw_countdown_overlay(guided, sec)

        time_remaining_s: Optional[float] = None
        if self._set_end_wall is not None:
            time_remaining_s = max(0.0, self._set_end_wall - time.monotonic())
            self._update_timer_label(time_remaining_s)

        annotated, _ = self.process_frame(
            frame_bgr,
            timestamp_ms,
            time_remaining_s=time_remaining_s,
        )

        if self.record_var.get():
            if not self.recorder.is_recording:
                h, w = annotated.shape[:2]
                self.recorder.start(w, h)
                self.rec_badge.configure(text="REC ●", fg_color="#7F1D1D", text_color="#FCA5A5")
            self.recorder.write_frame(annotated)

        self._last_frame_bgr = annotated

        if time_remaining_s is not None and time_remaining_s <= 0.0:
            duration_s = (
                self._timer_duration_s
                if self._timer_duration_s is not None
                else (time.monotonic() - (self._set_start_wall or time.monotonic()))
            )
            annotated = draw_timeout_banner(annotated, "0 POINTS TO GRYFFINDOR!", elapsed_s=0.0)
            self._complete_timed_set(duration_s)
        elif (
            self._timeout_banner_until is not None
            and self._timeout_banner_start is not None
            and time.perf_counter() < self._timeout_banner_until
        ):
            elapsed = max(0.0, time.perf_counter() - self._timeout_banner_start)
            annotated = draw_timeout_banner(
                annotated, "0 POINTS TO GRYFFINDOR!", elapsed_s=elapsed
            )

        return annotated

    def _complete_timed_set(self, duration_s: float) -> None:
        last_frame = self._last_frame_bgr
        self.stop_stream()
        self._update_timer_label(0.0)
        self._cancel_summary_delay()
        now = time.perf_counter()
        self._timeout_banner_start = now
        self._timeout_banner_until = now + 4.0
        self.voice_coach.play_taunt(
            text="Zero points to Gryffindor!",
            play_melody=bool(self.chime_var.get()),
            speak_tts=bool(self.voice_var.get()),
        )
        if last_frame is not None:
            self._render_frame(
                draw_timeout_banner(last_frame, "0 POINTS TO GRYFFINDOR!", elapsed_s=0.0)
            )
            self._timeout_anim_job = self.after(33, self._animate_timeout_banner)
        self.status_label.configure(
            text=f"0 POINTS TO GRYFFINDOR! Completed {self.analyzer.total_reps} reps."
        )
        self._summary_delay_job = self.after(
            4050, lambda d=duration_s: self._open_deferred_summary(d)
        )

    def _cancel_summary_delay(self) -> None:
        if self._summary_delay_job is not None:
            try:
                self.after_cancel(self._summary_delay_job)
            except Exception:
                pass
            self._summary_delay_job = None

    def _open_deferred_summary(self, duration_s: float) -> None:
        self._summary_delay_job = None
        self._show_summary_popup(duration_s=duration_s, header_text="0 POINTS TO GRYFFINDOR!")

    def _animate_timeout_banner(self) -> None:
        self._timeout_anim_job = None
        if (
            self._timeout_banner_until is None
            or self._timeout_banner_start is None
            or self._last_frame_bgr is None
        ):
            return
        now = time.perf_counter()
        if now >= self._timeout_banner_until:
            self._timeout_banner_start = None
            self._timeout_banner_until = None
            return
        elapsed = max(0.0, now - self._timeout_banner_start)
        self._render_frame(
            draw_timeout_banner(
                self._last_frame_bgr, "0 POINTS TO GRYFFINDOR!", elapsed_s=elapsed
            )
        )
        self._timeout_anim_job = self.after(33, self._animate_timeout_banner)

    def _show_summary_popup(
        self,
        total_reps: Optional[int] = None,
        clap_reps: Optional[int] = None,
        standard_reps: Optional[int] = None,
        duration_s: float = 0.0,
        avg_clap_conf: Optional[float] = None,
        header_text: str = "0 POINTS TO GRYFFINDOR!",
    ) -> ctk.CTkToplevel:
        """Open a Set Summary dialog showing total count, clap count, and set stats."""
        if self._summary_popup is not None:
            try:
                self._summary_popup.destroy()
            except Exception:
                pass
            self._summary_popup = None

        total = self.analyzer.total_reps if total_reps is None else int(total_reps)
        clap = self.analyzer.clap_reps if clap_reps is None else int(clap_reps)
        std = self.analyzer.standard_reps if standard_reps is None else int(standard_reps)
        if avg_clap_conf is None:
            recs = self.analyzer.records
            clap_recs = [r.clap_confidence for r in recs if r.clap_detected]
            if clap_recs:
                avg_conf = float(sum(clap_recs) / len(clap_recs))
            elif recs:
                avg_conf = float(sum(r.clap_confidence for r in recs) / len(recs))
            else:
                avg_conf = 0.0
        else:
            avg_conf = float(avg_clap_conf)

        popup = ctk.CTkToplevel(self)
        popup.title("Set Summary")
        popup.geometry("420x390")
        popup.resizable(False, False)
        popup.configure(fg_color=_BG_CANVAS)
        popup.transient(self)
        self._summary_popup = popup

        card = ctk.CTkFrame(
            popup,
            fg_color=_BG_CARD,
            corner_radius=14,
            border_width=1,
            border_color=_BORDER_SUBTLE,
        )
        card.pack(fill="both", expand=True, padx=16, pady=16)
        card.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkLabel(
            card,
            text=header_text,
            font=ctk.CTkFont(size=18, weight="bold"),
            text_color=_GRYFFINDOR_GOLD,
        ).grid(row=0, column=0, columnspan=2, padx=16, pady=(16, 10))

        # 1. Count (Total Push-Ups)
        c_box = ctk.CTkFrame(card, fg_color=_BG_INNER, corner_radius=10)
        c_box.grid(row=1, column=0, padx=(14, 6), pady=6, sticky="ew")
        ctk.CTkLabel(
            c_box,
            text="1. Count (Total)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=_TEXT_MUTED,
        ).pack(pady=(10, 2))
        ctk.CTkLabel(
            c_box,
            text=str(total),
            font=ctk.CTkFont(size=32, weight="bold"),
            text_color=_TEXT_PRIMARY,
        ).pack(pady=(0, 10))

        # 2. Clap (Number of Times)
        k_box = ctk.CTkFrame(card, fg_color=_BG_INNER, corner_radius=10)
        k_box.grid(row=1, column=1, padx=(6, 14), pady=6, sticky="ew")
        ctk.CTkLabel(
            k_box,
            text="2. Clap (Times)",
            font=ctk.CTkFont(size=12, weight="bold"),
            text_color=_ACCENT_CYAN,
        ).pack(pady=(10, 2))
        ctk.CTkLabel(
            k_box,
            text=str(clap),
            font=ctk.CTkFont(size=32, weight="bold"),
            text_color=_TEXT_PRIMARY,
        ).pack(pady=(0, 10))

        stats = ctk.CTkFrame(card, fg_color=_BG_INNER, corner_radius=10)
        stats.grid(row=2, column=0, columnspan=2, padx=14, pady=8, sticky="ew")
        ctk.CTkLabel(
            stats,
            text=(
                f"Standard Push-Ups: {std}\n"
                f"Set Duration: {duration_s:.1f}s\n"
                f"Avg ML Clap Confidence: {avg_conf * 100:.0f}%"
            ),
            font=ctk.CTkFont(size=13),
            text_color="#CBD5E1",
            justify="left",
        ).pack(padx=14, pady=12, anchor="w")

        def _start_another() -> None:
            self._close_summary_popup()
            self.reset_session()
            self.start_stream(self._video_source)

        btn_row = ctk.CTkFrame(card, fg_color="transparent")
        btn_row.grid(row=3, column=0, columnspan=2, padx=14, pady=(8, 16), sticky="ew")
        btn_row.grid_columnconfigure((0, 1), weight=1)

        ctk.CTkButton(
            btn_row,
            text="Start Another Set",
            command=_start_another,
            fg_color="#16A34A",
            hover_color="#15803D",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=0, padx=(0, 6), sticky="ew")

        ctk.CTkButton(
            btn_row,
            text="Close",
            command=self._close_summary_popup,
            fg_color="#334155",
            hover_color="#475569",
            font=ctk.CTkFont(size=13, weight="bold"),
        ).grid(row=0, column=1, padx=(6, 0), sticky="ew")

        popup.protocol("WM_DELETE_WINDOW", self._close_summary_popup)
        return popup

    def _close_summary_popup(self) -> None:
        if self._summary_popup is not None:
            try:
                self._summary_popup.destroy()
            except Exception:
                pass
            self._summary_popup = None

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: int,
        time_remaining_s: Optional[float] = None,
    ) -> tuple[np.ndarray, Optional[BiomechMetrics]]:
        """Run PoseLandmarker -> PushUpAnalyzer -> draw_hud on a single BGR frame."""
        landmarker = self._ensure_landmarker()
        pose_frame = landmarker.detect(frame_bgr, timestamp_ms)
        metrics: Optional[BiomechMetrics] = None

        if pose_frame is not None:
            metrics = self.analyzer.process(pose_frame)
            self._update_metrics_ui(metrics)
            self._dispatch_audio_cues(metrics)
            annotated = draw_hud(
                frame_bgr, metrics, pose_frame, time_remaining_s=time_remaining_s
            )
        else:
            annotated = draw_hud(frame_bgr, None, None, time_remaining_s=time_remaining_s)
            annotated = draw_camera_guide(annotated)

        return annotated, metrics

    def _dispatch_audio_cues(self, metrics: BiomechMetrics) -> None:
        if metrics.rep_just_completed is not None:
            rec = metrics.rep_just_completed
            self._recent_reps.appendleft(rec)
            self._refresh_recent_reps()
            if rec.clap_detected:
                self.ml_toast_label.configure(
                    text=(
                        f"ML Classified: CLAP PUSH-UP ({rec.clap_confidence * 100:.0f}%) | "
                        f"1. Count: {metrics.total_reps}  2. Clap: {metrics.clap_reps} times"
                    ),
                    text_color=_ACCENT_CYAN,
                )
            else:
                self.ml_toast_label.configure(
                    text=(
                        f"ML Classified: STANDARD PUSH-UP | "
                        f"1. Count: {metrics.total_reps}  2. Clap: {metrics.clap_reps} times"
                    ),
                    text_color="#60A5FA",
                )
            if self.chime_var.get():
                play_rep_chime(rec.clap_detected)
            if rec.clap_detected:
                self.voice_coach.speak(f"Clap! {metrics.total_reps}", category="clap")
            else:
                self.voice_coach.speak(str(metrics.total_reps), category="rep")
            return

        if metrics.form_status == FormStatus.HIP_SAG:
            self.voice_coach.speak("Hip sag", category="form")
        elif metrics.form_status == FormStatus.PIKE:
            self.voice_coach.speak("Pike", category="form")
        elif "lower" in metrics.status_message.lower():
            self.voice_coach.speak("Go lower", category="form")

    def _refresh_recent_reps(self) -> None:
        if not self._recent_reps:
            self.recent_reps_label.configure(text="No reps completed yet.", text_color="#64748B")
            return
        lines = []
        for rec in self._recent_reps:
            kind = "CLAP" if rec.clap_detected else "STD "
            lines.append(
                f"#{rec.rep_index} {kind} | {rec.duration_s:.1f}s | "
                f"{rec.min_elbow_angle:.0f}° | {rec.form_status.label}"
            )
        self.recent_reps_label.configure(text="\n".join(lines), text_color="#CBD5E1")

    def _update_fps(self) -> None:
        now = time.monotonic()
        if self._last_frame_wall is not None:
            dt = now - self._last_frame_wall
            if dt > 0.0:
                inst = 1.0 / dt
                self._fps_ema = (
                    inst if self._fps_ema == 0.0 else (0.85 * self._fps_ema + 0.15 * inst)
                )
                self.fps_badge.configure(text=f"FPS: {self._fps_ema:.1f}")
        self._last_frame_wall = now

    def _render_frame(self, frame_bgr: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        try:
            scaling = float(ctk.ScalingTracker.get_widget_scaling(self.video_label))
            if scaling <= 0.0:
                scaling = 1.0
        except Exception:
            scaling = 1.0

        target_w = max(240.0, (self.video_label.winfo_width() - 8) / scaling)
        target_h = max(180.0, (self.video_label.winfo_height() - 8) / scaling)
        img_w, img_h = pil_img.size
        if img_w > 0 and img_h > 0:
            scale = min(target_w / img_w, target_h / img_h)
            disp_w = max(1, int(img_w * scale))
            disp_h = max(1, int(img_h * scale))
        else:
            disp_w, disp_h = 640, 480

        ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(disp_w, disp_h))
        self._current_ctk_image = ctk_img
        self.video_label.configure(image=ctk_img, text="")

    def _update_metrics_ui(self, metrics: BiomechMetrics) -> None:
        self.clap_count_label.configure(text=str(metrics.clap_reps))
        self.standard_count_label.configure(text=str(metrics.standard_reps))
        self.total_count_label.configure(text=str(metrics.total_reps))

        self._set_phase_pill(metrics.phase)
        self._set_form_badge(metrics.form_status)

        elbow = metrics.elbow_angle
        if np.isfinite(elbow):
            self.elbow_value_label.configure(text=f"{elbow:.0f}°")
            elbow_norm = float(np.clip((elbow - 40.0) / 140.0, 0.0, 1.0))
            self.elbow_progress.set(elbow_norm)
        else:
            self.elbow_value_label.configure(text="---°")
            self.elbow_progress.set(0.0)

        l_str = f"{metrics.left_elbow_angle:.0f}°" if np.isfinite(metrics.left_elbow_angle) else "---°"
        r_str = (
            f"{metrics.right_elbow_angle:.0f}°" if np.isfinite(metrics.right_elbow_angle) else "---°"
        )
        p_str = f"{metrics.plank_angle:.0f}°" if np.isfinite(metrics.plank_angle) else "---°"
        self.elbow_lr_label.configure(text=f"L: {l_str}  |  R: {r_str}  |  Plank: {p_str}")

        d_clap = metrics.d_clap
        if np.isfinite(d_clap):
            self.clap_dist_label.configure(text=f"{d_clap:.2f}")
            prox = float(np.clip(1.0 - (d_clap - 0.2) / 1.2, 0.0, 1.0))
            self.clap_progress.set(prox)
        else:
            self.clap_dist_label.configure(text="---")
            self.clap_progress.set(0.0)

        self.clap_conf_label.configure(
            text=f"Clap Confidence: {metrics.clap_confidence * 100:.0f}%"
        )
        if metrics.status_message:
            self.status_label.configure(text=metrics.status_message)

    def _set_phase_pill(self, phase: Phase) -> None:
        bg, fg = _PHASE_COLORS.get(phase, ("#1E293B", "#CBD5E1"))
        self.phase_pill.configure(text=phase.value, fg_color=bg, text_color=fg)

    def _set_form_badge(self, status: FormStatus) -> None:
        bg, fg = _FORM_COLORS.get(status, ("#1E293B", _TEXT_MUTED))
        self.form_badge.configure(text=status.label, fg_color=bg, text_color=fg)

    def on_closing(self) -> None:
        """Release capture thread, recorder, VoiceCoach, landmarker, and destroy window cleanly."""
        self._cancel_summary_delay()
        self._close_summary_popup()
        self.stop_stream()
        self.voice_coach.close(timeout=0.2)
        if self.landmarker is not None:
            try:
                self.landmarker.close()
            except Exception:
                pass
            self.landmarker = None
        self.destroy()
