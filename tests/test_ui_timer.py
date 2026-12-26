"""Unit and integration tests for ClapPushUpApp Set Timer modes (Free, 15s, 30s, 60s)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pushup_clap.ui.app as app_module  # noqa: E402
from pushup_clap.ui import ClapPushUpApp, VoiceCoach  # noqa: E402


@pytest.fixture(scope="module")
def _shared_app():
    vc = VoiceCoach(enabled=False)
    app = ClapPushUpApp(voice_coach=vc)
    app.chime_var.set(False)
    app.voice_var.set(False)
    app.update_idletasks()
    try:
        yield app
    finally:
        app.on_closing()


@pytest.fixture
def ui_app(_shared_app: ClapPushUpApp):
    _shared_app._cancel_summary_delay()
    _shared_app._close_summary_popup()
    _shared_app.stop_stream()
    _shared_app.reset_session()
    _shared_app._on_timer_change("Free")
    _shared_app.update_idletasks()
    return _shared_app


def test_timer_header_layout_and_no_emoji(ui_app: ClapPushUpApp) -> None:
    """Verify TIMER pill and timer_top_label are gridded with non-zero size and no clipped emoji."""
    assert ui_app.timer_badge_pill.cget("text") == "TIMER"
    top_text = ui_app.timer_top_label.cget("text")
    assert top_text == "FREE"
    assert "\u23f1" not in top_text

    assert ui_app.timer_header_card.winfo_manager() == "grid"
    assert ui_app.timer_badge_pill.winfo_width() > 0
    assert ui_app.timer_badge_pill.winfo_height() > 0
    assert ui_app.timer_top_label.winfo_width() > 0
    assert ui_app.timer_top_label.winfo_height() > 0


@pytest.mark.parametrize(
    ("label", "duration_s"),
    [("15s", 15), ("30s", 30), ("60s", 60)],
)
def test_timed_set_full_1x_countdown_and_timeout(
    ui_app: ClapPushUpApp,
    monkeypatch: pytest.MonkeyPatch,
    label: str,
    duration_s: int,
) -> None:
    """Verify 3-2-1-Go countdown -> 1.0x second-by-second timer -> 0 POINTS TO GRYFFINDOR!"""
    fake_now = [1000.0]
    monkeypatch.setattr(app_module.time, "monotonic", lambda: fake_now[0])

    # 1) Select timer mode
    ui_app._on_timer_change(label)
    assert ui_app._timer_duration_s == float(duration_s)
    assert ui_app.timer_top_label.cget("text") == f"{duration_s:.1f}s"
    assert ui_app.timer_remaining_label.cget("text") == f"Timer: {duration_s:.1f}s"

    # 2) Pre-start state before first frame arrives: _set_end_wall is None, READY • XX.Xs
    ui_app._pending_countdown_s = 4.0
    ui_app._countdown_end_wall = None
    ui_app._set_end_wall = None
    ui_app.timer_top_label.configure(text=f"READY • {duration_s:.1f}s")
    assert ui_app._advance_timer_state() is False
    assert ui_app._set_end_wall is None
    assert ui_app.timer_top_label.cget("text").startswith("READY •")

    # 3) First frame arrives -> 4.0s countdown (3 -> 2 -> 1 -> START!) starts at t=1000.0
    ui_app._pending_countdown_s = None
    ui_app._countdown_end_wall = fake_now[0] + 4.0
    ui_app._last_frame_bgr = np.zeros((480, 640, 3), dtype=np.uint8)

    for offset, expected_sec in [(0.1, 3), (1.1, 2), (2.1, 1)]:
        fake_now[0] = 1000.0 + offset
        assert ui_app._advance_timer_state() is False
        assert ui_app._set_end_wall is None
        assert ui_app.timer_top_label.cget("text") == f"COUNTDOWN: {expected_sec}"

    # 4th second (remaining in (0.0, 1.0]) shows START! while _set_end_wall is still None
    fake_now[0] = 1003.1
    assert ui_app._advance_timer_state() is False
    assert ui_app._set_end_wall is None
    assert ui_app.timer_top_label.cget("text") == "START!"

    # 4) Full 4s countdown hits 0 at t=1004.0 -> active timer starts at full duration
    fake_now[0] = 1004.0
    assert ui_app._advance_timer_state() is False
    assert ui_app._countdown_end_wall is None
    assert ui_app._set_end_wall == pytest.approx(1004.0 + duration_s)
    assert ui_app.timer_top_label.cget("text") == f"{duration_s:.1f}s"

    # 5) Step second-by-second at exact 1.0x speed down to 1.0s
    for elapsed in range(1, duration_s):
        fake_now[0] = 1004.0 + elapsed
        expected_rem = float(duration_s - elapsed)
        assert ui_app._advance_timer_state() is False
        assert ui_app.timer_top_label.cget("text") == f"{expected_rem:.1f}s"
        assert ui_app.timer_remaining_label.cget("text") == f"Timer: {expected_rem:.1f}s"

    # 6) Reach 0.0s -> triggers _complete_timed_set, keeps timer_top_label at 0.0s, defers popup
    fake_now[0] = 1004.0 + duration_s
    assert ui_app._advance_timer_state() is True
    assert ui_app.timer_top_label.cget("text") == "0.0s"
    assert "0 POINTS TO GRYFFINDOR!" in ui_app.status_label.cget("text")
    assert ui_app._summary_delay_job is not None
    assert ui_app._summary_popup is None
    ui_app._cancel_summary_delay()
    ui_app._open_deferred_summary(float(duration_s))
    assert ui_app._summary_popup is not None


def test_render_frame_respects_dpi_scaling(
    ui_app: ClapPushUpApp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _render_frame divides winfo_width/height by widget DPI scaling to prevent cropping."""
    monkeypatch.setattr(app_module.ctk.ScalingTracker, "get_widget_scaling", lambda _w: 1.5)
    monkeypatch.setattr(ui_app.video_label, "winfo_width", lambda: 908)
    monkeypatch.setattr(ui_app.video_label, "winfo_height", lambda: 683)

    ui_app._render_frame(np.zeros((480, 640, 3), dtype=np.uint8))
    assert ui_app._current_ctk_image is not None
    disp_w, disp_h = ui_app._current_ctk_image._size
    # (908 - 8) / 1.5 = 600, (683 - 8) / 1.5 = 450 -> 600x450 logical -> 900x675 physical (fits!)
    assert disp_w <= 600
    assert disp_h <= 450


def test_free_mode_never_times_out(
    ui_app: ClapPushUpApp,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Free mode displays FREE and never triggers timeout even after 120s."""
    fake_now = [2000.0]
    monkeypatch.setattr(app_module.time, "monotonic", lambda: fake_now[0])

    ui_app._on_timer_change("Free")
    assert ui_app._timer_duration_s is None
    assert ui_app.timer_top_label.cget("text") == "FREE"
    assert ui_app.timer_remaining_label.cget("text") == "Timer: --"

    ui_app._countdown_end_wall = fake_now[0] + 3.0
    fake_now[0] = 2003.0
    assert ui_app._advance_timer_state() is False
    assert ui_app._set_end_wall is None
    assert ui_app.timer_top_label.cget("text") == "FREE"

    fake_now[0] = 2123.0
    assert ui_app._advance_timer_state() is False
    assert ui_app._summary_popup is None
    assert ui_app.timer_top_label.cget("text") == "FREE"
