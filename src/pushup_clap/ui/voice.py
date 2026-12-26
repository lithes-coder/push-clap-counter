"""Non-blocking background Voice Coach using Windows System.Speech with winsound fallback."""

from __future__ import annotations

import queue
import subprocess
import sys
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Union

import numpy as np

try:
    import winsound  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - non-Windows fallback
    winsound = None  # type: ignore[assignment]

_CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
_IMMEDIATE_CATEGORIES = frozenset({"countdown", "rep", "clap"})
DEFAULT_TAUNT_WAV = Path("assets/hp_taunt.wav")


def _ensure_hp_taunt_wav(path: Union[str, Path] = DEFAULT_TAUNT_WAV) -> Path:
    """Return path to a 4.00s Celesta-style Harry Potter magical chime + spell-fizzle WAV."""
    out_path = Path(path)
    if out_path.exists() and out_path.stat().st_size > 0:
        try:
            with wave.open(str(out_path), "rb") as wf:
                dur = wf.getnframes() / float(wf.getframerate() or 1)
            if dur >= 3.9:
                return out_path
        except Exception:
            pass

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sr = 44100
    duration_s = 4.0
    t = np.linspace(0.0, duration_s, int(sr * duration_s), endpoint=False)
    audio = np.zeros_like(t, dtype=np.float64)

    # 1) Mystical Celesta-style arpeggio (0.00s - 2.75s): B4, E5, G5, F#5, E5, B5, A5, F#5
    notes = [
        (0.00, 493.88, 0.55),
        (0.32, 659.25, 0.55),
        (0.64, 783.99, 0.55),
        (0.96, 739.99, 0.55),
        (1.28, 659.25, 0.65),
        (1.62, 987.77, 0.70),
        (1.98, 880.00, 0.65),
        (2.34, 739.99, 0.70),
    ]
    for start_s, freq, dur_s in notes:
        mask = (t >= start_s) & (t < start_s + dur_s)
        nt = t[mask] - start_s
        # Celesta timbre: pure fundamental + soft 2nd & 4th bell harmonics
        env = (1.0 - np.exp(-nt / 0.008)) * np.exp(-3.6 * nt)
        tone = (
            0.70 * np.sin(2.0 * np.pi * freq * nt)
            + 0.22 * np.sin(2.0 * np.pi * (2.0 * freq) * nt)
            + 0.08 * np.sin(2.0 * np.pi * (4.0 * freq) * nt)
        )
        audio[mask] += 0.45 * env * tone

    # Subtle twinkling bell shimmer (0.20s - 2.80s)
    m_shim = (t >= 0.20) & (t < 2.80)
    ts = t[m_shim] - 0.20
    shim_env = np.sin(np.pi * np.clip(ts / 2.60, 0.0, 1.0)) * (0.5 + 0.5 * np.sin(2.0 * np.pi * 11.0 * ts))
    audio[m_shim] += 0.10 * shim_env * np.sin(2.0 * np.pi * 1975.53 * ts)

    # 2) Playful spell-fizzle descending sweep (2.80s - 4.00s)
    m_fiz = t >= 2.80
    tf = t[m_fiz] - 2.80
    f_sweep = 660.0 - 440.0 * (tf / 1.20) + 22.0 * np.sin(2.0 * np.pi * 14.0 * tf)
    env_fiz = np.clip(tf / 0.04, 0.0, 1.0) * np.exp(-2.2 * tf)
    phase_fiz = 2.0 * np.pi * np.cumsum(f_sweep) / sr
    rng = np.random.default_rng(7)
    sparkle_noise = 0.12 * np.exp(-3.0 * tf) * rng.standard_normal(tf.size)
    audio[m_fiz] += 0.55 * env_fiz * (0.7 * np.sin(phase_fiz) + 0.3 * np.sin(2.0 * phase_fiz)) + sparkle_noise

    peak = float(np.max(np.abs(audio)))
    if peak > 1e-6:
        audio = audio / peak * 0.88
    pcm = np.clip(audio * 32767.0, -32768, 32767).astype(np.int16)

    tmp_path = out_path.with_suffix(".wav.tmp")
    with wave.open(str(tmp_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    tmp_path.replace(out_path)
    return out_path


@dataclass(frozen=True)
class _SpeechItem:
    text: str
    category: str


class VoiceCoach:
    """Thread-safe, non-blocking TTS coach with per-category cooldowns."""

    def __init__(
        self,
        enabled: bool = True,
        form_cooldown_s: float = 3.5,
        queue_size: int = 3,
    ) -> None:
        self._enabled = bool(enabled)
        self._form_cooldown_s = float(form_cooldown_s)
        self._queue: queue.Queue[Optional[_SpeechItem]] = queue.Queue(maxsize=max(1, queue_size))
        self._lock = threading.Lock()
        self._last_spoken: Dict[str, float] = {}
        self._stop_event = threading.Event()
        self._closed = False
        self._active_proc: Optional[subprocess.Popen] = None

        try:
            _ensure_hp_taunt_wav()
        except Exception:
            pass

        self._thread = threading.Thread(target=self._worker, name="VoiceCoach", daemon=True)
        self._thread.start()

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            self._enabled = bool(enabled)

    def speak(
        self,
        text: str,
        category: str = "general",
        cooldown_s: Optional[float] = None,
    ) -> bool:
        """Queue a phrase for spoken playback if enabled and not on cooldown.

        Returns True if the message was queued, False if skipped/dropped.
        """
        clean = str(text).strip()
        if not clean:
            return False

        with self._lock:
            if self._closed or not self._enabled:
                return False

            if cooldown_s is not None:
                effective_cd = float(cooldown_s)
            elif category in _IMMEDIATE_CATEGORIES:
                effective_cd = 0.0
            elif category == "form":
                effective_cd = self._form_cooldown_s
            else:
                effective_cd = 0.0

            now = time.monotonic()
            if effective_cd > 0.0:
                last = self._last_spoken.get(category)
                if last is not None and (now - last) < effective_cd:
                    return False

            self._last_spoken[category] = now

        item = _SpeechItem(text=clean, category=category)
        if self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                pass
        try:
            self._queue.put_nowait(item)
            return True
        except queue.Full:
            return False

    def play_countdown_cue(self, step: str) -> None:
        """Play an instant 0ms-latency countdown tone ('3', '2', '1', or 'Go') in a background thread."""
        if self._closed or self._stop_event.is_set() or winsound is None:
            return

        label = str(step).strip().lower()

        def _cue() -> None:
            try:
                if label in ("go", "0"):
                    winsound.Beep(1047, 110)
                    if not self._stop_event.is_set():
                        winsound.Beep(1318, 220)
                else:
                    winsound.Beep(880, 180)
            except Exception:
                pass

        threading.Thread(target=_cue, name="CountdownCue", daemon=True).start()

    def play_taunt(
        self,
        text: str = "Zero points to Gryffindor!",
        play_melody: bool = True,
        speak_tts: bool = True,
        wav_path: Union[str, Path] = DEFAULT_TAUNT_WAV,
    ) -> None:
        """Play a 4.00s Harry Potter Celesta chime + spell-fizzle WAV (with Beep fallback) and TTS."""
        if self._closed or self._stop_event.is_set():
            return

        if speak_tts and self.enabled:
            self.speak(text, category="countdown")

        if not play_melody or winsound is None:
            return

        def _taunt_sound() -> None:
            try:
                resolved = _ensure_hp_taunt_wav(wav_path)
                if self._stop_event.is_set():
                    return
                winsound.PlaySound(str(resolved), winsound.SND_FILENAME)
                return
            except Exception:
                pass

            notes = (
                (494, 240, 0.05),
                (659, 240, 0.05),
                (784, 240, 0.05),
                (659, 500, 0.0),
            )
            for freq, dur_ms, pause_s in notes:
                if self._stop_event.is_set():
                    return
                try:
                    winsound.Beep(freq, dur_ms)
                except Exception:
                    return
                if pause_s > 0.0 and not self._stop_event.is_set():
                    time.sleep(pause_s)

        threading.Thread(target=_taunt_sound, name="HPTaunt", daemon=True).start()

    def close(self, timeout: float = 1.5) -> None:
        """Stop the background speech worker and terminate the persistent speech process."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._stop_event.set()
            proc = self._active_proc

        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write("__EXIT__\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except Exception:
                pass

        self._drain_queue()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass

        if self._thread.is_alive():
            self._thread.join(timeout=timeout)

        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass

    def __enter__(self) -> "VoiceCoach":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _start_persistent_tts(self) -> Optional[subprocess.Popen]:
        if not sys.platform.startswith("win"):
            return None
        ps_script = (
            "Add-Type -AssemblyName System.Speech; "
            "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            "$s.Rate = 2; "
            "while (($line = [Console]::In.ReadLine()) -ne $null) { "
            "if ($line -eq '__EXIT__') { break }; "
            "$s.Speak($line) "
            "}"
        )
        try:
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", ps_script],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                creationflags=_CREATE_NO_WINDOW,
            )
            with self._lock:
                self._active_proc = proc
            return proc
        except Exception:
            return None

    def _worker(self) -> None:
        proc = self._start_persistent_tts()
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is None or self._stop_event.is_set():
                break

            clean_line = " ".join(item.text.splitlines()).strip()
            if not clean_line:
                continue

            if sys.platform.startswith("win"):
                if proc is None or proc.poll() is not None or proc.stdin is None:
                    proc = self._start_persistent_tts()
                if proc is not None and proc.stdin is not None:
                    try:
                        proc.stdin.write(clean_line + "\n")
                        proc.stdin.flush()
                        continue
                    except Exception:
                        proc = None

            if winsound is not None:
                try:
                    winsound.Beep(660, 60)
                except Exception:
                    pass

        if proc is not None and proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write("__EXIT__\n")
                    proc.stdin.flush()
                    proc.stdin.close()
                proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
        with self._lock:
            self._active_proc = None
