# Clap Push-Up Counter (MediaPipe 3D)

A desktop computer-vision application for tracking **standard** and **clap (plyometric)** push-ups in real time using MediaPipe's 3D `PoseLandmarker`, One-Euro landmark smoothing, and a dark-themed `CustomTkinter` interface.

## Overview

- **3D MediaPipe `PoseLandmarker`**: Runs `mediapipe.tasks.python.vision.PoseLandmarker` (`RunningMode.VIDEO`) with `models/pose_landmarker_full.task` to extract 3D world landmarks (meters) and 2D image landmarks.
- **One-Euro Filtering**: Smooths 3D and 2D landmarks using real monotonic frame `dt` to reduce jitter at lockout/bottom without lagging during explosive ascent.
- **Standard & Clap Push-Up Detection**:
  - 3D elbow angle tracking (`Auto`, `Clap`, and `Standard` modes)
  - Plank alignment validation (`Good Plank`, `Hip Sag`, `Pike`, `Low Confidence`)
  - Shoulder-width-normalized 3D wrist-to-wrist distance (`d_clap`) and calibrated clap confidence scoring
  - False-positive rejection (ignores standing claps, partial reps, and bottom bounce)
- **3-Second Countdown**: Gives you 3 seconds after clicking **Start** to get into plank position before rep counting begins.
- **Voice Coach (TTS)**: Non-blocking background speech coach with per-category cooldowns for form cues (`Hip sag`, `Pike`) and immediate rep/countdown callouts.
- **MP4 Set Recording**: Optional toggle to record annotated set clips to `recordings/set_YYYYMMDD_HHMMSS.mp4`.
- **CSV Export**: Export per-rep metrics (mode, clap status, confidence, min elbow angle, min clap distance, duration, form status) to CSV.

## Setup & Run

A Python 3.11 virtual environment (`.venv`) and `models/pose_landmarker_full.task` are used to run the app.

### 1. Create environment & install dependencies (if setting up fresh)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Run the application

```powershell
.venv\Scripts\python.exe main.py
```

### 3. Run tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```

## Camera Placement Tips

- **Angle**: Position the camera at a **front-45° oblique angle** so both arms/wrists (for clap detection) and your torso/legs (for plank alignment) are clearly visible.
- **Distance**: Place the camera **1.5–2 meters** away.
- **Framing**: Keep your **full body visible** (head, shoulders, wrists, hips, knees, and ankles) inside the frame throughout the set.
- **Lighting & Background**: Use even front/side lighting and avoid strong backlighting so pose confidence stays high.

## Project Structure

- `main.py` — Application entry point
- `requirements.txt` — Python dependencies
- `models/pose_landmarker_full.task` — MediaPipe PoseLandmarker model
- `src/pushup_clap/biomech/` — `types.py`, `filters.py`, `angles.py`, `state_machine.py`
- `src/pushup_clap/vision/` — `landmarker.py`, `capture.py`, `overlay.py`, `recorder.py`
- `src/pushup_clap/ui/` — `app.py`, `voice.py`
- `tests/` — `test_biomech.py`, `test_vision.py`
