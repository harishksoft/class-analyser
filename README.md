# Children's Online Class Quality Analyser

A modular, CLI-only Python 3.11+ application that loads a local class recording or downloads one from a URL, extracts multimodal signals (timestamped transcription, audio/pacing metrics, and scene-change keyframes with pre-blur camera/lighting telemetry and optional face blurring), evaluates the lesson with OpenAI `gpt-4o` Structured Outputs, and deterministically classifies class quality as **Poor**, **Average**, **Good**, or **Excellent**.

---

## Prerequisites

1. **Python 3.11+** (this project pins `3.12.2` locally via `.python-version` and `.venv` without altering your global Python).
2. **`ffmpeg`** installed and available on your system `PATH`:
   - **Windows**: `winget install Gyan.FFmpeg`
   - **macOS**: `brew install ffmpeg`
   - **Ubuntu / Debian**: `sudo apt update && sudo apt install ffmpeg`
   Verify installation:
   ```bash
   ffmpeg -version
   ```
3. **OpenAI API Key** with access to `whisper-1` and `gpt-4o`.

---

## Setup

1. **Create and activate a virtual environment** (skip if `.venv` is already set up):
   ```powershell
   # Windows PowerShell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Set your OpenAI API key**:
   ```bash
   cp .env.example .env
   ```
   Open `.env` and add your real key:
   ```env
   OPENAI_API_KEY=sk-...
   ```

---

## How to Run

1. Open `config.py` and configure the top-level variables:
   - `VIDEO_URL`: Local video path (use a raw string `r"D:\folder\video.mp4"` or forward slashes `"D:/folder/video.mp4"`), direct MP4/WebM URL, Google Drive share link (*"Anyone with the link"*), or hosted video URL supported by `yt-dlp`.
   - `OPTIONAL_TRANSCRIPT_PATH`: Path to an existing `.txt`, `.srt`, or `.vtt` transcript (preserves speaker prefixes like `Name: ...`), or `None` to auto-transcribe with `whisper-1`.
   - `OPTIONAL_TOPIC_BRIEF`: Short topic description (e.g., `"Online chess class for intermediate players, focusing on tactics and strategy."`), or `None` to auto-infer from the opening minutes.
   - `BLUR_FACES`: `True` (default) to blur detected faces before sending keyframes to OpenAI, or `False` to disable.
   - `OPTIONAL_TRANSCRIPTION_LANGUAGE`: Optional ISO-639-1 language code for Whisper (e.g., `"en"`), or `None` for automatic detection.

2. Run the CLI:
   ```powershell
   # Windows (using the project's Python 3.12 .venv directly)
   .venv\Scripts\python.exe main.py
   ```
   ```bash
   # Or with the virtual environment activated (Windows / macOS / Linux)
   python main.py
   ```

3. **View Results**:
   - A formatted Rich summary table prints directly in the terminal (Final Tier, Weighted Score `0–100`, 5-Dimension Breakdown, Audio & Visual Signals, Timestamped Observations, Misleading Signals Flagged, Top Strengths, and Actionable Improvements).
   - Full structured JSON output is saved to `assessment_output.json`.
   - All temporary downloaded/extracted media files are automatically deleted on exit or error.

---

## Project Structure

- `config.py`: User-editable inputs and environment/`ffmpeg` validation.
- `schemas.py`: Pydantic v2 models (`DimensionScore`, `TimestampedObservation`, `ClassAssessment`, `TierClassification`, `FinalAssessmentReport`).
- `extractor.py`: Local/remote video loading, `ffmpeg` mono 16 kHz MP3 extraction, `.txt`/`.srt`/`.vtt` parsing or chunked Whisper transcription with silence trimming, `pydub` + `numpy` pacing metrics, and OpenCV scene-change keyframes with pre-blur lighting/face visibility metrics.
- `evaluator.py`: `gpt-4o` Structured Outputs rubric evaluation and deterministic weighted scoring + dealbreaker guardrails.
- `main.py`: CLI runner with guaranteed temp-file cleanup, Rich terminal output, and `assessment_output.json` export.
- `PROJECT_GUIDE.md`: Detailed breakdown of evaluation criteria, rubric weights, guardrails, and tools/methods used.
