# Class Analyser — Setup, Usage & Evaluation Guide

A CLI-only Python application that extracts audio, transcription, and visual signals from an online children's class recording, evaluates teaching quality with OpenAI `gpt-4o`, and deterministically classifies the session as **Poor**, **Average**, **Good**, or **Excellent**.

---

## 1. How to Setup and Run the Project

### Prerequisites
1. **Python 3.11+** (this project pins `3.12.2` locally via `.python-version` and `.venv` without altering your global Python).
2. **`ffmpeg`** installed and available on your system `PATH`:
   - **Windows**: `winget install Gyan.FFmpeg`
   - **macOS**: `brew install ffmpeg`
   - **Linux (Ubuntu/Debian)**: `sudo apt update && sudo apt install ffmpeg`
   - Verify installation: `ffmpeg -version`
3. **OpenAI API Key** with access to `whisper-1` and `gpt-4o`.

### Installation
1. **Create and activate a project virtual environment** (from the project root):
   ```powershell
   # Windows PowerShell (using Python 3.12 / 3.11+)
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```
2. **Install Python dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure your API key**:
   - Copy `.env.example` to `.env`:
     ```bash
     cp .env.example .env
     ```
   - Open `.env` and set your key:
     ```env
     OPENAI_API_KEY=sk-...
     ```

### Configure Inputs (`config.py`)
Edit the four top-level variables in `config.py` before running:
- `VIDEO_URL`: Source recording. Supports:
  - **Local video file** (use a raw string `r"D:\folder\class.mp4"` or forward slashes `"D:/folder/class.mp4"` on Windows, or a `file://` URI)
  - **Direct MP4/WebM URL**
  - **Google Drive share link** (set to *"Anyone with the link"*)
  - **Hosted video URL** supported by `yt-dlp`
- `OPTIONAL_TRANSCRIPT_PATH`: Path to an existing `.txt`, `.srt`, or `.vtt` transcript file (recommended when available because speaker names like `Teacher:` / `Student:` are preserved), or `None` to auto-transcribe with OpenAI `whisper-1`.
- `OPTIONAL_TOPIC_BRIEF`: Short description of the intended lesson (e.g., `"Online chess class for intermediate players, focusing on tactics and strategy."`), or `None` to let `gpt-4o` auto-infer the topic from the opening minutes.
- `BLUR_FACES`: `True` (default) to blur detected faces in extracted keyframes before sending images to OpenAI, or `False` to disable.

### Run the Application
```powershell
.venv\Scripts\python.exe main.py
```
*(Or simply `python main.py` while `.venv` is activated.)*

### Outputs & Cleanup
- **Terminal Report**: Displays Final Tier, Weighted Score (`0–100`), 5-Dimension Breakdown table, Audio & Visual signal metrics, Timestamped Observations, Misleading Signals Flagged, Top Strengths, and Actionable Improvements.
- **JSON Export**: Saves the full structured output to `assessment_output.json`.
- **Automatic Cleanup**: All temporary downloaded videos, extracted MP3s, and audio chunks are stored in an ephemeral temp directory and guaranteed to be deleted in `finally` on exit or error (your original local video file is never modified or deleted).

---

## 2. Evaluation Criteria, Decision Logic & Tools Used

The final classification is reached in **three stages**, combining objective signal processing, multimodal LLM rubric scoring, and deterministic Python scoring/guardrails.

### Stage 1: Signal & Media Extraction (`extractor.py`)

| Signal / Step | What It Measures or Produces | Tool / Method Used |
|---|---|---|
| **Video Acquisition** | Resolves local files or downloads remote recordings into ephemeral temp storage | `pathlib.Path` (local / `file://`), `requests` (direct MP4/WebM & Google Drive confirmation-token download), `yt-dlp` (hosted videos & fallback) |
| **Audio Extraction** | Extracts mono, 16 kHz, 64 kbps MP3 audio | `ffmpeg` (`libmp3lame`) |
| **Timestamped Transcript** | Produces `[MM:SS] ...` lines; uses speaker prefixes if present in `.vtt`/`.srt`/`.txt` | **Provided file**: custom `.txt`/`.srt`/`.vtt` parser (`load_existing_transcript`)<br>**Auto-transcribe**: OpenAI `whisper-1` (`verbose_json`, segment timestamps); splits audio `> 24 MB` or `> 12 min` into 10-minute (`600s`) chunks via `ffmpeg`, skips silent chunks, trims `>5s` leading silence per chunk while shifting timestamps via `pydub`, and chains rolling `prompt` context |
| **Audio & Pacing Metrics** | Duration, word count, estimated WPM, silence %, RMS loudness variance, and silence intervals `>= 8.0s` | `pydub` + `numpy` (100 ms RMS windows; adaptive silence threshold `max(min(mean_dbfs - 14.0, -30.0), -52.0)`) |
| **Representative Keyframes** | `8–10` key visual moments (slides, whiteboard, transitions) resized to max width `768px` (JPEG base64), plus `visual_change_rate` (changes/min) | `opencv-python` (`cv2`): HSV 2D histograms (`cv2.calcHist`), Bhattacharyya distance (`cv2.HISTCMP_BHATTACHARYYA`, change threshold `>= 0.15`), temporally spaced peak selection |
| **Pre-Blur Camera, Lighting & Privacy** | Measures `face_visibility_rate_pct`, `mean_face_brightness`, `low_light_frames_count`, and `lighting_assessment` before blurring detected faces when `BLUR_FACES=True` | `opencv-python` Haar Cascade (`haarcascade_frontalface_default.xml`) + grayscale luma calculation + `cv2.GaussianBlur` |

### Stage 2: Multimodal Rubric Scoring (`evaluator.py` & `schemas.py`)

- **Tool / Method**: OpenAI `gpt-4o` (`temperature=0.2`) with **Structured Outputs** (`client.beta.chat.completions.parse` validated against the Pydantic v2 `ClassAssessment` schema).
- **Inputs Sent**: Topic instruction (`OPTIONAL_TOPIC_BRIEF` or auto-infer instruction), objective audio & visual metrics JSON, full timestamped transcript, and the `8–10` `[MM:SS]`-labeled keyframes.

#### The 5 Weighted Rubric Dimensions (each scored `1` to `5`)

| # | Dimension | Weight | Criteria Evaluated |
|---|---|---|---|
| 1 | **Student Engagement & Turn-Taking** | **30%** | Genuine one-to-one interaction, calling students individually by name, considering everyone in class (start & puzzle-solving), open-ended questions, and wait-time vs. one-way monologue |
| 2 | **Pedagogical Clarity & Topic Fit** | **25%** | Structured intro (including new-joiner self-introductions), clear explanation, topic-related videos/worked examples, comprehension checks, conclusion/recap, alignment to `OPTIONAL_TOPIC_BRIEF` (or inferred topic), and homework (`HWs`) assigned |
| 3 | **Audio & Delivery Pacing** | **20%** | Speech pacing, vocal clarity, energetic delivery, and absence of disruptive dead air or audio glitches (distinguishing explicit puzzle-solving think-time from technical/awkward silence) |
| 4 | **Visual & Screen Effectiveness** | **15%** | Lesson visuals (board/slides/videos, readability, screen-to-speech sync) **and** tutor camera presentation (camera ON, clean `8x8`/virtual background, face visibility & lighting via pre-blur metrics) |
| 5 | **Rapport & Child-Friendly Tone** | **10%** | Warmth, happy/pleasant child-friendly tone, energetic communication, welcoming new joiners, patience, specific praise, and encouraging handling of mistakes |

#### Anti-Misleading-Signal Checks & Qualitative Outputs
The evaluator is explicitly instructed not to trust naive metrics blindly:
- **High teacher WPM** does *not* equal engagement (often indicates a one-way lecture).
- **High RMS loudness variance / energy** can reflect background noise, mic bumps, or shouting rather than quality delivery.
- **High `visual_change_rate`** can reflect tab switching or technical fumbling rather than purposeful teaching.

Along with the 5 dimension scores (each with justification and `MM:SS` `key_timestamps`), `gpt-4o` outputs:
- `5–8` specific `TimestampedObservation` entries (`strength`, `issue`, or `misleading_signal`)
- `misleading_signals_flagged`
- `2–3` `top_strengths` and `2–3` `actionable_improvements`

### Stage 3: Deterministic Final Decision (`evaluator.py`)

The final tier is computed **deterministically in Python** (`calculate_tier_classification()`), never left to the LLM:

1. **Weighted Score (`0–100` scale)**:
   $$\text{Weighted Score} = \sum_{i=1}^{5} \left(\frac{\text{score}_i}{5.0} \times \text{weight}_i\right)$$
2. **Raw Tier Mapping**:
   - `85 – 100`: **Excellent**
   - `70 – 84`: **Good**
   - `50 – 69`: **Average**
   - `0 – 49`: **Poor**
3. **Dealbreaker Guardrail**:
   - If **Audio & Delivery Pacing == 1** **OR** **Student Engagement & Turn-Taking == 1**:
     - If `weighted_score < 55`, the final tier is forced to **`Poor`**.
     - If `weighted_score >= 55`, the final tier is capped at **`Average`** (even if the raw score would be `Good`).
     - Both `guardrail_triggered` and `override_reason` are recorded in the terminal report and `assessment_output.json`.
