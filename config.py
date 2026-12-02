"""Configuration settings and runtime environment validation for Class Analyser.

Edit the top-level input variables below before running `python main.py`.
Secrets (such as OPENAI_API_KEY) must be supplied via environment variables or a `.env` file.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

# =============================================================================
# User-Editable Run Configuration
# =============================================================================

# URL or local file path to the class recording.
# Supports:
# - Local video paths (use a raw string `r"D:\path\to\video.mp4"` or forward slashes `"D:/path/to/video.mp4"`)
# - Direct MP4/WebM URLs
# - Google Drive share links or hosted video URLs supported by yt-dlp / requests
VIDEO_URL: str = r"D:\class-analyser\input\weak\B482 Intermediate Part  - 2026-09-02.mp4"

# Optional path to an existing .txt, .srt, or .vtt transcript file.
# Set to None to automatically extract audio and transcribe with Whisper.
OPTIONAL_TRANSCRIPT_PATH: Optional[str] = r"D:\class-analyser\input\weak\B482 Intermediate -transcript-1.1.vtt"

# Optional short description of what the class is intended to teach
# (e.g., "Grade 4 Fractions"). Set to None to auto-infer from the transcript.
OPTIONAL_TOPIC_BRIEF: Optional[str] = "Online chess class for intermediate players."

# Blur detected faces in extracted keyframes for child privacy before sending
# images to the OpenAI API.
BLUR_FACES: bool = True

# Optional ISO-639-1 language hint for Whisper (e.g., "en", "ml") or None for
# automatic language detection.
OPTIONAL_TRANSCRIPTION_LANGUAGE: Optional[str] = None

# =============================================================================
# Internal / Model & Extraction Defaults
# =============================================================================

OPENAI_TRANSCRIPTION_MODEL: str = "whisper-1"
OPENAI_EVALUATION_MODEL: str = "gpt-4o"

# Whisper file size limit is 25 MB; chunk above 24 MB or >12 minutes into
# 10-minute segments so long silences / accents do not degrade decoding.
WHISPER_MAX_FILE_BYTES: int = 24 * 1024 * 1024
WHISPER_ALWAYS_CHUNK_THRESHOLD_SECONDS: int = 12 * 60
WHISPER_CHUNK_DURATION_SECONDS: int = 10 * 60

# Keyframe extraction settings.
TARGET_KEYFRAME_COUNT_MIN: int = 8
TARGET_KEYFRAME_COUNT_MAX: int = 10
KEYFRAME_MAX_WIDTH: int = 768

# Audio silence threshold and duration for dead-air detection.
DEAD_AIR_MIN_SECONDS: float = 8.0

OUTPUT_JSON_PATH: Path = Path("assessment_output.json")

class ConfigurationError(RuntimeError):
    """Raised when required environment variables or system binaries are missing."""

def load_openai_api_key() -> str:
    """Load and validate OPENAI_API_KEY from the environment / .env file."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if not api_key or api_key == "your_key_here":
        raise ConfigurationError(
            "OPENAI_API_KEY is missing or unset.\n"
            "Create a `.env` file (see `.env.example`) or export OPENAI_API_KEY "
            "in your shell before running `python main.py`."
        )
    return api_key

def validate_ffmpeg_installed() -> str:
    """Ensure `ffmpeg` is available on PATH and return its executable path."""
    ffmpeg_path = shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise ConfigurationError(
            "`ffmpeg` was not found on your system PATH.\n"
            "Install ffmpeg first (e.g. `winget install Gyan.FFmpeg` on Windows, "
            "`brew install ffmpeg` on macOS, or `sudo apt install ffmpeg` on Linux) "
            "and restart your terminal."
        )
    return ffmpeg_path

_CONTROL_CHAR_TO_ESCAPE = {
    "\x07": "\\a",
    "\x08": "\\b",
    "\x0c": "\\f",
    "\n": "\\n",
    "\r": "\\r",
    "\t": "\\t",
    "\x0b": "\\v",
}

def resolve_local_video_path(source: str) -> Optional[Path]:
    """Return a resolved local Path if `source` points to a local file or `file://` URI, else None."""
    cleaned = (source or "").strip().strip('"').strip("'")
    if not cleaned:
        return None

    lowered = cleaned.lower()
    if lowered.startswith(("http://", "https://")):
        return None

    if lowered.startswith("file://"):
        from urllib.parse import unquote, urlparse

        parsed = urlparse(cleaned)
        raw_path = unquote(parsed.path)
        # Strip leading slash on Windows drive paths like `/D:/...`
        if len(raw_path) >= 3 and raw_path[0] == "/" and raw_path[2] == ":":
            raw_path = raw_path[1:]
        return Path(raw_path).expanduser()

    # Recover accidentally unescaped Windows paths like "\average" -> "\x07verage".
    if any(ch in cleaned for ch in _CONTROL_CHAR_TO_ESCAPE):
        recovered = "".join(_CONTROL_CHAR_TO_ESCAPE.get(ch, ch) for ch in cleaned)
        recovered_path = Path(recovered).expanduser()
        if recovered_path.exists():
            return recovered_path

    return Path(cleaned).expanduser()

def validate_video_url(video_url: str = VIDEO_URL) -> str:
    """Validate that a non-placeholder VIDEO_URL or existing local file path is configured."""
    cleaned = (video_url or "").strip()
    if not cleaned or "example.com/path/to/class_recording.mp4" in cleaned:
        raise ConfigurationError(
            "VIDEO_URL is not configured in `config.py`.\n"
            "Edit `VIDEO_URL` in `config.py` to point to a local video file "
            "(e.g., `r\"D:\\path\\to\\video.mp4\"`) or a remote video URL."
        )

    local_path = resolve_local_video_path(cleaned)
    if local_path is not None:
        resolved = local_path.resolve()
        if not resolved.is_file():
            raise ConfigurationError(
                f"Local video file not found: {local_path}\n"
                "Tip: On Windows, use a raw string `r\"D:\\folder\\video.mp4\"` "
                "or forward slashes `\"D:/folder/video.mp4\"` in `config.py`."
            )
        return str(resolved)

    return cleaned

def validate_optional_transcript_path(
    transcript_path: Optional[str] = OPTIONAL_TRANSCRIPT_PATH,
) -> Optional[Path]:
    """Validate OPTIONAL_TRANSCRIPT_PATH if provided and check its extension."""
    if transcript_path is None:
        return None
    path = Path(transcript_path).expanduser()
    if not path.is_file():
        raise ConfigurationError(
            f"OPTIONAL_TRANSCRIPT_PATH does not exist or is not a file: {path}"
        )
    if path.suffix.lower() not in {".txt", ".srt", ".vtt"}:
        raise ConfigurationError(
            f"Unsupported transcript format `{path.suffix}`. "
            "Supported formats: .txt, .srt, .vtt."
        )
    return path
