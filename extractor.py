"""Local media downloading, audio/pacing extraction, transcription, and keyframe sampling."""

from __future__ import annotations

import base64
import math
import re
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlparse

import cv2
import numpy as np
import requests
import yt_dlp
from openai import OpenAI
from pydub import AudioSegment

import config

_GDRIVE_PATTERNS = (
    re.compile(r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)"),
    re.compile(r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]+)"),
    re.compile(r"drive\.google\.com/uc\?(?:.*&)?id=([a-zA-Z0-9_-]+)"),
)
_DIRECT_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mkv", ".mov", ".m4v", ".avi"}


@dataclass
class ExtractedKeyframe:
    """Representative video frame encoded for multimodal evaluation."""

    timestamp: str
    seconds: float
    scene_diff_score: float
    faces_detected: int
    faces_blurred: int
    frame_brightness: float
    face_brightness: Optional[float]
    jpeg_base64: str


@dataclass
class ExtractedSignals:
    """All local signals extracted from a class recording."""

    transcript_text: str
    transcript_source: str
    audio_metrics: dict[str, Any]
    visual_metrics: dict[str, Any]
    keyframes: list[ExtractedKeyframe]


def format_mm_ss(seconds: float) -> str:
    """Format non-negative seconds into `MM:SS`."""
    total_sec = max(0, int(round(seconds)))
    minutes, secs = divmod(total_sec, 60)
    return f"{minutes:02d}:{secs:02d}"


def _extract_gdrive_file_id(url: str) -> Optional[str]:
    for pattern in _GDRIVE_PATTERNS:
        match = pattern.search(url)
        if match:
            return match.group(1)
    return None


def _is_direct_video_url(url: str) -> bool:
    parsed = urlparse(url)
    suffix = Path(parsed.path).suffix.lower()
    return suffix in _DIRECT_VIDEO_EXTENSIONS


def _download_with_requests(url: str, dest_path: Path) -> Path:
    """Stream-download a direct media URL to `dest_path`."""
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ClassAnalyser/1.0)"}
    with requests.get(url, stream=True, timeout=60, headers=headers, allow_redirects=True) as resp:
        resp.raise_for_status()
        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/html" in content_type:
            raise RuntimeError(
                f"Expected video stream from URL but received HTML ({content_type})."
            )
        with open(dest_path, "wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)

    if not dest_path.exists() or dest_path.stat().st_size == 0:
        raise RuntimeError("Downloaded video file is empty.")
    return dest_path


def _download_gdrive_with_requests(file_id: str, dest_path: Path) -> Path:
    """Download a publicly shared Google Drive file, handling confirmation tokens."""
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ClassAnalyser/1.0)"}
    base_url = "https://drive.usercontent.google.com/download"
    params = {"id": file_id, "export": "download", "confirm": "t"}

    resp = session.get(base_url, params=params, stream=True, timeout=60, headers=headers)
    resp.raise_for_status()

    content_type = resp.headers.get("Content-Type", "").lower()
    if "text/html" in content_type:
        # Fallback to classic endpoint if usercontent returns a confirm page.
        classic_url = "https://drive.google.com/uc"
        resp = session.get(
            classic_url,
            params={"export": "download", "id": file_id},
            stream=True,
            timeout=60,
            headers=headers,
        )
        resp.raise_for_status()
        confirm_token = None
        for key, value in resp.cookies.items():
            if key.startswith("download_warning"):
                confirm_token = value
                break
        if confirm_token:
            resp = session.get(
                classic_url,
                params={"export": "download", "id": file_id, "confirm": confirm_token},
                stream=True,
                timeout=60,
                headers=headers,
            )
            resp.raise_for_status()

    if "text/html" in resp.headers.get("Content-Type", "").lower():
        raise RuntimeError(
            "Google Drive returned an HTML page instead of video data. "
            "Ensure the share link grants viewer access to 'Anyone with the link'."
        )

    with open(dest_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=1024 * 1024):
            if chunk:
                f.write(chunk)

    if not dest_path.exists() or dest_path.stat().st_size == 0:
        raise RuntimeError("Downloaded Google Drive video file is empty.")
    return dest_path


def _download_with_ytdlp(url: str, output_dir: Path) -> Path:
    """Download hosted video URLs via yt-dlp into `output_dir`."""
    outtmpl = str(output_dir / "source_video.%(ext)s")
    ydl_opts = {
        "outtmpl": outtmpl,
        "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        downloaded = Path(ydl.prepare_filename(info))
        if downloaded.exists() and downloaded.stat().st_size > 0:
            return downloaded

    candidates = [p for p in output_dir.glob("source_video.*") if p.is_file() and p.stat().st_size > 0]
    if not candidates:
        raise RuntimeError(f"yt-dlp completed without producing a video file for: {url}")
    return candidates[0]


def download_video(video_url: str, output_dir: Path) -> Path:
    """Resolve a local video file or download from direct URL, Google Drive, or yt-dlp."""
    local_path = config.resolve_local_video_path(video_url)
    if local_path is not None:
        resolved = local_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(
                f"Local video file not found: {local_path}. "
                "On Windows, use a raw string r\"...\" or forward slashes in config.py."
            )
        return resolved

    parsed = urlparse(video_url)
    ext = Path(parsed.path).suffix.lower()
    if ext not in _DIRECT_VIDEO_EXTENSIONS:
        ext = ".mp4"
    direct_dest = output_dir / f"source_video{ext}"

    gdrive_id = _extract_gdrive_file_id(video_url)
    if gdrive_id:
        try:
            return _download_gdrive_with_requests(gdrive_id, output_dir / "source_video.mp4")
        except Exception as gdrive_err:
            try:
                return _download_with_ytdlp(video_url, output_dir)
            except Exception as ytdlp_err:
                raise RuntimeError(
                    f"Failed to download Google Drive video.\n"
                    f"Direct Drive error: {gdrive_err}\n"
                    f"yt-dlp fallback error: {ytdlp_err}"
                ) from ytdlp_err

    if _is_direct_video_url(video_url):
        try:
            return _download_with_requests(video_url, direct_dest)
        except Exception as req_err:
            try:
                return _download_with_ytdlp(video_url, output_dir)
            except Exception as ytdlp_err:
                raise RuntimeError(
                    f"Failed to download direct video URL.\n"
                    f"requests error: {req_err}\n"
                    f"yt-dlp fallback error: {ytdlp_err}"
                ) from ytdlp_err

    try:
        return _download_with_ytdlp(video_url, output_dir)
    except Exception as ytdlp_err:
        try:
            return _download_with_requests(video_url, direct_dest)
        except Exception as req_err:
            raise RuntimeError(
                f"Failed to download video from {video_url}.\n"
                f"yt-dlp error: {ytdlp_err}\n"
                f"requests fallback error: {req_err}"
            ) from req_err


def extract_mono_audio(video_path: Path, audio_path: Path, ffmpeg_bin: str = "ffmpeg") -> Path:
    """Extract mono 16kHz MP3 audio from `video_path` using ffmpeg."""
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0 or not audio_path.exists() or audio_path.stat().st_size == 0:
        stderr_tail = (proc.stderr or "").strip()[-800:]
        raise RuntimeError(
            f"ffmpeg failed to extract mono 16kHz MP3 audio from `{video_path.name}`.\n"
            f"ffmpeg stderr:\n{stderr_tail}"
        )
    return audio_path


def _parse_subtitle_timestamp_to_seconds(ts: str) -> float:
    """Parse `HH:MM:SS,mmm`, `HH:MM:SS.mmm`, or `MM:SS.mmm` into seconds."""
    cleaned = ts.strip().replace(",", ".")
    parts = cleaned.split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return 0.0


def load_existing_transcript(transcript_path: Path) -> str:
    """Load `.txt`, `.srt`, or `.vtt` transcript and normalize cues to `[MM:SS] text`."""
    raw = transcript_path.read_text(encoding="utf-8", errors="replace").strip()
    suffix = transcript_path.suffix.lower()

    if suffix == ".txt":
        return raw

    lines: list[str] = []
    current_ts: Optional[str] = None
    cue_buffer: list[str] = []

    def _flush_cue() -> None:
        nonlocal current_ts, cue_buffer
        if cue_buffer:
            joined = " ".join(part.strip() for part in cue_buffer if part.strip())
            joined = re.sub(r"<[^>]+>", "", joined).strip()
            if joined:
                prefix = f"[{current_ts}] " if current_ts else ""
                lines.append(f"{prefix}{joined}")
        current_ts = None
        cue_buffer = []

    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            _flush_cue()
            continue
        if suffix == ".vtt" and (
            stripped.startswith("WEBVTT")
            or stripped.startswith("NOTE")
            or stripped.startswith("Kind:")
            or stripped.startswith("Language:")
        ):
            continue
        if stripped.isdigit() and not cue_buffer and current_ts is None:
            continue
        if "-->" in stripped:
            _flush_cue()
            start_token = stripped.split("-->", 1)[0].strip().split()[0]
            current_ts = format_mm_ss(_parse_subtitle_timestamp_to_seconds(start_token))
            continue
        cue_buffer.append(stripped)

    _flush_cue()
    return "\n".join(lines) if lines else raw


def _split_audio_chunks(
    audio_path: Path,
    chunks_dir: Path,
    chunk_duration_sec: int = config.WHISPER_CHUNK_DURATION_SECONDS,
    ffmpeg_bin: str = "ffmpeg",
) -> list[tuple[Path, float]]:
    """Split an MP3 into `chunk_duration_sec` segments and return `(path, start_offset_sec)`."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    pattern = chunks_dir / "chunk_%03d.mp3"
    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(audio_path),
        "-f",
        "segment",
        "-segment_time",
        str(chunk_duration_sec),
        "-c",
        "copy",
        str(pattern),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    chunk_paths = sorted(chunks_dir.glob("chunk_*.mp3"))
    if proc.returncode != 0 or not chunk_paths:
        stderr_tail = (proc.stderr or "").strip()[-800:]
        raise RuntimeError(
            f"ffmpeg failed to split audio into chunks.\nffmpeg stderr:\n{stderr_tail}"
        )

    result: list[tuple[Path, float]] = []
    cumulative_offset = 0.0
    for chunk_path in chunk_paths:
        seg = AudioSegment.from_file(chunk_path)
        duration_ms = len(seg)
        # Skip tiny trailing MP3 frame fragments (<150ms) because Whisper rejects <0.1s audio.
        if duration_ms >= 150:
            result.append((chunk_path, cumulative_offset))
        cumulative_offset += duration_ms / 1000.0
    return result


def _prepare_chunk_for_whisper(
    chunk_path: Path,
    offset_sec: float,
    work_dir: Path,
    chunk_index: int,
) -> Optional[tuple[Path, float]]:
    """Skip purely silent chunks and trim >5s of leading silence so Whisper decodes reliably."""
    seg = AudioSegment.from_file(chunk_path)
    if len(seg) < 150 or not math.isfinite(seg.dBFS):
        return None

    mono = seg.set_channels(1)
    samples = np.array(mono.get_array_of_samples(), dtype=np.float64)
    max_possible = float(1 << (8 * mono.sample_width - 1))
    normalized = samples / max_possible

    window_sec = 0.1
    window_samples = max(1, int(mono.frame_rate * window_sec))
    num_windows = len(normalized) // window_samples
    if num_windows == 0:
        return chunk_path, offset_sec

    trimmed_arr = normalized[: num_windows * window_samples].reshape(num_windows, window_samples)
    rms_windows = np.sqrt(np.mean(trimmed_arr ** 2, axis=1))
    dbfs_windows = 20.0 * np.log10(np.maximum(rms_windows, 1e-10))
    threshold_dbfs = max(min(mono.dBFS - 14.0, -30.0), -52.0)

    active_indices = np.where(dbfs_windows >= threshold_dbfs)[0]
    if len(active_indices) == 0:
        return None

    first_active_sec = float(active_indices[0]) * window_sec
    if first_active_sec <= 5.0:
        return chunk_path, offset_sec

    trim_sec = max(0.0, first_active_sec - 1.0)
    trim_ms = int(round(trim_sec * 1000.0))
    if len(seg) - trim_ms < 150:
        return None

    trimmed_path = work_dir / f"whisper_trimmed_{chunk_index:03d}.mp3"
    with open(trimmed_path, "wb") as trimmed_file:
        seg[trim_ms:].export(trimmed_file, format="mp3", bitrate="64k")
    return trimmed_path, offset_sec + trim_sec


def transcribe_audio_with_whisper(
    audio_path: Path,
    client: OpenAI,
    temp_dir: Path,
    ffmpeg_bin: str = "ffmpeg",
    topic_brief: Optional[str] = None,
    language: Optional[str] = config.OPTIONAL_TRANSCRIPTION_LANGUAGE,
) -> str:
    """Transcribe MP3 audio via OpenAI whisper-1 with `[MM:SS]` segment timestamps.

    Chunks recordings >24 MB or >12 minutes into 10-minute segments, trims >5s
    leading silence per chunk, and chains prompt context across chunks.
    """
    file_size = audio_path.stat().st_size
    audio_duration_sec = len(AudioSegment.from_file(audio_path)) / 1000.0
    chunks_dir = temp_dir / "audio_chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)

    if (
        file_size > config.WHISPER_MAX_FILE_BYTES
        or audio_duration_sec > config.WHISPER_ALWAYS_CHUNK_THRESHOLD_SECONDS
    ):
        chunks = _split_audio_chunks(
            audio_path=audio_path,
            chunks_dir=chunks_dir,
            chunk_duration_sec=config.WHISPER_CHUNK_DURATION_SECONDS,
            ffmpeg_bin=ffmpeg_bin,
        )
    else:
        chunks = [(audio_path, 0.0)]

    transcript_lines: list[str] = []
    rolling_prompt = (topic_brief or "").strip()[:200]

    for idx, (chunk_path, offset_sec) in enumerate(chunks):
        prepared = _prepare_chunk_for_whisper(chunk_path, offset_sec, chunks_dir, idx)
        if prepared is None:
            continue
        send_path, adjusted_offset = prepared

        create_kwargs: dict[str, Any] = {
            "model": config.OPENAI_TRANSCRIPTION_MODEL,
            "response_format": "verbose_json",
            "timestamp_granularities": ["segment"],
        }
        if language:
            create_kwargs["language"] = language
        if rolling_prompt:
            create_kwargs["prompt"] = rolling_prompt

        with open(send_path, "rb") as audio_file:
            response = client.audio.transcriptions.create(
                file=audio_file,
                **create_kwargs,
            )

        segments = getattr(response, "segments", None)
        if segments is None and isinstance(response, dict):
            segments = response.get("segments")

        chunk_texts: list[str] = []
        if segments:
            for seg in segments:
                start = seg["start"] if isinstance(seg, dict) else getattr(seg, "start", 0.0)
                text = seg["text"] if isinstance(seg, dict) else getattr(seg, "text", "")
                cleaned_text = (text or "").strip()
                if cleaned_text:
                    ts = format_mm_ss(float(start) + adjusted_offset)
                    transcript_lines.append(f"[{ts}] {cleaned_text}")
                    chunk_texts.append(cleaned_text)
        else:
            fallback_text = getattr(response, "text", "") or (
                response.get("text", "") if isinstance(response, dict) else ""
            )
            if fallback_text.strip():
                cleaned_fb = fallback_text.strip()
                transcript_lines.append(f"[{format_mm_ss(adjusted_offset)}] {cleaned_fb}")
                chunk_texts.append(cleaned_fb)

        if chunk_texts:
            rolling_prompt = " ".join(chunk_texts)[-220:]

    return "\n".join(transcript_lines)


def _count_transcript_words(transcript_text: str) -> int:
    """Count spoken words while excluding `[MM:SS]` timestamp markers."""
    without_ts = re.sub(r"\[\d{2,3}:\d{2}\]", " ", transcript_text)
    return len(re.findall(r"\b[\w']+\b", without_ts))


def compute_audio_metrics(
    audio_path: Path,
    transcript_text: str,
    dead_air_min_seconds: float = config.DEAD_AIR_MIN_SECONDS,
) -> dict[str, Any]:
    """Compute duration, WPM, long silences (>8s), silence %, and RMS loudness variance."""
    audio = AudioSegment.from_file(audio_path)
    total_duration_seconds = len(audio) / 1000.0
    word_count = _count_transcript_words(transcript_text)
    speaking_rate_wpm = (
        round(word_count / (total_duration_seconds / 60.0), 1)
        if total_duration_seconds > 0
        else 0.0
    )

    if len(audio) == 0:
        return {
            "total_duration_seconds": 0.0,
            "total_duration_formatted": "00:00",
            "word_count": word_count,
            "speaking_rate_wpm": 0.0,
            "long_silences_count": 0,
            "long_silences_timestamps": [],
            "total_silence_percentage": 0.0,
            "rms_loudness_variance": 0.0,
            "rms_dbfs_mean": -math.inf,
        }

    mono_audio = audio.set_channels(1)
    samples = np.array(mono_audio.get_array_of_samples(), dtype=np.float64)
    max_possible = float(1 << (8 * mono_audio.sample_width - 1))
    normalized = samples / max_possible

    # Analyze in 100ms windows for fast, accurate silence and RMS variance metrics.
    window_sec = 0.1
    window_samples = max(1, int(mono_audio.frame_rate * window_sec))
    num_windows = len(normalized) // window_samples
    if num_windows == 0:
        rms_windows = np.array([float(np.sqrt(np.mean(normalized ** 2)))])
    else:
        trimmed = normalized[: num_windows * window_samples].reshape(num_windows, window_samples)
        rms_windows = np.sqrt(np.mean(trimmed ** 2, axis=1))

    eps = 1e-10
    dbfs_windows = 20.0 * np.log10(np.maximum(rms_windows, eps))

    mean_dbfs = mono_audio.dBFS if np.isfinite(mono_audio.dBFS) else -60.0
    silence_threshold_dbfs = max(min(mean_dbfs - 14.0, -30.0), -52.0)
    silent_mask = dbfs_windows < silence_threshold_dbfs

    total_silence_percentage = round(float(np.mean(silent_mask) * 100.0), 2)
    rms_loudness_variance = round(float(np.var(rms_windows)), 6)

    # Identify contiguous silent stretches longer than `dead_air_min_seconds`.
    long_silences: list[str] = []
    min_silent_windows = int(math.ceil(dead_air_min_seconds / window_sec))
    run_start: Optional[int] = None
    for idx, is_silent in enumerate(silent_mask):
        if is_silent and run_start is None:
            run_start = idx
        elif not is_silent and run_start is not None:
            run_len = idx - run_start
            if run_len >= min_silent_windows:
                start_sec = run_start * window_sec
                end_sec = idx * window_sec
                dur_sec = end_sec - start_sec
                long_silences.append(
                    f"{format_mm_ss(start_sec)}-{format_mm_ss(end_sec)} ({dur_sec:.1f}s)"
                )
            run_start = None
    if run_start is not None:
        run_len = len(silent_mask) - run_start
        if run_len >= min_silent_windows:
            start_sec = run_start * window_sec
            end_sec = len(silent_mask) * window_sec
            dur_sec = end_sec - start_sec
            long_silences.append(
                f"{format_mm_ss(start_sec)}-{format_mm_ss(end_sec)} ({dur_sec:.1f}s)"
            )

    return {
        "total_duration_seconds": round(total_duration_seconds, 2),
        "total_duration_formatted": format_mm_ss(total_duration_seconds),
        "word_count": word_count,
        "speaking_rate_wpm": speaking_rate_wpm,
        "long_silences_count": len(long_silences),
        "long_silences_timestamps": long_silences,
        "total_silence_percentage": total_silence_percentage,
        "rms_loudness_variance": rms_loudness_variance,
        "rms_dbfs_mean": round(float(mean_dbfs), 2) if np.isfinite(mean_dbfs) else None,
    }


def _resize_to_max_width(frame: np.ndarray, max_width: int = config.KEYFRAME_MAX_WIDTH) -> np.ndarray:
    height, width = frame.shape[:2]
    if width <= max_width:
        return frame
    scale = max_width / float(width)
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(frame, (max_width, new_height), interpolation=cv2.INTER_AREA)


def _analyze_and_optionally_blur_faces(
    frame: np.ndarray,
    cascade: Optional[cv2.CascadeClassifier],
    blur_faces: bool,
) -> tuple[np.ndarray, int, int, float, Optional[float]]:
    """Measure pre-blur frame/face brightness and optionally blur detected faces."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    frame_brightness = round(float(np.mean(gray)), 1)

    if cascade is None:
        return frame, 0, 0, frame_brightness, None

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(18, 18),
    )
    if len(faces) == 0:
        return frame, 0, 0, frame_brightness, None

    face_lumas = []
    for (x, y, w, h) in faces:
        roi_gray = gray[y : y + h, x : x + w]
        if roi_gray.size > 0:
            face_lumas.append(float(np.mean(roi_gray)))
    face_brightness = round(float(np.mean(face_lumas)), 1) if face_lumas else None
    detected_count = int(len(faces))

    if not blur_faces:
        return frame, detected_count, 0, frame_brightness, face_brightness

    anonymized = frame.copy()
    frame_h, frame_w = anonymized.shape[:2]
    for (x, y, w, h) in faces:
        pad_x = int(w * 0.15)
        pad_y = int(h * 0.15)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(frame_w, x + w + pad_x)
        y2 = min(frame_h, y + h + pad_y)
        roi = anonymized[y1:y2, x1:x2]
        if roi.size == 0:
            continue
        ksize_w = max(23, (w // 2) | 1)
        ksize_h = max(23, (h // 2) | 1)
        anonymized[y1:y2, x1:x2] = cv2.GaussianBlur(roi, (ksize_w, ksize_h), 30)
    return anonymized, detected_count, detected_count, frame_brightness, face_brightness


def _compute_hsv_histogram(frame: np.ndarray) -> np.ndarray:
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0, beta=1, norm_type=cv2.NORM_MINMAX)
    return hist


def extract_visual_keyframes(
    video_path: Path,
    blur_faces: bool = config.BLUR_FACES,
    min_frames: int = config.TARGET_KEYFRAME_COUNT_MIN,
    max_frames: int = config.TARGET_KEYFRAME_COUNT_MAX,
) -> tuple[list[ExtractedKeyframe], dict[str, Any]]:
    """Sample 8-10 representative keyframes via histogram scene-change detection."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open video file: {video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0 or math.isnan(fps):
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_sec = total_frames / fps if total_frames > 0 else 0.0

        # Sample roughly 250-400 candidate frames across the video.
        if total_frames > 0:
            step_frames = max(1, total_frames // 300)
        else:
            step_frames = max(1, int(round(fps * 2.0)))

        candidates: list[tuple[int, float, float, np.ndarray]] = []
        prev_hist: Optional[np.ndarray] = None
        frame_idx = 0

        while True:
            ret = cap.grab()
            if not ret:
                break
            if frame_idx % step_frames == 0:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    hist = _compute_hsv_histogram(frame)
                    if prev_hist is None:
                        diff = 0.0
                    else:
                        diff = float(
                            cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)
                        )
                    timestamp_sec = frame_idx / fps
                    candidates.append((frame_idx, timestamp_sec, diff, frame))
                    prev_hist = hist
            frame_idx += 1

        if not candidates:
            raise RuntimeError(f"No readable video frames found in: {video_path}")

        if duration_sec <= 0:
            duration_sec = candidates[-1][1]

        diffs = np.array([c[2] for c in candidates], dtype=np.float64)
        # Count transitions exceeding a meaningful visual change threshold.
        scene_change_threshold = 0.15
        scene_changes = int(np.sum(diffs >= scene_change_threshold))
        duration_minutes = max(duration_sec / 60.0, 1e-6)
        visual_change_rate = round(scene_changes / duration_minutes, 2)
        mean_visual_diff = round(float(np.mean(diffs)), 4)

        target_count = min(max_frames, max(min_frames, 9))
        target_count = min(target_count, len(candidates))

        # Select scene-change peaks with minimum temporal spacing so frames cover the lesson.
        min_gap_sec = max(1.0, duration_sec / (target_count * 1.4)) if duration_sec > 0 else 0.0
        selected_indices: list[int] = []

        # Sort candidate indices by descending histogram difference.
        ranked = sorted(range(len(candidates)), key=lambda i: candidates[i][2], reverse=True)
        for idx in ranked:
            if len(selected_indices) >= target_count:
                break
            ts = candidates[idx][1]
            if all(abs(ts - candidates[s][1]) >= min_gap_sec for s in selected_indices):
                selected_indices.append(idx)

        # Backfill with evenly spaced candidates if video is largely static.
        if len(selected_indices) < target_count:
            even_positions = np.linspace(0, len(candidates) - 1, num=target_count, dtype=int)
            for pos in even_positions:
                pos_int = int(pos)
                if pos_int not in selected_indices:
                    selected_indices.append(pos_int)
                if len(selected_indices) >= target_count:
                    break

        selected_indices = sorted(selected_indices[:target_count])

        face_cascade: Optional[cv2.CascadeClassifier] = None
        if hasattr(cv2, "CascadeClassifier"):
            cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            loaded_cascade = cv2.CascadeClassifier(cascade_path)
            if not loaded_cascade.empty():
                face_cascade = loaded_cascade

        keyframes: list[ExtractedKeyframe] = []
        total_faces_blurred = 0
        frames_with_visible_face = 0
        low_light_frames_count = 0
        frame_brightness_values: list[float] = []
        face_brightness_values: list[float] = []

        for idx in selected_indices:
            _, ts_sec, diff_score, raw_frame = candidates[idx]
            # Detect faces at up to 1280px width first so small webcam thumbnails are caught,
            # then downscale to max width 768px for API upload.
            detect_frame = _resize_to_max_width(raw_frame, 1280)
            processed, detected_count, blurred_count, frame_luma, face_luma = (
                _analyze_and_optionally_blur_faces(detect_frame, face_cascade, blur_faces)
            )
            resized = _resize_to_max_width(processed, config.KEYFRAME_MAX_WIDTH)

            total_faces_blurred += blurred_count
            frame_brightness_values.append(frame_luma)
            if detected_count > 0:
                frames_with_visible_face += 1
            if face_luma is not None:
                face_brightness_values.append(face_luma)
                if face_luma < 75.0:
                    low_light_frames_count += 1
            elif frame_luma < 55.0:
                low_light_frames_count += 1

            ok, encoded = cv2.imencode(
                ".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            )
            if not ok:
                continue
            b64_str = base64.b64encode(encoded.tobytes()).decode("utf-8")
            keyframes.append(
                ExtractedKeyframe(
                    timestamp=format_mm_ss(ts_sec),
                    seconds=round(ts_sec, 2),
                    scene_diff_score=round(diff_score, 4),
                    faces_detected=detected_count,
                    faces_blurred=blurred_count,
                    frame_brightness=frame_luma,
                    face_brightness=face_luma,
                    jpeg_base64=b64_str,
                )
            )

        num_frames = len(keyframes)
        face_visibility_rate_pct = (
            round((frames_with_visible_face / num_frames) * 100.0, 1)
            if num_frames > 0
            else 0.0
        )
        mean_frame_brightness = (
            round(float(np.mean(frame_brightness_values)), 1)
            if frame_brightness_values
            else 0.0
        )
        mean_face_brightness = (
            round(float(np.mean(face_brightness_values)), 1)
            if face_brightness_values
            else None
        )
        if frames_with_visible_face == 0:
            lighting_assessment = "no_face_detected"
        elif (mean_face_brightness is not None and mean_face_brightness < 80.0) or (
            num_frames > 0 and low_light_frames_count >= max(1, num_frames // 2)
        ):
            lighting_assessment = "low_light"
        else:
            lighting_assessment = "adequate"

        visual_metrics = {
            "keyframes_extracted": num_frames,
            "visual_change_rate": visual_change_rate,
            "scene_changes_detected": scene_changes,
            "mean_histogram_diff": mean_visual_diff,
            "blur_faces_enabled": blur_faces,
            "total_faces_blurred": total_faces_blurred,
            "frames_with_visible_face": frames_with_visible_face,
            "face_visibility_rate_pct": face_visibility_rate_pct,
            "mean_frame_brightness": mean_frame_brightness,
            "mean_face_brightness": mean_face_brightness,
            "low_light_frames_count": low_light_frames_count,
            "lighting_assessment": lighting_assessment,
        }
        return keyframes, visual_metrics
    finally:
        cap.release()


def extract_all_signals(
    video_url: str,
    openai_api_key: str,
    optional_transcript_path: Optional[Path] = None,
    optional_topic_brief: Optional[str] = None,
    blur_faces: bool = config.BLUR_FACES,
    ffmpeg_bin: str = "ffmpeg",
    work_dir: Optional[Path] = None,
    status_callback: Optional[Callable[[str], None]] = None,
) -> ExtractedSignals:
    """Download video, extract audio & metrics, transcribe (if needed), and sample keyframes."""

    def _notify(msg: str) -> None:
        if status_callback:
            status_callback(msg)

    def _run_in_dir(root_dir: Path) -> ExtractedSignals:
        local_candidate = config.resolve_local_video_path(video_url)
        if local_candidate is not None:
            _notify(f"Using local video file ({local_candidate.name})...")
        else:
            _notify("Downloading video recording...")
        video_path = download_video(video_url, root_dir)

        _notify("Extracting mono 16kHz MP3 audio via ffmpeg...")
        audio_path = extract_mono_audio(
            video_path=video_path,
            audio_path=root_dir / "extracted_audio.mp3",
            ffmpeg_bin=ffmpeg_bin,
        )

        if optional_transcript_path is not None:
            _notify(f"Loading provided transcript ({optional_transcript_path.name})...")
            transcript_text = load_existing_transcript(optional_transcript_path)
            transcript_source = str(optional_transcript_path)
        else:
            _notify("Transcribing audio with OpenAI whisper-1...")
            client = OpenAI(api_key=openai_api_key)
            transcript_text = transcribe_audio_with_whisper(
                audio_path=audio_path,
                client=client,
                temp_dir=root_dir,
                ffmpeg_bin=ffmpeg_bin,
                topic_brief=optional_topic_brief,
            )
            transcript_source = f"openai:{config.OPENAI_TRANSCRIPTION_MODEL}"

        _notify("Computing audio & pacing metrics...")
        audio_metrics = compute_audio_metrics(audio_path, transcript_text)

        _notify("Sampling representative visual keyframes (scene-change detection)...")
        keyframes, visual_metrics = extract_visual_keyframes(
            video_path=video_path,
            blur_faces=blur_faces,
        )

        return ExtractedSignals(
            transcript_text=transcript_text,
            transcript_source=transcript_source,
            audio_metrics=audio_metrics,
            visual_metrics=visual_metrics,
            keyframes=keyframes,
        )

    if work_dir is not None:
        return _run_in_dir(work_dir)

    with tempfile.TemporaryDirectory(prefix="class_analyser_") as tmp_dir:
        return _run_in_dir(Path(tmp_dir))
