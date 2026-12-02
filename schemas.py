"""Pydantic v2 schemas for structured class quality assessment and reporting."""

from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

MM_SS_PATTERN = re.compile(r"^\d{2,3}:\d{2}$")

RUBRIC_DIMENSIONS: tuple[tuple[str, float], ...] = (
    ("Student Engagement & Turn-Taking", 30.0),
    ("Pedagogical Clarity & Topic Fit", 25.0),
    ("Audio & Delivery Pacing", 20.0),
    ("Visual & Screen Effectiveness", 15.0),
    ("Rapport & Child-Friendly Tone", 10.0),
)

DimensionName = Literal[
    "Student Engagement & Turn-Taking",
    "Pedagogical Clarity & Topic Fit",
    "Audio & Delivery Pacing",
    "Visual & Screen Effectiveness",
    "Rapport & Child-Friendly Tone",
]


_TIMESTAMP_TOKEN_RE = re.compile(r"(\d{1,3}:\d{2}(?::\d{2})?)")


def normalize_mm_ss(value: str) -> str:
    """Normalize timestamp strings (including ranges like `00:00-01:41`) to `MM:SS`."""
    cleaned = value.strip().strip("[]()")
    # If the model supplies a range (`00:00-01:41`) or annotated note (`00:00 (10.0s)`),
    # extract the starting timestamp token first.
    match = _TIMESTAMP_TOKEN_RE.search(cleaned)
    token = match.group(1) if match else cleaned
    parts = token.split(":")
    if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
        minutes = int(parts[0])
        seconds = int(parts[1])
        if 0 <= seconds < 60:
            return f"{minutes:02d}:{seconds:02d}"
    if len(parts) == 3 and all(p.isdigit() for p in parts):
        hours, minutes, seconds = int(parts[0]), int(parts[1]), int(parts[2])
        if 0 <= seconds < 60:
            total_minutes = hours * 60 + minutes
            return f"{total_minutes:02d}:{seconds:02d}"
    raise ValueError(f"Timestamp must be formatted as MM:SS, got: {value!r}")


class DimensionScore(BaseModel):
    """Score and evidence-backed justification for one rubric dimension."""

    name: DimensionName = Field(
        description="Exact rubric dimension name."
    )
    score: int = Field(
        description="Integer score from 1 (very poor) to 5 (exemplary)."
    )
    justification: str = Field(
        description=(
            "Concise, evidence-based reasoning citing concrete transcript or "
            "audio/visual details."
        )
    )
    key_timestamps: list[str] = Field(
        default_factory=list,
        description="Key MM:SS timestamps supporting this score.",
    )

    @field_validator("score")
    @classmethod
    def validate_score_range(cls, value: int) -> int:
        if not 1 <= value <= 5:
            raise ValueError(f"Dimension score must be between 1 and 5, got {value}.")
        return value

    @field_validator("key_timestamps")
    @classmethod
    def validate_timestamps(cls, values: list[str]) -> list[str]:
        return [normalize_mm_ss(v) for v in values]


class TimestampedObservation(BaseModel):
    """A concrete, timestamped observation from the class recording."""

    timestamp: str = Field(
        description="Timestamp in MM:SS format where the event occurs."
    )
    category: Literal["strength", "issue", "misleading_signal"] = Field(
        description="Observation type: strength, issue, or misleading_signal."
    )
    observation: str = Field(
        description=(
            "Specific, concrete detail observed in audio, transcript, or screen "
            "(avoid generic praise)."
        )
    )

    @field_validator("timestamp")
    @classmethod
    def validate_timestamp(cls, value: str) -> str:
        return normalize_mm_ss(value)


class ClassAssessment(BaseModel):
    """Structured multimodal evaluation returned by gpt-4o."""

    inferred_topic: str = Field(
        description=(
            "Intended lesson topic inferred from the opening minutes or confirmed "
            "from OPTIONAL_TOPIC_BRIEF."
        )
    )
    topic_alignment_notes: str = Field(
        description=(
            "Assessment of how well the class stays aligned to the intended topic."
        )
    )
    dimensions: list[DimensionScore] = Field(
        description="Exactly 5 DimensionScore items covering all 5 rubric dimensions."
    )
    observations: list[TimestampedObservation] = Field(
        description="5 to 8 concrete, timestamped observations across the recording."
    )
    misleading_signals_flagged: list[str] = Field(
        default_factory=list,
        description=(
            "Potential false positives or misleading signals detected (e.g., high "
            "teacher WPM masking monologue, loud background noise, tech fumbling)."
        ),
    )
    top_strengths: list[str] = Field(
        description="2 to 3 concrete, evidence-backed strengths."
    )
    actionable_improvements: list[str] = Field(
        description="2 to 3 specific, actionable improvements for the instructor."
    )

    @field_validator("dimensions")
    @classmethod
    def validate_five_dimensions(
        cls, value: list[DimensionScore]
    ) -> list[DimensionScore]:
        if len(value) != 5:
            raise ValueError(f"Expected exactly 5 dimensions, got {len(value)}.")
        expected = {name for name, _ in RUBRIC_DIMENSIONS}
        actual = {dim.name for dim in value}
        if actual != expected:
            missing = sorted(expected - actual)
            extra = sorted(actual - expected)
            raise ValueError(
                f"Dimensions must match the 5 rubric dimensions exactly. "
                f"Missing: {missing}, Extra: {extra}"
            )
        return value

    @field_validator("observations")
    @classmethod
    def validate_observations_count(
        cls, value: list[TimestampedObservation]
    ) -> list[TimestampedObservation]:
        if not 5 <= len(value) <= 8:
            raise ValueError(
                f"Expected 5 to 8 observations, got {len(value)}."
            )
        return value

    @field_validator("top_strengths")
    @classmethod
    def validate_top_strengths_count(cls, value: list[str]) -> list[str]:
        if not 2 <= len(value) <= 3:
            raise ValueError(
                f"Expected 2 to 3 top_strengths, got {len(value)}."
            )
        return value

    @field_validator("actionable_improvements")
    @classmethod
    def validate_improvements_count(cls, value: list[str]) -> list[str]:
        if not 2 <= len(value) <= 3:
            raise ValueError(
                f"Expected 2 to 3 actionable_improvements, got {len(value)}."
            )
        return value


class TierClassification(BaseModel):
    """Deterministic weighted score, final tier, and guardrail audit info."""

    weighted_score: float = Field(
        description="Deterministic weighted score on a 0-100 scale."
    )
    raw_tier: Literal["Poor", "Average", "Good", "Excellent"]
    final_tier: Literal["Poor", "Average", "Good", "Excellent"]
    guardrail_triggered: bool = False
    override_reason: Optional[str] = None
    dimension_weights: dict[str, float]


class FinalAssessmentReport(BaseModel):
    """Complete output persisted to assessment_output.json."""

    video_url: str
    optional_topic_brief: Optional[str]
    transcript_source: str
    blur_faces_enabled: bool
    audio_metrics: dict
    visual_metrics: dict
    classification: TierClassification
    assessment: ClassAssessment
