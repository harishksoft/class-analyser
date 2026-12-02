"""Multimodal GPT-4o rubric evaluation and deterministic tier classification."""

from __future__ import annotations

import json
from typing import Literal, Optional

from openai import OpenAI

import config
from extractor import ExtractedSignals
from schemas import (
    RUBRIC_DIMENSIONS,
    ClassAssessment,
    TierClassification,
)

TierName = Literal["Poor", "Average", "Good", "Excellent"]

_TIER_ORDER: dict[TierName, int] = {
    "Poor": 0,
    "Average": 1,
    "Good": 2,
    "Excellent": 3,
}

_SYSTEM_PROMPT = """\
You are an expert evaluator of live online children's classes. You will receive:
1. Objective audio & pacing metrics (duration, estimated WPM, >8s silence counts & timestamps, silence percentage, RMS loudness variance).
2. Objective visual & camera metrics (`visual_change_rate`, scene changes detected, keyframe count, pre-blur `face_visibility_rate_pct`, `mean_face_brightness`, `low_light_frames_count`, and `lighting_assessment`).
3. A timestamped transcript (`[MM:SS] ...`).
4. Representative visual keyframes (JPEG images labeled with their `[MM:SS]` timestamp and pre-blur brightness/face counts; faces may be blurred for child privacy).
5. Optionally, an intended topic brief (`OPTIONAL_TOPIC_BRIEF`).

Your task is to return a rigorous, evidence-based `ClassAssessment` following the exact 5 rubric dimensions below (each scored 1 to 5):

1. "Student Engagement & Turn-Taking" (Weight: 30%)
   - Evaluate genuine one-to-one interaction, calling on students individually by name, considering *every* student in the class (both during opening check-ins and during puzzle-solving/guided practice), open-ended questions, and wait-time vs. a one-way teacher monologue.
2. "Pedagogical Clarity & Topic Fit" (Weight: 25%)
   - Evaluate logical lesson flow: proper introduction (including giving new joiners time for self-introduction rather than jumping abruptly into revision), clear explanation, topic-related videos/worked examples, comprehension checks, conclusion/recap, alignment to `OPTIONAL_TOPIC_BRIEF` (or auto-inferred topic), and whether homework (`HWs`) was assigned or shared before ending.
3. "Audio & Delivery Pacing" (Weight: 20%)
   - Evaluate speech pacing, vocal clarity, energetic delivery, and absence of disruptive dead air or audio glitches.
   - CRITICAL THINK-TIME RULE: Distinguish intentional student think-time (e.g., when the instructor explicitly asks students to think or solve a puzzle for 30-120 seconds before resuming discussion) from disruptive dead air / technical silence. Do NOT score `Audio & Delivery Pacing` as `1` solely because of structured puzzle-solving think-time.
4. "Visual & Screen Effectiveness" (Weight: 15%)
   - Evaluate both:
     (a) Lesson visuals: helpfulness of board/slides/videos, readability, and screen-to-speech sync vs. static screen or technical fumbling.
     (b) Tutor camera presentation: whether the tutor's camera stays ON while teaching, whether a clean/branded virtual background (e.g. academy `8x8` background) is kept without visual glitches, and whether the tutor's face is visible and well-lit (use both the keyframes and the objective pre-blur `face_visibility_rate_pct` / `lighting_assessment` / `mean_face_brightness` metrics).
5. "Rapport & Child-Friendly Tone" (Weight: 10%)
   - Evaluate warmth, happy/pleasant child-friendly tone, energetic communication, welcoming new joiners, patience, specific praise, and encouraging handling of student hesitation or mistakes.

CRITICAL — WATCH OUT FOR MISLEADING SIGNALS:
- High teacher word count or fast WPM does NOT equal student engagement; it often indicates a one-way lecture with no turn-taking.
- High audio energy or RMS loudness variance can be caused by background noise, microphone clipping/bumps, or chaotic shouting rather than clear, engaging delivery.
- Rapid screen changes (`visual_change_rate`) can indicate tab switching, screen-sharing glitches, or technical fumbling rather than purposeful visual instruction.
- Long `>8s` silences preceded by explicit prompts to "think" or "solve" are intentional puzzle think-time, not necessarily dead air—verify against the transcript.

OUTPUT RULES:
- Return all 5 dimensions using the exact dimension names above, each with an integer score (1-5), concise evidence-based justification, and `MM:SS` key_timestamps.
- Every `timestamp` and `key_timestamps` entry MUST be a single `MM:SS` point-in-time string (e.g., `"01:41"`), NOT a range like `"00:00-01:41"`. If referencing an interval, use its start timestamp `"MM:SS"` and mention the range in the text.
- Provide 5 to 8 `observations` with concrete `MM:SS` timestamps, category (`strength`, `issue`, or `misleading_signal`), and specific details (no generic praise like "great job").
- List any detected misleading signals in `misleading_signals_flagged`.
- Provide 2 to 3 `top_strengths` and 2 to 3 `actionable_improvements`.
"""


def _score_to_raw_tier(weighted_score: float) -> TierName:
    """Map deterministic 0-100 weighted score to Poor/Average/Good/Excellent."""
    if weighted_score >= 85.0:
        return "Excellent"
    if weighted_score >= 70.0:
        return "Good"
    if weighted_score >= 50.0:
        return "Average"
    return "Poor"


def calculate_tier_classification(assessment: ClassAssessment) -> TierClassification:
    """Deterministically compute weighted score (0-100), tier, and dealbreaker overrides."""
    weights_map = {name: weight for name, weight in RUBRIC_DIMENSIONS}
    scores_by_name = {dim.name: dim.score for dim in assessment.dimensions}

    weighted_score = sum(
        (scores_by_name[name] / 5.0) * weight for name, weight in RUBRIC_DIMENSIONS
    )
    weighted_score = round(weighted_score, 2)
    raw_tier = _score_to_raw_tier(weighted_score)

    dealbreakers: list[str] = []
    if scores_by_name["Audio & Delivery Pacing"] == 1:
        dealbreakers.append("Audio & Delivery Pacing scored 1/5")
    if scores_by_name["Student Engagement & Turn-Taking"] == 1:
        dealbreakers.append("Student Engagement & Turn-Taking scored 1/5")

    guardrail_triggered = False
    override_reason: Optional[str] = None
    final_tier: TierName = raw_tier

    if dealbreakers:
        guardrail_triggered = True
        cap_tier: TierName = "Poor" if weighted_score < 55.0 else "Average"
        if _TIER_ORDER[raw_tier] > _TIER_ORDER[cap_tier] or cap_tier == "Poor":
            final_tier = cap_tier
        reason_prefix = "; ".join(dealbreakers)
        if final_tier != raw_tier:
            override_reason = (
                f"Dealbreaker guardrail applied ({reason_prefix}): "
                f"tier downgraded from {raw_tier} to {final_tier} "
                f"(weighted score {weighted_score:.2f})."
            )
        else:
            override_reason = (
                f"Dealbreaker guardrail triggered ({reason_prefix}): "
                f"tier capped at {final_tier} (weighted score {weighted_score:.2f})."
            )

    return TierClassification(
        weighted_score=weighted_score,
        raw_tier=raw_tier,
        final_tier=final_tier,
        guardrail_triggered=guardrail_triggered,
        override_reason=override_reason,
        dimension_weights=weights_map,
    )


def _build_user_content(
    signals: ExtractedSignals,
    optional_topic_brief: Optional[str],
) -> list[dict]:
    """Assemble multimodal user message blocks (metrics + transcript + labeled keyframes)."""
    if optional_topic_brief and optional_topic_brief.strip():
        topic_instruction = (
            f"INTENDED TOPIC BRIEF (provided by user): {optional_topic_brief.strip()}\n"
            "Evaluate Pedagogical Clarity & Topic Fit directly against this intended topic."
        )
    else:
        topic_instruction = (
            "INTENDED TOPIC BRIEF: None provided.\n"
            "Auto-infer the intended lesson topic from the first few minutes of the "
            "transcript, state it in `inferred_topic`, and evaluate topic alignment against it."
        )

    header_text = (
        f"{topic_instruction}\n\n"
        f"OBJECTIVE AUDIO & PACING METRICS:\n"
        f"{json.dumps(signals.audio_metrics, indent=2)}\n\n"
        f"OBJECTIVE VISUAL METRICS:\n"
        f"{json.dumps(signals.visual_metrics, indent=2)}\n\n"
        f"TRANSCRIPT (source: {signals.transcript_source}):\n"
        f"{signals.transcript_text}\n\n"
        f"EXTRACTED KEYFRAMES ({len(signals.keyframes)} representative frames below):"
    )

    content_blocks: list[dict] = [{"type": "text", "text": header_text}]
    for kf in signals.keyframes:
        content_blocks.append(
            {
                "type": "text",
                "text": (
                    f"Keyframe at [{kf.timestamp}] "
                    f"(scene_diff_score={kf.scene_diff_score}, "
                    f"faces_detected={kf.faces_detected}, "
                    f"faces_blurred={kf.faces_blurred}, "
                    f"frame_brightness={kf.frame_brightness}, "
                    f"face_brightness={kf.face_brightness}):"
                ),
            }
        )
        content_blocks.append(
            {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{kf.jpeg_base64}",
                    "detail": "auto",
                },
            }
        )
    return content_blocks


def evaluate_class(
    signals: ExtractedSignals,
    openai_api_key: str,
    optional_topic_brief: Optional[str] = None,
) -> tuple[ClassAssessment, TierClassification]:
    """Run gpt-4o structured evaluation and deterministic tier classification."""
    client = OpenAI(api_key=openai_api_key)
    user_content = _build_user_content(signals, optional_topic_brief)

    completion = client.beta.chat.completions.parse(
        model=config.OPENAI_EVALUATION_MODEL,
        temperature=0.2,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        response_format=ClassAssessment,
    )

    message = completion.choices[0].message
    if getattr(message, "refusal", None):
        raise RuntimeError(f"OpenAI refused the evaluation request: {message.refusal}")
    if message.parsed is None:
        raise RuntimeError(
            "OpenAI returned an empty parsed assessment. Check model output and schema."
        )

    assessment: ClassAssessment = message.parsed
    classification = calculate_tier_classification(assessment)
    return assessment, classification
