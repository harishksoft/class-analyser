"""CLI entry point for the Children's Online Class Quality Analyser."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

import config
from evaluator import evaluate_class
from extractor import extract_all_signals
from schemas import RUBRIC_DIMENSIONS, FinalAssessmentReport

console = Console()

_TIER_STYLE = {
    "Excellent": "bold green",
    "Good": "bold cyan",
    "Average": "bold yellow",
    "Poor": "bold red",
}

_CATEGORY_STYLE = {
    "strength": "green",
    "issue": "red",
    "misleading_signal": "yellow",
}


def render_terminal_report(report: FinalAssessmentReport) -> None:
    """Print a clean, readable terminal report with Rich tables and panels."""
    cls = report.classification
    assessment = report.assessment
    tier_style = _TIER_STYLE.get(cls.final_tier, "bold white")

    summary_lines = [
        f"[bold]Final Tier:[/bold] [{tier_style}]{cls.final_tier}[/{tier_style}]",
        f"[bold]Weighted Score:[/bold] {cls.weighted_score:.2f} / 100.00 (Raw Tier: {cls.raw_tier})",
        f"[bold]Inferred Topic:[/bold] {assessment.inferred_topic}",
        f"[bold]Topic Alignment:[/bold] {assessment.topic_alignment_notes}",
    ]
    if cls.guardrail_triggered and cls.override_reason:
        summary_lines.append(
            f"[bold yellow]Guardrail Override:[/bold yellow] {cls.override_reason}"
        )

    console.print()
    console.print(
        Panel(
            "\n".join(summary_lines),
            title="Class Quality Assessment",
            border_style="bright_blue",
        )
    )

    # 5-Dimension Breakdown Table
    dim_table = Table(
        title="5-Dimension Rubric Breakdown",
        box=box.ROUNDED,
        show_lines=True,
    )
    dim_table.add_column("Dimension", style="bold", no_wrap=False)
    dim_table.add_column("Weight", justify="right")
    dim_table.add_column("Score", justify="center")
    dim_table.add_column("Weighted Pts", justify="right")
    dim_table.add_column("Key Timestamps", justify="center")
    dim_table.add_column("Justification", no_wrap=False)

    weights = dict(RUBRIC_DIMENSIONS)
    for dim in assessment.dimensions:
        weight = weights[dim.name]
        pts = (dim.score / 5.0) * weight
        timestamps = ", ".join(dim.key_timestamps) if dim.key_timestamps else "-"
        dim_table.add_row(
            dim.name,
            f"{weight:.0f}%",
            f"{dim.score}/5",
            f"{pts:.1f}/{weight:.0f}",
            timestamps,
            dim.justification,
        )
    console.print(dim_table)

    # Objective Signal Summary
    audio = report.audio_metrics
    visual = report.visual_metrics
    console.print(
        Panel(
            (
                f"[bold]Duration:[/bold] {audio.get('total_duration_formatted', 'N/A')}  |  "
                f"[bold]Est. WPM:[/bold] {audio.get('speaking_rate_wpm', 'N/A')}  |  "
                f"[bold]Dead Air (>8s):[/bold] {audio.get('long_silences_count', 0)}  |  "
                f"[bold]Silence %:[/bold] {audio.get('total_silence_percentage', 'N/A')}%\n"
                f"[bold]RMS Variance:[/bold] {audio.get('rms_loudness_variance', 'N/A')}  |  "
                f"[bold]Keyframes:[/bold] {visual.get('keyframes_extracted', 0)}  |  "
                f"[bold]Visual Change Rate:[/bold] {visual.get('visual_change_rate', 'N/A')} /min\n"
                f"[bold]Face Visibility:[/bold] {visual.get('face_visibility_rate_pct', 'N/A')}%  |  "
                f"[bold]Lighting:[/bold] {visual.get('lighting_assessment', 'N/A')} "
                f"(face={visual.get('mean_face_brightness', 'N/A')})  |  "
                f"[bold]Faces Blurred:[/bold] {visual.get('total_faces_blurred', 0)}"
            ),
            title="Extracted Audio & Visual Signals",
            border_style="dim",
        )
    )

    # Timestamped Observations
    obs_table = Table(
        title="Timestamped Observations",
        box=box.ROUNDED,
        show_lines=True,
    )
    obs_table.add_column("Time", justify="center", style="bold cyan", no_wrap=True)
    obs_table.add_column("Category", justify="center", no_wrap=True)
    obs_table.add_column("Observation", no_wrap=False)
    for obs in assessment.observations:
        cat_style = _CATEGORY_STYLE.get(obs.category, "white")
        obs_table.add_row(
            obs.timestamp,
            f"[{cat_style}]{obs.category}[/{cat_style}]",
            obs.observation,
        )
    console.print(obs_table)

    # Misleading Signals Flagged
    if assessment.misleading_signals_flagged:
        flagged_text = "\n".join(
            f"- {item}" for item in assessment.misleading_signals_flagged
        )
    else:
        flagged_text = "None flagged."
    console.print(
        Panel(
            flagged_text,
            title="Misleading Signals Flagged",
            border_style="yellow",
        )
    )

    # Top Strengths & Actionable Improvements
    strengths_text = "\n".join(f"- {s}" for s in assessment.top_strengths)
    improvements_text = "\n".join(
        f"{idx}. {item}"
        for idx, item in enumerate(assessment.actionable_improvements, start=1)
    )
    console.print(
        Panel(strengths_text, title="Top Strengths", border_style="green")
    )
    console.print(
        Panel(
            improvements_text,
            title="Actionable Improvements",
            border_style="magenta",
        )
    )


def run() -> int:
    """Validate prerequisites, run extraction + evaluation with guaranteed cleanup."""
    try:
        api_key = config.load_openai_api_key()
        ffmpeg_bin = config.validate_ffmpeg_installed()
        video_url = config.validate_video_url(config.VIDEO_URL)
        transcript_path = config.validate_optional_transcript_path(
            config.OPTIONAL_TRANSCRIPT_PATH
        )
    except config.ConfigurationError as exc:
        console.print(Panel(str(exc), title="Configuration Error", border_style="red"))
        return 1

    temp_dir = Path(tempfile.mkdtemp(prefix="class_analyser_"))
    try:
        with console.status("[bold cyan]Starting analysis...[/bold cyan]") as status:
            signals = extract_all_signals(
                video_url=video_url,
                openai_api_key=api_key,
                optional_transcript_path=transcript_path,
                optional_topic_brief=config.OPTIONAL_TOPIC_BRIEF,
                blur_faces=config.BLUR_FACES,
                ffmpeg_bin=ffmpeg_bin,
                work_dir=temp_dir,
                status_callback=lambda msg: status.update(f"[bold cyan]{msg}[/bold cyan]"),
            )

            status.update("[bold cyan]Evaluating multimodal signals with gpt-4o...[/bold cyan]")
            assessment, classification = evaluate_class(
                signals=signals,
                openai_api_key=api_key,
                optional_topic_brief=config.OPTIONAL_TOPIC_BRIEF,
            )

        report = FinalAssessmentReport(
            video_url=video_url,
            optional_topic_brief=config.OPTIONAL_TOPIC_BRIEF,
            transcript_source=signals.transcript_source,
            blur_faces_enabled=config.BLUR_FACES,
            audio_metrics=signals.audio_metrics,
            visual_metrics=signals.visual_metrics,
            classification=classification,
            assessment=assessment,
        )

        config.OUTPUT_JSON_PATH.write_text(
            report.model_dump_json(indent=2),
            encoding="utf-8",
        )

        render_terminal_report(report)
        console.print(
            f"\n[bold green]Saved structured output to:[/bold green] "
            f"{config.OUTPUT_JSON_PATH.resolve()}\n"
        )
        return 0
    except Exception as exc:
        console.print(
            Panel(
                f"{type(exc).__name__}: {exc}",
                title="Analysis Failed",
                border_style="red",
            )
        )
        return 1
    finally:
        # Guarantee deletion of all temporary video, audio, and frame files.
        shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(run())
