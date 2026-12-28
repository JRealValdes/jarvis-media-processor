"""``jmp job`` subcommands: submit, status, list, cancel."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer

from jarvis_media_processor.config import get_settings
from jarvis_media_processor.jobs.models import JobProgress
from jarvis_media_processor.jobs.pipeline import cli_fine_warp_request
from jarvis_media_processor.jobs.progress import format_job_progress_lines
from jarvis_media_processor.jobs.service import (
    cancel_job,
    get_job,
    list_jobs,
    submit_and_run,
)
from jarvis_media_processor.jobs.store import JobStoreError
from jarvis_media_processor.output.live_progress import LiveProgressPrinter

job_app = typer.Typer(
    name="job",
    help="Standalone graft jobs (submit / status / list / cancel).",
    no_args_is_help=True,
)


@job_app.command("submit")
def job_submit(
    base: Annotated[Path, typer.Argument(help="Base media path.")],
    donor: Annotated[Path, typer.Argument(help="Donor media path.")],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output MKV path (must not overwrite inputs)."),
    ],
    no_video: Annotated[
        bool,
        typer.Option("--no-video", help="Skip visual matching during align."),
    ] = False,
    force_head_tail_lock: Annotated[
        bool,
        typer.Option(
            "--force-head-tail-lock",
            help=(
                "Force the head/tail (start/end) lock recipe even when strategy-0 "
                "would fall back. Experimental listen check."
            ),
        ),
    ] = False,
    auto_linear_lock: Annotated[
        bool,
        typer.Option(
            "--auto-linear-lock",
            help=(
                "Find the activity-coincidence line automatically and place "
                "head/tail locks on it. Skips appearance-based lock search."
            ),
        ),
    ] = False,
    head_lock_base: Annotated[
        float | None,
        typer.Option(
            "--head-lock-base",
            help="User head lock time on the base timeline (seconds).",
        ),
    ] = None,
    head_lock_donor: Annotated[
        float | None,
        typer.Option(
            "--head-lock-donor",
            help="User head lock time on the donor timeline (seconds).",
        ),
    ] = None,
    tail_lock_base: Annotated[
        float | None,
        typer.Option(
            "--tail-lock-base",
            help="User tail lock time on the base timeline (seconds).",
        ),
    ] = None,
    tail_lock_donor: Annotated[
        float | None,
        typer.Option(
            "--tail-lock-donor",
            help="User tail lock time on the donor timeline (seconds).",
        ),
    ] = None,
    lock_by_shot_cut: Annotated[
        bool,
        typer.Option(
            "--lock-by-shot-cut",
            help=(
                "Treat each named lock second as a shot cut. If that window has "
                "exactly one detected cut, trust its timestamp; do not compare "
                "appearance across versions."
            ),
        ),
    ] = False,
    lock_shot_window: Annotated[
        float,
        typer.Option(
            "--lock-shot-window",
            help=(
                "Shot-cut search window in seconds from the named lock second. "
                "Use 1 normally, or 2 when the cut is doubtful."
            ),
        ),
    ] = 1.0,
    skip_fine_warp: Annotated[
        bool,
        typer.Option("--skip-fine-warp", help="Mux reconstructed WAV without fine-warp."),
    ] = False,
    force_fine_warp: Annotated[
        bool,
        typer.Option(
            "--fine-warp",
            help=(
                "Run fine-warp even after a head/tail lock. "
                "Head/tail jobs skip fine-warp by default."
            ),
        ),
    ] = False,
    no_optimize: Annotated[
        bool,
        typer.Option(
            "--no-optimize",
            help=(
                "Disable post-mux optimize even when the output exceeds the size "
                "threshold (overrides JMP_JOBS_OPTIMIZE_AFTER_MUX)."
            ),
        ),
    ] = False,
    idempotency_key: Annotated[
        str | None,
        typer.Option(
            "--idempotency-key",
            help="Reuse an in-flight or succeeded job with this key.",
        ),
    ] = None,
    no_auto_idempotency: Annotated[
        bool,
        typer.Option(
            "--no-auto-idempotency",
            help="Do not derive an idempotency key from paths/options.",
        ),
    ] = False,
    cleanup: Annotated[
        bool,
        typer.Option(
            "--cleanup",
            help="Delete bulky workspace media after success.",
        ),
    ] = False,
    no_progress: Annotated[
        bool,
        typer.Option(
            "--no-progress",
            help="Disable the live graft progress summary on stderr.",
        ),
    ] = False,
    donor_language: Annotated[
        str,
        typer.Option("--donor-language", help="Mux language tag for grafted track."),
    ] = "spa",
    donor_title: Annotated[
        str,
        typer.Option("--donor-title", help="Track title for donor audio."),
    ] = "Spanish (reconstructed)",
    base_audio_language: Annotated[
        str | None,
        typer.Option(
            "--base-audio-language",
            help="Base audio language for match / fine-warp / gap fill (e.g. eng).",
        ),
    ] = None,
    base_audio_stream: Annotated[
        int | None,
        typer.Option(
            "--base-audio-stream",
            help="Base 0-based audio stream index (overrides --base-audio-language).",
        ),
    ] = None,
    donor_match_language: Annotated[
        str | None,
        typer.Option(
            "--donor-match-language",
            help="Donor audio language used for alignment match (e.g. eng).",
        ),
    ] = None,
    donor_match_stream: Annotated[
        int | None,
        typer.Option(
            "--donor-match-stream",
            help="Donor 0-based match stream index (overrides --donor-match-language).",
        ),
    ] = None,
    donor_audio_language: Annotated[
        str | None,
        typer.Option(
            "--donor-audio-language",
            help="Donor audio language to reconstruct/graft (e.g. spa).",
        ),
    ] = None,
    donor_audio_stream: Annotated[
        int | None,
        typer.Option(
            "--donor-audio-stream",
            help="Donor 0-based graft stream index (overrides --donor-audio-language).",
        ),
    ] = None,
) -> None:
    """Submit a graft job and run it in-process (status persisted on disk)."""
    settings = get_settings()
    printer = LiveProgressPrinter(sys.stderr, enabled=not no_progress)

    def _on_progress(progress: JobProgress) -> None:
        lines = format_job_progress_lines(progress)
        text = lines[0] if printer.tty else "\n".join(lines)
        printer.emit(
            text,
            progress.model_dump(mode="json"),
            force=progress.percent >= 100.0 or progress.stage in {"done", ""},
        )

    printer.start_heartbeat()
    try:
        record = submit_and_run(
            base,
            donor,
            output,
            use_video=not no_video,
            force_head_tail_lock=force_head_tail_lock,
            auto_linear_lock=auto_linear_lock,
            head_lock_base=head_lock_base,
            head_lock_donor=head_lock_donor,
            tail_lock_base=tail_lock_base,
            tail_lock_donor=tail_lock_donor,
            lock_by_shot_cut=lock_by_shot_cut,
            lock_shot_window=lock_shot_window,
            fine_warp=cli_fine_warp_request(
                skip_fine_warp=skip_fine_warp,
                force_fine_warp=force_fine_warp,
            ),
            optimize_after_mux=False if no_optimize else None,
            donor_language=donor_language,
            donor_title=donor_title,
            base_audio_language=base_audio_language,
            base_audio_stream=base_audio_stream,
            donor_match_language=donor_match_language,
            donor_match_stream=donor_match_stream,
            donor_audio_language=donor_audio_language,
            donor_audio_stream=donor_audio_stream,
            idempotency_key=idempotency_key,
            auto_idempotency=not no_auto_idempotency,
            cleanup_workspace_on_success=cleanup or None,
            settings=settings,
            on_progress=_on_progress,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        printer.close()
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    printer.close()
    typer.echo(record.model_dump_json(indent=2))
    if record.state.value == "failed":
        raise typer.Exit(code=1)


@job_app.command("status")
def job_status(
    job_id: Annotated[str, typer.Argument(help="Job id (UUID).")],
) -> None:
    """Print persisted job status JSON."""
    try:
        record = get_job(job_id)
    except JobStoreError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(record.model_dump_json(indent=2))


@job_app.command("list")
def job_list() -> None:
    """List jobs under JMP_WORK_DIR/jobs (newest first)."""
    jobs = list_jobs()
    if not jobs:
        typer.echo("[]")
        return
    summary = [
        {
            "id": j.id,
            "state": j.state.value,
            "progress": j.progress.model_dump(),
            "output": str(j.params.output_path),
            "updated_at": j.updated_at.isoformat(),
        }
        for j in jobs
    ]
    import json

    typer.echo(json.dumps(summary, indent=2))


@job_app.command("cancel")
def job_cancel(
    job_id: Annotated[str, typer.Argument(help="Job id (UUID).")],
) -> None:
    """Request cancel (immediate if pending; cooperative if running)."""
    try:
        record = cancel_job(job_id)
    except JobStoreError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(record.model_dump_json(indent=2))
