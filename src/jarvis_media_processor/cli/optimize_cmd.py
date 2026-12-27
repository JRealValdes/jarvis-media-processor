"""``jmp optimize`` command."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Annotated

import typer

from jarvis_media_processor.audio import FFmpegNotFoundError
from jarvis_media_processor.config import get_settings
from jarvis_media_processor.media import MediaFileNotFoundError
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.output import (
    OptimizeProfile,
    OptimizeProgress,
    OptimizeSpecError,
    OutputPathError,
    assess_optimize_potential,
    format_optimize_progress_line,
    optimize_mkv,
)
from jarvis_media_processor.output.live_progress import LiveProgressPrinter


def optimize_command(
    source: Annotated[Path, typer.Argument(help="Input media path (never modified).")],
    output: Annotated[
        Path,
        typer.Option("--output", "-o", help="Output MKV path (must not overwrite input)."),
    ],
    profile: Annotated[
        OptimizeProfile,
        typer.Option(
            "--profile",
            "-p",
            help=(
                "Quality/size profile: archive (HEVC CRF~18, default), "
                "balanced (HEVC CRF~21), compact (HEVC CRF~26 + maxrate, WEB-DL-like), "
                "audio-slim (video copy + audio re-encode), remux (stream copy + drop)."
            ),
        ),
    ] = OptimizeProfile.ARCHIVE,
    keep_audio: Annotated[
        str | None,
        typer.Option(
            "--keep-audio",
            help=(
                "Comma-separated audio language tags to keep (e.g. spa,eng). "
                "Omit to keep all audio streams."
            ),
        ),
    ] = None,
    keep_subs: Annotated[
        str | None,
        typer.Option(
            "--keep-subs",
            help=(
                "Comma-separated subtitle language tags to keep (e.g. spa,eng). "
                "Omit to keep all subtitle streams."
            ),
        ),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option(
            "--dry-run",
            help="Print the FFmpeg command and exit without writing output.",
        ),
    ] = False,
    no_progress: Annotated[
        bool,
        typer.Option(
            "--no-progress",
            help="Disable the live percent / ETA progress line.",
        ),
    ] = False,
) -> None:
    """Remux or re-encode a multi-track MKV to reduce size while keeping soft tracks."""
    settings = get_settings()
    digest = hashlib.sha1(str(Path(output).resolve()).encode("utf-8")).hexdigest()[:12]
    sidecar_dir = Path(settings.work_dir) / "progress" / "optimize" / digest
    printer = LiveProgressPrinter(
        sys.stderr,
        sidecar_json=sidecar_dir / "progress.json",
        sidecar_log=sidecar_dir / "progress.log",
        enabled=not no_progress,
    )

    def _on_progress(progress: OptimizeProgress) -> None:
        line = format_optimize_progress_line(progress)
        printer.emit(
            line,
            {
                "kind": "optimize",
                "output": str(Path(output)),
                "percent": progress.percent,
                "out_time_seconds": progress.out_time_seconds,
                "total_seconds": progress.total_seconds,
                "speed": progress.speed,
                "eta_seconds": progress.eta_seconds,
                "line": line,
            },
            force=progress.percent >= 100.0,
        )

    if not dry_run:
        printer.start_heartbeat()
    try:
        result = optimize_mkv(
            source,
            output,
            profile=profile,
            keep_audio=keep_audio,
            keep_subs=keep_subs,
            settings=settings,
            dry_run=dry_run,
            on_progress=None if dry_run else _on_progress,
        )
    except (
        MediaFileNotFoundError,
        OutputPathError,
        OptimizeSpecError,
        FFmpegNotFoundError,
        ValueError,
        RuntimeError,
    ) as exc:
        printer.close()
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    printer.close()
    if dry_run:
        assert isinstance(result, list)
        typer.echo(" ".join(result))
        return

    typer.echo(str(result))


def optimize_assess_command(
    source: Annotated[Path, typer.Argument(help="Input media path to assess.")],
    profile: Annotated[
        OptimizeProfile,
        typer.Option(
            "--profile",
            "-p",
            help=(
                "Assess against this optimize target: archive (default, near-transparent) "
                "or compact (WEB-DL-like size)."
            ),
        ),
    ] = OptimizeProfile.ARCHIVE,
) -> None:
    """Estimate if optimize is likely worthwhile before encoding."""
    settings = get_settings()
    try:
        if not source.is_file():
            raise MediaFileNotFoundError(f"Media file not found: {source}")
        info = inspect_media(source, settings=settings)
        assessment = assess_optimize_potential(
            source,
            info,
            size_threshold_bytes=settings.optimize_size_threshold_bytes,
            skip_efficient_max_bitrate_bps=settings.optimize_skip_efficient_max_bitrate_bps,
            profile=profile,
        )
    except (MediaFileNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    bitrate = (
        f"{assessment.video_bitrate_bps} bps"
        if assessment.video_bitrate_bps is not None
        else "unknown"
    )
    bpppf = (
        f"{assessment.bits_per_pixel_frame:.4f}"
        if assessment.bits_per_pixel_frame is not None
        else "unknown"
    )
    typer.echo(f"Profile: {assessment.profile}")
    typer.echo(f"Potential: {assessment.level.value.upper()} ({assessment.score}/100)")
    typer.echo(f"Recommend optimize: {'yes' if assessment.recommend_optimize else 'no'}")
    typer.echo(
        "Estimated reduction: "
        f"{assessment.estimated_reduction_min_percent}%–"
        f"{assessment.estimated_reduction_max_percent}%"
    )
    typer.echo(f"Video codec: {assessment.video_codec or 'unknown'}")
    typer.echo(f"Estimated video bitrate: {bitrate}")
    typer.echo(f"Bits/pixel/frame: {bpppf}")
    typer.echo(f"Reason: {assessment.reason}")
