"""``jmp audit`` command: post-mux sync check on a grafted file."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from jarvis_media_processor.audio import FFmpegNotFoundError
from jarvis_media_processor.config import get_settings
from jarvis_media_processor.media import MediaFileNotFoundError
from jarvis_media_processor.report.sync_audit import audit_grafted_media, write_sync_audit
from jarvis_media_processor.report.sync_correct import correct_grafted_media


def audit_command(
    media: Annotated[
        Path,
        typer.Argument(help="Grafted media with base reference + grafted audio."),
    ],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Write sync_audit.json here."),
    ] = None,
    base_language: Annotated[
        str | None,
        typer.Option("--base-audio-language", help="Base reference language tag."),
    ] = "eng",
    graft_language: Annotated[
        str | None,
        typer.Option("--graft-language", help="Grafted audio language tag."),
    ] = "spa",
    base_stream: Annotated[
        int | None,
        typer.Option("--base-audio-stream", help="0-based base audio stream."),
    ] = None,
    graft_stream: Annotated[
        int | None,
        typer.Option("--graft-stream", help="0-based grafted audio stream."),
    ] = None,
    correct: Annotated[
        bool,
        typer.Option(
            "--correct",
            help="If the audit fails on a smooth residual, warp the graft, remux, and re-audit.",
        ),
    ] = False,
) -> None:
    """Measure grafted-vs-base residual lag on an existing file.

    Without ``--correct`` this is a gate only. With ``--correct``, a failed
    audit on a smooth residual rewrites the grafted track and audits again.
    """
    settings = get_settings()
    dest_media = media
    try:
        result = audit_grafted_media(
            media,
            settings=settings,
            base_language=base_language,
            graft_language=graft_language,
            base_stream=base_stream,
            graft_stream=graft_stream,
        )
        if correct and result.status == "fail":
            correction = correct_grafted_media(
                media,
                settings=settings,
                base_language=base_language,
                graft_language=graft_language,
                base_stream=base_stream,
                graft_stream=graft_stream,
                output_path=media,
                audit=result,
            )
            if correction.applied:
                typer.echo(f"corrected: {correction.reason}")
                result = correction.audit
                dest_media = correction.output_path
            else:
                typer.echo(f"correction skipped: {correction.reason}")
    except MediaFileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except (FFmpegNotFoundError, ValueError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    dest = output or dest_media.with_name(dest_media.stem + ".sync_audit.json")
    write_sync_audit(result, dest)
    typer.echo(result.summary_line())
    for finding in result.findings:
        typer.echo(f"  {finding.severity}: {finding.message}")
    typer.echo(f"wrote {dest}")
    if result.status == "fail":
        raise typer.Exit(code=1)
    if result.status == "review":
        raise typer.Exit(code=2)
