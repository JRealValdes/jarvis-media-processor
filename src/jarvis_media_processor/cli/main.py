"""CLI entry point for Jarvis Media Processor (``jmp``)."""

from __future__ import annotations

import logging
from typing import Annotated

import typer

from jarvis_media_processor import __version__
from jarvis_media_processor.cli.align_cmd import align_command
from jarvis_media_processor.cli.analyze_audio_cmd import analyze_audio_command
from jarvis_media_processor.cli.audit_cmd import audit_command
from jarvis_media_processor.cli.batch_cmd import batch_app
from jarvis_media_processor.cli.fine_warp_cmd import fine_warp_command
from jarvis_media_processor.cli.fixtures_cmd import fixtures_app
from jarvis_media_processor.cli.inspect_cmd import inspect_command
from jarvis_media_processor.cli.job_cmd import job_app
from jarvis_media_processor.cli.match_visual_cmd import match_visual_command
from jarvis_media_processor.cli.mux_cmd import mux_command
from jarvis_media_processor.cli.nightly_cmd import nightly_app
from jarvis_media_processor.cli.optimize_cmd import optimize_assess_command, optimize_command
from jarvis_media_processor.cli.reconstruct_cmd import reconstruct_command
from jarvis_media_processor.cli.regression_cmd import regression_app
from jarvis_media_processor.cli.schedule_cmd import schedule_app
from jarvis_media_processor.cli.subtitle_cmd import subtitle_app
from jarvis_media_processor.config import get_settings
from jarvis_media_processor.logging_config import configure_logging

app = typer.Typer(
    name="jmp",
    help=(
        "Jarvis Media Processor — graft donor audio onto a base media timeline. "
        "Base keeps video and synced audio; donor provides the audio track to add."
    ),
    no_args_is_help=True,
)
app.command("inspect")(inspect_command)
app.command("analyze-audio")(analyze_audio_command)
app.command("match-visual")(match_visual_command)
app.command("align")(align_command)
app.command("reconstruct")(reconstruct_command)
app.command("fine-warp")(fine_warp_command)
app.command("mux")(mux_command)
app.command("audit")(audit_command)
app.command("optimize")(optimize_command)
app.command("optimize-assess")(optimize_assess_command)
app.add_typer(job_app, name="job")
app.add_typer(batch_app, name="batch")
app.add_typer(schedule_app, name="schedule")
app.add_typer(nightly_app, name="nightly")
app.add_typer(fixtures_app, name="fixtures")
app.add_typer(regression_app, name="regression")
app.add_typer(subtitle_app, name="subtitle")

logger = logging.getLogger(__name__)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(__version__)
        raise typer.Exit()


@app.callback()
def global_options(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version",
            "-V",
            help="Show version and exit.",
            callback=_version_callback,
            is_eager=True,
        ),
    ] = None,
    log_level: Annotated[
        str | None,
        typer.Option(
            "--log-level",
            help="Override JMP_LOG_LEVEL for this invocation.",
        ),
    ] = None,
) -> None:
    """Global options applied before any subcommand."""
    settings = get_settings()
    configure_logging(log_level or settings.log_level)
    logger.debug("jmp %s starting", __version__)


@app.command("version")
def version_cmd() -> None:
    """Print the package version."""
    typer.echo(__version__)


def main() -> None:
    """Console-script entry point."""
    app()


if __name__ == "__main__":
    main()
