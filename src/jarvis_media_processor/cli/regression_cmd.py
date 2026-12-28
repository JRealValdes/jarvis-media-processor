"""``jmp regression`` commands — pack / list title skeletons."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Annotated

import typer

from jarvis_media_processor.regression.pack import pack_align_workspace
from jarvis_media_processor.regression.replay import regression_fixtures_root

logger = logging.getLogger(__name__)

regression_app = typer.Typer(
    help="Pack and inspect graft regression skeletons (no media in git)."
)


@regression_app.command("pack")
def regression_pack(
    align_workspace: Annotated[
        Path,
        typer.Argument(
            help=(
                "Align workspace with visual/ and audio_*. Dense jobs also need "
                "activity_sync.json; head/tail lock jobs use alignment.json."
            ),
        ),
    ],
    slug: Annotated[
        str,
        typer.Option("--slug", help="Opaque fixture slug, e.g. anchor-04."),
    ],
    label: Annotated[
        str,
        typer.Option(
            "--label",
            help='Anonymous label, e.g. "Regression anchor 04" (no real titles).',
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help="Output skeleton.json path (default: tests/fixtures/regression/<slug>/).",
        ),
    ] = None,
) -> None:
    """Pack an align workspace into tests/fixtures/regression/<slug>/skeleton.json."""
    out = output or (regression_fixtures_root() / slug / "skeleton.json")
    skeleton = pack_align_workspace(
        align_workspace,
        slug=slug,
        label=label,
        output_path=out,
    )
    walk_path = out.parent / "walk.json"
    walk_note = f", walk -> {walk_path}" if walk_path.is_file() else ""
    typer.echo(
        f"packed {skeleton.slug}: {len(skeleton.matches)} matches, "
        f"{len(skeleton.expected_segments)} segments -> {out}{walk_note}"
    )


@regression_app.command("list")
def regression_list() -> None:
    """List bundled regression skeleton slugs."""
    root = regression_fixtures_root()
    if not root.is_dir():
        typer.echo("(no fixtures directory)")
        return
    for path in sorted(root.glob("*/skeleton.json")):
        typer.echo(path.parent.name)
