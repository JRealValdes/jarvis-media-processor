"""``jmp nightly`` subcommands: show, plan, tick, proposals, serve."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from jarvis_media_processor.config import get_settings
from jarvis_media_processor.nightly.models import ProposalStatus
from jarvis_media_processor.nightly.service import plan_nightly_tick, run_nightly_tick
from jarvis_media_processor.nightly.store import NightlyStore, default_nightly_state_dir
from jarvis_media_processor.nightly.window import WindowParseError

nightly_app = typer.Typer(
    name="nightly",
    help=(
        "Overnight library optimize (movies-first). Prefer OS schedulers invoking "
        "``tick``; use ``serve`` for daytime review of demos."
    ),
    no_args_is_help=True,
)

proposals_app = typer.Typer(
    name="proposals",
    help="List / accept / reject compression proposals.",
    no_args_is_help=True,
)
nightly_app.add_typer(proposals_app, name="proposals")


def _path_str(value: Path | None) -> str | None:
    return str(value) if value is not None else None


def _store() -> NightlyStore:
    settings = get_settings()
    return NightlyStore(default_nightly_state_dir(settings), settings=settings)


@nightly_app.command("show")
def nightly_show() -> None:
    """Print resolved nightly settings."""
    settings = get_settings()
    state = default_nightly_state_dir(settings)
    payload: dict[str, object] = {
        "nightly_movies_dir": _path_str(settings.nightly_movies_dir),
        "nightly_state_dir": str(state),
        "nightly_window_start": settings.nightly_window_start,
        "nightly_window_finish": settings.nightly_window_finish,
        "nightly_max_pending": settings.nightly_max_pending,
        "nightly_pipeline_enabled": settings.nightly_pipeline_enabled,
        "nightly_create_proposal": settings.nightly_create_proposal,
        "nightly_ui_enabled": settings.nightly_ui_enabled,
        "nightly_ui_host": settings.nightly_ui_host,
        "nightly_ui_port": settings.nightly_ui_port,
        "work_dir": str(settings.work_dir),
        "preferred_entry": "jmp nightly tick",
        "review_ui": "jmp nightly serve",
        "docs": "docs/nightly-library-optimize.md",
    }
    store = NightlyStore(state, settings=settings)
    payload["pending_proposals"] = store.pending_count()
    typer.echo(json.dumps(payload, indent=2))


@nightly_app.command("plan")
def nightly_plan(
    movies_dir: Annotated[
        Path | None,
        typer.Argument(help="Movies root (default: JMP_NIGHTLY_MOVIES_DIR)."),
    ] = None,
) -> None:
    """Show assess/cache plan and cached-only winner preview (no writes)."""
    try:
        plan = plan_nightly_tick(movies_dir=movies_dir)
    except (OSError, ValueError, WindowParseError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        json.dumps(
            {
                "movies_dir": str(plan.movies_dir),
                "pipeline_enabled": plan.pipeline_enabled,
                "window_active": plan.window_active,
                "counts": plan.counts(),
                "max_pending": plan.max_pending,
                "stop_reason": plan.stop_reason.value if plan.stop_reason else None,
                "winner_asset_id": plan.winner_asset_id,
                "winner_path": _path_str(plan.winner_path),
                "winner_estimated_saving_bytes": plan.winner_estimated_saving_bytes,
                "winner_reason": plan.winner_reason,
                "assets": [
                    {
                        "asset_id": a.asset_id,
                        "path": str(a.path),
                        "action": a.action.value,
                        "reason": a.reason,
                        "worthy": a.worthy,
                        "estimated_saving_bytes": a.estimated_saving_bytes,
                        "from_cache": a.from_cache,
                    }
                    for a in plan.assets
                ],
            },
            indent=2,
        )
    )


@nightly_app.command("tick")
def nightly_tick(
    movies_dir: Annotated[
        Path | None,
        typer.Argument(help="Movies root (default: JMP_NIGHTLY_MOVIES_DIR)."),
    ] = None,
    dry_run: Annotated[
        bool,
        typer.Option("--dry-run", help="Plan assesses only; do not write cache/run."),
    ] = False,
) -> None:
    """Run one overnight tick (assess + rank + optional proposal)."""
    settings = get_settings()
    try:
        summary = run_nightly_tick(
            movies_dir=movies_dir,
            dry_run=dry_run,
            settings=settings,
        )
    except (OSError, ValueError, WindowParseError, RuntimeError) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(
        json.dumps(
            {
                "id": summary.id,
                "movies_dir": str(summary.movies_dir),
                "dry_run": summary.dry_run,
                "stop_reason": summary.stop_reason.value,
                "scanned": summary.scanned,
                "assessed_fresh": summary.assessed_fresh,
                "reused_cache": summary.reused_cache,
                "worthy_count": summary.worthy_count,
                "pending_count": summary.pending_count,
                "max_pending": summary.max_pending,
                "winner_asset_id": summary.winner_asset_id,
                "winner_path": _path_str(summary.winner_path),
                "winner_estimated_saving_bytes": summary.winner_estimated_saving_bytes,
                "proposal_id": summary.proposal_id,
                "health_passed": summary.health_passed,
                "actual_saving_bytes": summary.actual_saving_bytes,
                "compressed_path": _path_str(summary.compressed_path),
                "demo_path": _path_str(summary.demo_path),
                "notes": summary.notes,
            },
            indent=2,
        )
    )


@proposals_app.command("list")
def proposals_list(
    all_statuses: Annotated[
        bool,
        typer.Option("--all", help="Include non-pending proposals."),
    ] = False,
) -> None:
    """List proposals (pending by default)."""
    store = _store()
    rows = (
        store.list_proposals()
        if all_statuses
        else store.list_proposals(status=ProposalStatus.PENDING)
    )
    typer.echo(
        json.dumps(
            [
                {
                    "id": p.id,
                    "asset_id": p.asset_id,
                    "status": p.status.value,
                    "source_path": str(p.source_path),
                    "estimated_saving_bytes": p.estimated_saving_bytes,
                    "actual_saving_bytes": p.actual_saving_bytes,
                    "demo_path": _path_str(p.demo_path),
                }
                for p in rows
            ],
            indent=2,
        )
    )


@proposals_app.command("accept")
def proposals_accept(
    proposal_id: Annotated[str, typer.Argument(help="Proposal UUID.")],
) -> None:
    """Accept a proposal: replace original with compressed; delete demo."""
    from jarvis_media_processor.nightly.decide import (
        ProposalDecisionError,
        accept_proposal,
    )

    store = _store()
    try:
        record = accept_proposal(store, proposal_id)
    except ProposalDecisionError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps({"id": record.id, "status": record.status.value}, indent=2))


@proposals_app.command("reject")
def proposals_reject(
    proposal_id: Annotated[str, typer.Argument(help="Proposal UUID.")],
    reason: Annotated[
        str,
        typer.Option("--reason", "-r", help="Optional reject reason."),
    ] = "",
) -> None:
    """Reject a proposal: delete compressed + demo; block until source changes."""
    from jarvis_media_processor.nightly.decide import (
        ProposalDecisionError,
        reject_proposal,
    )

    store = _store()
    try:
        record = reject_proposal(store, proposal_id, reason=reason)
    except ProposalDecisionError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    typer.echo(json.dumps({"id": record.id, "status": record.status.value}, indent=2))


@nightly_app.command("serve")
def nightly_serve(
    host: Annotated[
        str | None,
        typer.Option("--host", help="Bind host (default: JMP_NIGHTLY_UI_HOST)."),
    ] = None,
    port: Annotated[
        int | None,
        typer.Option("--port", help="Bind port (default: JMP_NIGHTLY_UI_PORT)."),
    ] = None,
) -> None:
    """Run the Review API + UI (daytime accept/reject)."""
    import uvicorn

    settings = get_settings()
    if not settings.nightly_ui_enabled:
        typer.echo("Nightly UI disabled (JMP_NIGHTLY_UI_ENABLED=false).", err=True)
        raise typer.Exit(code=1)

    bind_host = host or settings.nightly_ui_host
    bind_port = port or settings.nightly_ui_port
    typer.echo(f"Nightly review UI on http://{bind_host}:{bind_port}/")
    uvicorn.run(
        "jarvis_media_processor.nightly.review_app:create_review_app",
        factory=True,
        host=bind_host,
        port=bind_port,
        log_level=settings.log_level.lower(),
    )
