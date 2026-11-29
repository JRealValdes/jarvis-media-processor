"""Nightly tick: scan, assess with cache, rank winner, respect soft window + pending cap."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.nightly.assess import Assessor, build_assess_record, default_assessor
from jarvis_media_processor.nightly.models import (
    AssessAction,
    AssessRecord,
    HealthCheckResult,
    NightlyPlan,
    NightlyRunSummary,
    PlannedAsset,
    ProposalStatus,
    StopReason,
    utc_now,
)
from jarvis_media_processor.nightly.scan import asset_id_for, fingerprint_file, scan_movie_files
from jarvis_media_processor.nightly.store import NightlyStore, default_nightly_state_dir
from jarvis_media_processor.nightly.window import parse_hhmm, should_start_new_unit

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]
Compressor = Callable[[Path, Path], Path]
HealthChecker = Callable[[Path, Path], HealthCheckResult]
DemoBuilder = Callable[[Path, Path, Path, float], Path]


def resolve_movies_dir(
    movies_dir: Path | None = None,
    *,
    settings: Settings | None = None,
) -> Path:
    """Resolve movies root from arg or ``JMP_NIGHTLY_MOVIES_DIR``."""
    cfg = settings or get_settings()
    resolved = Path(movies_dir) if movies_dir is not None else cfg.nightly_movies_dir
    if resolved is None:
        raise ValueError("Movies directory required (pass a path or set JMP_NIGHTLY_MOVIES_DIR).")
    return Path(resolved)


def _default_store(cfg: Settings) -> NightlyStore:
    return NightlyStore(default_nightly_state_dir(cfg), settings=cfg)


def _fingerprint_blocked(
    store: NightlyStore,
    asset_id: str,
    *,
    size_bytes: int,
    mtime_ns: int,
    statuses: frozenset[ProposalStatus],
) -> bool:
    """True when a proposal in ``statuses`` still matches this fingerprint."""
    for status in statuses:
        for proposal in store.list_proposals(status=status):
            if proposal.asset_id != asset_id:
                continue
            fp = proposal.fingerprint
            if fp.size_bytes == size_bytes and fp.mtime_ns == mtime_ns:
                return True
    return False


_BLOCK_STATUSES = frozenset({ProposalStatus.REJECTED, ProposalStatus.FAILED_HEALTH})


def _has_pending_for_asset(store: NightlyStore, asset_id: str) -> bool:
    return any(p.asset_id == asset_id for p in store.list_proposals(status=ProposalStatus.PENDING))


def select_winner(
    records: list[AssessRecord],
    store: NightlyStore,
    *,
    max_pending: int,
) -> tuple[AssessRecord | None, str]:
    """Pick the eligible worthy record with the highest estimated saving.

    Excludes rejected-without-change and assets that already have a pending proposal.
    When pending count >= max_pending, returns ``(None, reason)``.
    """
    pending = store.pending_count()
    if pending >= max_pending:
        return None, f"Pending proposals ({pending}) at or above cap ({max_pending})."

    eligible: list[AssessRecord] = []
    for record in records:
        if not record.worthy:
            continue
        if _has_pending_for_asset(store, record.asset_id):
            continue
        if _fingerprint_blocked(
            store,
            record.asset_id,
            size_bytes=record.fingerprint.size_bytes,
            mtime_ns=record.fingerprint.mtime_ns,
            statuses=_BLOCK_STATUSES,
        ):
            continue
        eligible.append(record)

    if not eligible:
        return None, "No eligible worthy candidates."

    eligible.sort(
        key=lambda r: (-r.estimated_saving_bytes, -r.score, r.asset_id),
    )
    winner = eligible[0]
    return winner, (
        f"Highest estimated saving ({winner.estimated_saving_bytes} bytes) "
        f"among {len(eligible)} eligible candidate(s)."
    )


def plan_nightly_tick(
    *,
    movies_dir: Path | None = None,
    settings: Settings | None = None,
    store: NightlyStore | None = None,
    now: datetime | None = None,
) -> NightlyPlan:
    """Build a dry plan: cache hits vs assess, plus ranked winner (no writes)."""
    cfg = settings or get_settings()
    try:
        root = resolve_movies_dir(movies_dir, settings=cfg)
    except ValueError:
        return NightlyPlan(
            movies_dir=Path("."),
            pipeline_enabled=cfg.nightly_pipeline_enabled,
            stop_reason=StopReason.NO_MOVIES_DIR,
            winner_reason="Movies directory not configured.",
        )

    nightly = store or _default_store(cfg)
    start = parse_hhmm(cfg.nightly_window_start)
    finish = parse_hhmm(cfg.nightly_window_finish)
    clock = now or datetime.now().astimezone()
    window_active = should_start_new_unit(clock, start=start, finish=finish)

    plan = NightlyPlan(
        movies_dir=root,
        pending_count=nightly.pending_count(),
        max_pending=cfg.nightly_max_pending,
        window_active=window_active,
        pipeline_enabled=cfg.nightly_pipeline_enabled,
    )

    if not cfg.nightly_pipeline_enabled:
        plan.stop_reason = StopReason.PIPELINE_DISABLED
        plan.winner_reason = "Nightly pipeline disabled."
        return plan

    if not window_active:
        plan.stop_reason = StopReason.WINDOW_FINISH
        plan.winner_reason = "Outside soft overnight window."
        return plan

    files = scan_movie_files(root)
    cached_worthy: list[AssessRecord] = []

    for path in files:
        asset_id = asset_id_for(root, path)
        fp = fingerprint_file(path)
        cached = nightly.load_assess(asset_id)
        if cached is not None and cached.fingerprint.matches(fp):
            plan.assets.append(
                PlannedAsset(
                    asset_id=asset_id,
                    path=path,
                    action=AssessAction.REUSE_CACHE,
                    reason="Fingerprint unchanged; reuse assessment.",
                    worthy=cached.worthy,
                    estimated_saving_bytes=cached.estimated_saving_bytes,
                    from_cache=True,
                )
            )
            cached_worthy.append(cached)
            continue
        plan.assets.append(
            PlannedAsset(
                asset_id=asset_id,
                path=path,
                action=AssessAction.ASSESS,
                reason="New or modified file; assess on tick.",
                from_cache=False,
            )
        )

    # Ranking preview uses only cached records that remain valid; fresh assesses
    # are unknown until tick. Prefer full ranking after tick for accuracy.
    winner, reason = select_winner(
        cached_worthy,
        nightly,
        max_pending=cfg.nightly_max_pending,
    )
    if plan.pending_count >= cfg.nightly_max_pending:
        plan.stop_reason = StopReason.PENDING_FULL
        plan.winner_reason = reason
    elif winner is not None:
        plan.winner_asset_id = winner.asset_id
        plan.winner_path = winner.path
        plan.winner_estimated_saving_bytes = winner.estimated_saving_bytes
        plan.winner_reason = (
            reason + " (cached-only preview; tick may change after fresh assesses)."
        )
    else:
        needs_assess = any(a.action == AssessAction.ASSESS for a in plan.assets)
        if needs_assess:
            plan.winner_reason = (
                "No cached winner yet; tick will assess new/modified files then rank."
            )
        else:
            plan.stop_reason = StopReason.NO_CANDIDATES
            plan.winner_reason = reason

    return plan


def run_nightly_tick(
    *,
    movies_dir: Path | None = None,
    dry_run: bool = False,
    settings: Settings | None = None,
    store: NightlyStore | None = None,
    assessor: Assessor | None = None,
    clock: Clock | None = None,
    compressor: Compressor | None = None,
    health_checker: HealthChecker | None = None,
    demo_builder: DemoBuilder | None = None,
) -> NightlyRunSummary:
    """Run one overnight tick: assess, rank, optionally compress+health+demo.

    Soft FINISH is checked before each new atomic unit (assess one file, or
    start a proposal build). An in-flight unit is allowed to finish.
    """
    cfg = settings or get_settings()
    now_fn = clock or (lambda: datetime.now().astimezone())
    start_t = parse_hhmm(cfg.nightly_window_start)
    finish_t = parse_hhmm(cfg.nightly_window_finish)

    try:
        root = resolve_movies_dir(movies_dir, settings=cfg)
    except ValueError as exc:
        summary = NightlyRunSummary(
            id="00000000-0000-0000-0000-000000000000",
            movies_dir=Path("."),
            dry_run=dry_run,
            stop_reason=StopReason.NO_MOVIES_DIR,
            max_pending=cfg.nightly_max_pending,
            notes=[str(exc)],
            finished_at=utc_now(),
        )
        return summary

    nightly = store or _default_store(cfg)
    run_id = nightly.new_run_id()
    summary = NightlyRunSummary(
        id=run_id,
        movies_dir=root,
        dry_run=dry_run,
        max_pending=cfg.nightly_max_pending,
        pending_count=nightly.pending_count(),
    )

    logger.info(
        "nightly.tick.start movies_dir=%s dry_run=%s pending=%s max_pending=%s",
        root,
        dry_run,
        summary.pending_count,
        summary.max_pending,
    )

    if not cfg.nightly_pipeline_enabled:
        summary.stop_reason = StopReason.PIPELINE_DISABLED
        summary.notes.append("Pipeline disabled via JMP_NIGHTLY_PIPELINE_ENABLED.")
        summary.finished_at = utc_now()
        if not dry_run:
            nightly.save_run(summary)
        return summary

    if not should_start_new_unit(now_fn(), start=start_t, finish=finish_t):
        summary.stop_reason = StopReason.WINDOW_FINISH
        summary.notes.append("Outside soft overnight window at tick start.")
        summary.finished_at = utc_now()
        if not dry_run:
            nightly.save_run(summary)
        return summary

    assess_fn = assessor or default_assessor(cfg)
    files = scan_movie_files(root)
    summary.scanned = len(files)
    records: list[AssessRecord] = []

    for path in files:
        if not should_start_new_unit(now_fn(), start=start_t, finish=finish_t):
            summary.stop_reason = StopReason.WINDOW_FINISH
            summary.notes.append(
                f"Soft FINISH reached before assessing {path.name}; resume next night."
            )
            logger.info("nightly.tick.window_finish path=%s", path)
            break

        asset_id = asset_id_for(root, path)
        fp = fingerprint_file(path)
        cached = nightly.load_assess(asset_id)
        if cached is not None and cached.fingerprint.matches(fp):
            summary.reused_cache += 1
            summary.assets.append(
                PlannedAsset(
                    asset_id=asset_id,
                    path=path,
                    action=AssessAction.REUSE_CACHE,
                    reason="Fingerprint unchanged.",
                    worthy=cached.worthy,
                    estimated_saving_bytes=cached.estimated_saving_bytes,
                    from_cache=True,
                )
            )
            records.append(cached)
            continue

        if dry_run:
            summary.assets.append(
                PlannedAsset(
                    asset_id=asset_id,
                    path=path,
                    action=AssessAction.ASSESS,
                    reason="Would assess (dry-run).",
                    from_cache=False,
                )
            )
            continue

        logger.info("nightly.tick.assess asset_id=%s", asset_id)
        assessment = assess_fn(path)
        # Finish current unit even if window ends during assess (already started).
        record = build_assess_record(root, path, assessment, fingerprint=fp)
        nightly.save_assess(record)
        summary.assessed_fresh += 1
        summary.assets.append(
            PlannedAsset(
                asset_id=asset_id,
                path=path,
                action=AssessAction.ASSESS,
                reason="Assessed and cached.",
                worthy=record.worthy,
                estimated_saving_bytes=record.estimated_saving_bytes,
                from_cache=False,
            )
        )
        records.append(record)

    summary.worthy_count = sum(1 for r in records if r.worthy)
    summary.pending_count = nightly.pending_count()

    if summary.stop_reason == StopReason.WINDOW_FINISH:
        # Still try to rank with what we have so far for reporting.
        pass

    if summary.pending_count >= cfg.nightly_max_pending:
        summary.stop_reason = StopReason.PENDING_FULL
        summary.notes.append(
            f"Pending proposals ({summary.pending_count}) at cap ({cfg.nightly_max_pending}); "
            "no new compression candidate selected."
        )
        winner, reason = None, summary.notes[-1]
    else:
        winner, reason = select_winner(
            records,
            nightly,
            max_pending=cfg.nightly_max_pending,
        )
        if winner is None and summary.stop_reason != StopReason.WINDOW_FINISH:
            summary.stop_reason = StopReason.NO_CANDIDATES
        elif winner is not None and summary.stop_reason != StopReason.WINDOW_FINISH:
            summary.stop_reason = StopReason.COMPLETE

    if winner is not None:
        summary.winner_asset_id = winner.asset_id
        summary.winner_path = winner.path
        summary.winner_estimated_saving_bytes = winner.estimated_saving_bytes
        summary.notes.append(reason)
    elif reason:
        summary.notes.append(reason)

    # Phase 2: materialize at most one proposal when enabled and still in window.
    if (
        winner is not None
        and not dry_run
        and cfg.nightly_create_proposal
        and summary.stop_reason
        not in {
            StopReason.PENDING_FULL,
            StopReason.PIPELINE_DISABLED,
            StopReason.NO_MOVIES_DIR,
        }
    ):
        if summary.stop_reason == StopReason.WINDOW_FINISH:
            summary.notes.append(
                "Winner ranked but soft FINISH already reached; defer proposal to next night."
            )
        elif not should_start_new_unit(now_fn(), start=start_t, finish=finish_t):
            summary.stop_reason = StopReason.WINDOW_FINISH
            summary.notes.append("Soft FINISH reached before proposal build; defer to next night.")
        else:
            try:
                from jarvis_media_processor.nightly.propose import build_proposal_for_winner

                built = build_proposal_for_winner(
                    winner,
                    nightly,
                    settings=cfg,
                    compressor=compressor,
                    health_checker=health_checker,
                    demo_builder=demo_builder,
                )
            except (OSError, ValueError, RuntimeError) as exc:
                logger.exception("nightly.tick.propose_failed asset_id=%s", winner.asset_id)
                summary.notes.append(f"Proposal build failed: {exc}")
                summary.stop_reason = StopReason.COMPLETE
            else:
                summary.proposal_id = built.proposal.id
                summary.compressed_path = built.proposal.compressed_path
                summary.demo_path = built.proposal.demo_path
                summary.health_passed = built.health_passed
                summary.actual_saving_bytes = built.proposal.actual_saving_bytes
                summary.pending_count = nightly.pending_count()
                if built.health_passed:
                    summary.stop_reason = StopReason.PROPOSAL_BUILT
                    summary.notes.append(
                        f"Proposal {built.proposal.id} ready "
                        f"(saving {built.proposal.actual_saving_bytes} bytes)."
                    )
                else:
                    summary.stop_reason = StopReason.HEALTH_FAILED
                    summary.notes.append(
                        f"Proposal {built.proposal.id} failed health check; demo not created."
                    )

    summary.finished_at = utc_now()
    logger.info(
        "nightly.tick.end run_id=%s stop=%s scanned=%s fresh=%s cache=%s worthy=%s "
        "winner=%s proposal=%s",
        summary.id,
        summary.stop_reason.value,
        summary.scanned,
        summary.assessed_fresh,
        summary.reused_cache,
        summary.worthy_count,
        summary.winner_asset_id,
        summary.proposal_id,
    )
    if not dry_run:
        nightly.save_run(summary)
        _write_run_report_markdown(nightly, summary)
    return summary


def _write_run_report_markdown(store: NightlyStore, summary: NightlyRunSummary) -> None:
    """Write a human-readable run report beside run.json."""
    path = store.runs_dir / summary.id / "report.md"
    lines = [
        f"# Nightly run `{summary.id}`",
        "",
        f"- Movies dir: `{summary.movies_dir}`",
        f"- Stop reason: `{summary.stop_reason.value}`",
        f"- Scanned: {summary.scanned}",
        f"- Assessed fresh: {summary.assessed_fresh}",
        f"- Reused cache: {summary.reused_cache}",
        f"- Worthy: {summary.worthy_count}",
        f"- Pending proposals: {summary.pending_count} / {summary.max_pending}",
        f"- Winner: `{summary.winner_asset_id or 'none'}`",
        f"- Estimated saving (bytes): {summary.winner_estimated_saving_bytes}",
        f"- Proposal: `{summary.proposal_id or 'none'}`",
        f"- Health passed: {summary.health_passed}",
        f"- Actual saving (bytes): {summary.actual_saving_bytes}",
        f"- Compressed: `{summary.compressed_path or ''}`",
        f"- Demo: `{summary.demo_path or ''}`",
        "",
        "## Notes",
    ]
    if summary.notes:
        lines.extend(f"- {note}" for note in summary.notes)
    else:
        lines.append("- (none)")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
