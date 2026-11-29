"""Accept / reject nightly compression proposals."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path

from jarvis_media_processor.nightly.models import ProposalRecord, ProposalStatus, utc_now
from jarvis_media_processor.nightly.scan import fingerprint_file
from jarvis_media_processor.nightly.store import NightlyStore, NightlyStoreError

logger = logging.getLogger(__name__)


class ProposalDecisionError(RuntimeError):
    """Accept/reject could not be completed safely."""


def _unlink_quiet(path: Path | None) -> None:
    if path is None:
        return
    try:
        if path.is_file():
            path.unlink()
    except OSError as exc:
        logger.warning("Could not delete %s: %s", path, exc)


def _cleanup_demo_work(proposal: ProposalRecord) -> None:
    if proposal.demo_path is None:
        return
    work = proposal.demo_path.parent / "_demo_work"
    if work.is_dir():
        shutil.rmtree(work, ignore_errors=True)


def accept_proposal(store: NightlyStore, proposal_id: str) -> ProposalRecord:
    """Replace the library original with the compressed file; delete the demo.

    Safety: verify fingerprint still matches, move original aside, move compressed
    into place, then remove the backup. On failure after moving the original,
    restore from backup when possible.
    """
    proposal = store.load_proposal(proposal_id)
    if proposal.status != ProposalStatus.PENDING:
        raise ProposalDecisionError(
            f"Proposal {proposal_id} is {proposal.status.value}, not pending."
        )
    if proposal.compressed_path is None or not Path(proposal.compressed_path).is_file():
        raise ProposalDecisionError(f"Compressed file missing for proposal {proposal_id}.")
    source = Path(proposal.source_path)
    if not source.is_file():
        raise ProposalDecisionError(f"Original media missing: {source}")

    current_fp = fingerprint_file(source)
    if not proposal.fingerprint.matches(current_fp):
        raise ProposalDecisionError(
            "Original file changed since the proposal was created; refusing replace."
        )

    compressed = Path(proposal.compressed_path)
    backup = source.with_name(source.name + ".jmp-bak")
    if backup.exists():
        raise ProposalDecisionError(f"Backup already exists: {backup}")

    logger.info(
        "nightly.accept start proposal_id=%s source=%s compressed=%s",
        proposal_id,
        source,
        compressed,
    )
    try:
        source.replace(backup)
    except OSError as exc:
        raise ProposalDecisionError(f"Could not move original aside: {exc}") from exc

    try:
        shutil.move(str(compressed), str(source))
    except OSError as exc:
        # Restore original
        try:
            backup.replace(source)
        except OSError as restore_exc:
            raise ProposalDecisionError(
                f"Replace failed ({exc}); also failed to restore backup ({restore_exc}). "
                f"Manual recovery needed from {backup}."
            ) from restore_exc
        raise ProposalDecisionError(f"Could not move compressed into place: {exc}") from exc

    _unlink_quiet(backup)
    _unlink_quiet(proposal.demo_path)
    _cleanup_demo_work(proposal)

    proposal.status = ProposalStatus.ACCEPTED
    proposal.decided_at = utc_now()
    proposal.compressed_path = source  # now lives at library path
    proposal.demo_path = None
    proposal.notes = (proposal.notes + " Accepted; original replaced.").strip()
    store.save_proposal(proposal)
    logger.info("nightly.accept done proposal_id=%s", proposal_id)
    return proposal


def reject_proposal(
    store: NightlyStore,
    proposal_id: str,
    *,
    reason: str = "",
) -> ProposalRecord:
    """Discard compressed + demo; keep original; block re-proposal until source changes."""
    proposal = store.load_proposal(proposal_id)
    if proposal.status != ProposalStatus.PENDING:
        raise ProposalDecisionError(
            f"Proposal {proposal_id} is {proposal.status.value}, not pending."
        )

    _unlink_quiet(proposal.compressed_path)
    _unlink_quiet(proposal.demo_path)
    _cleanup_demo_work(proposal)

    proposal.status = ProposalStatus.REJECTED
    proposal.decided_at = utc_now()
    proposal.compressed_path = None
    proposal.demo_path = None
    note = reason.strip() or "Rejected by operator."
    proposal.notes = note
    store.save_proposal(proposal)
    logger.info("nightly.reject done proposal_id=%s", proposal_id)
    return proposal


def require_proposal(store: NightlyStore, proposal_id: str) -> ProposalRecord:
    """Load or raise a friendly error."""
    try:
        return store.load_proposal(proposal_id)
    except NightlyStoreError as exc:
        raise ProposalDecisionError(str(exc)) from exc
