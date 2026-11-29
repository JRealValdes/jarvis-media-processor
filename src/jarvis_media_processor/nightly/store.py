"""Filesystem persistence for nightly analysis, proposals, and run summaries."""

from __future__ import annotations

import hashlib
import re
import uuid
from pathlib import Path

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.nightly.models import (
    AssessRecord,
    FileFingerprint,
    NightlyRunSummary,
    ProposalRecord,
    ProposalStatus,
    utc_now,
)

_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


class NightlyStoreError(RuntimeError):
    """Nightly store failure."""


def default_nightly_state_dir(settings: Settings) -> Path:
    """Resolve ``JMP_NIGHTLY_STATE_DIR`` or ``JMP_WORK_DIR/nightly``."""
    if settings.nightly_state_dir is not None:
        return Path(settings.nightly_state_dir)
    return Path(settings.work_dir) / "nightly"


def _asset_filename(asset_id: str) -> str:
    digest = hashlib.sha256(asset_id.encode("utf-8")).hexdigest()[:40]
    return f"{digest}.json"


class NightlyStore:
    """State under ``{state_dir}/analysis|proposals|runs``."""

    def __init__(self, root: Path | None = None, *, settings: Settings | None = None) -> None:
        cfg = settings or get_settings()
        self.root = Path(root) if root is not None else default_nightly_state_dir(cfg)
        self.analysis_dir = self.root / "analysis"
        self.proposals_dir = self.root / "proposals"
        self.runs_dir = self.root / "runs"
        self.analysis_dir.mkdir(parents=True, exist_ok=True)
        self.proposals_dir.mkdir(parents=True, exist_ok=True)
        self.runs_dir.mkdir(parents=True, exist_ok=True)

    def assess_path(self, asset_id: str) -> Path:
        """Path to the cached assess JSON for ``asset_id``."""
        return self.analysis_dir / _asset_filename(asset_id)

    def load_assess(self, asset_id: str) -> AssessRecord | None:
        """Load a cached assessment, or None."""
        path = self.assess_path(asset_id)
        if not path.is_file():
            return None
        return AssessRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def save_assess(self, record: AssessRecord) -> None:
        """Atomically persist an assessment record."""
        path = self.assess_path(record.asset_id)
        _atomic_write_json(path, record.model_dump_json(indent=2))

    def list_assessments(self) -> list[AssessRecord]:
        """All cached assessments."""
        rows: list[AssessRecord] = []
        for child in self.analysis_dir.glob("*.json"):
            rows.append(AssessRecord.model_validate_json(child.read_text(encoding="utf-8")))
        rows.sort(key=lambda r: r.asset_id)
        return rows

    def proposal_dir(self, proposal_id: str) -> Path:
        """Directory for one proposal."""
        return self.proposals_dir / proposal_id

    def proposal_json_path(self, proposal_id: str) -> Path:
        """Path to ``proposal.json``."""
        return self.proposal_dir(proposal_id) / "proposal.json"

    def save_proposal(self, record: ProposalRecord) -> None:
        """Atomically persist a proposal."""
        record.updated_at = utc_now()
        path = self.proposal_json_path(record.id)
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(path, record.model_dump_json(indent=2))

    def load_proposal(self, proposal_id: str) -> ProposalRecord:
        """Load a proposal by id."""
        path = self.proposal_json_path(proposal_id)
        if not path.is_file():
            raise NightlyStoreError(f"Proposal not found: {proposal_id}")
        return ProposalRecord.model_validate_json(path.read_text(encoding="utf-8"))

    def list_proposals(self, *, status: ProposalStatus | None = None) -> list[ProposalRecord]:
        """List proposals, optionally filtered by status (newest first)."""
        rows: list[ProposalRecord] = []
        for child in self.proposals_dir.iterdir():
            if not child.is_dir():
                continue
            path = child / "proposal.json"
            if not path.is_file():
                continue
            rows.append(ProposalRecord.model_validate_json(path.read_text(encoding="utf-8")))
        if status is not None:
            rows = [r for r in rows if r.status == status]
        rows.sort(key=lambda r: r.updated_at, reverse=True)
        return rows

    def pending_count(self) -> int:
        """Number of proposals awaiting human decision."""
        return len(self.list_proposals(status=ProposalStatus.PENDING))

    def create_proposal(
        self,
        *,
        asset_id: str,
        source_path: Path,
        fingerprint: FileFingerprint,
        estimated_saving_bytes: int = 0,
        status: ProposalStatus = ProposalStatus.PENDING,
        notes: str = "",
        proposal_id: str | None = None,
    ) -> ProposalRecord:
        """Create and persist a proposal placeholder (Phase 1 / tests)."""
        pid = proposal_id or str(uuid.uuid4())
        if not _UUID_RE.match(pid):
            raise NightlyStoreError(f"Invalid proposal id: {pid}")
        if self.proposal_json_path(pid).is_file():
            raise NightlyStoreError(f"Proposal already exists: {pid}")

        record = ProposalRecord(
            id=pid,
            asset_id=asset_id,
            source_path=Path(source_path),
            fingerprint=fingerprint,
            status=status,
            estimated_saving_bytes=estimated_saving_bytes,
            notes=notes,
        )
        self.save_proposal(record)
        return record

    def new_run_id(self) -> str:
        """Allocate a run id."""
        return str(uuid.uuid4())

    def save_run(self, summary: NightlyRunSummary) -> None:
        """Persist a run summary."""
        path = self.runs_dir / summary.id / "run.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(path, summary.model_dump_json(indent=2))

    def load_run(self, run_id: str) -> NightlyRunSummary:
        """Load a run summary."""
        path = self.runs_dir / run_id / "run.json"
        if not path.is_file():
            raise NightlyStoreError(f"Run not found: {run_id}")
        return NightlyRunSummary.model_validate_json(path.read_text(encoding="utf-8"))

    def list_runs(self) -> list[NightlyRunSummary]:
        """All runs, newest first."""
        rows: list[NightlyRunSummary] = []
        for child in self.runs_dir.iterdir():
            if not child.is_dir():
                continue
            path = child / "run.json"
            if path.is_file():
                rows.append(NightlyRunSummary.model_validate_json(path.read_text(encoding="utf-8")))
        rows.sort(key=lambda r: r.started_at, reverse=True)
        return rows


def _atomic_write_json(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(payload + "\n", encoding="utf-8")
    tmp.replace(path)
