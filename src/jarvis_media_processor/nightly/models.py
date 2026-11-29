"""Nightly library optimize domain models."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    """Timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class StopReason(StrEnum):
    """Why a nightly tick ended."""

    COMPLETE = "complete"
    WINDOW_FINISH = "window_finish"
    PENDING_FULL = "pending_full"
    PIPELINE_DISABLED = "pipeline_disabled"
    NO_MOVIES_DIR = "no_movies_dir"
    NO_CANDIDATES = "no_candidates"
    HEALTH_FAILED = "health_failed"
    PROPOSAL_BUILT = "proposal_built"


class AssessAction(StrEnum):
    """What happened (or would happen) for one scanned file."""

    ASSESS = "assess"
    REUSE_CACHE = "reuse_cache"
    SKIP_MISSING = "skip_missing"


class FileFingerprint(BaseModel):
    """Identity of a library file for cache invalidation."""

    path: Path
    size_bytes: int
    mtime_ns: int

    def matches(self, other: FileFingerprint) -> bool:
        """True when size and mtime match (path compared separately by caller)."""
        return self.size_bytes == other.size_bytes and self.mtime_ns == other.mtime_ns


class AssessRecord(BaseModel):
    """Persisted worthiness assessment for one library file."""

    asset_id: str
    path: Path
    fingerprint: FileFingerprint
    worthy: bool
    estimated_saving_bytes: int
    score: int
    level: str
    reason: str
    assessed_at: datetime = Field(default_factory=utc_now)
    video_codec: str | None = None
    video_bitrate_bps: int | None = None
    bits_per_pixel_frame: float | None = None
    reduction_min_percent: int = 0
    reduction_max_percent: int = 0


class ProposalStatus(StrEnum):
    """Lifecycle of a compression proposal."""

    PENDING = "pending"
    ACCEPTED = "accepted"
    REJECTED = "rejected"
    FAILED_HEALTH = "failed_health"


class TrackIdentity(BaseModel):
    """Comparable identity for an audio or subtitle stream."""

    kind: str
    language: str = ""
    title: str = ""
    codec_name: str = ""


class HealthCheckResult(BaseModel):
    """Outcome of comparing original vs compressed media."""

    passed: bool
    reasons: list[str] = Field(default_factory=list)
    original_duration_seconds: float | None = None
    compressed_duration_seconds: float | None = None
    original_audio_count: int = 0
    compressed_audio_count: int = 0
    original_subtitle_count: int = 0
    compressed_subtitle_count: int = 0
    missing_audio: list[TrackIdentity] = Field(default_factory=list)
    missing_subtitles: list[TrackIdentity] = Field(default_factory=list)


class ProposalRecord(BaseModel):
    """One compression proposal awaiting human accept/reject."""

    id: str
    asset_id: str
    source_path: Path
    fingerprint: FileFingerprint
    status: ProposalStatus = ProposalStatus.PENDING
    estimated_saving_bytes: int = 0
    actual_saving_bytes: int | None = None
    source_size_bytes: int | None = None
    compressed_size_bytes: int | None = None
    compressed_path: Path | None = None
    demo_path: Path | None = None
    health: HealthCheckResult | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    decided_at: datetime | None = None
    notes: str = ""


class DemoSegment(BaseModel):
    """One timed slice taken from the full runtime for the comparative demo."""

    start_seconds: float
    duration_seconds: float
    index: int


class PlannedAsset(BaseModel):
    """Per-file plan row for ``jmp nightly plan`` / tick reporting."""

    asset_id: str
    path: Path
    action: AssessAction
    reason: str
    worthy: bool | None = None
    estimated_saving_bytes: int | None = None
    from_cache: bool = False


class NightlyPlan(BaseModel):
    """Dry plan: what will be assessed / reused and who wins compression ranking."""

    movies_dir: Path
    pending_count: int = 0
    max_pending: int = 3
    window_active: bool = True
    pipeline_enabled: bool = True
    assets: list[PlannedAsset] = Field(default_factory=list)
    winner_asset_id: str | None = None
    winner_path: Path | None = None
    winner_estimated_saving_bytes: int | None = None
    winner_reason: str = ""
    stop_reason: StopReason | None = None

    def counts(self) -> dict[str, int]:
        assess = sum(1 for a in self.assets if a.action == AssessAction.ASSESS)
        reuse = sum(1 for a in self.assets if a.action == AssessAction.REUSE_CACHE)
        return {
            "total": len(self.assets),
            "assess": assess,
            "reuse_cache": reuse,
            "pending": self.pending_count,
        }


class NightlyRunSummary(BaseModel):
    """Persisted outcome of one overnight tick."""

    id: str
    movies_dir: Path
    started_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None
    dry_run: bool = False
    stop_reason: StopReason = StopReason.COMPLETE
    pending_count: int = 0
    max_pending: int = 3
    scanned: int = 0
    assessed_fresh: int = 0
    reused_cache: int = 0
    worthy_count: int = 0
    winner_asset_id: str | None = None
    winner_path: Path | None = None
    winner_estimated_saving_bytes: int | None = None
    proposal_id: str | None = None
    compressed_path: Path | None = None
    demo_path: Path | None = None
    health_passed: bool | None = None
    actual_saving_bytes: int | None = None
    notes: list[str] = Field(default_factory=list)
    assets: list[PlannedAsset] = Field(default_factory=list)
