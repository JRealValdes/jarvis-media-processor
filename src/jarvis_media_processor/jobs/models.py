"""Job records, states, and progress for standalone execution."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum, StrEnum
from pathlib import Path

from pydantic import BaseModel, Field


class JobState(str, Enum):
    """Lifecycle states for a processing job."""

    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


TERMINAL_STATES = frozenset({JobState.SUCCEEDED, JobState.FAILED, JobState.CANCELLED})


def utc_now() -> datetime:
    """Timezone-aware UTC timestamp."""
    return datetime.now(UTC)


class JobStepStatus(StrEnum):
    """Lifecycle of one graft pipeline step."""

    PENDING = "pending"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    SKIPPED = "skipped"


class JobStepProgress(BaseModel):
    """Progress for one named pipeline step."""

    name: str
    status: JobStepStatus = JobStepStatus.PENDING
    percent: float | None = Field(default=None, ge=0.0, le=100.0)
    elapsed_seconds: float | None = Field(default=None, ge=0.0)
    eta_seconds: float | None = Field(default=None, ge=0.0)
    message: str = ""


class JobProgress(BaseModel):
    """Structured progress snapshot.

    Extra fields are optional so older ``job.json`` records still load.
    """

    percent: float = Field(default=0.0, ge=0.0, le=100.0)
    stage: str = ""
    message: str = ""
    elapsed_seconds: float | None = Field(default=None, ge=0.0)
    eta_seconds: float | None = Field(default=None, ge=0.0)
    step_percent: float | None = Field(default=None, ge=0.0, le=100.0)
    steps: list[JobStepProgress] = Field(default_factory=list)


class JobError(BaseModel):
    """Structured failure payload."""

    code: str
    message: str
    stage: str | None = None


class JobParams(BaseModel):
    """Immutable submission parameters."""

    base_path: Path
    donor_path: Path
    output_path: Path
    use_video: bool = True
    force_head_tail_lock: bool = False
    auto_linear_lock: bool = False
    head_lock_base: float | None = None
    head_lock_donor: float | None = None
    tail_lock_base: float | None = None
    tail_lock_donor: float | None = None
    lock_by_shot_cut: bool = False
    lock_shot_window: float = 1.0
    # None = auto: skip fine-warp after a head/tail lock recipe, otherwise run it.
    fine_warp: bool | None = None
    optimize_after_mux: bool | None = None
    donor_language: str = "spa"
    donor_title: str = "Spanish (reconstructed)"
    # Match / graft audio selection (language tags or 0-based audio indices).
    # Defaults preserve first-audio behavior. Index overrides language when set.
    base_audio_language: str | None = None
    base_audio_stream: int | None = None
    donor_match_language: str | None = None
    donor_match_stream: int | None = None
    donor_audio_language: str | None = None
    donor_audio_stream: int | None = None
    idempotency_key: str | None = None


class JobRecord(BaseModel):
    """Persisted job status (JSON on the local filesystem)."""

    id: str
    params: JobParams
    state: JobState = JobState.PENDING
    progress: JobProgress = Field(default_factory=JobProgress)
    error: JobError | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    started_at: datetime | None = None
    finished_at: datetime | None = None
    workspace: Path | None = None
    artifacts: dict[str, Path] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)

    def touch(self) -> None:
        """Bump ``updated_at``."""
        self.updated_at = utc_now()

    def is_terminal(self) -> bool:
        """Return True when the job will not run further."""
        return self.state in TERMINAL_STATES
