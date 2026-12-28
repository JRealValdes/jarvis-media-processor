"""High-level job submit / query API used by the CLI."""

from __future__ import annotations

from pathlib import Path

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.jobs.models import JobParams, JobRecord, JobState
from jarvis_media_processor.jobs.pipeline import (
    ProgressCallback,
    default_idempotency_key,
    run_graft_pipeline,
)
from jarvis_media_processor.jobs.store import JobStore


def submit_and_run(
    base: Path,
    donor: Path,
    output: Path,
    *,
    use_video: bool = True,
    force_head_tail_lock: bool = False,
    auto_linear_lock: bool = False,
    head_lock_base: float | None = None,
    head_lock_donor: float | None = None,
    tail_lock_base: float | None = None,
    tail_lock_donor: float | None = None,
    lock_by_shot_cut: bool = False,
    lock_shot_window: float = 1.0,
    fine_warp: bool | None = None,
    optimize_after_mux: bool | None = None,
    donor_language: str = "spa",
    donor_title: str = "Spanish (reconstructed)",
    base_audio_language: str | None = None,
    base_audio_stream: int | None = None,
    donor_match_language: str | None = None,
    donor_match_stream: int | None = None,
    donor_audio_language: str | None = None,
    donor_audio_stream: int | None = None,
    idempotency_key: str | None = None,
    auto_idempotency: bool = True,
    cleanup_workspace_on_success: bool | None = None,
    settings: Settings | None = None,
    store: JobStore | None = None,
    on_progress: ProgressCallback | None = None,
) -> JobRecord:
    """Create a job (honoring idempotency) and run the graft pipeline."""
    cfg = settings or get_settings()
    job_store = store or JobStore(settings=cfg)
    key = idempotency_key
    if key is None and auto_idempotency:
        key = default_idempotency_key(
            base,
            donor,
            output,
            use_video=use_video,
            force_head_tail_lock=force_head_tail_lock,
            auto_linear_lock=auto_linear_lock,
            head_lock_base=head_lock_base,
            head_lock_donor=head_lock_donor,
            tail_lock_base=tail_lock_base,
            tail_lock_donor=tail_lock_donor,
            lock_by_shot_cut=lock_by_shot_cut,
            lock_shot_window=lock_shot_window,
            fine_warp=fine_warp,
            optimize_after_mux=optimize_after_mux,
            base_audio_language=base_audio_language,
            base_audio_stream=base_audio_stream,
            donor_match_language=donor_match_language,
            donor_match_stream=donor_match_stream,
            donor_audio_language=donor_audio_language,
            donor_audio_stream=donor_audio_stream,
        )
    params = JobParams(
        base_path=Path(base),
        donor_path=Path(donor),
        output_path=Path(output),
        use_video=use_video,
        force_head_tail_lock=force_head_tail_lock,
        auto_linear_lock=auto_linear_lock,
        head_lock_base=head_lock_base,
        head_lock_donor=head_lock_donor,
        tail_lock_base=tail_lock_base,
        tail_lock_donor=tail_lock_donor,
        lock_by_shot_cut=lock_by_shot_cut,
        lock_shot_window=lock_shot_window,
        fine_warp=fine_warp,
        optimize_after_mux=optimize_after_mux,
        donor_language=donor_language,
        donor_title=donor_title,
        base_audio_language=base_audio_language,
        base_audio_stream=base_audio_stream,
        donor_match_language=donor_match_language,
        donor_match_stream=donor_match_stream,
        donor_audio_language=donor_audio_language,
        donor_audio_stream=donor_audio_stream,
        idempotency_key=key,
    )
    record = job_store.create(params)
    if record.is_terminal():
        return record
    if record.state == JobState.RUNNING:
        # Another process may own it; just return current snapshot.
        return record

    cleanup = (
        cfg.jobs_cleanup_workspace_on_success
        if cleanup_workspace_on_success is None
        else cleanup_workspace_on_success
    )
    return run_graft_pipeline(
        record,
        job_store,
        settings=cfg,
        cleanup_workspace_on_success=cleanup,
        on_progress=on_progress,
    )


def get_job(job_id: str, *, store: JobStore | None = None) -> JobRecord:
    """Load job status."""
    return (store or JobStore()).load(job_id)


def list_jobs(*, store: JobStore | None = None) -> list[JobRecord]:
    """List known jobs."""
    return (store or JobStore()).list_jobs()


def cancel_job(job_id: str, *, store: JobStore | None = None) -> JobRecord:
    """Request cancellation (cooperative if running)."""
    return (store or JobStore()).request_cancel(job_id)
