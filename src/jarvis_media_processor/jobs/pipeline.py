"""End-to-end graft pipeline invoked by the job runner."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

from jarvis_media_processor.alignment.detect import detect_alignment
from jarvis_media_processor.alignment.head_tail_lock import parse_user_head_tail_locks
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.jobs.models import JobError, JobProgress, JobRecord, JobState, utc_now
from jarvis_media_processor.jobs.progress import GraftProgressTracker, format_job_progress_lines
from jarvis_media_processor.jobs.store import JobStore
from jarvis_media_processor.media.audio_select import (
    match_languages_equal,
    resolve_audio_stream_index,
)
from jarvis_media_processor.media.errors import AudioStreamSelectError
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.output.live_progress import append_progress_log, atomic_write_json
from jarvis_media_processor.output.mux import mux_mkv, validate_output_path
from jarvis_media_processor.output.optimize import (
    OptimizeProfile,
    OptimizeProgress,
    optimize_mkv,
    should_optimize_output,
)
from jarvis_media_processor.reconstruct.fine_warp_pipeline import fine_warp_reconstructed_audio
from jarvis_media_processor.reconstruct.pipeline import reconstruct_donor_audio
from jarvis_media_processor.report.sync_audit import audit_grafted_media, write_sync_audit
from jarvis_media_processor.report.sync_correct import correct_grafted_media

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[JobProgress], None]
EmitFn = Callable[[float, str, str], None]


class JobCancelled(Exception):
    """Raised when a cooperative cancel is observed between stages."""


class JobPipelineError(RuntimeError):
    """Pipeline stage failure with a stable error code."""

    def __init__(self, code: str, message: str, *, stage: str) -> None:
        super().__init__(message)
        self.code = code
        self.stage = stage


def _check_cancel(store: JobStore, job_id: str) -> None:
    if store.is_cancel_requested(job_id):
        raise JobCancelled("Cancel requested")


def run_graft_pipeline(
    record: JobRecord,
    store: JobStore,
    *,
    settings: Settings | None = None,
    on_progress: ProgressCallback | None = None,
    cleanup_workspace_on_success: bool = False,
) -> JobRecord:
    """Run align → reconstruct → [fine-warp] → mux → [optimize] → sync audit.

    If the audit fails on a correctable residual, warp the grafted track once,
    remux, and audit again.

    Updates the store after each stage. Sources are never overwritten.
    Post-mux optimize runs only when enabled and size/codec gates say it helps.
    """
    cfg = settings or get_settings()
    job_id = record.id
    params = record.params

    tracker = GraftProgressTracker(fine_warp=params.fine_warp is not False)
    sidecar_json = store.job_dir(job_id) / "progress.json"
    sidecar_log = store.job_dir(job_id) / "progress.log"
    last_logged_line = ""

    def publish(progress: JobProgress) -> None:
        nonlocal last_logged_line
        record.progress = progress
        record.touch()
        store.save(record)
        atomic_write_json(sidecar_json, progress.model_dump(mode="json"))
        lines = format_job_progress_lines(progress)
        if lines and lines[0] != last_logged_line:
            append_progress_log(sidecar_log, lines[0])
            last_logged_line = lines[0]
        if on_progress is not None:
            on_progress(progress)

    def emit(percent: float, stage: str, message: str) -> None:
        # ``percent`` remains the historical overall milestone for callers/tests.
        del percent
        if stage == "done":
            tracker.stage = "done"
            tracker.message = message
            for step in tracker.steps:
                if step.status.value == "running":
                    tracker.finish(step.name)
                elif step.status.value == "pending":
                    tracker.skip(step.name)
            publish(tracker.snapshot())
            return
        current = next((step for step in tracker.steps if step.name == stage), None)
        if current is not None and current.status.value == "running":
            publish(tracker.update(stage, percent=current.percent, message=message))
            return
        for step in tracker.steps:
            if step.status.value == "running" and step.name != stage:
                tracker.finish(step.name)
        publish(tracker.start(stage, message, percent=0.0))

    try:
        validate_output_path(params.output_path, params.base_path, params.donor_path)
    except Exception as exc:
        raise JobPipelineError("unsafe_output", str(exc), stage="validate") from exc

    if not params.base_path.is_file():
        raise JobPipelineError(
            "base_missing",
            f"Base media not found: {params.base_path}",
            stage="validate",
        )
    if not params.donor_path.is_file():
        raise JobPipelineError(
            "donor_missing",
            f"Donor media not found: {params.donor_path}",
            stage="validate",
        )

    work = Path(record.workspace or (store.job_dir(job_id) / "workspace"))
    work.mkdir(parents=True, exist_ok=True)
    record.workspace = work
    record.state = JobState.RUNNING
    record.started_at = record.started_at or utc_now()
    store.save(record)

    try:
        _check_cancel(store, job_id)
        emit(5.0, "inspect", "Reading base duration and audio streams")
        inspection = inspect_media(params.base_path, settings=cfg)
        base_duration = inspection.duration_seconds
        if base_duration is None or base_duration <= 0:
            raise JobPipelineError(
                "base_duration",
                "Could not determine base media duration.",
                stage="inspect",
            )
        record.notes.append(f"base_duration={base_duration:.3f}s")
        try:
            donor_info = inspect_media(params.donor_path, settings=cfg)
            base_audio_idx = resolve_audio_stream_index(
                inspection,
                language=params.base_audio_language,
                stream_index=params.base_audio_stream,
            )
            donor_match_idx = resolve_audio_stream_index(
                donor_info,
                language=params.donor_match_language,
                stream_index=params.donor_match_stream,
            )
            donor_graft_idx = resolve_audio_stream_index(
                donor_info,
                language=params.donor_audio_language,
                stream_index=params.donor_audio_stream,
            )
        except AudioStreamSelectError as exc:
            raise JobPipelineError(
                "audio_stream_select",
                str(exc),
                stage="inspect",
            ) from exc
        same_language = match_languages_equal(
            params.base_audio_language,
            params.donor_match_language,
        )
        # When the user picked streams (not languages), still detect shared match lang.
        if (
            not same_language
            and (
                params.base_audio_stream is not None
                or params.donor_match_stream is not None
                or params.base_audio_language
                or params.donor_match_language
            )
            and base_audio_idx is not None
            and donor_match_idx is not None
        ):
            base_lang = inspection.audio_streams[base_audio_idx].language
            donor_lang = donor_info.audio_streams[donor_match_idx].language
            same_language = match_languages_equal(base_lang, donor_lang)
        record.notes.append(
            "audio_streams: "
            f"base_match={base_audio_idx!s} "
            f"donor_match={donor_match_idx!s} "
            f"donor_graft={donor_graft_idx!s} "
            f"same_language_audio={same_language}"
        )
        store.save(record)

        _check_cancel(store, job_id)
        emit(15.0, "align", "Detecting alignment")
        align_dir = work / "align"
        align_dir.mkdir(parents=True, exist_ok=True)

        def _on_align_progress(step_percent: float, message: str) -> None:
            publish(tracker.update("align", percent=step_percent, message=message))

        alignment = detect_alignment(
            params.base_path,
            params.donor_path,
            align_dir,
            settings=cfg,
            use_video=params.use_video,
            force_head_tail_lock=params.force_head_tail_lock,
            auto_linear_lock=params.auto_linear_lock,
            user_head_tail_locks=parse_user_head_tail_locks(
                head_base=params.head_lock_base,
                head_donor=params.head_lock_donor,
                tail_base=params.tail_lock_base,
                tail_donor=params.tail_lock_donor,
                shot_cut=params.lock_by_shot_cut,
                shot_window_seconds=params.lock_shot_window,
            ),
            base_audio_stream_index=base_audio_idx,
            donor_match_stream_index=donor_match_idx,
            same_language_audio=same_language,
            on_progress=_on_align_progress,
        )
        publish(tracker.finish("align", "Alignment ready"))
        alignment_path = align_dir / "alignment.json"
        alignment_path.write_text(
            alignment.model_dump_json(indent=2) + "\n",
            encoding="utf-8",
        )
        record.artifacts["alignment_json"] = alignment_path
        store.save(record)

        _check_cancel(store, job_id)
        emit(45.0, "reconstruct", "Reconstructing donor audio on base timeline")
        recon_dir = work / "reconstruct"
        recon = reconstruct_donor_audio(
            params.donor_path,
            alignment,
            recon_dir,
            base_duration=float(base_duration),
            settings=cfg,
            audio_stream_index=donor_graft_idx,
            base_audio_stream_index=base_audio_idx,
        )
        publish(tracker.finish("reconstruct", "Donor audio reconstructed"))
        record.artifacts["reconstructed_wav"] = recon.output_wav
        if recon.output_wav.with_name("processing_report.json").is_file():
            record.artifacts["processing_report"] = recon.output_wav.with_name(
                "processing_report.json"
            )
        store.save(record)

        donor_audio = recon.output_wav
        run_fine_warp, fine_warp_note = resolve_job_fine_warp(
            params.fine_warp,
            alignment_path,
        )
        if run_fine_warp:
            _check_cancel(store, job_id)
            emit(70.0, "fine_warp", "Fine-warping reconstructed audio vs base reference")
            fine_dir = work / "fine-warp"
            fine = fine_warp_reconstructed_audio(
                params.base_path,
                recon.output_wav,
                fine_dir,
                settings=cfg,
                base_audio_stream_index=base_audio_idx,
            )
            donor_audio = fine.output_wav
            publish(tracker.finish("fine_warp", "Fine-warp complete"))
            record.artifacts["fine_warped_wav"] = fine.output_wav
            if fine.plan_json is not None:
                record.artifacts["fine_warp_plan"] = fine.plan_json
            store.save(record)
        else:
            tracker.skip("fine_warp", fine_warp_note)
            record.notes.append(fine_warp_note)

        _check_cancel(store, job_id)
        emit(85.0, "mux", "Muxing output MKV")
        out = mux_mkv(
            params.base_path,
            donor_audio,
            params.output_path,
            settings=cfg,
            donor_language=params.donor_language,
            donor_title=params.donor_title,
        )
        publish(tracker.finish("mux", "Output MKV muxed"))
        record.artifacts["output_mkv"] = out
        store.save(record)

        _check_cancel(store, job_id)
        out = _maybe_optimize_after_mux(
            record,
            store,
            cfg,
            work=work,
            output=out,
            emit=emit,
            tracker=tracker,
            publish=publish,
        )

        _check_cancel(store, job_id)
        emit(96.0, "sync_audit", "Auditing grafted-vs-base sync on output MKV")
        audit_dir = work / "sync-audit"
        try:
            audit = audit_grafted_media(
                out,
                settings=cfg,
                base_language=params.base_audio_language or "eng",
                graft_language=params.donor_language,
                base_stream=params.base_audio_stream,
                work_dir=audit_dir,
            )
        except Exception as exc:
            raise JobPipelineError(
                "sync_audit_error",
                f"Post-mux sync audit failed: {exc}",
                stage="sync_audit",
            ) from exc
        audit_path = write_sync_audit(audit, audit_dir / "sync_audit.json")
        record.artifacts["sync_audit"] = audit_path
        record.notes.append(audit.summary_line())
        if audit.status == "fail":
            emit(97.0, "sync_audit", "Correcting residual lag on output MKV")
            try:
                correction = correct_grafted_media(
                    out,
                    settings=cfg,
                    base_language=params.base_audio_language or "eng",
                    graft_language=params.donor_language,
                    base_stream=params.base_audio_stream,
                    work_dir=audit_dir / "correct",
                    output_path=out,
                    audit=audit,
                )
            except Exception as exc:
                raise JobPipelineError(
                    "sync_audit_error",
                    f"Post-mux sync correction failed: {exc}",
                    stage="sync_audit",
                ) from exc
            if correction.applied:
                record.notes.append(
                    f"Sync correction applied ({correction.reason}); "
                    f"{correction.audit.summary_line()}"
                )
                audit = correction.audit
                audit_path = write_sync_audit(audit, audit_dir / "sync_audit.json")
                record.artifacts["sync_audit"] = audit_path
                record.artifacts["output_mkv"] = out
            else:
                record.notes.append(f"Sync correction skipped: {correction.reason}")
        if audit.status == "fail":
            detail = "; ".join(f.message for f in audit.findings if f.severity == "error")
            raise JobPipelineError(
                "sync_audit_failed",
                detail or audit.summary_line(),
                stage="sync_audit",
            )
        if audit.status == "review":
            record.notes.append("Sync audit needs review.")
        publish(tracker.finish("sync_audit", audit.summary_line()))
        store.save(record)

        if cleanup_workspace_on_success:
            _cleanup_intermediates(work)
            record.notes.append("Cleaned intermediate workspace files after success.")

        emit(100.0, "done", "Job succeeded")
        record.state = JobState.SUCCEEDED
        record.finished_at = utc_now()
        store.save(record)
        return record

    except JobCancelled:
        record.state = JobState.CANCELLED
        record.finished_at = utc_now()
        record.progress = JobProgress(
            percent=record.progress.percent,
            stage=record.progress.stage,
            message="Cancelled",
        )
        record.notes.append("Cancelled cooperatively between stages.")
        store.save(record)
        return record
    except JobPipelineError as exc:
        record.state = JobState.FAILED
        record.finished_at = utc_now()
        record.error = JobError(code=exc.code, message=str(exc), stage=exc.stage)
        record.progress.message = str(exc)
        if record.progress.stage:
            publish(tracker.fail(record.progress.stage, str(exc)))
        store.save(record)
        return record
    except Exception as exc:
        logger.exception("Job %s failed", job_id)
        record.state = JobState.FAILED
        record.finished_at = utc_now()
        record.error = JobError(
            code="internal",
            message=str(exc),
            stage=record.progress.stage or None,
        )
        record.progress.message = str(exc)
        if record.progress.stage:
            publish(tracker.fail(record.progress.stage, str(exc)))
        store.save(record)
        return record


def _maybe_optimize_after_mux(
    record: JobRecord,
    store: JobStore,
    cfg: Settings,
    *,
    work: Path,
    output: Path,
    emit: EmitFn,
    tracker: GraftProgressTracker,
    publish: Callable[[JobProgress], None],
) -> Path:
    """Run archive optimize when size/codec policy says it is worth it."""
    params = record.params
    enabled = (
        cfg.jobs_optimize_after_mux
        if params.optimize_after_mux is None
        else params.optimize_after_mux
    )
    mux_info = inspect_media(output, settings=cfg)
    decision = should_optimize_output(
        output,
        mux_info,
        enabled=enabled,
        size_threshold_bytes=cfg.optimize_size_threshold_bytes,
        skip_efficient_max_bitrate_bps=cfg.optimize_skip_efficient_max_bitrate_bps,
    )
    record.notes.append(f"optimize_decision: {decision.reason}")
    store.save(record)

    if not decision.should_run:
        publish(tracker.skip("optimize", decision.reason))
        return output

    profile = OptimizeProfile(str(cfg.jobs_optimize_profile).strip().lower())
    size_before = output.stat().st_size
    emit(92.0, "optimize", f"Optimizing oversized output ({profile.value})")
    opt_tmp = work / "optimized.mkv"

    def _on_optimize_progress(progress: OptimizeProgress) -> None:
        eta = ""
        if progress.eta_seconds is not None:
            eta = f", ETA {int(progress.eta_seconds)}s"
        publish(
            tracker.update(
                "optimize",
                percent=progress.percent,
                message=f"Optimizing {progress.percent:.0f}%{eta}",
            )
        )

    optimize_mkv(
        output,
        opt_tmp,
        profile=profile,
        settings=cfg,
        on_progress=_on_optimize_progress,
    )
    output.unlink(missing_ok=True)
    opt_tmp.replace(params.output_path)
    final = Path(params.output_path)
    size_after = final.stat().st_size if final.is_file() else 0
    record.artifacts["output_mkv"] = final
    record.notes.append(
        f"optimize applied profile={profile.value} "
        f"size_before={size_before} size_after={size_after}"
    )
    publish(tracker.finish("optimize", "Optimize complete"))
    store.save(record)
    return final


def _cleanup_intermediates(workspace: Path) -> None:
    """Remove bulky intermediates; keep JSON plans/reports if present."""
    for name in ("align", "reconstruct", "fine-warp", "sync-audit"):
        path = workspace / name
        if not path.is_dir():
            continue
        for pattern in ("*.wav", "*.png"):
            for item in path.rglob(pattern):
                try:
                    item.unlink(missing_ok=True)
                except OSError:
                    pass
        # Drop empty frame dirs if any
        for child in sorted(path.rglob("*"), reverse=True):
            if child.is_dir():
                try:
                    child.rmdir()
                except OSError:
                    pass


def alignment_used_head_tail_lock(alignment_path: Path) -> bool:
    """Return True when ``alignment.json`` records a head/tail lock recipe."""
    try:
        payload = json.loads(alignment_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    evidence = payload.get("evidence") if isinstance(payload, dict) else None
    if not isinstance(evidence, dict):
        return False
    return bool(evidence.get("head_tail_lock"))


def resolve_job_fine_warp(
    requested: bool | None,
    alignment_path: Path,
) -> tuple[bool, str]:
    """Decide whether to run fine-warp for this job.

    ``None`` means auto: run on every recipe, including head/tail lock.
    Explicit ``True`` / ``False`` always win.
    """
    if requested is True:
        return True, "fine_warp enabled by job params"
    if requested is False:
        return False, "fine_warp skipped by job params"
    _ = alignment_path
    return True, "fine_warp enabled by default"


def cli_fine_warp_request(*, skip_fine_warp: bool, force_fine_warp: bool) -> bool | None:
    """Map CLI flags to JobParams.fine_warp (None = auto)."""
    if skip_fine_warp and force_fine_warp:
        raise ValueError("Use only one of --fine-warp and --skip-fine-warp.")
    if skip_fine_warp:
        return False
    if force_fine_warp:
        return True
    return None


def _fine_warp_key(fine_warp: bool | None) -> str:
    if fine_warp is None:
        return "auto"
    return str(int(fine_warp))


def default_idempotency_key(
    base: Path,
    donor: Path,
    output: Path,
    *,
    use_video: bool,
    fine_warp: bool | None,
    force_head_tail_lock: bool = False,
    auto_linear_lock: bool = False,
    head_lock_base: float | None = None,
    head_lock_donor: float | None = None,
    tail_lock_base: float | None = None,
    tail_lock_donor: float | None = None,
    lock_by_shot_cut: bool = False,
    lock_shot_window: float = 1.0,
    optimize_after_mux: bool | None = None,
    base_audio_language: str | None = None,
    base_audio_stream: int | None = None,
    donor_match_language: str | None = None,
    donor_match_stream: int | None = None,
    donor_audio_language: str | None = None,
    donor_audio_stream: int | None = None,
) -> str:
    """Stable key for identical graft submissions."""
    opt = "default" if optimize_after_mux is None else str(int(optimize_after_mux))
    parts = [
        str(Path(base).resolve()),
        str(Path(donor).resolve()),
        str(Path(output).resolve()),
        f"video={int(use_video)}",
        f"fine={_fine_warp_key(fine_warp)}",
        f"optimize={opt}",
        f"base_a={base_audio_language or ''}:{base_audio_stream!s}",
        f"donor_match={donor_match_language or ''}:{donor_match_stream!s}",
        f"donor_graft={donor_audio_language or ''}:{donor_audio_stream!s}",
    ]
    if force_head_tail_lock:
        parts.append("force_head_tail=1")
    if auto_linear_lock:
        parts.append("auto_linear=1")
    if (
        any(
            v is not None
            for v in (head_lock_base, head_lock_donor, tail_lock_base, tail_lock_donor)
        )
        or lock_by_shot_cut
    ):
        parts.append(
            "user_locks="
            f"{head_lock_base!s}:{head_lock_donor!s}:"
            f"{tail_lock_base!s}:{tail_lock_donor!s}:"
            f"shot={int(lock_by_shot_cut)}:win={lock_shot_window!s}"
        )
    return "|".join(parts)
