"""High-level alignment detection for base/donor media pairs."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from pathlib import Path

import numpy as np

from jarvis_media_processor.alignment.activity_sync import (
    ActivitySyncResult,
    activity_sync_trusted_for_pairs,
    activity_time_pairs,
    estimate_speed_offset_activity,
)
from jarvis_media_processor.alignment.audio_refine import refine_alignment_audio_offset
from jarvis_media_processor.alignment.auto_linear_lock import (
    evaluate_auto_linear_lock_from_report,
)
from jarvis_media_processor.alignment.curve_walk import CurveLock
from jarvis_media_processor.alignment.estimate import (
    ChunkTimingHint,
    bridge_missing_base_gaps,
    bridge_surplus_donor_gaps,
    close_donor_continuous_seams,
    estimate_alignment,
    estimate_alignment_visual_first,
    sanitize_alignment_segments,
    subtract_base_intervals,
)
from jarvis_media_processor.alignment.evidence import (
    TimePair,
    filter_pairs_excluding_donor,
    landmark_time_pairs,
    merge_evidence,
    visual_time_pairs,
)
from jarvis_media_processor.alignment.head_tail_lock import (
    HeadTailLockError,
    HeadTailLockResult,
    UserHeadTailLockSpec,
    alignment_from_head_tail_lock,
    evaluate_head_tail_lock_from_report,
    evaluate_user_head_tail_locks_from_report,
)
from jarvis_media_processor.alignment.models import AlignmentDocument, TimelineInterval
from jarvis_media_processor.alignment.same_language_audio import (
    build_same_language_audio_pairs,
    refine_same_language_constant_speed,
)
from jarvis_media_processor.alignment.unrelated import (
    apply_unrelated_to_document,
    complementary_donor_intervals,
    detect_curve_gaps,
    slice_envelope,
)
from jarvis_media_processor.audio import analyze_media_audio, analyze_wav_file
from jarvis_media_processor.audio.models import AcousticLandmark, AudioAnalysisArtifact
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.video import match_perceived_visuals, perceive_media_visuals
from jarvis_media_processor.video.activity import ActivityEnvelope
from jarvis_media_processor.video.confirm import make_frame_confirmer
from jarvis_media_processor.video.models import FrameCorrespondence, VisualMatchReport

logger = logging.getLogger(__name__)


def _lock_for_donor_chunk(
    locks: list[CurveLock],
    start: float,
    end: float,
) -> CurveLock | None:
    """Pick the walk lock that belongs to a donor keep-range.

    Blind cross-correlation of a mid-timeline donor slice against the full base
    often latches onto a false offset; the curve-walk resume lock is trusted.

    Prefer the lock closest to the chunk start on the donor timeline — that is
    the post-gap / head resume — not a later speed-refine that may have
    wandered back toward a pre-gap offset.
    """
    if not locks:
        return None
    inside = [lock for lock in locks if start - 1e-6 <= lock.donor_time <= end + 1e-6]
    if inside:
        return min(
            inside,
            key=lambda lock: (abs(lock.donor_time - start), -lock.score),
        )
    mid = 0.5 * (start + end)
    return min(locks, key=lambda lock: abs(lock.donor_time - mid))


def _envelope_from_report(
    times: list[float],
    values: list[float],
    *,
    sample_period: float,
) -> ActivityEnvelope | None:
    if len(times) < 4 or len(times) != len(values):
        return None
    return ActivityEnvelope(
        times=np.asarray(times, dtype=np.float64),
        values=np.asarray(values, dtype=np.float64),
        sample_period=sample_period,
    )


def _timing_hints_from_locks(
    locks: list[CurveLock] | None,
    *,
    min_score: float = 0.5,
) -> list[ChunkTimingHint]:
    """Convert trusted curve-walk locks into chunk recovery hints.

    Weak locks are omitted — the same gate as activity TimePairs — so a
    low-score offset≈0 lock cannot steer per-chunk recovery.
    """
    if not locks:
        return []
    hints: list[ChunkTimingHint] = []
    for lock in locks:
        if float(lock.score) < float(min_score):
            continue
        hints.append(
            ChunkTimingHint(
                speed=float(lock.speed),
                offset_seconds=float(lock.offset_seconds),
                score=float(lock.score),
                donor_time=float(lock.donor_time),
            )
        )
    return hints


def lag_step_gap_blocks_seam_close(doc: AlignmentDocument) -> bool:
    """True when a same-language lag step left a base gap that must stay open."""
    if "same_language_lag_step_delta" in doc.evidence:
        return True
    return any("lag_step" in (item.reason or "") for item in doc.uncertain_intervals)


def detect_alignment_from_artifacts(
    base_audio: AudioAnalysisArtifact,
    donor_audio: AudioAnalysisArtifact,
    *,
    visual_matches: list[FrameCorrespondence] | None = None,
    activity_pairs: list[TimePair] | None = None,
    unrelated_donor_intervals: list[TimelineInterval] | None = None,
    missing_base_intervals: list[TimelineInterval] | None = None,
    walk_locks: list[CurveLock] | None = None,
    base_path: Path | None = None,
    donor_path: Path | None = None,
    inlier_tolerance: float = 0.12,
    visual_inlier_tolerance: float = 1.5,
    min_visual_pairs: int = 8,
    visual_min_inlier_ratio: float = 0.55,
    audio_downweight: float = 0.2,
    same_language_audio: bool = False,
    speed_min: float = 0.85,
    speed_max: float = 1.2,
    audio_refine_window_seconds: float = 2.0,
    audio_refine_min_score: float = 0.05,
    refine_audio_offset: bool = True,
    activity_pair_min_score: float = 0.5,
) -> AlignmentDocument:
    """Run visual-first escalating sync using precomputed analysis artifacts."""
    excluded = [
        (item.start, item.end)
        for item in (unrelated_donor_intervals or [])
        if item.timeline == "donor"
    ]
    same_language_notes: list[str] = []
    if same_language_audio:
        raw_audio_pairs, _prior, same_language_notes = build_same_language_audio_pairs(
            base_audio,
            donor_audio,
        )
        audio_pairs = filter_pairs_excluding_donor(raw_audio_pairs, excluded)
    else:
        audio_pairs = filter_pairs_excluding_donor(
            landmark_time_pairs(base_audio.landmarks, donor_audio.landmarks),
            excluded,
        )
    phash_pairs = filter_pairs_excluding_donor(
        visual_time_pairs(visual_matches or []),
        excluded,
    )
    visual_pairs = merge_evidence(
        filter_pairs_excluding_donor(activity_pairs or [], excluded),
        phash_pairs,
    )
    if visual_matches or activity_pairs:
        doc = estimate_alignment_visual_first(
            visual_pairs,
            audio_pairs,
            base_duration=base_audio.duration_seconds,
            donor_duration=donor_audio.duration_seconds,
            audio_inlier_tolerance=inlier_tolerance,
            visual_inlier_tolerance=visual_inlier_tolerance,
            min_visual_pairs=min_visual_pairs,
            visual_min_inlier_ratio=visual_min_inlier_ratio,
            audio_downweight=audio_downweight,
            same_language_audio=same_language_audio,
            speed_min=speed_min,
            speed_max=speed_max,
            donor_exclude=excluded or None,
            timing_hints=_timing_hints_from_locks(walk_locks, min_score=activity_pair_min_score),
        )
    else:
        # Same-language constrained landmarks are noisier than visual locks; a
        # slightly wider inlier band + lower coverage gate lets the global
        # prior (often PAL 0.96) win instead of a fragmented piecewise map.
        audio_tol = float(inlier_tolerance)
        audio_min_ratio = 0.85
        if same_language_audio:
            audio_tol = max(audio_tol, 3.0)
            audio_min_ratio = 0.55
        doc = estimate_alignment(
            audio_pairs,
            base_duration=base_audio.duration_seconds,
            donor_duration=donor_audio.duration_seconds,
            inlier_tolerance=audio_tol,
            min_inlier_ratio=audio_min_ratio,
            speed_min=speed_min,
            speed_max=speed_max,
        )
    if same_language_notes:
        doc.notes = list(same_language_notes) + list(doc.notes)
        evidence = dict(doc.evidence)
        evidence["same_language_audio"] = 1
        evidence["same_language_audio_pairs"] = float(len(audio_pairs))
        doc.evidence = evidence
    if same_language_audio:
        # Bake a film-wide residual into the affine so reconstruct starts
        # closer before fine-warp polish.
        doc = refine_same_language_constant_speed(doc, base_audio, donor_audio)
    excluded_for_bridge = list(excluded)
    bridges, recovered_surplus, bridge_notes = bridge_surplus_donor_gaps(
        doc.segments,
        excluded_for_bridge,
        base_duration=base_audio.duration_seconds,
    )
    if bridges:
        doc.segments = sorted(
            list(doc.segments) + bridges,
            key=lambda s: (s.base_start, s.donor_start),
        )
        doc.notes = list(doc.notes) + bridge_notes
        evidence = dict(doc.evidence)
        evidence["bridged_surplus_chunks"] = len(bridges)
        doc.evidence = evidence
        for note in bridge_notes:
            logger.info("%s", note)

    recovered_set = {(round(a, 3), round(b, 3)) for a, b in recovered_surplus}

    def _is_recovered(item: TimelineInterval) -> bool:
        key = (round(float(item.start), 3), round(float(item.end), 3))
        return key in recovered_set

    unrelated_kept = [
        item
        for item in (unrelated_donor_intervals or [])
        if item.timeline != "donor" or not _is_recovered(item)
    ]
    # Trim missing by surplus bridges first, then try neighbor fill of residuals.
    missing_after_surplus = subtract_base_intervals(
        list(missing_base_intervals or []),
        [(seg.base_start, seg.base_end) for seg in bridges],
    )
    missing_tuples = [
        (float(item.start), float(item.end))
        for item in missing_after_surplus
        if item.timeline == "base"
    ]
    missing_bridges, recovered_missing, missing_notes = bridge_missing_base_gaps(
        doc.segments,
        missing_tuples,
        donor_duration=donor_audio.duration_seconds,
    )
    if missing_bridges:
        doc.segments = sorted(
            list(doc.segments) + missing_bridges,
            key=lambda s: (s.base_start, s.donor_start),
        )
        doc.notes = list(doc.notes) + missing_notes
        evidence = dict(doc.evidence)
        evidence["bridged_missing_chunks"] = len(missing_bridges)
        doc.evidence = evidence
        for note in missing_notes:
            logger.info("%s", note)
    elif missing_notes:
        doc.notes = list(doc.notes) + missing_notes

    # Drop nested base keeps, fix adjacent donor rewinds, drop duplicate donor.
    sanitized, sanitize_notes = sanitize_alignment_segments(doc.segments)
    if sanitize_notes:
        doc.segments = sanitized
        doc.notes = list(doc.notes) + sanitize_notes
        evidence = dict(doc.evidence)
        evidence["sanitized_segment_notes"] = len(sanitize_notes)
        doc.evidence = evidence
        for note in sanitize_notes:
            if note.startswith(("Dropped ", "Resolved ", "Removed ", "Skipped donor-rewind")):
                logger.info("%s", note)

    # Donor-continuous base seams: slow both neighbors by one common factor.
    # Skip when a same-language lag step left an intentional base gap. The
    # donor stays continuous across that gap; closing it would collapse the
    # two offsets back into one affine.
    skip_seam_close = lag_step_gap_blocks_seam_close(doc)
    if skip_seam_close:
        doc.notes = list(doc.notes) + [
            "Skipped donor-continuous seam close (same-language lag-step gap)."
        ]
        seam_closed = 0
    else:
        closed_segments, seam_notes = close_donor_continuous_seams(doc.segments)
        seam_closed = sum(1 for n in seam_notes if n.startswith("Closed donor-continuous seam"))
        if seam_closed:
            doc.segments = closed_segments
            doc.notes = list(doc.notes) + seam_notes
            evidence = dict(doc.evidence)
            evidence["closed_donor_continuous_seams"] = seam_closed
            doc.evidence = evidence
            for note in seam_notes:
                if note.startswith("Closed donor-continuous seam"):
                    logger.info("%s", note)
        elif seam_notes:
            doc.notes = list(doc.notes) + seam_notes

    # Any residual missing must not overlap Spanish placements (incl. bridges).
    missing_kept = subtract_base_intervals(
        missing_after_surplus,
        [(seg.base_start, seg.base_end) for seg in doc.segments],
    )
    if unrelated_kept or missing_kept:
        apply_unrelated_to_document(
            doc,
            unrelated_kept,
            missing_base=missing_kept or None,
        )
    elif (bridges or missing_bridges or seam_closed) and not unrelated_kept and not missing_kept:
        # All structural edits recovered — clear empty lists on the doc.
        doc.unrelated_donor_intervals = []
        doc.missing_base_intervals = []
        evidence = dict(doc.evidence)
        evidence["unrelated_donor_spans"] = 0
        evidence["unrelated_donor_seconds"] = 0
        evidence["missing_base_spans"] = 0
        doc.evidence = evidence
    if refine_audio_offset and (visual_matches or activity_pairs):
        doc, refinement = refine_alignment_audio_offset(
            doc,
            base_audio,
            donor_audio,
            window_seconds=audio_refine_window_seconds,
            min_score=audio_refine_min_score,
        )
        if refinement.applied:
            logger.info(
                "Audio fine-offset Δ=%+.3fs score=%.3f",
                refinement.delta_seconds,
                refinement.score,
            )
    doc.base_path = base_path or base_audio.source_path
    doc.donor_path = donor_path or donor_audio.source_path
    return doc


def _activity_pairs_from_report(
    report: VisualMatchReport,
    *,
    settings: Settings | None = None,
) -> tuple[
    list[TimePair],
    ActivitySyncResult | None,
    list[TimelineInterval],
    list[TimelineInterval],
    list[CurveLock],
    list[str],
]:
    cfg = settings or get_settings()
    period = float(report.params.get("activity_sample_period", 1.0) or 1.0)
    base_env = _envelope_from_report(
        report.base_activity_times,
        report.base_activity_values,
        sample_period=period,
    )
    donor_env = _envelope_from_report(
        report.donor_activity_times,
        report.donor_activity_values,
        sample_period=period,
    )
    if base_env is None or donor_env is None:
        return [], None, [], [], [], []
    frame_confirm = None
    if report.base_frames and report.donor_frames:
        frame_confirm = make_frame_confirmer(
            report.base_frames,
            report.donor_frames,
            max_distance=int(cfg.video_match_max_distance),
            max_time_delta=max(2.0, 1.5 / max(cfg.video_sample_fps, 0.1)),
        )
    walk = detect_curve_gaps(
        base_env,
        donor_env,
        window_seconds=cfg.alignment_unrelated_window_seconds,
        hop_seconds=cfg.alignment_unrelated_hop_seconds,
        min_score=cfg.alignment_unrelated_min_score,
        min_span_seconds=cfg.alignment_unrelated_min_span_seconds,
        max_surplus_seconds=cfg.alignment_unrelated_max_surplus_seconds,
        missing_base_fill_seconds=cfg.alignment_missing_base_fill_seconds,
        confirm_seconds=cfg.alignment_curve_confirm_seconds,
        frame_confirm=frame_confirm,
    )
    unrelated = walk.unrelated_donor_intervals
    missing_base = walk.missing_base_intervals
    walk_notes = list(walk.notes)
    for note in walk_notes:
        logger.info("Curve walk: %s", note)

    # Fit activity sync per contiguous donor chunk outside ads.
    coarse = estimate_speed_offset_activity(
        base_env,
        donor_env,
        speed_min=cfg.alignment_speed_min,
        speed_max=cfg.alignment_speed_max,
    )
    donor_duration = float(donor_env.times[-1]) if donor_env.times.size else 0.0
    chunks = complementary_donor_intervals(donor_duration, unrelated)
    pairs: list[TimePair] = []
    sync = coarse
    best_chunk_score = -1.0
    min_pair_score = float(cfg.alignment_activity_pair_min_score)
    skipped_weak_chunks = 0
    for start, end in chunks:
        chunk = slice_envelope(donor_env, start, end)
        if chunk is None:
            continue
        walk_lock = _lock_for_donor_chunk(walk.locks, start, end)
        if walk_lock is not None:
            chunk_sync = ActivitySyncResult(
                speed=float(walk_lock.speed),
                offset_seconds=float(walk_lock.offset_seconds),
                score=float(walk_lock.score),
                method="curve_walk_lock",
            )
        else:
            chunk_sync = estimate_speed_offset_activity(
                base_env,
                chunk,
                speed_min=cfg.alignment_speed_min,
                speed_max=cfg.alignment_speed_max,
            )
        if activity_sync_trusted_for_pairs(chunk_sync, min_score=min_pair_score):
            pairs.extend(activity_time_pairs(base_env, chunk, sync=chunk_sync))
        else:
            skipped_weak_chunks += 1
            walk_notes.append(
                f"Skipped activity pairs for donor {start:.1f}-{end:.1f}s "
                f"(score={chunk_sync.score:.3f} < {min_pair_score:.2f}; "
                f"method={chunk_sync.method})."
            )
        if chunk_sync.score > best_chunk_score:
            best_chunk_score = chunk_sync.score
            sync = chunk_sync
    if not chunks:
        if activity_sync_trusted_for_pairs(sync, min_score=min_pair_score):
            pairs = activity_time_pairs(base_env, donor_env, sync=sync)
        else:
            skipped_weak_chunks += 1
            walk_notes.append(
                f"Skipped activity pairs for full donor "
                f"(score={sync.score:.3f} < {min_pair_score:.2f}; "
                f"method={sync.method})."
            )
    if skipped_weak_chunks:
        logger.info(
            "Gated %d weak activity chunk(s) below pair min_score=%.2f",
            skipped_weak_chunks,
            min_pair_score,
        )
    logger.info(
        "Activity sync method=%s speed=%.4f offset=%.3fs score=%.3f pairs=%d "
        "unrelated=%d missing_base=%d chunks=%d",
        sync.method,
        sync.speed,
        sync.offset_seconds,
        sync.score,
        len(pairs),
        len(unrelated),
        len(missing_base),
        len(chunks),
    )
    return pairs, sync, unrelated, missing_base, list(walk.locks), walk_notes


def _automatic_head_tail_lock(
    report: object,
    *,
    auto_linear_lock: bool,
) -> HeadTailLockResult:
    """Choose appearance strategy-0, then the line-first automatic lock."""
    if auto_linear_lock:
        return evaluate_auto_linear_lock_from_report(report)
    lock = evaluate_head_tail_lock_from_report(report)
    if lock.accepted:
        return lock
    linear = evaluate_auto_linear_lock_from_report(report)
    if linear.accepted:
        linear.notes = [
            f"Strategy-0 head/tail lock fallback ({lock.status}).",
            *lock.notes,
            *linear.notes,
        ]
        return linear
    if linear.speed is not None and lock.speed is None:
        linear.notes = [
            f"Strategy-0 head/tail lock fallback ({lock.status}).",
            *lock.notes,
            *linear.notes,
        ]
        return linear
    return lock


def detect_alignment(
    base_path: Path | str,
    donor_path: Path | str,
    workspace: Path | str,
    *,
    settings: Settings | None = None,
    use_video: bool = True,
    base_audio_stream_index: int | None = None,
    donor_match_stream_index: int | None = None,
    same_language_audio: bool = False,
    force_head_tail_lock: bool = False,
    auto_linear_lock: bool = False,
    user_head_tail_locks: UserHeadTailLockSpec | None = None,
    on_progress: Callable[[float, str], None] | None = None,
) -> AlignmentDocument:
    """Analyze base/donor media and emit an escalating alignment document.

    Args:
        base_path: Base media (timeline authority).
        donor_path: Donor media (audio to graft).
        workspace: Working directory for intermediate artifacts.
        settings: Optional settings override.
        use_video: If True, also gather visual match evidence when possible.
        base_audio_stream_index: Optional base audio stream for match analysis.
        donor_match_stream_index: Optional donor audio stream for match analysis
            (may differ from the graft/reconstruct stream).
        same_language_audio: When True, do not downweight audio landmarks vs visual.
        force_head_tail_lock: If True, emit the head/tail (start/end) lock recipe
            even when strategy-0 would fall back, provided a map can be built.
        auto_linear_lock: If True, skip appearance-based lock search and fit the
            automatic activity-coincidence line, then place head/tail locks on it.
        user_head_tail_locks: Optional user-pinned head/tail times. When set,
            strategy-0 uses those locks (optionally snapped to a unique shot cut)
            and skips automatic lock search.
        on_progress: Optional ``(percent, message)`` callback for align substeps.

    Returns:
        ``AlignmentDocument`` written under ``workspace``.
    """
    cfg = settings or get_settings()
    if force_head_tail_lock and not use_video:
        raise RuntimeError("force_head_tail_lock requires visual perception")
    if auto_linear_lock and not use_video:
        raise RuntimeError("auto_linear_lock requires visual perception")
    if user_head_tail_locks is not None and not use_video:
        raise RuntimeError("user head/tail locks require visual perception")
    if user_head_tail_locks is not None:
        user_head_tail_locks.validate()
    base = Path(base_path)
    donor = Path(donor_path)
    work = Path(workspace)
    work.mkdir(parents=True, exist_ok=True)

    def _progress(percent: float, message: str) -> None:
        if on_progress is not None:
            on_progress(percent, message)

    _progress(5.0, "Analyzing base audio")
    base_audio = analyze_media_audio(
        base,
        work / "audio_base",
        role="base",
        settings=cfg,
        audio_stream_index=base_audio_stream_index,
    )
    _progress(20.0, "Analyzing donor audio")
    donor_audio = analyze_media_audio(
        donor,
        work / "audio_donor",
        role="donor",
        settings=cfg,
        audio_stream_index=donor_match_stream_index,
    )

    visual_matches: list[FrameCorrespondence] = []
    activity_pairs: list[TimePair] = []
    unrelated_donor: list[TimelineInterval] = []
    missing_base: list[TimelineInterval] = []
    walk_locks: list[CurveLock] = []
    walk_notes: list[str] = []
    strategy0_notes: list[str] = []
    if use_video:
        try:
            visual_dir = work / "visual"
            _progress(35.0, "Sampling frames and activity envelopes")
            report = perceive_media_visuals(base, donor, visual_dir, settings=cfg)
            _progress(70.0, "Evaluating head/tail lock")
            visual_matches = report.matches
            if report.base_frames and report.donor_frames:
                if user_head_tail_locks is not None:
                    try:
                        lock = evaluate_user_head_tail_locks_from_report(
                            report,
                            user_head_tail_locks,
                            workspace=visual_dir / "shot_locks",
                            settings=cfg,
                        )
                    except HeadTailLockError as exc:
                        raise RuntimeError(str(exc)) from exc
                    cheap = alignment_from_head_tail_lock(
                        lock,
                        base_duration=float(base_audio.duration_seconds),
                        donor_duration=float(donor_audio.duration_seconds),
                        base_path=base.resolve(),
                        donor_path=donor.resolve(),
                        force=True,
                    )
                    if cheap is None:
                        raise RuntimeError(
                            "User head/tail locks could not build a recipe "
                            f"({lock.status})."
                        )
                else:
                    lock = _automatic_head_tail_lock(
                        report,
                        auto_linear_lock=auto_linear_lock,
                    )
                    cheap = alignment_from_head_tail_lock(
                        lock,
                        base_duration=float(base_audio.duration_seconds),
                        donor_duration=float(donor_audio.duration_seconds),
                        base_path=base.resolve(),
                        donor_path=donor.resolve(),
                        force=force_head_tail_lock,
                    )
                    if cheap is None and force_head_tail_lock:
                        raise RuntimeError(
                            "Forced head/tail lock could not build a recipe "
                            f"({lock.status})."
                        )
                if cheap is not None:
                    if cfg.alignment_audio_refine_window_seconds and report.base_frames:
                        cheap, refinement = refine_alignment_audio_offset(
                            cheap,
                            base_audio,
                            donor_audio,
                            window_seconds=cfg.alignment_audio_refine_window_seconds,
                            min_score=cfg.alignment_audio_refine_min_score,
                        )
                        if refinement.applied:
                            logger.info(
                                "Audio fine-offset Δ=%+.3fs score=%.3f",
                                refinement.delta_seconds,
                                refinement.score,
                            )
                    out = work / "alignment.json"
                    skip_note = (
                        "Dense visual matching skipped after user-pinned head/tail lock."
                        if user_head_tail_locks is not None
                        else (
                            "Dense visual matching skipped after forced head/tail lock."
                            if force_head_tail_lock and not lock.accepted
                            else (
                                "Dense visual matching skipped after automatic linear lock."
                                if str(lock.status).startswith("auto_linear")
                                else "Dense visual matching skipped after strategy-0 accept."
                            )
                        )
                    )
                    cheap.notes = list(cheap.notes) + [
                        skip_note,
                        "Post-export audit remains required after mux.",
                    ]
                    out.write_text(cheap.model_dump_json(indent=2) + "\n", encoding="utf-8")
                    logger.info(
                        "Alignment strategy-0 %s confidence=%.2f -> %s",
                        lock.status,
                        cheap.confidence,
                        out,
                    )
                    _progress(100.0, "Alignment strategy-0 accepted")
                    return cheap
                strategy0_notes = [
                    f"Strategy-0 head/tail lock fallback ({lock.status}).",
                    *lock.notes,
                ]
            elif (
                force_head_tail_lock
                or auto_linear_lock
                or user_head_tail_locks is not None
            ):
                raise RuntimeError(
                    "Head/tail lock needs sampled base and donor frames."
                )
            _progress(78.0, "Dense visual matching")
            report = match_perceived_visuals(report, visual_dir, settings=cfg)
            _progress(88.0, "Activity sync and curve-walk")
            visual_matches = report.matches
            (
                activity_pairs,
                activity_sync,
                unrelated_donor,
                missing_base,
                walk_locks,
                walk_notes,
            ) = _activity_pairs_from_report(report, settings=cfg)
            if activity_sync is not None:
                (work / "activity_sync.json").write_text(
                    json.dumps(
                        {
                            "method": activity_sync.method,
                            "speed": activity_sync.speed,
                            "offset_seconds": activity_sync.offset_seconds,
                            "score": activity_sync.score,
                            "pair_count": len(activity_pairs),
                            "unrelated_donor_intervals": [
                                {
                                    "start": item.start,
                                    "end": item.end,
                                    "reason": item.reason,
                                }
                                for item in unrelated_donor
                            ],
                            "missing_base_intervals": [
                                {
                                    "start": item.start,
                                    "end": item.end,
                                    "reason": item.reason,
                                }
                                for item in missing_base
                            ],
                            "curve_walk_notes": walk_notes,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
        except Exception as exc:  # noqa: BLE001 - video is optional evidence
            if (
                force_head_tail_lock
                or auto_linear_lock
                or user_head_tail_locks is not None
            ):
                raise
            logger.warning("Visual matching skipped: %s", exc)

    _progress(94.0, "Estimating alignment recipe")
    doc = detect_alignment_from_artifacts(
        base_audio,
        donor_audio,
        visual_matches=visual_matches,
        activity_pairs=activity_pairs,
        unrelated_donor_intervals=unrelated_donor,
        missing_base_intervals=missing_base,
        walk_locks=walk_locks,
        base_path=base.resolve(),
        donor_path=donor.resolve(),
        inlier_tolerance=cfg.alignment_inlier_tolerance_seconds,
        visual_inlier_tolerance=cfg.alignment_visual_inlier_tolerance_seconds,
        min_visual_pairs=cfg.alignment_visual_min_pairs,
        visual_min_inlier_ratio=cfg.alignment_visual_min_inlier_ratio,
        audio_downweight=cfg.alignment_audio_downweight,
        same_language_audio=same_language_audio,
        speed_min=cfg.alignment_speed_min,
        speed_max=cfg.alignment_speed_max,
        audio_refine_window_seconds=cfg.alignment_audio_refine_window_seconds,
        audio_refine_min_score=cfg.alignment_audio_refine_min_score,
        refine_audio_offset=bool(visual_matches or activity_pairs),
        activity_pair_min_score=cfg.alignment_activity_pair_min_score,
    )
    if strategy0_notes:
        doc.notes = strategy0_notes + list(doc.notes)
        evidence = dict(doc.evidence)
        evidence["head_tail_lock"] = 0
        doc.evidence = evidence
    if walk_notes:
        # Keep decision trail on the alignment doc (also in activity_sync.json).
        decision_notes = [
            n
            for n in walk_notes
            if n.startswith("Break decision")
            or n.startswith("Rejected surplus")
            or n.startswith("Surplus donor")
            or n.startswith("Missing base")
            or n.startswith("Speed refine")
        ]
        doc.notes = list(doc.notes) + decision_notes
        evidence = dict(doc.evidence)
        evidence["curve_walk_note_count"] = len(walk_notes)
        doc.evidence = evidence

    out = work / "alignment.json"
    out.write_text(doc.model_dump_json(indent=2) + "\n", encoding="utf-8")
    logger.info("Alignment strategy=%s confidence=%.2f -> %s", doc.strategy, doc.confidence, out)
    _progress(100.0, "Alignment complete")
    return doc


def detect_alignment_from_landmarks(
    base_landmarks: list[AcousticLandmark],
    donor_landmarks: list[AcousticLandmark],
    *,
    base_duration: float | None = None,
    donor_duration: float | None = None,
    inlier_tolerance: float = 0.12,
    same_language_audio: bool = False,
    base_energy_envelope: list[float] | None = None,
    donor_energy_envelope: list[float] | None = None,
    energy_hop_seconds: float = 0.01,
) -> AlignmentDocument:
    """Convenience for unit tests: estimate alignment from landmark lists only."""
    base_audio = AudioAnalysisArtifact(
        source_path=Path("base"),
        sample_rate=16_000,
        channels=1,
        duration_seconds=base_duration or 0.0,
        landmarks=base_landmarks,
        energy_hop_seconds=energy_hop_seconds,
        energy_envelope=list(base_energy_envelope or []),
    )
    donor_audio = AudioAnalysisArtifact(
        source_path=Path("donor"),
        sample_rate=16_000,
        channels=1,
        duration_seconds=donor_duration or 0.0,
        landmarks=donor_landmarks,
        energy_hop_seconds=energy_hop_seconds,
        energy_envelope=list(donor_energy_envelope or []),
    )
    return detect_alignment_from_artifacts(
        base_audio,
        donor_audio,
        inlier_tolerance=inlier_tolerance,
        same_language_audio=same_language_audio,
    )


def detect_alignment_from_wavs(
    base_wav: Path | str,
    donor_wav: Path | str,
    *,
    settings: Settings | None = None,
) -> AlignmentDocument:
    """Analyze two WAV files (no container demux) and estimate alignment."""
    cfg = settings or get_settings()
    base_audio = analyze_wav_file(base_wav, role="base", settings=cfg)
    donor_audio = analyze_wav_file(donor_wav, role="donor", settings=cfg)
    return detect_alignment_from_artifacts(
        base_audio,
        donor_audio,
        base_path=Path(base_wav).resolve(),
        donor_path=Path(donor_wav).resolve(),
        inlier_tolerance=cfg.alignment_inlier_tolerance_seconds,
    )
