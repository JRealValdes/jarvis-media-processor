"""High-level visual matching for a base/donor pair."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.video.activity import (
    ActivityEnvelope,
    build_fused_activity_envelope,
)
from jarvis_media_processor.video.extract import extract_sampled_frames
from jarvis_media_processor.video.match import match_frames, match_frames_two_phase
from jarvis_media_processor.video.models import VisualMatchReport
from jarvis_media_processor.video.shots import shot_boundary_times

logger = logging.getLogger(__name__)

# Prefer two-phase matches; fall back to brute pHash if too sparse.
_MIN_TWO_PHASE_MATCHES = 8


def perceive_media_visuals(
    base_path: Path | str,
    donor_path: Path | str,
    workspace: Path | str,
    *,
    settings: Settings | None = None,
    fps: float | None = None,
) -> VisualMatchReport:
    """Sample frames and build activity envelopes without matching.

    Strategy-0 only needs frames + envelopes. Dense visual matching can wait
    until the cheap head/tail lock falls back.
    """
    cfg = settings or get_settings()
    base = Path(base_path)
    donor = Path(donor_path)
    work = Path(workspace)
    work.mkdir(parents=True, exist_ok=True)
    sample_fps = float(cfg.video_sample_fps if fps is None else fps)

    base_frames = extract_sampled_frames(
        base,
        work / "base_frames",
        role="base",
        settings=cfg,
        fps=sample_fps,
    )
    donor_frames = extract_sampled_frames(
        donor,
        work / "donor_frames",
        role="donor",
        settings=cfg,
        fps=sample_fps,
    )
    base_shots = shot_boundary_times(
        base_frames, min_distance=cfg.video_shot_min_distance
    )
    donor_shots = shot_boundary_times(
        donor_frames, min_distance=cfg.video_shot_min_distance
    )
    base_activity = build_fused_activity_envelope(base_frames)
    donor_activity = build_fused_activity_envelope(donor_frames)

    report = VisualMatchReport(
        base_path=base.resolve(),
        donor_path=donor.resolve(),
        base_frames=base_frames,
        donor_frames=donor_frames,
        matches=[],
        base_shot_times=sorted(base_shots),
        donor_shot_times=sorted(donor_shots),
        base_activity_times=base_activity.times.tolist(),
        base_activity_values=base_activity.values.tolist(),
        donor_activity_times=donor_activity.times.tolist(),
        donor_activity_values=donor_activity.values.tolist(),
        params={
            "sample_fps": sample_fps,
            "phash_size": cfg.video_phash_size,
            "normalize_size": cfg.video_normalize_size,
            "crop_letterbox": int(cfg.video_crop_letterbox),
            "max_distance": cfg.video_match_max_distance,
            "max_per_base": cfg.video_match_max_per_base,
            "shot_min_distance": cfg.video_shot_min_distance,
            "base_shot_count": len(base_shots),
            "donor_shot_count": len(donor_shots),
            "activity_sample_period": base_activity.sample_period,
            "activity_method": "fused_max_phash_structural",
            "activity_structural_weight": 0.5,
            "match_method": "perception_only",
        },
    )
    _write_visual_report(work, report)
    logger.info(
        "Visual perception %s vs %s: %d/%d frames @ %.3f fps -> %s",
        base.name,
        donor.name,
        len(base_frames),
        len(donor_frames),
        sample_fps,
        work / "visual_match_report.json",
    )
    return report


def match_perceived_visuals(
    report: VisualMatchReport,
    workspace: Path | str,
    *,
    settings: Settings | None = None,
) -> VisualMatchReport:
    """Fill ``report.matches`` from an already perceived frame/envelope set."""
    cfg = settings or get_settings()
    work = Path(workspace)
    work.mkdir(parents=True, exist_ok=True)
    period = float(report.params.get("activity_sample_period", 1.0) or 1.0)
    base_activity = ActivityEnvelope(
        times=_as_float_array(report.base_activity_times),
        values=_as_float_array(report.base_activity_values),
        sample_period=period,
    )
    donor_activity = ActivityEnvelope(
        times=_as_float_array(report.donor_activity_times),
        values=_as_float_array(report.donor_activity_values),
        sample_period=period,
    )

    from jarvis_media_processor.alignment.activity_sync import (
        estimate_speed_offset_activity,
    )

    coarse = estimate_speed_offset_activity(
        base_activity,
        donor_activity,
        speed_min=cfg.alignment_speed_min,
        speed_max=cfg.alignment_speed_max,
    )
    matches = match_frames_two_phase(
        report.base_frames,
        report.donor_frames,
        base_activity,
        donor_activity,
        speed=coarse.speed,
        offset_seconds=coarse.offset_seconds,
        max_distance=cfg.video_match_max_distance,
        max_matches_per_base=cfg.video_match_max_per_base,
        half_window=cfg.alignment_unrelated_window_seconds,
        min_activity_score=cfg.alignment_unrelated_min_score,
        donor_search_seconds=min(120.0, cfg.alignment_unrelated_max_surplus_seconds),
        base_shot_times=set(report.base_shot_times),
        donor_shot_times=set(report.donor_shot_times),
    )
    match_method = "activity_then_frames"
    two_phase_count = len(matches)
    if two_phase_count < _MIN_TWO_PHASE_MATCHES:
        brute = match_frames(
            report.base_frames,
            report.donor_frames,
            max_distance=cfg.video_match_max_distance,
            max_matches_per_base=cfg.video_match_max_per_base,
            base_shot_times=set(report.base_shot_times),
            donor_shot_times=set(report.donor_shot_times),
        )
        if len(brute) > two_phase_count:
            logger.info(
                "Two-phase visual match sparse (%d); using brute-force pHash (%d).",
                two_phase_count,
                len(brute),
            )
            matches = brute
            match_method = "phash_bruteforce_fallback"

    params = dict(report.params)
    params.update(
        {
            "match_method": match_method,
            "activity_sync_speed": coarse.speed,
            "activity_sync_offset": coarse.offset_seconds,
            "activity_sync_score": coarse.score,
        }
    )
    matched = report.model_copy(update={"matches": matches, "params": params})
    _write_visual_report(work, matched)
    logger.info(
        "Visual match %s vs %s: %d matches (%s) -> %s",
        matched.base_path.name,
        matched.donor_path.name,
        len(matches),
        match_method,
        work / "visual_match_report.json",
    )
    return matched


def match_media_visuals(
    base_path: Path | str,
    donor_path: Path | str,
    workspace: Path | str,
    *,
    settings: Settings | None = None,
) -> VisualMatchReport:
    """Sample frames and match in two phases: activity derivatives, then frames.

    1. Build fused activity envelopes (pHash-diff floor + structural edge change).
    2. Propose base↔donor times from a coarse activity sync + peaks/shots.
    3. Confirm each proposal with actual frame pHash (reject lookalike curves).
    4. If confirmed matches are too sparse, fall back to brute-force pHash.

    Detected shot cuts boost confidence so they act as stronger temporal anchors.
    """
    report = perceive_media_visuals(
        base_path, donor_path, workspace, settings=settings
    )
    return match_perceived_visuals(report, workspace, settings=settings)


def _write_visual_report(workspace: Path, report: VisualMatchReport) -> None:
    out = workspace / "visual_match_report.json"
    out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")


def _as_float_array(values: list[float]) -> np.ndarray:
    return np.asarray(values, dtype=np.float64)
