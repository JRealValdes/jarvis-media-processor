"""Worthiness assessment for nightly library optimize."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.nightly.models import AssessRecord, FileFingerprint, utc_now
from jarvis_media_processor.nightly.scan import asset_id_for, fingerprint_file
from jarvis_media_processor.output.optimize import (
    OptimizePotentialAssessment,
    assess_optimize_potential,
)

Assessor = Callable[[Path], OptimizePotentialAssessment]


def estimated_saving_bytes(size_bytes: int, assessment: OptimizePotentialAssessment) -> int:
    """Midpoint of the heuristic reduction range applied to file size."""
    if size_bytes <= 0:
        return 0
    mid = (
        assessment.estimated_reduction_min_percent + assessment.estimated_reduction_max_percent
    ) / 2.0
    return max(0, int(size_bytes * (mid / 100.0)))


def build_assess_record(
    movies_dir: Path,
    path: Path,
    assessment: OptimizePotentialAssessment,
    *,
    fingerprint: FileFingerprint | None = None,
) -> AssessRecord:
    """Build a persisted assess record from an optimize-potential assessment."""
    fp = fingerprint or fingerprint_file(path)
    return AssessRecord(
        asset_id=asset_id_for(movies_dir, path),
        path=path.resolve(),
        fingerprint=fp,
        worthy=bool(assessment.recommend_optimize),
        estimated_saving_bytes=estimated_saving_bytes(fp.size_bytes, assessment),
        score=int(assessment.score),
        level=assessment.level.value,
        reason=assessment.reason,
        assessed_at=utc_now(),
        video_codec=assessment.video_codec,
        video_bitrate_bps=assessment.video_bitrate_bps,
        bits_per_pixel_frame=assessment.bits_per_pixel_frame,
        reduction_min_percent=assessment.estimated_reduction_min_percent,
        reduction_max_percent=assessment.estimated_reduction_max_percent,
    )


def default_assessor(settings: Settings | None = None) -> Assessor:
    """Return an assessor that probes the file with FFprobe + optimize heuristics."""
    cfg = settings or get_settings()

    def _assess(path: Path) -> OptimizePotentialAssessment:
        info = inspect_media(path, settings=cfg)
        return assess_optimize_potential(
            path,
            info,
            size_threshold_bytes=cfg.optimize_size_threshold_bytes,
            skip_efficient_max_bitrate_bps=cfg.optimize_skip_efficient_max_bitrate_bps,
        )

    return _assess
