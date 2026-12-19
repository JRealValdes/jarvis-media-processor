"""Temporal alignment between base and donor timelines."""

from jarvis_media_processor.alignment.detect import (
    detect_alignment,
    detect_alignment_from_artifacts,
    detect_alignment_from_landmarks,
    detect_alignment_from_wavs,
)
from jarvis_media_processor.alignment.activity_sync import (
    ActivitySyncResult,
    activity_time_pairs,
    estimate_offset_crosscorr,
    estimate_speed_offset_activity,
)
from jarvis_media_processor.alignment.audio_refine import (
    AudioOffsetRefinement,
    apply_offset_delta,
    estimate_fine_audio_offset,
    refine_alignment_audio_offset,
)
from jarvis_media_processor.alignment.estimate import (
    ChunkTimingHint,
    estimate_alignment,
    estimate_alignment_per_donor_chunk,
    estimate_alignment_visual_first,
)
from jarvis_media_processor.alignment.models import (
    AlignmentDocument,
    AlignmentSegment,
    SyncStrategyLevel,
    TimelineInterval,
)
from jarvis_media_processor.alignment.piecewise import (
    build_piecewise_alignment,
    select_monotonic_correspondences,
)
from jarvis_media_processor.alignment.curve_walk import walk_activity_curves
from jarvis_media_processor.alignment.unrelated import (
    detect_curve_gaps,
    detect_unrelated_donor_spans,
)
from jarvis_media_processor.alignment.same_language_audio import (
    apply_base_lag_to_constant_speed,
    build_same_language_audio_pairs,
    constrained_landmark_time_pairs,
    constrained_onset_residual_pairs,
    estimate_coarse_base_lag_for_affine,
    estimate_linear_lag_drift,
    estimate_speed_offset_prior,
    onset_flux_from_energy_envelope,
    refine_same_language_constant_speed,
    refine_same_language_segments_by_lag_walk,
    speed_offset_from_lag_drift,
    walk_local_base_lags_with_continuity,
)

__all__ = [
    "ActivitySyncResult",
    "AlignmentDocument",
    "AlignmentSegment",
    "AudioOffsetRefinement",
    "ChunkTimingHint",
    "SyncStrategyLevel",
    "TimelineInterval",
    "activity_time_pairs",
    "apply_base_lag_to_constant_speed",
    "apply_offset_delta",
    "build_piecewise_alignment",
    "build_same_language_audio_pairs",
    "constrained_landmark_time_pairs",
    "constrained_onset_residual_pairs",
    "detect_alignment",
    "detect_alignment_from_artifacts",
    "detect_alignment_from_landmarks",
    "detect_alignment_from_wavs",
    "detect_curve_gaps",
    "detect_unrelated_donor_spans",
    "estimate_alignment",
    "estimate_alignment_per_donor_chunk",
    "estimate_coarse_base_lag_for_affine",
    "estimate_linear_lag_drift",
    "walk_activity_curves",
    "estimate_alignment_visual_first",
    "estimate_fine_audio_offset",
    "estimate_offset_crosscorr",
    "estimate_speed_offset_activity",
    "estimate_speed_offset_prior",
    "onset_flux_from_energy_envelope",
    "refine_alignment_audio_offset",
    "refine_same_language_constant_speed",
    "refine_same_language_segments_by_lag_walk",
    "select_monotonic_correspondences",
    "speed_offset_from_lag_drift",
    "walk_local_base_lags_with_continuity",
]
