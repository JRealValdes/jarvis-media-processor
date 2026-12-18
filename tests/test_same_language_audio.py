"""Tests for same-language constrained audio evidence."""

from __future__ import annotations

import numpy as np

from jarvis_media_processor.alignment.detect import detect_alignment_from_artifacts
from jarvis_media_processor.alignment.evidence import landmark_time_pairs
from jarvis_media_processor.alignment.same_language_audio import (
    build_same_language_audio_pairs,
    constrained_landmark_time_pairs,
    constrained_onset_residual_pairs,
    estimate_speed_offset_prior,
    onset_flux_from_energy_envelope,
    refine_prior_from_landmark_votes,
)
from jarvis_media_processor.audio.models import AcousticLandmark, AudioAnalysisArtifact


def _lm(t: float, strength: float = 0.9) -> AcousticLandmark:
    return AcousticLandmark(time_seconds=t, strength=strength, kind="energy_peak")


def _artifact(
    *,
    role: str,
    duration: float,
    landmarks: list[AcousticLandmark],
    envelope: list[float] | None = None,
    hop: float = 0.05,
) -> AudioAnalysisArtifact:
    return AudioAnalysisArtifact(
        source_path=role,
        role=role,
        sample_rate=16_000,
        channels=1,
        duration_seconds=duration,
        landmarks=landmarks,
        energy_hop_seconds=hop,
        energy_envelope=list(envelope or []),
    )


def test_duration_prior_snaps_to_pal_seed() -> None:
    prior = estimate_speed_offset_prior(base_duration=1000.0, donor_duration=960.0)
    assert abs(prior.speed - 0.96) < 1e-9
    assert prior.method == "duration_ratio"


def test_constrained_pairs_reject_far_cartesian_decoys() -> None:
    """Cartesian top peaks can invent a wrong chain; constrained stays on prior."""
    speed, offset = 0.96, 0.5
    # True landmarks along the diagonal
    true_base = [10.0, 100.0, 200.0, 300.0, 400.0]
    true_donor = [speed * t + offset for t in true_base]
    # Strong decoys far off the diagonal (would poison Cartesian matching)
    decoy_base = [_lm(t, 1.0) for t in true_base]
    decoy_donor = [_lm(t, 1.0) for t in true_donor]
    decoy_donor += [_lm(800.0, 1.0), _lm(850.0, 1.0), _lm(900.0, 1.0)]
    decoy_base += [_lm(50.0, 1.0), _lm(150.0, 1.0)]

    cartesian = landmark_time_pairs(decoy_base, decoy_donor, max_landmarks=20)
    assert any(abs(p.donor_time - (speed * p.base_time + offset)) > 50 for p in cartesian)

    prior = estimate_speed_offset_prior(base_duration=500.0, donor_duration=480.0)
    prior = refine_prior_from_landmark_votes(decoy_base, decoy_donor, prior)
    constrained = constrained_landmark_time_pairs(
        decoy_base, decoy_donor, prior, window_seconds=12.0
    )
    assert constrained
    assert all(
        abs(p.donor_time - (prior.speed * p.base_time + prior.offset_seconds)) <= 12.0
        for p in constrained
    )
    # Must recover true correspondences, not only decoy–decoy pairs
    recovered = {
        (round(p.base_time, 1), round(p.donor_time, 1))
        for p in constrained
    }
    for b, d in zip(true_base, true_donor, strict=True):
        assert any(
            abs(pb - b) < 0.2 and abs(pd - d) < 1.0 for pb, pd in recovered
        )


def test_onset_flux_prefers_attack_not_rms_plateau() -> None:
    """RMS plateau peak is late; onset flux peaks at the attack."""
    hop = 0.05
    n = int(10.0 / hop)
    env = np.zeros(n, dtype=np.float64)
    attack = int(2.0 / hop)
    # Rising attack then long high plateau (RMS peak later/mid-plateau)
    env[attack : attack + 3] = np.linspace(0.1, 1.0, 3)
    env[attack + 3 :] = 1.0
    # Add a slight later bump that would attract RMS landmark prominence
    later = int(5.0 / hop)
    env[later] = 1.2

    flux = onset_flux_from_energy_envelope(env.tolist())
    flux_peak_t = float(np.argmax(flux) * hop)
    rms_peak_t = float(np.argmax(env) * hop)
    assert flux_peak_t < 3.0
    assert rms_peak_t >= 5.0 - 1e-9
    assert rms_peak_t - flux_peak_t > 1.5


def test_onset_residual_tracks_true_lag_not_rms_bias() -> None:
    """Shared onset events with an RMS-only bump offset must not pull residual."""
    hop = 0.05
    speed, offset = 0.96, 0.0
    base_dur = 120.0
    donor_dur = speed * base_dur
    n_b = int(base_dur / hop)
    n_d = int(donor_dur / hop)
    base_env = np.zeros(n_b, dtype=np.float64) + 0.05
    donor_env = np.zeros(n_d, dtype=np.float64) + 0.05

    # Place matching attacks every 15s on the diagonal
    for bt in (20.0, 40.0, 60.0, 80.0, 100.0):
        dt = speed * bt + offset
        bi = int(round(bt / hop))
        di = int(round(dt / hop))
        if 2 <= bi < n_b - 2 and 2 <= di < n_d - 2:
            base_env[bi - 1 : bi + 2] = [0.2, 1.0, 0.3]
            donor_env[di - 1 : di + 2] = [0.2, 1.0, 0.3]
        # RMS decoy ~3s later: slow ramp to a high plateau (strong RMS, weak onset)
        decoy = di + int(round(3.0 / hop))
        ramp_n = int(round(2.5 / hop))
        if 0 <= decoy and decoy + ramp_n < n_d:
            donor_env[decoy : decoy + ramp_n] = np.linspace(0.05, 1.5, ramp_n)
            if decoy + ramp_n < n_d - 5:
                donor_env[decoy + ramp_n : decoy + ramp_n + 5] = 1.5

    landmarks_b = [_lm(t) for t in (20.0, 40.0, 60.0, 80.0, 100.0)]
    landmarks_d = [_lm(speed * t) for t in (20.0, 40.0, 60.0, 80.0, 100.0)]
    # Strong RMS decoy landmarks off-onset
    landmarks_d += [_lm(speed * t + 3.0, 1.0) for t in (20.0, 40.0, 60.0)]

    base = _artifact(
        role="base",
        duration=base_dur,
        landmarks=landmarks_b,
        envelope=base_env.tolist(),
        hop=hop,
    )
    donor = _artifact(
        role="donor",
        duration=donor_dur,
        landmarks=landmarks_d,
        envelope=donor_env.tolist(),
        hop=hop,
    )
    prior = estimate_speed_offset_prior(
        base_duration=base_dur, donor_duration=donor_dur
    )
    pairs, samples, notes = constrained_onset_residual_pairs(
        base,
        donor,
        prior,
        window_seconds=12.0,
        step_seconds=20.0,
        search_seconds=6.0,
        min_score=0.15,
    )
    assert notes
    accepted = [s for s in samples if not s.uncertain]
    assert accepted
    # Residuals should stay near 0, not snap to +3s RMS decoy
    median_res = float(np.median([abs(s.residual_seconds) for s in accepted]))
    assert median_res < 1.0
    assert pairs
    assert all(abs(p.donor_time - (speed * p.base_time + offset)) < 1.5 for p in pairs)


def test_same_language_path_recovers_pal_map() -> None:
    speed, offset = 0.96, 0.5
    base_times = [15.0, 45.0, 90.0, 150.0, 210.0, 300.0]
    donor_times = [speed * t + offset for t in base_times]
    hop = 0.05
    base_dur = 360.0
    donor_dur = speed * base_dur + offset + 1.0
    n_b = int(base_dur / hop)
    n_d = int(donor_dur / hop)
    base_env = np.full(n_b, 0.05)
    donor_env = np.full(n_d, 0.05)
    for bt, dt in zip(base_times, donor_times, strict=True):
        bi = int(round(bt / hop))
        di = int(round(dt / hop))
        base_env[max(0, bi - 1) : bi + 2] = [0.3, 1.0, 0.3]
        donor_env[max(0, di - 1) : di + 2] = [0.3, 1.0, 0.3]

    # Decoy landmarks that Cartesian would love
    base_lms = [_lm(t) for t in base_times] + [_lm(20.0, 1.0), _lm(200.0, 1.0)]
    donor_lms = [_lm(t) for t in donor_times] + [_lm(250.0, 1.0), _lm(260.0, 1.0)]

    base = _artifact(
        role="base",
        duration=base_dur,
        landmarks=base_lms,
        envelope=base_env.tolist(),
        hop=hop,
    )
    donor = _artifact(
        role="donor",
        duration=donor_dur,
        landmarks=donor_lms,
        envelope=donor_env.tolist(),
        hop=hop,
    )
    pairs, prior, notes = build_same_language_audio_pairs(base, donor)
    assert pairs
    assert notes
    assert abs(prior.speed - 0.96) < 0.02

    doc = detect_alignment_from_artifacts(
        base,
        donor,
        same_language_audio=True,
        inlier_tolerance=0.35,
    )
    assert doc.segments
    # Prefer a single global speed model when the prior is recoverable.
    speed_used = doc.global_speed or doc.segments[0].speed
    assert abs(speed_used - speed) < 0.05
    if doc.global_speed is not None:
        assert abs((doc.global_offset_seconds or 0.0) - offset) < 1.5
    # Mid-film mapping should stay near the true affine
    mid_base = 150.0
    seg = next(
        s
        for s in doc.segments
        if s.base_start - 1e-6 <= mid_base <= s.base_end + 1e-6
    )
    pred = seg.speed * mid_base + seg.offset_seconds
    expect = speed * mid_base + offset
    assert abs(pred - expect) < 2.0
