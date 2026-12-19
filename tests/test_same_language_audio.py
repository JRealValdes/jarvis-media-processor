"""Tests for same-language constrained audio evidence."""

from __future__ import annotations

import numpy as np

from jarvis_media_processor.alignment.detect import detect_alignment_from_artifacts
from jarvis_media_processor.alignment.evidence import landmark_time_pairs
from jarvis_media_processor.alignment.models import (
    AlignmentDocument,
    AlignmentSegment,
    SyncStrategyLevel,
)
from jarvis_media_processor.alignment.same_language_audio import (
    LagStepBreak,
    LocalBaseLagSample,
    apply_base_lag_to_constant_speed,
    build_same_language_audio_pairs,
    constrained_landmark_time_pairs,
    constrained_onset_residual_pairs,
    detect_lag_reacquisition_break,
    detect_lag_step_break,
    estimate_linear_lag_drift,
    estimate_speed_offset_prior,
    onset_flux_from_energy_envelope,
    refine_prior_from_landmark_votes,
    refine_segment_by_continuity_lag_walk,
    resample_onset_envelope_to_base,
    speed_offset_from_lag_drift,
    split_constant_speed_at_lag_step,
    walk_local_base_lags_with_continuity,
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


def test_apply_base_lag_bumps_offset_by_speed_times_lag() -> None:
    doc = AlignmentDocument(
        strategy=SyncStrategyLevel.CONSTANT_SPEED,
        confidence=0.8,
        global_speed=0.96,
        global_offset_seconds=-0.4,
        segments=[
            AlignmentSegment(
                base_start=0.4,
                base_end=100.0,
                donor_start=0.0,
                donor_end=95.6,
                speed=0.96,
                offset_seconds=-0.4,
                confidence=0.8,
            )
        ],
        notes=[],
        evidence={},
    )
    refined = apply_base_lag_to_constant_speed(
        doc,
        base_lag_seconds=1.5,
        base_duration=120.0,
        donor_duration=115.0,
    )
    assert refined.global_offset_seconds is not None
    assert abs(refined.global_offset_seconds - (-0.4 + 0.96 * 1.5)) < 1e-9
    assert refined.segments[0].speed == 0.96
    assert refined.evidence.get("same_language_coarse_lag") == 1.5


def test_resample_onset_envelope_follows_affine() -> None:
    hop = 0.05
    donor = np.zeros(200, dtype=np.float64)
    donor[100] = 1.0  # peak at t=5.0
    warped = resample_onset_envelope_to_base(
        donor, hop=hop, speed=0.96, offset_seconds=0.5, base_length=150
    )
    # base t such that 0.96*t+0.5=5 → t=(5-0.5)/0.96
    expect_t = (5.0 - 0.5) / 0.96
    peak_t = float(np.argmax(warped) * hop)
    assert abs(peak_t - expect_t) < hop * 1.5


def test_detect_lag_step_break_finds_earliest_sustained_jump() -> None:
    samples = [
        LocalBaseLagSample(base_time=float(t), lag_seconds=0.2, score=0.8)
        for t in range(100, 200, 20)
    ] + [
        LocalBaseLagSample(base_time=float(t), lag_seconds=-4.2, score=0.8)
        for t in range(220, 320, 20)
    ] + [
        # Later larger jump must not win over the earlier break.
        LocalBaseLagSample(base_time=float(t), lag_seconds=-9.0, score=0.8)
        for t in range(400, 500, 20)
    ]
    br = detect_lag_step_break(samples, min_abs_delta=3.0, side_window=3)
    assert br is not None
    assert br.lag_delta < -3.0
    assert br.pre_end_base < 250.0
    assert br.post_start_base > br.pre_end_base


def test_split_constant_speed_keeps_donor_continuous_across_gap() -> None:
    doc = AlignmentDocument(
        strategy=SyncStrategyLevel.CONSTANT_SPEED,
        confidence=0.7,
        global_speed=0.96,
        global_offset_seconds=1.0,
        segments=[
            AlignmentSegment(
                base_start=0.0,
                base_end=500.0,
                donor_start=1.0,
                donor_end=481.0,
                speed=0.96,
                offset_seconds=1.0,
                confidence=0.7,
            )
        ],
        notes=[],
        evidence={},
    )
    br = LagStepBreak(
        pre_end_base=200.0,
        post_start_base=204.4,
        lag_before=0.2,
        lag_after=-4.2,
        lag_delta=-4.4,
    )
    split = split_constant_speed_at_lag_step(
        doc, br, base_duration=500.0, donor_duration=480.0
    )
    assert split.strategy == SyncStrategyLevel.PIECEWISE
    assert len(split.segments) == 2
    s1, s2 = split.segments
    # Donor should meet across the base gap (continuity).
    assert abs(s1.donor_end - s2.donor_start) < 0.15
    assert s2.base_start > s1.base_end
    # Gap stays uncertain only — do not auto-fill from base (wrong language on dubs).
    assert not any(
        abs(m.start - s1.base_end) < 1e-6 and abs(m.end - s2.base_start) < 1e-6
        for m in split.missing_base_intervals
    )


def test_segment_trims_base_end_to_preserve_speed_at_donor_eof() -> None:
    from jarvis_media_processor.alignment.same_language_audio import (
        _segment_with_speed_offset,
    )

    seg = AlignmentSegment(
        base_start=100.0,
        base_end=1000.0,
        donor_start=0.0,
        donor_end=1.0,
        speed=0.96,
        offset_seconds=-3.0,
        confidence=0.7,
    )
    out = _segment_with_speed_offset(
        seg, speed=0.96, offset_seconds=-3.0, donor_duration=500.0
    )
    assert abs(out.speed - 0.96) < 1e-12
    assert out.donor_end <= 500.0 + 1e-9
    # donor_end ≈ speed*base_end + offset
    assert abs(out.donor_end - (out.speed * out.base_end + out.offset_seconds)) < 1e-6
    assert out.base_end < 1000.0


def test_estimate_linear_lag_drift_and_speed_correction() -> None:
    """Late audio that grows ~1.24%/s maps to a higher corrected speed."""
    samples = [
        LocalBaseLagSample(base_time=float(t), lag_seconds=0.02 + 0.0124 * (t - 3700.0), score=0.9)
        for t in range(3700, 3950, 15)
    ]
    drift = estimate_linear_lag_drift(samples, min_samples=6, min_t_span=60.0)
    assert drift is not None
    assert abs(drift.slope - 0.0124) < 1e-3
    s0, o0 = 0.9598, -1.71
    s1, o1 = speed_offset_from_lag_drift(speed=s0, offset_seconds=o0, drift=drift)
    assert abs(s1 - s0 * (1.0 + drift.slope)) < 1e-9
    assert abs(o1 - (o0 + s0 * drift.intercept)) < 1e-9
    assert s1 > s0


def test_continuity_walk_backward_from_lock_covers_pre_lock_shoulder() -> None:
    """Backward leg from a mid lock must sample times earlier than the lock."""
    hop = 0.05
    speed, offset = 0.96, 1.0
    base_dur = 300.0
    n_b = int(base_dur / hop)
    n_d = int((speed * base_dur + offset + 5.0) / hop)
    base_env = np.full(n_b, 0.02)
    donor_env = np.full(n_d, 0.02)
    for bt in range(30, 280, 6):
        bi = int(round(bt / hop))
        di = int(round((speed * bt + offset) / hop))
        if 1 <= bi < n_b - 1:
            base_env[bi - 1 : bi + 2] = [0.2, 1.0, 0.2]
        if 1 <= di < n_d - 1:
            donor_env[di - 1 : di + 2] = [0.2, 1.0, 0.2]
    base = _artifact(
        role="base",
        duration=base_dur,
        landmarks=[],
        envelope=base_env.tolist(),
        hop=hop,
    )
    donor = _artifact(
        role="donor",
        duration=speed * base_dur + offset,
        landmarks=[],
        envelope=donor_env.tolist(),
        hop=hop,
    )
    lock = 200.0
    samples = walk_local_base_lags_with_continuity(
        base,
        donor,
        speed=speed,
        offset_seconds=offset,
        base_start=40.0,
        base_end=280.0,
        step_seconds=10.0,
        window_seconds=6.0,
        direction="both",
        lock_base_time=lock,
        min_score=0.15,
    )
    assert samples
    times = [s.base_time for s in samples]
    assert min(times) < lock - 20.0
    assert max(times) > lock + 20.0
    # Backward-only also works and stays on a smooth chain.
    back = walk_local_base_lags_with_continuity(
        base,
        donor,
        speed=speed,
        offset_seconds=offset,
        base_start=40.0,
        base_end=lock,
        step_seconds=10.0,
        window_seconds=6.0,
        direction="backward",
        seed_lag_seconds=0.0,
        min_score=0.15,
    )
    assert len(back) >= 4
    assert back[0].base_time > back[-1].base_time


def test_continuity_walk_tracks_small_drift_without_wide_jump() -> None:
    """Continuity search should follow a mild linear residual, not jump ±8s."""
    hop = 0.05
    speed, offset = 0.96, 1.0
    true_alpha = 0.01  # residual lag slope if mapped at `speed`
    base_dur = 400.0
    # Build matching onset peaks: donor uses slightly faster true speed.
    true_speed = speed * (1.0 + true_alpha)
    n_b = int(base_dur / hop)
    n_d = int((true_speed * base_dur + offset + 5.0) / hop)
    base_env = np.full(n_b, 0.02)
    donor_env = np.full(n_d, 0.02)
    for bt in range(40, 380, 8):
        bi = int(round(bt / hop))
        dt = true_speed * bt + offset
        di = int(round(dt / hop))
        if 1 <= bi < n_b - 1:
            base_env[bi - 1 : bi + 2] = [0.2, 1.0, 0.2]
        if 1 <= di < n_d - 1:
            donor_env[di - 1 : di + 2] = [0.2, 1.0, 0.2]

    base = _artifact(
        role="base",
        duration=base_dur,
        landmarks=[_lm(float(t)) for t in range(40, 380, 40)],
        envelope=base_env.tolist(),
        hop=hop,
    )
    donor = _artifact(
        role="donor",
        duration=true_speed * base_dur + offset,
        landmarks=[_lm(true_speed * t + offset) for t in range(40, 380, 40)],
        envelope=donor_env.tolist(),
        hop=hop,
    )
    samples = walk_local_base_lags_with_continuity(
        base,
        donor,
        speed=speed,
        offset_seconds=offset,
        base_start=50.0,
        base_end=360.0,
        step_seconds=10.0,
        window_seconds=6.0,
        seed_search_seconds=1.5,
        min_score=0.2,
    )
    assert len(samples) >= 8
    # Continuity should track the growing residual without ±8s false jumps.
    assert all(abs(s.lag_seconds) < 6.0 for s in samples)
    # Smooth path: consecutive lag changes stay small.
    deltas = [
        abs(samples[i].lag_seconds - samples[i - 1].lag_seconds)
        for i in range(1, len(samples))
    ]
    assert float(np.median(deltas)) < 0.5
    drift = estimate_linear_lag_drift(
        samples, min_samples=6, min_t_span=40.0, min_score=0.2
    )
    assert drift is not None
    assert drift.slope > 0.003


def test_refine_segment_corrects_post_lock_speed_drift() -> None:
    """Piecewise post segment with wrong speed gets continuity speed fix."""
    hop = 0.05
    bad_speed, offset = 0.96, 1.0
    true_speed = 0.972
    base_dur = 500.0
    n_b = int(base_dur / hop)
    n_d = int((true_speed * base_dur + offset + 10.0) / hop) + 10
    base_env = np.full(n_b, 0.02)
    donor_env = np.full(n_d, 0.02)
    for bt in range(20, int(base_dur) - 20, 6):
        bi = int(round(bt / hop))
        di = int(round((true_speed * bt + offset) / hop))
        if 1 <= bi < n_b - 1:
            base_env[bi - 1 : bi + 2] = [0.25, 1.0, 0.25]
        if 1 <= di < n_d - 1:
            donor_env[di - 1 : di + 2] = [0.25, 1.0, 0.25]

    base = _artifact(
        role="base",
        duration=base_dur,
        landmarks=[],
        envelope=base_env.tolist(),
        hop=hop,
    )
    donor = _artifact(
        role="donor",
        duration=true_speed * base_dur + offset + 1.0,
        landmarks=[],
        envelope=donor_env.tolist(),
        hop=hop,
    )
    doc = AlignmentDocument(
        strategy=SyncStrategyLevel.PIECEWISE,
        confidence=0.7,
        global_speed=bad_speed,
        global_offset_seconds=None,
        segments=[
            AlignmentSegment(
                base_start=0.0,
                base_end=100.0,
                donor_start=offset,
                donor_end=bad_speed * 100.0 + offset,
                speed=bad_speed,
                offset_seconds=offset,
                confidence=0.7,
            ),
            AlignmentSegment(
                base_start=100.0,
                base_end=base_dur,
                donor_start=bad_speed * 100.0 + offset,
                donor_end=bad_speed * base_dur + offset,
                speed=bad_speed,
                offset_seconds=offset,
                confidence=0.7,
            ),
        ],
        notes=[],
        evidence={},
    )
    refined = refine_segment_by_continuity_lag_walk(doc, 1, base, donor)
    post = refined.segments[1]
    assert abs(post.speed - true_speed) < 0.01
    assert refined.evidence.get("same_language_continuity_speed_fix", 0) >= 1


def test_detect_lag_reacquisition_after_quiet_gap() -> None:
    """Lock-loss then a new lag plateau becomes an offset step with base gap."""
    samples = [
        LocalBaseLagSample(base_time=float(t), lag_seconds=-0.7, score=0.85)
        for t in range(4200, 4330, 10)
    ] + [
        # Quiet / weak intervening region
        LocalBaseLagSample(base_time=float(t), lag_seconds=0.0, score=0.25)
        for t in range(4340, 4500, 15)
    ] + [
        LocalBaseLagSample(base_time=float(t), lag_seconds=-7.7, score=0.8)
        for t in range(4520, 4600, 10)
    ]
    br = detect_lag_reacquisition_break(
        samples, min_abs_delta=2.0, min_gap_seconds=20.0, side_window=3
    )
    assert br is not None
    assert br.lag_delta < -2.0
    assert br.pre_end_base < 4340.0
    assert br.post_start_base > br.pre_end_base


def test_detect_lag_step_break_small_delta_after_lock() -> None:
    """Continuity walk can surface a sub-3s step that the coarse detector skips."""
    samples = [
        LocalBaseLagSample(base_time=float(t), lag_seconds=0.05, score=0.85)
        for t in range(100, 160, 10)
    ] + [
        LocalBaseLagSample(base_time=float(t), lag_seconds=1.2, score=0.85)
        for t in range(170, 230, 10)
    ]
    assert detect_lag_step_break(samples, min_abs_delta=3.0, side_window=3) is None
    br = detect_lag_step_break(
        samples, min_abs_delta=0.8, side_window=3, max_side_lag_std=0.45
    )
    assert br is not None
    assert br.lag_delta > 0.8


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
