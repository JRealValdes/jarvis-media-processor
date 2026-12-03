"""Unit tests for dense post-reconstruct fine-warp."""

from __future__ import annotations

import numpy as np

from jarvis_media_processor.reconstruct.fine_warp import (
    SharedOnsetLandmark,
    apply_lag_curve,
    blend_lag_with_onset_peaks,
    comparable_onset_envelope,
    estimate_dense_lag_field,
    estimate_local_lag,
    filter_landmarks_by_local_consensus,
    find_clear_shared_landmarks,
    interpolate_from_pillars,
    lag_curve_from_dense,
    onset_peak_lag_hint,
    plan_and_apply_fine_warp,
    select_lag_pillars,
)


def _bursts(
    sample_rate: int,
    times: list[float],
    *,
    duration: float,
    width: float = 0.02,
    amp: float = 0.9,
) -> np.ndarray:
    """Transient clicks (broadband) so band-limited onset envelopes lock."""
    n = int(round(duration * sample_rate))
    out = np.zeros(n, dtype=np.float64)
    half = max(1, int(round(width * sample_rate)))
    for t in times:
        center = int(round(t * sample_rate))
        a = max(0, center - half // 2)
        b = min(n, a + half)
        if b > a:
            # decaying click → high-frequency onset energy
            ramp = np.linspace(1.0, 0.0, b - a, dtype=np.float64)
            out[a:b] = amp * ramp * ((-1.0) ** np.arange(b - a))
    return out


def _shifted(signal: np.ndarray, sample_rate: int, lag_seconds: float) -> np.ndarray:
    """Positive lag ⇒ content moves later (pad leading silence)."""
    shift = int(round(lag_seconds * sample_rate))
    out = np.zeros_like(signal)
    if shift >= 0:
        if shift < signal.size:
            out[shift:] = signal[: signal.size - shift]
    else:
        out[: signal.size + shift] = signal[-shift:]
    return out


def test_comparable_onset_envelope_nonempty() -> None:
    sr = 8_000
    x = _bursts(sr, [1.0, 2.0, 3.0], duration=4.0)
    env, hop = comparable_onset_envelope(x, sr)
    assert env.size > 10
    assert hop > 0
    assert float(np.max(env)) > 0


def test_estimate_local_lag_recovers_shift_on_onset_env() -> None:
    sr = 8_000
    times = [3.0, 5.0, 7.0, 9.0, 11.0]
    base = _bursts(sr, times, duration=14.0)
    lag = 0.25
    recon = _shifted(base, sr, lag)
    base_env, hop = comparable_onset_envelope(base, sr)
    recon_env, _ = comparable_onset_envelope(recon, sr)
    est, score, zero = estimate_local_lag(
        base_env,
        recon_env,
        hop=hop,
        center_seconds=7.0,
        window_seconds=4.0,
        max_lag_seconds=0.6,
    )
    assert score > zero
    assert abs(est - lag) <= 0.04


def test_apply_lag_curve_corrects_late_recon() -> None:
    sr = 8_000
    truth_t = 1.0
    recon = _bursts(sr, [truth_t + 0.2], duration=2.5)
    curve = np.full(recon.size, 0.2, dtype=np.float64)
    warped = apply_lag_curve(recon, sr, curve)
    peak_t = int(np.argmax(np.abs(warped))) / sr
    assert abs(peak_t - truth_t) < 0.04


def test_pillars_reject_weak_score_and_interp_preserves_sign() -> None:
    lags = np.asarray([0.45, -0.7, 0.40, 0.42], dtype=np.float64)
    conf = np.asarray([0.5, 0.4, 0.5, 0.5], dtype=np.float64)
    scores = np.asarray([0.78, 0.22, 0.75, 0.76], dtype=np.float64)
    pillars = select_lag_pillars(
        conf, scores, confidence_tau=0.08, min_pillar_score=0.4
    )
    assert bool(pillars[0]) and not bool(pillars[1]) and bool(pillars[2])
    times = np.asarray([0.0, 1.0, 2.0, 3.0], dtype=np.float64)
    field = interpolate_from_pillars(times, lags, pillars, fallback_lag=0.0)
    # Weak middle inherits neighbors (~+0.45), not the spurious -0.7 or a negative prior.
    assert field[1] > 0.3


def test_interp_max_gap_and_break_blocks_poison() -> None:
    """Distant pillars / structural breaks must not drag weak mid regions."""
    times = np.asarray([0.0, 30.0, 60.0, 200.0, 230.0], dtype=np.float64)
    lags = np.asarray([-0.98, -0.97, -0.96, 0.05, 0.06], dtype=np.float64)
    pillars = np.asarray([True, True, True, True, True], dtype=bool)
    dense_t = np.arange(0.0, 231.0, 10.0, dtype=np.float64)
    dense_lags = np.zeros_like(dense_t)
    dense_pillars = np.zeros(dense_t.size, dtype=bool)
    for pt, pl in zip(times, lags, strict=True):
        idx = int(np.argmin(np.abs(dense_t - pt)))
        dense_lags[idx] = pl
        dense_pillars[idx] = True
    dense_field = interpolate_from_pillars(
        dense_t,
        dense_lags,
        dense_pillars,
        fallback_lag=0.0,
        max_gap_seconds=90.0,
        extrapolate_seconds=20.0,
    )
    gap_idx = int(np.argmin(np.abs(dense_t - 130.0)))
    assert abs(float(dense_field[gap_idx])) < 0.05
    late_idx = int(np.argmin(np.abs(dense_t - 230.0)))
    assert float(dense_field[late_idx]) > 0.0

    # Even a short gap must not bridge when a structural break sits between.
    short_t = np.asarray([10.0, 20.0, 30.0, 40.0], dtype=np.float64)
    short_lags = np.asarray([0.2, 0.0, 0.0, -0.2], dtype=np.float64)
    short_p = np.asarray([True, False, False, True], dtype=bool)
    blocked = interpolate_from_pillars(
        short_t,
        short_lags,
        short_p,
        fallback_lag=0.0,
        max_gap_seconds=60.0,
        extrapolate_seconds=5.0,
        break_intervals=[(22.0, 28.0)],
    )
    assert abs(float(blocked[1])) < 0.05
    assert abs(float(blocked[2])) < 0.05


def test_onset_peak_magnet_blends_toward_matched_peaks() -> None:
    sr = 8_000
    times = [2.0, 2.4, 2.8, 3.2]
    base = _bursts(sr, times, duration=5.0)
    true_lag = 0.12
    recon = _shifted(base, sr, true_lag)
    base_env, hop = comparable_onset_envelope(base, sr)
    recon_env, _ = comparable_onset_envelope(recon, sr)
    peak_lag, n = onset_peak_lag_hint(
        base_env,
        recon_env,
        hop=hop,
        center_seconds=2.6,
        window_seconds=2.5,
        max_lag_seconds=0.5,
        min_peaks=2,
    )
    assert n >= 2
    assert peak_lag is not None
    assert abs(float(peak_lag) - true_lag) <= 0.05
    blended = blend_lag_with_onset_peaks(
        0.40, peak_lag=peak_lag, n_matches=n, peak_weight=0.5
    )
    assert abs(blended - true_lag) < abs(0.40 - true_lag)


def test_local_consensus_drops_outlier_landmark_lags() -> None:
    lms = [
        SharedOnsetLandmark(10.0, -0.08, 0.5, 1.0),
        SharedOnsetLandmark(20.0, -0.10, 0.5, 1.0),
        SharedOnsetLandmark(30.0, -0.09, 0.5, 1.0),
        SharedOnsetLandmark(40.0, -0.85, 0.5, 1.0),  # outlier false lock
        SharedOnsetLandmark(50.0, -0.07, 0.5, 1.0),
    ]
    kept = filter_landmarks_by_local_consensus(
        lms, window_seconds=60.0, max_deviation_seconds=0.22, min_neighbors=2
    )
    assert all(abs(lm.lag_seconds) < 0.3 for lm in kept)
    assert not any(abs(lm.lag_seconds - -0.85) < 1e-6 for lm in kept)
    assert len(kept) >= 4


def test_clear_landmarks_recover_shared_attacks() -> None:
    sr = 8_000
    times = [5.0, 12.0, 20.0, 28.0]
    base = _bursts(sr, times, duration=35.0)
    lag = 0.18
    recon = _shifted(base, sr, lag)
    base_env, hop = comparable_onset_envelope(base, sr)
    recon_env, _ = comparable_onset_envelope(recon, sr)
    landmarks = find_clear_shared_landmarks(
        base_env,
        recon_env,
        hop=hop,
        max_lag_seconds=0.6,
        min_prominence_ratio=0.2,
        min_peak_distance_seconds=1.0,
    )
    assert len(landmarks) >= 3
    med = float(np.median([lm.lag_seconds for lm in landmarks]))
    assert abs(med - lag) <= 0.05


def test_landmark_field_ignores_edge_false_locks() -> None:
    """Clear landmarks mid-film should dominate; lone edge spikes must not."""
    hop = 0.01
    duration = 40.0
    n = int(duration / hop)
    base = np.zeros(n, dtype=np.float64)
    recon = np.zeros(n, dtype=np.float64)
    for center in (12.0, 18.0, 24.0, 30.0):
        i = int(round(center / hop))
        base[i] = 1.0
        j = int(round((center + 0.15) / hop))
        recon[j] = 1.0
    # Spurious early energy only on recon (no mutual landmark).
    recon[int(round(4.0 / hop))] = 1.0

    times, lags, _knots, global_lag, notes, landmarks = estimate_dense_lag_field(
        base,
        recon,
        hop=hop,
        duration_seconds=duration,
        step_seconds=1.0,
        max_lag_seconds=0.5,
        max_interp_gap_seconds=20.0,
        extrapolate_seconds=8.0,
        landmark_min_prominence=0.2,
    )
    assert landmarks
    assert any("landmark" in n.lower() for n in notes)
    assert abs(float(global_lag) - 0.15) < 0.08
    mid = float(np.interp(20.0, times, lags)) if times.size else 0.0
    assert abs(mid - 0.15) < 0.1
    early = float(np.interp(4.0, times, lags)) if times.size else 0.0
    # No bridge from a false early lock at the search edge.
    assert early > -0.35


def test_dense_curve_has_no_zero_gaps() -> None:
    times = np.asarray([10.0, 12.0, 14.0], dtype=np.float64)
    lags = np.asarray([0.1, 0.12, 0.11], dtype=np.float64)
    curve = lag_curve_from_dense(times, lags, duration_seconds=20.0, sample_rate=100)
    # Outside knots, endpoints are held — never forced to 0.
    assert float(curve[0]) == 0.1
    assert float(curve[-1]) == 0.11
    mid = curve[int(12.0 * 100)]
    assert abs(mid - 0.12) < 1e-6


def test_plan_and_apply_reduces_large_residual_lag() -> None:
    sr = 8_000
    times = [6.0, 8.0, 10.0, 12.0, 14.0]
    base = _bursts(sr, times, duration=20.0)
    lag = 0.35
    recon = _shifted(base, sr, lag)
    warped, plan = plan_and_apply_fine_warp(
        base,
        recon,
        sr,
        max_lag_seconds=0.8,
        window_seconds=3.0,
        step_seconds=1.0,
        context_window_seconds=6.0,
        prior_weight=0.1,
        smooth_seconds=4.0,
        landmark_min_prominence=0.2,
        max_interp_gap_seconds=30.0,
        extrapolate_seconds=10.0,
    )
    assert plan.knots
    assert plan.landmarks
    assert abs(plan.global_lag_seconds - lag) < 0.12

    def _peak_near(signal: np.ndarray, t: float, radius: float = 0.35) -> float:
        lo = max(0, int((t - radius) * sr))
        hi = min(signal.size, int((t + radius) * sr))
        seg = np.abs(np.asarray(signal[lo:hi], dtype=np.float64))
        if float(seg.sum()) < 1e-9:
            return t
        return (lo + int(np.argmax(seg))) / sr

    err_before = [abs(_peak_near(recon, t) - t) for t in times]
    err_after = [abs(_peak_near(np.asarray(warped), t) - t) for t in times]
    assert float(np.mean(err_after)) < float(np.mean(err_before)) * 0.5
    assert float(np.mean(err_after)) < 0.08
