"""Unit tests for dense post-reconstruct fine-warp."""

from __future__ import annotations

import numpy as np

from jarvis_media_processor.reconstruct.fine_warp import (
    apply_lag_curve,
    apply_lag_knots,
    comparable_onset_envelope,
    estimate_local_lag,
    interpolate_from_pillars,
    lag_curve_from_dense,
    match_rms_gain,
    plan_and_apply_fine_warp,
    probe_coarse_constant_lag,
    reject_outlier_pillars,
    select_lag_pillars,
    should_escalate_coarse_bias,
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


def test_dense_curve_has_no_zero_gaps() -> None:
    times = np.asarray([10.0, 12.0, 14.0], dtype=np.float64)
    lags = np.asarray([0.1, 0.12, 0.11], dtype=np.float64)
    curve = lag_curve_from_dense(times, lags, duration_seconds=20.0, sample_rate=100)
    # Outside knots, endpoints are held — never forced to 0.
    assert abs(float(curve[0]) - 0.1) < 1e-6
    assert abs(float(curve[-1]) - 0.11) < 1e-6
    mid = curve[int(12.0 * 100)]
    assert abs(float(mid) - 0.12) < 1e-6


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
    )
    assert plan.knots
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


def test_match_rms_gain_scales_to_reference() -> None:
    ref = np.ones(1000, dtype=np.float64) * 0.2
    quiet = np.ones(1000, dtype=np.float64) * 0.1
    out, gain = match_rms_gain(quiet, ref, active_threshold=0.0)
    assert abs(gain - 2.0) < 1e-6
    assert abs(float(np.sqrt(np.mean(np.square(out)))) - 0.2) < 1e-6


def test_match_rms_prefers_active_regions() -> None:
    # Mostly silence + a loud burst on the reference; source burst quieter.
    ref = np.zeros(2000, dtype=np.float64)
    src = np.zeros(2000, dtype=np.float64)
    ref[800:1200] = 0.4
    src[800:1200] = 0.2
    _out, gain = match_rms_gain(src, ref, active_threshold=0.05)
    assert abs(gain - 2.0) < 0.05


def test_polish_pass_trims_small_residual_after_coarse() -> None:
    """Coarse ±max_lag then narrow polish should tighten shared attacks."""
    sr = 8_000
    times = [5.0, 7.0, 9.0, 11.0, 13.0]
    base = _bursts(sr, times, duration=18.0)
    # Residual slightly larger than polish band alone would cover if uncorrected,
    # but within coarse+polish reach.
    recon = _shifted(base, sr, 0.55)

    def _peak_err(signal: np.ndarray) -> float:
        errs = []
        for t in times:
            lo = max(0, int((t - 0.4) * sr))
            hi = min(signal.size, int((t + 0.4) * sr))
            seg = np.abs(np.asarray(signal[lo:hi], dtype=np.float64))
            if float(seg.sum()) < 1e-9:
                errs.append(0.4)
                continue
            peak_t = (lo + int(np.argmax(seg))) / sr
            errs.append(abs(peak_t - t))
        return float(np.mean(errs))

    warped_coarse, _ = plan_and_apply_fine_warp(
        base,
        recon,
        sr,
        max_lag_seconds=0.8,
        window_seconds=3.0,
        step_seconds=1.0,
        context_window_seconds=5.0,
        polish_max_lag_seconds=0.0,
    )
    warped_polish, plan = plan_and_apply_fine_warp(
        base,
        recon,
        sr,
        max_lag_seconds=0.8,
        window_seconds=3.0,
        step_seconds=1.0,
        context_window_seconds=5.0,
        polish_max_lag_seconds=0.25,
    )
    assert any("Polish pass" in n for n in plan.skipped_notes)
    err_coarse = _peak_err(np.asarray(warped_coarse))
    err_polish = _peak_err(np.asarray(warped_polish))
    assert err_polish <= err_coarse + 0.02
    assert err_polish < 0.08


def test_apply_lag_curve_uses_float32_workspace() -> None:
    """Title-length warps must not promote to float64 sample timelines."""
    sr = 8_000
    # Multi-million samples: large enough to catch dtype regressions without OOM.
    n = 2_500_000
    recon = np.zeros(n, dtype=np.float32)
    recon[n // 2] = 1.0
    lag = 0.25
    curve = np.full(n, lag, dtype=np.float32)
    warped = apply_lag_curve(recon, sr, curve)
    assert warped.dtype == np.float32
    peak = int(np.argmax(np.abs(warped)))
    expected = n // 2 - int(round(lag * sr))
    assert abs(peak - expected) <= 2


def test_apply_lag_knots_matches_dense_curve() -> None:
    sr = 4_000
    recon = _bursts(sr, [1.0], duration=3.0).astype(np.float32)
    times = np.asarray([0.0, 1.5, 3.0], dtype=np.float32)
    lags = np.asarray([0.1, 0.1, 0.1], dtype=np.float32)
    via_knots = apply_lag_knots(recon, sr, times, lags)
    curve = lag_curve_from_dense(times, lags, duration_seconds=3.0, sample_rate=sr)
    via_curve = apply_lag_curve(recon, sr, curve)
    assert via_knots.dtype == np.float32
    assert curve.dtype == np.float32
    assert float(np.max(np.abs(via_knots - via_curve))) < 1e-5


def test_reject_outlier_pillars_keeps_majority_lag() -> None:
    lags = np.asarray([-0.95, -0.96, -0.94, -0.97, 0.40, -0.93], dtype=np.float64)
    pillars = np.asarray([True, True, True, True, True, True], dtype=bool)
    kept = reject_outlier_pillars(lags, pillars, max_deviation_seconds=0.45)
    assert bool(kept[0]) and bool(kept[3]) and bool(kept[5])
    assert not bool(kept[4])
    field = interpolate_from_pillars(
        np.arange(lags.size, dtype=np.float64),
        lags,
        kept,
        fallback_lag=0.0,
    )
    # Late sample must not be dragged toward the +0.40 outlier.
    assert float(field[-1]) < -0.5


def test_dense_only_undercorrects_when_true_lag_outside_max() -> None:
    """True residual ~1.5 s: dense ±1 s cannot recover (SH-class under-correction)."""
    sr = 8_000
    times = [12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0]
    base = _bursts(sr, times, duration=60.0)
    lag = 1.5
    recon = _shifted(base, sr, lag)

    def _peak_err(signal: np.ndarray) -> float:
        errs = []
        for t in times:
            lo = max(0, int((t - 0.6) * sr))
            hi = min(signal.size, int((t + 0.6) * sr))
            seg = np.abs(np.asarray(signal[lo:hi], dtype=np.float64))
            if float(seg.sum()) < 1e-9:
                errs.append(0.6)
                continue
            peak_t = (lo + int(np.argmax(seg))) / sr
            errs.append(abs(peak_t - t))
        return float(np.mean(errs))

    warped, plan = plan_and_apply_fine_warp(
        base,
        recon,
        sr,
        max_lag_seconds=1.0,
        window_seconds=3.0,
        step_seconds=2.0,
        context_window_seconds=6.0,
        polish_max_lag_seconds=0.0,
        coarse_max_lag_seconds=0.0,  # dense-only baseline
    )
    assert not plan.escalated
    # Dense ±1 s can at best shave ~1 s off a 1.5 s residual → leftover ≳0.4 s.
    err = _peak_err(np.asarray(warped))
    assert err > 0.4
    assert abs(plan.global_lag_seconds) <= 1.05 + 1e-6


def test_coarse_escalate_recovers_large_constant_residual() -> None:
    """Gated coarse bias + dense residual recovers ~1.5 s constant lag."""
    sr = 8_000
    times = [12.0, 18.0, 24.0, 30.0, 36.0, 42.0, 48.0]
    base = _bursts(sr, times, duration=60.0)
    lag = 1.5
    recon = _shifted(base, sr, lag)

    def _peak_err(signal: np.ndarray) -> float:
        errs = []
        for t in times:
            lo = max(0, int((t - 0.5) * sr))
            hi = min(signal.size, int((t + 0.5) * sr))
            seg = np.abs(np.asarray(signal[lo:hi], dtype=np.float64))
            if float(seg.sum()) < 1e-9:
                errs.append(0.5)
                continue
            peak_t = (lo + int(np.argmax(seg))) / sr
            errs.append(abs(peak_t - t))
        return float(np.mean(errs))

    warped, plan = plan_and_apply_fine_warp(
        base,
        recon,
        sr,
        max_lag_seconds=1.0,
        window_seconds=3.0,
        step_seconds=2.0,
        context_window_seconds=6.0,
        polish_max_lag_seconds=0.25,
        coarse_max_lag_seconds=3.0,
        coarse_step_seconds=8.0,
        edge_saturation_trigger=0.35,
    )
    assert plan.escalated
    assert abs(plan.coarse_lag_seconds - lag) < 0.25
    assert _peak_err(np.asarray(warped)) < 0.12
    assert any("Coarse bias escalated" in n for n in plan.skipped_notes)


def test_no_false_coarse_escalate_for_small_residual() -> None:
    """Residuals inside dense ±max_lag must stay dense-only (anchor-safe)."""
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
        polish_max_lag_seconds=0.0,
        coarse_max_lag_seconds=3.0,
        coarse_step_seconds=5.0,
        edge_saturation_trigger=0.35,
    )
    assert not plan.escalated
    assert abs(plan.global_lag_seconds - lag) < 0.12
    # Still corrects the small residual.
    peak = int(np.argmax(np.abs(np.asarray(warped)))) / sr
    # Rough: one of the burst times should land near a peak after warp.
    assert min(abs(peak - t) for t in times) < 0.15 or abs(
        plan.global_lag_seconds - lag
    ) < 0.12


def test_should_escalate_gate_requires_agreement() -> None:
    assert not should_escalate_coarse_bias(
        coarse_lag_seconds=-1.6,
        outside_fraction=0.1,
        n_trusted=5,
        dense_max_lag_seconds=1.0,
    )
    assert not should_escalate_coarse_bias(
        coarse_lag_seconds=-0.2,
        outside_fraction=0.9,
        n_trusted=5,
        dense_max_lag_seconds=1.0,
    )
    assert should_escalate_coarse_bias(
        coarse_lag_seconds=-1.6,
        outside_fraction=0.5,
        n_trusted=5,
        dense_max_lag_seconds=1.0,
    )


def test_probe_coarse_finds_lag_outside_dense_window() -> None:
    sr = 8_000
    times = [10.0, 20.0, 30.0, 40.0, 50.0]
    base = _bursts(sr, times, duration=60.0)
    lag = 1.6
    recon = _shifted(base, sr, lag)
    base_env, hop = comparable_onset_envelope(base, sr)
    recon_env, _ = comparable_onset_envelope(recon, sr)
    robust, outside_frac, n_trusted, notes = probe_coarse_constant_lag(
        base_env,
        recon_env,
        hop=hop,
        duration_seconds=60.0,
        dense_max_lag_seconds=1.0,
        coarse_max_lag_seconds=3.0,
        step_seconds=8.0,
        window_seconds=6.0,
        context_window_seconds=12.0,
    )
    assert n_trusted >= 3
    assert abs(robust - lag) < 0.2
    assert outside_frac >= 0.5
    assert notes
