"""Dense residual lag field: reconstructed donor vs base track 0.

Builds a slowly varying lag ``L(t)`` from band-limited onset envelopes so
cross-language dialogue energy does not dominate. Every analysis step gets a
lag + confidence; low-confidence regions fall back to a robust global prior
instead of snapping to zero (which caused corrected/uncorrected islands).
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, filtfilt

from jarvis_media_processor.video.activity import normalize_activity

_WARP_BLOCK = 1_000_000
# Above this, allocate warp output as a disk memmap (16 GiB hosts OOMs on
# stereo title-length float32 recon + out held together in RAM).
_MEMMAP_OUT_BYTES = 1_500_000_000
# Onset / bandpass analysis does not need 48 kHz; decimate to keep filtfilt
# float64 temps off the title-length cliff (~3 GiB mono @48k).
_ANALYSIS_TARGET_HZ = 8_000


def _decimate_mono_for_analysis(
    mono: NDArray[np.floating],
    sample_rate: int,
    *,
    target_hz: int = _ANALYSIS_TARGET_HZ,
) -> tuple[NDArray[np.floating], int]:
    """Integer-factor decimate mono for envelope work (view when possible)."""
    if sample_rate <= 0 or mono.size == 0:
        return mono, sample_rate
    if sample_rate <= target_hz:
        return mono, sample_rate
    factor = max(1, int(round(float(sample_rate) / float(target_hz)))
    )
    if factor <= 1:
        return mono, sample_rate
    return mono[::factor], int(round(float(sample_rate) / float(factor)))


def _working_dtype(samples: NDArray[np.floating] | None = None) -> np.dtype:
    """Prefer float32 for title-length buffers (float64 OOMs on ~2h@48kHz)."""
    if samples is not None and samples.dtype == np.float32:
        return np.dtype(np.float32)
    return np.dtype(np.float32)


def _alloc_warp_out(channels: int, n: int, dtype: np.dtype) -> NDArray[np.floating]:
    """Allocate warp output; memmap to a temp file when the buffer is huge."""
    nbytes = int(channels) * int(n) * int(np.dtype(dtype).itemsize)
    if nbytes < _MEMMAP_OUT_BYTES:
        return np.empty((channels, n), dtype=dtype)
    fd, path = tempfile.mkstemp(prefix="jmp-fine-warp-", suffix=".f32")
    os.close(fd)
    out = np.memmap(path, dtype=dtype, mode="w+", shape=(channels, n))
    # Stash path for later unlink (memmap has no public tempfile hook).
    out._jmp_tmp_path = path  # type: ignore[attr-defined]
    return out


def _release_warp_buffer(samples: NDArray[np.floating] | None) -> None:
    """Flush/close a memmap warp buffer and delete its temp file if present."""
    if samples is None:
        return
    path = getattr(samples, "_jmp_tmp_path", None)
    if not path:
        return
    try:
        samples.flush()
    except Exception:
        pass
    try:
        # Drop memmap view before unlink (Windows requires this).
        samples._mmap.close()  # type: ignore[attr-defined]
    except Exception:
        pass
    try:
        os.unlink(path)
    except OSError:
        pass


@dataclass(frozen=True)
class LagKnot:
    """Lag sample on the shared base timeline (dense grid)."""

    time_seconds: float
    lag_seconds: float
    score: float
    improvement: float
    confidence: float = 0.0


@dataclass
class FineWarpPlan:
    """Lag-field plan plus diagnostics."""

    knots: list[LagKnot] = field(default_factory=list)
    global_lag_seconds: float = 0.0
    skipped_notes: list[str] = field(default_factory=list)
    # Coarse escalate diagnostics (additive; older plan JSON ignores these).
    coarse_lag_seconds: float = 0.0
    escalated: bool = False
    edge_saturation_fraction: float = 0.0


def _to_mono(samples: NDArray[np.floating]) -> NDArray[np.floating]:
    dtype = _working_dtype(samples if isinstance(samples, np.ndarray) else None)
    arr = np.asarray(samples, dtype=dtype)
    if arr.ndim == 2:
        return arr.mean(axis=0)
    return arr.reshape(-1)


def loudness_normalize(samples: NDArray[np.floating], *, eps: float = 1e-8) -> NDArray[np.floating]:
    """Peak-RMS normalize a mono clip for fairer cross-track comparison."""
    mono = _to_mono(samples)
    rms = float(np.sqrt(np.mean(np.square(mono))))
    if rms < eps:
        return mono
    return mono * np.float32(0.1 / rms)


def match_rms_gain(
    samples: NDArray[np.floating],
    reference: NDArray[np.floating],
    *,
    eps: float = 1e-8,
    max_gain: float = 4.0,
    active_threshold: float = 0.02,
) -> tuple[NDArray[np.floating], float]:
    """Apply one scalar gain so ``samples`` RMS ≈ ``reference`` RMS (mono).

    Prefers **active-region** RMS (``|x| > active_threshold``) so silence /
    sparse dialogue does not leave the graft quieter than the base where it
    matters. Falls back to full-file RMS if either side has too little activity.
    Multi-channel ``samples`` keep channel layout; gain is from mono mixes.
    Gain is clipped to ``[1/max_gain, max_gain]``.
    """
    ref_mono = _to_mono(reference)
    src = np.asarray(samples)
    src_mono = _to_mono(src)

    def _rms(mono: NDArray[np.floating]) -> float:
        if mono.size == 0:
            return 0.0
        thr = float(active_threshold)
        if thr > 0:
            # Avoid casting the whole mono buffer to float64 (title-length OOM).
            mask = np.abs(mono) > thr
            if int(np.count_nonzero(mask)) >= max(32, int(0.01 * mono.size)):
                active = mono[mask]
                return float(np.sqrt(np.mean(np.square(active))))
        return float(np.sqrt(np.mean(np.square(mono))))

    ref_rms = _rms(ref_mono)
    src_rms = _rms(src_mono)
    if ref_rms < eps or src_rms < eps:
        return np.asarray(samples), 1.0
    gain = ref_rms / src_rms
    lo = 1.0 / float(max_gain)
    hi = float(max_gain)
    gain = float(min(max(gain, lo), hi))
    dtype = _working_dtype(src if isinstance(src, np.ndarray) else None)
    out = np.asarray(src, dtype=dtype)
    g = dtype.type(gain)
    if abs(float(g) - 1.0) < 1e-12:
        return out, gain
    # Scale in place / by block so title-length stereo does not double RAM.
    if out.flags.writeable:
        n = int(out.shape[-1])
        for start in range(0, n, _WARP_BLOCK):
            end = min(n, start + _WARP_BLOCK)
            out[..., start:end] *= g
        return out, gain
    return out * g, gain


def reject_outlier_pillars(
    lags: NDArray[np.floating],
    pillars: NDArray[np.bool_],
    *,
    max_deviation_seconds: float = 0.45,
) -> NDArray[np.bool_]:
    """Drop pillars that disagree with the robust median lag.

    When early high-confidence locks agree on a large residual (often near the
    search edge), sparse opposite-sign locks later in the film must not pull
    the interpolated field toward zero — that under-corrects and sounds like
    progressive early drift.
    """
    mask = np.asarray(pillars, dtype=bool).copy()
    vals = np.asarray(lags, dtype=np.float64)
    if int(np.count_nonzero(mask)) < 3:
        return mask
    med = float(np.median(vals[mask]))
    keep = np.abs(vals - med) <= float(max_deviation_seconds)
    # Always keep the median-side majority; never wipe all pillars.
    trimmed = mask & keep
    if int(np.count_nonzero(trimmed)) >= max(2, int(0.25 * np.count_nonzero(mask))):
        return trimmed
    return mask


def bandpass_filter(
    samples: NDArray[np.floating],
    sample_rate: int,
    *,
    low_hz: float = 300.0,
    high_hz: float = 6000.0,
    order: int = 2,
) -> NDArray[np.floating]:
    """Butterworth band-pass to emphasize shared FX/attacks over dialogue body."""
    mono = _to_mono(samples)
    if mono.size < 16 or sample_rate <= 0:
        return mono
    nyq = 0.5 * float(sample_rate)
    lo = max(1.0, float(low_hz)) / nyq
    hi = min(float(high_hz), nyq * 0.95) / nyq
    if not (0.0 < lo < hi < 1.0):
        return mono
    b, a = butter(order, [lo, hi], btype="band")
    dtype = _working_dtype(mono)
    return np.asarray(filtfilt(b, a, mono), dtype=dtype)


def onset_envelope(
    samples: NDArray[np.floating],
    sample_rate: int,
    *,
    hop_seconds: float = 0.01,
    frame_seconds: float = 0.04,
) -> tuple[NDArray[np.floating], float]:
    """Half-wave-rectified log-energy flux (onset strength) of a mono signal."""
    mono = _to_mono(samples)
    dtype = _working_dtype(mono)
    if mono.size == 0 or sample_rate <= 0:
        return np.zeros(0, dtype=dtype), hop_seconds
    hop = max(1, int(round(sample_rate * hop_seconds)))
    frame = max(hop, int(round(sample_rate * frame_seconds)))
    if mono.size < frame:
        rms = float(np.sqrt(np.mean(np.square(mono))))
        return np.asarray([rms], dtype=dtype), hop / sample_rate

    window = np.hanning(frame).astype(dtype, copy=False)
    n_hops = 1 + (mono.size - frame) // hop
    energy = np.empty(n_hops, dtype=dtype)
    for i in range(n_hops):
        start = i * hop
        frame_samples = mono[start : start + frame] * window
        energy[i] = dtype.type(np.mean(np.square(frame_samples)))
    log_e = np.log1p(energy * dtype.type(1e4))
    flux = np.diff(log_e, prepend=log_e[0])
    onset = np.maximum(flux, 0.0)
    return onset, hop / sample_rate


def comparable_onset_envelope(
    samples: NDArray[np.floating],
    sample_rate: int,
    *,
    hop_seconds: float = 0.01,
    frame_seconds: float = 0.04,
    low_hz: float = 300.0,
    high_hz: float = 6000.0,
) -> tuple[NDArray[np.floating], float]:
    """Loudness-normalize, band-limit, then build an onset envelope for lag search."""
    normed = loudness_normalize(samples)
    filtered = bandpass_filter(normed, sample_rate, low_hz=low_hz, high_hz=high_hz)
    return onset_envelope(
        filtered,
        sample_rate,
        hop_seconds=hop_seconds,
        frame_seconds=frame_seconds,
    )


def _window_corr(
    base_env: NDArray[np.floating],
    recon_env: NDArray[np.floating],
    *,
    hop: float,
    center_seconds: float,
    lag_seconds: float,
    window_seconds: float,
) -> float:
    """Pearson-like correlation of envelopes in a window at a fixed lag."""
    if hop <= 0 or window_seconds <= 0:
        return 0.0
    half = 0.5 * window_seconds
    b0 = int(round((center_seconds - half) / hop))
    b1 = int(round((center_seconds + half) / hop)) + 1
    r0 = int(round((center_seconds - half + lag_seconds) / hop))
    r1 = r0 + (b1 - b0)
    if b0 < 0 or b1 > int(base_env.size) or r0 < 0 or r1 > int(recon_env.size):
        return 0.0
    if b1 - b0 < 4:
        return 0.0
    template = normalize_activity(np.asarray(base_env[b0:b1], dtype=np.float64))
    cand = normalize_activity(np.asarray(recon_env[r0:r1], dtype=np.float64))
    if template.size != cand.size or float(np.max(np.abs(template))) < 1e-12:
        return 0.0
    if float(np.max(np.abs(cand))) < 1e-12:
        return 0.0
    return float(np.mean(template * cand))


def estimate_local_lag(
    base_env: NDArray[np.floating],
    recon_env: NDArray[np.floating],
    *,
    hop: float,
    center_seconds: float,
    window_seconds: float,
    max_lag_seconds: float,
) -> tuple[float, float, float]:
    """Return ``(best_lag, best_score, zero_lag_score)`` for one analysis window."""
    if hop <= 0:
        return 0.0, 0.0, 0.0
    max_lag_hops = max(1, int(round(max_lag_seconds / hop)))
    best_lag = 0.0
    best_score = -1.0
    zero_score = _window_corr(
        base_env,
        recon_env,
        hop=hop,
        center_seconds=center_seconds,
        lag_seconds=0.0,
        window_seconds=window_seconds,
    )
    for lag_h in range(-max_lag_hops, max_lag_hops + 1):
        lag = lag_h * hop
        score = _window_corr(
            base_env,
            recon_env,
            hop=hop,
            center_seconds=center_seconds,
            lag_seconds=lag,
            window_seconds=window_seconds,
        )
        if score > best_score:
            best_score = score
            best_lag = lag
    if best_score < 0:
        return 0.0, 0.0, float(zero_score)
    return float(best_lag), float(best_score), float(zero_score)


def context_improvement(
    base_env: NDArray[np.floating],
    recon_env: NDArray[np.floating],
    *,
    hop: float,
    center_seconds: float,
    proposed_lag: float,
    context_window_seconds: float,
) -> float:
    """Wider-window correlation gain of ``proposed_lag`` vs lag=0 (big-picture check)."""
    with_lag = _window_corr(
        base_env,
        recon_env,
        hop=hop,
        center_seconds=center_seconds,
        lag_seconds=proposed_lag,
        window_seconds=context_window_seconds,
    )
    with_zero = _window_corr(
        base_env,
        recon_env,
        hop=hop,
        center_seconds=center_seconds,
        lag_seconds=0.0,
        window_seconds=context_window_seconds,
    )
    return float(with_lag - with_zero)


def _weighted_median(values: NDArray[np.floating], weights: NDArray[np.floating]) -> float:
    vals = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if vals.size == 0:
        return 0.0
    if float(np.sum(w)) <= 0:
        return float(np.median(vals))
    order = np.argsort(vals)
    vals = vals[order]
    w = w[order]
    cdf = np.cumsum(w)
    cutoff = 0.5 * float(cdf[-1])
    idx = int(np.searchsorted(cdf, cutoff, side="left"))
    idx = min(max(idx, 0), vals.size - 1)
    return float(vals[idx])


def select_lag_pillars(
    confidence: NDArray[np.floating],
    scores: NDArray[np.floating],
    *,
    confidence_tau: float = 0.08,
    min_pillar_score: float = 0.4,
) -> NDArray[np.bool_]:
    """Mark trustworthy steps (pillars) for interpolation.

    Weak absolute correlation must not become a pillar even if a spurious lag
    beats lag=0 by a thin margin (common in cross-language dialogue).
    """
    conf = np.asarray(confidence, dtype=np.float64)
    sc = np.asarray(scores, dtype=np.float64)
    return (conf >= float(confidence_tau)) & (sc >= float(min_pillar_score))


def interpolate_from_pillars(
    times: NDArray[np.floating],
    lags: NDArray[np.floating],
    pillars: NDArray[np.bool_],
    *,
    fallback_lag: float = 0.0,
) -> NDArray[np.float64]:
    """Dense field = interpolate pillar lags; identity fallback outside pillars."""
    t = np.asarray(times, dtype=np.float64)
    lag = np.asarray(lags, dtype=np.float64)
    mask = np.asarray(pillars, dtype=bool)
    if not np.any(mask):
        return np.full(t.shape, float(fallback_lag), dtype=np.float64)
    return np.interp(t, t[mask], lag[mask]).astype(np.float64)


def estimate_dense_lag_field(
    base_env: NDArray[np.floating],
    recon_env: NDArray[np.floating],
    *,
    hop: float,
    duration_seconds: float,
    window_seconds: float = 4.0,
    step_seconds: float = 2.0,
    max_lag_seconds: float = 1.0,
    context_window_seconds: float = 10.0,
    prior_weight: float = 0.02,
    smooth_seconds: float = 20.0,
    confidence_tau: float = 0.08,
    min_pillar_score: float = 0.4,
) -> tuple[NDArray[np.float64], NDArray[np.float64], list[LagKnot], float, list[str]]:
    """Dense lag grid from high-confidence pillars, interpolated elsewhere.

    Low-confidence steps do **not** fall back to a film-wide prior (that pulled
    +0.45s regions toward −0.08s and made late audio later). They inherit the
    surrounding pillar lag via interpolation, or 0 outside all pillars.

    Returns ``(times, lags, knots, global_lag, notes)``.
    """
    notes: list[str] = []
    if hop <= 0 or duration_seconds <= 0 or step_seconds <= 0:
        return (
            np.zeros(0),
            np.zeros(0),
            [],
            0.0,
            ["Invalid envelope timing for lag-field estimation."],
        )

    pad = 0.5 * max(window_seconds, context_window_seconds) + max_lag_seconds
    t0 = pad
    t1 = duration_seconds - pad
    if t1 <= t0:
        return np.zeros(0), np.zeros(0), [], 0.0, ["Timeline too short for fine-warp."]

    centers = np.arange(t0, t1 + 0.5 * step_seconds, step_seconds, dtype=np.float64)
    edge_eps = max(hop * 0.75, 1e-3)
    raw_lags = np.zeros(centers.size, dtype=np.float64)
    conf = np.zeros(centers.size, dtype=np.float64)
    scores = np.zeros(centers.size, dtype=np.float64)
    improves = np.zeros(centers.size, dtype=np.float64)

    for i, center in enumerate(centers):
        lag, score, zero_score = estimate_local_lag(
            base_env,
            recon_env,
            hop=hop,
            center_seconds=float(center),
            window_seconds=window_seconds,
            max_lag_seconds=max_lag_seconds,
        )
        margin = float(score - zero_score)
        ctx = context_improvement(
            base_env,
            recon_env,
            hop=hop,
            center_seconds=float(center),
            proposed_lag=lag,
            context_window_seconds=context_window_seconds,
        )
        scores[i] = score
        improves[i] = ctx
        raw_lags[i] = lag
        c = max(0.0, margin) * max(0.0, ctx)
        # Distrust saturations at the search edge (often wrong cross-lang peaks).
        if abs(lag) >= max_lag_seconds - edge_eps:
            c *= 0.2
        # Weak absolute lock: do not let thin margins create pillars.
        if score < float(min_pillar_score):
            c *= 0.25
        conf[i] = c

    pillars = select_lag_pillars(
        conf,
        scores,
        confidence_tau=confidence_tau,
        min_pillar_score=min_pillar_score,
    )
    n_before = int(np.count_nonzero(pillars))
    pillars = reject_outlier_pillars(raw_lags, pillars)
    n_pillars = int(np.count_nonzero(pillars))
    n_rejected = n_before - n_pillars
    if n_pillars:
        global_lag = float(np.median(raw_lags[pillars]))
    else:
        global_lag = 0.0
    notes.append(
        f"Lag pillars={n_pillars}/{centers.size}; median pillar lag={global_lag:+.3f}s."
    )
    if n_rejected:
        notes.append(
            f"Rejected {n_rejected} outlier pillar(s) disagreeing with median lag "
            f"(keeps residual correction from washing out mid/late film)."
        )

    # Light pull of pillar lags toward median (stability), then short smooth on pillars.
    pillar_lags = raw_lags.copy()
    for i in np.where(pillars)[0]:
        c = float(conf[i])
        pillar_lags[i] = (c * raw_lags[i] + prior_weight * global_lag) / (
            c + prior_weight
        )

    radius = max(0, int(round(smooth_seconds / step_seconds)))
    if radius > 0 and n_pillars >= 3:
        smoothed = pillar_lags.copy()
        pillar_idx = np.where(pillars)[0]
        for i in pillar_idx:
            lo = max(0, i - radius)
            hi = min(centers.size, i + radius + 1)
            local = np.zeros(centers.size, dtype=bool)
            local[lo:hi] = pillars[lo:hi]
            if not np.any(local):
                continue
            w = conf[local]
            v = pillar_lags[local]
            smoothed[i] = float(np.average(v, weights=np.maximum(w, 1e-6)))
        pillar_lags = smoothed

    blended = interpolate_from_pillars(
        centers,
        pillar_lags,
        pillars,
        fallback_lag=0.0,
    )
    notes.append(
        "Low-confidence steps interpolate adjacent pillars "
        "(not a film-wide prior; avoids wrong-direction fallback)."
    )

    knots = [
        LagKnot(
            time_seconds=float(centers[i]),
            lag_seconds=float(blended[i]),
            score=float(scores[i]),
            improvement=float(improves[i]),
            confidence=float(conf[i]),
        )
        for i in range(centers.size)
    ]
    return centers, blended, knots, float(global_lag), notes


def lag_curve_from_dense(
    times: NDArray[np.floating],
    lags: NDArray[np.floating],
    *,
    duration_seconds: float,
    sample_rate: int,
) -> NDArray[np.floating]:
    """Interpolate a dense step grid onto every audio sample (no zero gaps).

    Uses float32 and fills the curve in blocks so peak RAM stays near one
    title-length buffer instead of several float64 timelines.
    """
    dtype = _working_dtype()
    n = max(1, int(round(duration_seconds * sample_rate)))
    if times.size == 0:
        return np.zeros(n, dtype=dtype)
    t_knots = np.asarray(times, dtype=np.float64)
    lag_knots = np.asarray(lags, dtype=np.float64)
    left = float(lag_knots[0])
    right = float(lag_knots[-1])
    out = np.empty(n, dtype=dtype)
    inv_sr = 1.0 / float(sample_rate)
    for start in range(0, n, _WARP_BLOCK):
        end = min(n, start + _WARP_BLOCK)
        sample_t = np.arange(start, end, dtype=np.float64) * inv_sr
        out[start:end] = np.interp(
            sample_t, t_knots, lag_knots, left=left, right=right
        ).astype(dtype, copy=False)
    return out


def apply_lag_curve(
    recon_samples: NDArray[np.floating],
    sample_rate: int,
    lag_curve: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Resample reconstructed audio with ``out[t] = recon[t + L(t)]``.

    Block-wise indexing in float32 — never materializes a full-length
    ``sample_t`` / ``src_index`` float64 pair (title-length OOM).
    """
    dtype = _working_dtype(recon_samples if isinstance(recon_samples, np.ndarray) else None)
    recon = np.asarray(recon_samples, dtype=dtype)
    mono = recon.ndim == 1
    recon_2d = recon[np.newaxis, :] if mono else recon
    channels, n = int(recon_2d.shape[0]), int(recon_2d.shape[-1])
    if lag_curve.size != n:
        curve = np.zeros(n, dtype=dtype)
        m = min(n, int(lag_curve.size))
        curve[:m] = np.asarray(lag_curve[:m], dtype=dtype)
    else:
        curve = np.asarray(lag_curve, dtype=dtype)

    if float(np.max(np.abs(curve))) < 1e-9:
        return np.asarray(recon_samples, dtype=dtype)

    out = np.empty((channels, n), dtype=dtype)
    inv_sr = 1.0 / float(sample_rate)
    last = float(n - 1)

    for start in range(0, n, _WARP_BLOCK):
        end = min(n, start + _WARP_BLOCK)
        sample_t = np.arange(start, end, dtype=np.float64) * inv_sr
        pos = np.clip(
            (sample_t + curve[start:end].astype(np.float64, copy=False)) * float(sample_rate),
            0.0,
            last,
        )
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, n - 1)
        frac = (pos - i0.astype(np.float64)).astype(dtype, copy=False)
        one_m = dtype.type(1.0) - frac
        for c in range(channels):
            out[c, start:end] = recon_2d[c, i0] * one_m + recon_2d[c, i1] * frac

    if mono:
        return out[0]
    return out


def apply_lag_knots(
    recon_samples: NDArray[np.floating],
    sample_rate: int,
    times: NDArray[np.floating],
    lags: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Warp audio by interpolating a sparse lag grid per block (no dense curve).

    Large stereo outputs use a temp memmap so RAM need not hold recon+out.
    """
    dtype = _working_dtype(recon_samples if isinstance(recon_samples, np.ndarray) else None)
    recon = np.asarray(recon_samples, dtype=dtype)
    mono = recon.ndim == 1
    recon_2d = recon[np.newaxis, :] if mono else recon
    channels, n = int(recon_2d.shape[0]), int(recon_2d.shape[-1])
    t_knots = np.asarray(times, dtype=np.float64)
    lag_knots = np.asarray(lags, dtype=np.float64)
    if t_knots.size == 0:
        return recon

    left = float(lag_knots[0])
    right = float(lag_knots[-1])
    # Cheap skip when the whole field is ~0.
    if float(np.max(np.abs(lag_knots))) < 1e-9:
        return recon

    out = _alloc_warp_out(channels, n, dtype)
    inv_sr = 1.0 / float(sample_rate)
    last = float(n - 1)

    for start in range(0, n, _WARP_BLOCK):
        end = min(n, start + _WARP_BLOCK)
        sample_t = np.arange(start, end, dtype=np.float64) * inv_sr
        curve = np.interp(sample_t, t_knots, lag_knots, left=left, right=right)
        pos = np.clip((sample_t + curve) * float(sample_rate), 0.0, last)
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, n - 1)
        frac = (pos - i0.astype(np.float64)).astype(dtype, copy=False)
        one_m = dtype.type(1.0) - frac
        for c in range(channels):
            out[c, start:end] = recon_2d[c, i0] * one_m + recon_2d[c, i1] * frac

    if hasattr(out, "flush"):
        out.flush()
    if mono:
        # Copy mono off memmap so callers get a plain ndarray; release temp.
        mono_out = np.asarray(out[0], dtype=dtype).copy()
        _release_warp_buffer(out)
        return mono_out
    return out


def probe_coarse_constant_lag(
    base_env: NDArray[np.floating],
    recon_env: NDArray[np.floating],
    *,
    hop: float,
    duration_seconds: float,
    dense_max_lag_seconds: float,
    coarse_max_lag_seconds: float,
    step_seconds: float = 30.0,
    window_seconds: float = 8.0,
    context_window_seconds: float = 20.0,
    min_score: float = 0.35,
) -> tuple[float, float, int, list[str]]:
    """Sparse wide-lag probe for a near-constant residual outside the dense window.

    Returns ``(robust_lag, outside_fraction, n_trusted, notes)``.
    ``outside_fraction`` is the share of trusted probes with
    ``|lag| >= 0.9 * dense_max_lag`` (would saturate or miss under dense search).
    """
    notes: list[str] = []
    if (
        hop <= 0
        or duration_seconds <= 0
        or coarse_max_lag_seconds <= dense_max_lag_seconds + 1e-6
        or step_seconds <= 0
    ):
        return 0.0, 0.0, 0, notes

    pad = 0.5 * max(window_seconds, context_window_seconds) + coarse_max_lag_seconds
    t0 = pad
    t1 = duration_seconds - pad
    if t1 <= t0:
        return 0.0, 0.0, 0, ["Timeline too short for coarse lag probe."]

    centers = np.arange(t0, t1 + 0.5 * step_seconds, step_seconds, dtype=np.float64)
    trusted_lags: list[float] = []
    outside = 0
    for center in centers:
        lag, score, zero = estimate_local_lag(
            base_env,
            recon_env,
            hop=hop,
            center_seconds=float(center),
            window_seconds=window_seconds,
            max_lag_seconds=coarse_max_lag_seconds,
        )
        if score < float(min_score) or score <= zero + 1e-4:
            continue
        ctx = context_improvement(
            base_env,
            recon_env,
            hop=hop,
            center_seconds=float(center),
            proposed_lag=lag,
            context_window_seconds=context_window_seconds,
        )
        if ctx <= 0.0:
            continue
        trusted_lags.append(float(lag))
        if abs(lag) >= 0.9 * float(dense_max_lag_seconds):
            outside += 1

    n_trusted = len(trusted_lags)
    if n_trusted == 0:
        notes.append(
            f"Coarse probe: no trusted windows "
            f"(checked {centers.size} centers ±{coarse_max_lag_seconds:.1f}s)."
        )
        return 0.0, 0.0, 0, notes

    robust = float(np.median(np.asarray(trusted_lags, dtype=np.float64)))
    outside_frac = float(outside) / float(n_trusted)
    notes.append(
        f"Coarse probe: trusted={n_trusted}/{centers.size}; "
        f"median={robust:+.3f}s; outside_dense_frac={outside_frac:.2f}."
    )
    return robust, outside_frac, n_trusted, notes


def should_escalate_coarse_bias(
    *,
    coarse_lag_seconds: float,
    outside_fraction: float,
    n_trusted: int,
    dense_max_lag_seconds: float,
    edge_saturation_trigger: float = 0.35,
    min_trusted: int = 3,
) -> bool:
    """Gate coarse bias so small-residual titles keep dense-only behavior.

    Escalate only when a trusted sparse probe shows a robust lag that the
    dense ±max_lag search cannot represent, with agreement across probes.
    """
    if n_trusted < int(min_trusted):
        return False
    dense = float(dense_max_lag_seconds)
    if dense <= 0:
        return False
    outside_dense = abs(float(coarse_lag_seconds)) >= 0.85 * dense
    saturated = float(outside_fraction) >= float(edge_saturation_trigger)
    # Require both: large robust lag *and* enough probes outside the dense band.
    return bool(outside_dense and saturated)


def plan_lag_field(
    base_samples: NDArray[np.floating],
    recon_samples: NDArray[np.floating],
    sample_rate: int,
    *,
    max_lag_seconds: float = 1.0,
    window_seconds: float = 4.0,
    step_seconds: float = 2.0,
    context_window_seconds: float = 10.0,
    prior_weight: float = 0.02,
    smooth_seconds: float = 20.0,
    confidence_tau: float = 0.08,
    min_pillar_score: float = 0.4,
    hop_seconds: float = 0.01,
    frame_seconds: float = 0.04,
    band_low_hz: float = 300.0,
    band_high_hz: float = 6000.0,
) -> tuple[NDArray[np.floating], NDArray[np.floating], FineWarpPlan]:
    """Estimate a sparse lag grid from comparable onset envelopes.

    Returns ``(times, lags, plan)`` — callers warp with :func:`apply_lag_knots`
    so a full sample-rate curve is never required for title-length audio.
    """
    dtype = _working_dtype()
    base_mono = _to_mono(base_samples)
    recon_arr = np.asarray(recon_samples, dtype=dtype)
    recon_mono = _to_mono(recon_arr)
    n = min(base_mono.size, recon_mono.size)
    base_mono = base_mono[:n]
    recon_mono = recon_mono[:n]
    duration = float(n / sample_rate) if sample_rate else 0.0

    base_env, recon_env, hop = _onset_envs_for_lag(
        base_mono,
        recon_mono,
        sample_rate,
        hop_seconds=hop_seconds,
        frame_seconds=frame_seconds,
        band_low_hz=band_low_hz,
        band_high_hz=band_high_hz,
    )
    del recon_mono

    times, lags, knots, global_lag, notes = estimate_dense_lag_field(
        base_env,
        recon_env,
        hop=hop,
        duration_seconds=duration,
        window_seconds=window_seconds,
        step_seconds=step_seconds,
        max_lag_seconds=max_lag_seconds,
        context_window_seconds=context_window_seconds,
        prior_weight=prior_weight,
        smooth_seconds=smooth_seconds,
        confidence_tau=confidence_tau,
        min_pillar_score=min_pillar_score,
    )
    plan = FineWarpPlan(
        knots=knots,
        global_lag_seconds=global_lag,
        skipped_notes=notes,
    )
    return (
        np.asarray(times, dtype=dtype),
        np.asarray(lags, dtype=dtype),
        plan,
    )


def _onset_envs_for_lag(
    base_mono: NDArray[np.floating],
    recon_mono: NDArray[np.floating],
    sample_rate: int,
    *,
    hop_seconds: float = 0.01,
    frame_seconds: float = 0.04,
    band_low_hz: float = 300.0,
    band_high_hz: float = 6000.0,
) -> tuple[NDArray[np.floating], NDArray[np.floating], float]:
    """Decimate + comparable onset envelopes for lag estimation."""
    base_an, an_sr = _decimate_mono_for_analysis(base_mono, sample_rate)
    recon_an, _ = _decimate_mono_for_analysis(recon_mono, sample_rate)
    base_env, hop = comparable_onset_envelope(
        base_an,
        an_sr,
        hop_seconds=hop_seconds,
        frame_seconds=frame_seconds,
        low_hz=band_low_hz,
        high_hz=band_high_hz,
    )
    recon_env, _ = comparable_onset_envelope(
        recon_an,
        an_sr,
        hop_seconds=hop_seconds,
        frame_seconds=frame_seconds,
        low_hz=band_low_hz,
        high_hz=band_high_hz,
    )
    hop_f = float(hop) if hop > 0 else hop_seconds
    return base_env, recon_env, hop_f


def plan_and_apply_fine_warp(
    base_samples: NDArray[np.floating],
    recon_samples: NDArray[np.floating],
    sample_rate: int,
    *,
    max_lag_seconds: float = 1.0,
    window_seconds: float = 4.0,
    step_seconds: float = 2.0,
    context_window_seconds: float = 10.0,
    prior_weight: float = 0.02,
    smooth_seconds: float = 20.0,
    confidence_tau: float = 0.08,
    min_pillar_score: float = 0.4,
    band_low_hz: float = 300.0,
    band_high_hz: float = 6000.0,
    polish_max_lag_seconds: float = 0.25,
    coarse_max_lag_seconds: float = 3.0,
    coarse_step_seconds: float = 30.0,
    edge_saturation_trigger: float = 0.35,
) -> tuple[NDArray[np.floating], FineWarpPlan]:
    """Build a dense onset-based lag field and apply it to reconstructed audio.

    Optional **coarse constant bias** (``coarse_max_lag_seconds`` > dense max)
    probes a wider sparse search and, when gated, applies one film-wide lag
    before the dense ±``max_lag_seconds`` residual field. This recovers ~1–3 s
    constant residuals without widening every dense window (which invites
    cross-language false peaks). Set ``coarse_max_lag_seconds`` ≤ dense max
    (or 0) to disable.

    Optional second **polish** pass (``polish_max_lag_seconds`` > 0) re-estimates
    a narrow residual field on the warped audio. This trims tenths-of-a-second
    leftovers after the dense pass without reopening a wide search.
    """
    dtype = _working_dtype()
    recon_arr = np.asarray(recon_samples, dtype=dtype)
    base_mono = _to_mono(base_samples)
    n = min(
        base_mono.size,
        recon_arr.shape[-1] if recon_arr.ndim >= 1 else 0,
    )
    if recon_arr.ndim == 2:
        recon_work = recon_arr[:, :n]
    else:
        recon_work = recon_arr[:n]
    duration = float(n / sample_rate) if sample_rate else 0.0
    base_slice = base_mono[:n]

    coarse_cap = float(coarse_max_lag_seconds)
    dense_cap = float(max_lag_seconds)
    coarse_lag = 0.0
    escalated = False
    outside_frac = 0.0
    coarse_notes: list[str] = []

    if coarse_cap > dense_cap + 1e-6 and duration > 0:
        base_env, recon_env, hop = _onset_envs_for_lag(
            base_slice,
            _to_mono(recon_work),
            sample_rate,
            band_low_hz=band_low_hz,
            band_high_hz=band_high_hz,
        )
        coarse_lag, outside_frac, n_trusted, coarse_notes = probe_coarse_constant_lag(
            base_env,
            recon_env,
            hop=hop,
            duration_seconds=duration,
            dense_max_lag_seconds=dense_cap,
            coarse_max_lag_seconds=coarse_cap,
            step_seconds=float(coarse_step_seconds),
        )
        escalated = should_escalate_coarse_bias(
            coarse_lag_seconds=coarse_lag,
            outside_fraction=outside_frac,
            n_trusted=n_trusted,
            dense_max_lag_seconds=dense_cap,
            edge_saturation_trigger=float(edge_saturation_trigger),
        )
        del base_env, recon_env

    if escalated and abs(coarse_lag) > 1e-4:
        # Constant bias first: bring residual into the dense ±max_lag band.
        bias_times = np.asarray([0.0, duration], dtype=dtype)
        bias_lags = np.asarray([coarse_lag, coarse_lag], dtype=dtype)
        recon_work = apply_lag_knots(recon_work, sample_rate, bias_times, bias_lags)

    times, lags, plan = plan_lag_field(
        base_slice,
        recon_work,
        sample_rate,
        max_lag_seconds=max_lag_seconds,
        window_seconds=window_seconds,
        step_seconds=step_seconds,
        context_window_seconds=context_window_seconds,
        prior_weight=prior_weight,
        smooth_seconds=smooth_seconds,
        confidence_tau=confidence_tau,
        min_pillar_score=min_pillar_score,
        band_low_hz=band_low_hz,
        band_high_hz=band_high_hz,
    )
    plan.coarse_lag_seconds = float(coarse_lag)
    plan.escalated = bool(escalated)
    plan.edge_saturation_fraction = float(outside_frac)
    plan.skipped_notes = list(coarse_notes) + list(plan.skipped_notes)
    if escalated:
        plan.skipped_notes.insert(
            len(coarse_notes),
            f"Coarse bias escalated: applied constant L0={coarse_lag:+.3f}s "
            f"before dense ±{dense_cap:.2f}s residual.",
        )
        # Report total effective lag ≈ coarse + dense residual median.
        plan.global_lag_seconds = float(coarse_lag + plan.global_lag_seconds)
    elif coarse_notes:
        plan.skipped_notes.append("Coarse bias not escalated (gate not met).")

    warped = apply_lag_knots(recon_work, sample_rate, times, lags)
    del times, lags, recon_work, recon_arr

    polish = float(polish_max_lag_seconds)
    if polish > 1e-6:
        # Narrow residual polish: denser steps, shorter windows, same envelopes.
        polish_times, polish_lags, polish_plan = plan_lag_field(
            base_slice,
            warped,
            sample_rate,
            max_lag_seconds=polish,
            window_seconds=min(2.0, float(window_seconds)),
            step_seconds=min(1.0, float(step_seconds)),
            context_window_seconds=min(4.0, float(context_window_seconds)),
            prior_weight=prior_weight,
            smooth_seconds=min(8.0, float(smooth_seconds)),
            confidence_tau=confidence_tau,
            min_pillar_score=max(0.25, float(min_pillar_score) * 0.7),
            band_low_hz=band_low_hz,
            band_high_hz=band_high_hz,
        )
        polished = apply_lag_knots(warped, sample_rate, polish_times, polish_lags)
        _release_warp_buffer(warped)
        warped = polished
        plan.skipped_notes.append(
            f"Polish pass ±{polish:.2f}s: "
            + "; ".join(polish_plan.skipped_notes[:2])
            + f"; polish median={polish_plan.global_lag_seconds:+.3f}s."
        )

    return warped, plan
