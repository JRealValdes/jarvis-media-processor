"""Dense residual lag field: reconstructed donor vs base track 0.

Builds a slowly varying lag ``L(t)`` from band-limited onset envelopes so
cross-language dialogue energy does not dominate. High-confidence steps become
pillars; elsewhere the field interpolates nearby pillars (bounded gap) rather
than a film-wide prior or hard zero islands next to corrected regions.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, filtfilt, find_peaks

from jarvis_media_processor.video.activity import normalize_activity

_WARP_BLOCK = 1_000_000


@dataclass(frozen=True)
class LagKnot:
    """Lag sample on the shared base timeline (dense grid)."""

    time_seconds: float
    lag_seconds: float
    score: float
    improvement: float
    confidence: float = 0.0


@dataclass(frozen=True)
class SharedOnsetLandmark:
    """A clear shared attack used as a lag pillar (FX hit, isolated bang, …)."""

    time_seconds: float
    lag_seconds: float
    score: float
    prominence: float


@dataclass
class FineWarpPlan:
    """Lag-field plan plus diagnostics."""

    knots: list[LagKnot] = field(default_factory=list)
    global_lag_seconds: float = 0.0
    skipped_notes: list[str] = field(default_factory=list)
    landmarks: list[SharedOnsetLandmark] = field(default_factory=list)


def _to_mono(samples: NDArray[np.floating]) -> NDArray[np.float64]:
    arr = np.asarray(samples, dtype=np.float64)
    if arr.ndim == 2:
        return arr.mean(axis=0)
    return arr.reshape(-1)


def loudness_normalize(samples: NDArray[np.floating], *, eps: float = 1e-8) -> NDArray[np.float64]:
    """Peak-RMS normalize a mono clip for fairer cross-track comparison."""
    mono = _to_mono(samples)
    rms = float(np.sqrt(np.mean(np.square(mono))))
    if rms < eps:
        return mono
    return mono * (0.1 / rms)


def bandpass_filter(
    samples: NDArray[np.floating],
    sample_rate: int,
    *,
    low_hz: float = 300.0,
    high_hz: float = 6000.0,
    order: int = 2,
) -> NDArray[np.float64]:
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
    return np.asarray(filtfilt(b, a, mono), dtype=np.float64)


def onset_envelope(
    samples: NDArray[np.floating],
    sample_rate: int,
    *,
    hop_seconds: float = 0.01,
    frame_seconds: float = 0.04,
) -> tuple[NDArray[np.float64], float]:
    """Half-wave-rectified log-energy flux (onset strength) of a mono signal."""
    mono = _to_mono(samples)
    if mono.size == 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float64), hop_seconds
    hop = max(1, int(round(sample_rate * hop_seconds)))
    frame = max(hop, int(round(sample_rate * frame_seconds)))
    if mono.size < frame:
        rms = float(np.sqrt(np.mean(np.square(mono))))
        return np.asarray([rms], dtype=np.float64), hop / sample_rate

    window = np.hanning(frame)
    n_hops = 1 + (mono.size - frame) // hop
    energy = np.empty(n_hops, dtype=np.float64)
    for i in range(n_hops):
        start = i * hop
        frame_samples = mono[start : start + frame] * window
        energy[i] = float(np.mean(np.square(frame_samples)))
    log_e = np.log1p(energy * 1e4)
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
) -> tuple[NDArray[np.float64], float]:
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


def _env_window_slice(
    env: NDArray[np.floating],
    *,
    hop: float,
    center_seconds: float,
    window_seconds: float,
) -> tuple[NDArray[np.float64], float]:
    """Return ``(window_samples, window_start_seconds)`` for an envelope slice."""
    if hop <= 0 or window_seconds <= 0:
        return np.zeros(0, dtype=np.float64), 0.0
    half = 0.5 * window_seconds
    t0 = center_seconds - half
    b0 = int(round(t0 / hop))
    b1 = int(round((center_seconds + half) / hop)) + 1
    if b0 < 0 or b1 > int(env.size) or b1 - b0 < 4:
        return np.zeros(0, dtype=np.float64), 0.0
    return np.asarray(env[b0:b1], dtype=np.float64), float(b0 * hop)


def onset_peak_lag_hint(
    base_env: NDArray[np.floating],
    recon_env: NDArray[np.floating],
    *,
    hop: float,
    center_seconds: float,
    window_seconds: float,
    max_lag_seconds: float,
    min_peaks: int = 2,
) -> tuple[float | None, int]:
    """Soft magnet: median lag from matched onset peaks inside one window.

    Returns ``(lag_or_None, n_matches)``. Does **not** hard-snap dialogue
    landmarks; callers blend this hint with envelope correlation.
    """
    if hop <= 0 or max_lag_seconds <= 0:
        return None, 0
    base_w, base_t0 = _env_window_slice(
        base_env,
        hop=hop,
        center_seconds=center_seconds,
        window_seconds=window_seconds,
    )
    recon_w, recon_t0 = _env_window_slice(
        recon_env,
        hop=hop,
        center_seconds=center_seconds,
        window_seconds=window_seconds,
    )
    if base_w.size < 8 or recon_w.size < 8:
        return None, 0

    def _peaks(x: NDArray[np.float64]) -> NDArray[np.int64]:
        peak = float(np.max(x)) if x.size else 0.0
        if peak <= 1e-12:
            return np.zeros(0, dtype=np.int64)
        # Prefer sharp attacks; keep spacing so one transient is not many peaks.
        min_dist = max(1, int(round(0.05 / hop)))
        idx, _ = find_peaks(x, height=0.25 * peak, distance=min_dist)
        return np.asarray(idx, dtype=np.int64)

    b_peaks = _peaks(base_w)
    r_peaks = _peaks(recon_w)
    if b_peaks.size == 0 or r_peaks.size == 0:
        return None, 0

    b_times = base_t0 + b_peaks.astype(np.float64) * hop
    r_times = recon_t0 + r_peaks.astype(np.float64) * hop
    lags: list[float] = []
    used: set[int] = set()
    for bt in b_times:
        best_j = -1
        best_abs = float(max_lag_seconds) + 1.0
        for j, rt in enumerate(r_times):
            if j in used:
                continue
            d = float(rt - bt)
            ad = abs(d)
            if ad <= max_lag_seconds and ad < best_abs:
                best_abs = ad
                best_j = j
        if best_j >= 0:
            used.add(best_j)
            lags.append(float(r_times[best_j] - bt))

    if len(lags) < int(min_peaks):
        return None, len(lags)
    return float(np.median(np.asarray(lags, dtype=np.float64))), len(lags)


def blend_lag_with_onset_peaks(
    corr_lag: float,
    *,
    peak_lag: float | None,
    n_matches: int,
    peak_weight: float,
    min_peaks: int = 2,
) -> float:
    """Pull correlation lag toward matched onset peaks (bounded soft magnet)."""
    w = float(peak_weight)
    if (
        peak_lag is None
        or w <= 0.0
        or int(n_matches) < int(min_peaks)
    ):
        return float(corr_lag)
    # More matches → slightly stronger pull, capped by peak_weight.
    strength = min(w, w * (0.5 + 0.25 * float(n_matches)))
    # Prefer the peak magnet more when correlation chased a much larger lag
    # than shared attacks suggest (typical cross-language false lock).
    if abs(float(corr_lag)) > abs(float(peak_lag)) + 0.08:
        strength = min(1.0, strength + 0.25)
    # Dialogue-polish band: small peak lags get a firmer pull.
    if abs(float(peak_lag)) <= 0.25:
        strength = min(1.0, strength + 0.15)
    strength = min(max(strength, 0.0), 1.0)
    return float((1.0 - strength) * corr_lag + strength * float(peak_lag))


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


def _interval_blocks_bridge(
    t_a: float,
    t_b: float,
    break_intervals: list[tuple[float, float]] | None,
) -> bool:
    """True when any structural break overlaps the open interval (t_a, t_b)."""
    if not break_intervals:
        return False
    lo = min(float(t_a), float(t_b))
    hi = max(float(t_a), float(t_b))
    for b0, b1 in break_intervals:
        s = float(b0)
        e = float(b1)
        if e <= s:
            continue
        # Touching at an endpoint is OK; overlapping the open span is not.
        if s < hi and e > lo and not (e <= lo + 1e-9 or s >= hi - 1e-9):
            # Require a positive-length overlap with the interior.
            overlap = min(e, hi) - max(s, lo)
            if overlap > 1e-6:
                return True
    return False


def interpolate_from_pillars(
    times: NDArray[np.floating],
    lags: NDArray[np.floating],
    pillars: NDArray[np.bool_],
    *,
    fallback_lag: float = 0.0,
    max_gap_seconds: float | None = None,
    extrapolate_seconds: float | None = None,
    break_intervals: list[tuple[float, float]] | None = None,
) -> NDArray[np.float64]:
    """Dense field = interpolate pillar lags; identity fallback outside pillars.

    When ``max_gap_seconds`` is set, gaps larger than that between neighboring
    pillars do not bridge. Structural ``break_intervals`` (missing-base / surplus
    seams on the base timeline) also forbid bridging. Beyond the first/last
    pillar, ``extrapolate_seconds`` holds lag with inertia (default: half gap).
    """
    t = np.asarray(times, dtype=np.float64)
    lag = np.asarray(lags, dtype=np.float64)
    mask = np.asarray(pillars, dtype=bool)
    if not np.any(mask):
        return np.full(t.shape, float(fallback_lag), dtype=np.float64)

    if max_gap_seconds is None or float(max_gap_seconds) <= 0:
        if not break_intervals:
            return np.interp(t, t[mask], lag[mask]).astype(np.float64)
        # Still need break-aware bridging even without a max gap.
        max_gap = float(np.inf)
    else:
        max_gap = float(max_gap_seconds)

    hold = (
        float(extrapolate_seconds)
        if extrapolate_seconds is not None and float(extrapolate_seconds) > 0
        else 0.5 * (max_gap if np.isfinite(max_gap) else 90.0)
    )
    pillar_t = t[mask]
    pillar_lag = lag[mask]
    out = np.full(t.shape, float(fallback_lag), dtype=np.float64)
    n_p = int(pillar_t.size)

    # Inertia: hold first/last pillar lag for a bounded outward span.
    out[(t < float(pillar_t[0])) & (t >= float(pillar_t[0]) - hold)] = float(
        pillar_lag[0]
    )
    out[(t > float(pillar_t[-1])) & (t <= float(pillar_t[-1]) + hold)] = float(
        pillar_lag[-1]
    )

    if n_p == 1:
        out[np.abs(t - float(pillar_t[0])) <= hold] = float(pillar_lag[0])
        return out

    for i in range(n_p - 1):
        t_a = float(pillar_t[i])
        t_b = float(pillar_t[i + 1])
        la = float(pillar_lag[i])
        lb = float(pillar_lag[i + 1])
        gap = t_b - t_a
        blocked = _interval_blocks_bridge(t_a, t_b, break_intervals)
        if gap <= max_gap + 1e-9 and not blocked:
            sel = (t >= t_a) & (t <= t_b)
            if np.any(sel):
                out[sel] = np.interp(t[sel], [t_a, t_b], [la, lb])
        else:
            # Large or structural gap: local hold only (inertia), no bridge.
            out[(t >= t_a) & (t <= min(t_a + hold, t_b))] = la
            out[(t <= t_b) & (t >= max(t_b - hold, t_a))] = lb
    return out


def find_clear_shared_landmarks(
    base_env: NDArray[np.floating],
    recon_env: NDArray[np.floating],
    *,
    hop: float,
    max_lag_seconds: float,
    min_prominence_ratio: float = 0.35,
    min_peak_distance_seconds: float = 2.5,
    max_landmarks: int = 200,
    min_landmark_score: float = 0.28,
    min_score_improvement: float = 0.04,
) -> list[SharedOnsetLandmark]:
    """Detect clear coincident attacks (explosions, isolated hits, …).

    Landmarks require a prominent base onset with a unique recon partner inside
    ``±max_lag`` (mutual nearest), must beat lag=0 by a margin, and must not
    sit on the search edge. This is the primary “magnet” — not a 1:1 dialogue
    landmark snap.
    """
    if hop <= 0 or max_lag_seconds <= 0:
        return []
    base = np.asarray(base_env, dtype=np.float64)
    recon = np.asarray(recon_env, dtype=np.float64)
    if base.size < 8 or recon.size < 8:
        return []

    peak_b = float(np.max(base))
    peak_r = float(np.max(recon))
    if peak_b <= 1e-12 or peak_r <= 1e-12:
        return []

    min_dist = max(1, int(round(float(min_peak_distance_seconds) / hop)))
    b_idx, b_prop = find_peaks(
        base,
        height=float(min_prominence_ratio) * peak_b,
        distance=min_dist,
        prominence=float(min_prominence_ratio) * 0.5 * peak_b,
    )
    r_idx, r_prop = find_peaks(
        recon,
        height=float(min_prominence_ratio) * peak_r,
        distance=min_dist,
        prominence=float(min_prominence_ratio) * 0.5 * peak_r,
    )
    if b_idx.size == 0 or r_idx.size == 0:
        return []

    b_times = b_idx.astype(np.float64) * hop
    r_times = r_idx.astype(np.float64) * hop
    b_prom = np.asarray(b_prop["prominences"], dtype=np.float64)
    edge = float(max_lag_seconds) * 0.85
    # Local refine stays near the peak match (do not re-open full ±max search).
    refine_radius = min(0.12, 0.25 * float(max_lag_seconds))
    refine_hops = max(1, int(round(refine_radius / hop)))

    # Mutual nearest match within ±max_lag.
    landmarks: list[SharedOnsetLandmark] = []
    used_r: set[int] = set()
    order = np.argsort(-b_prom)  # strongest base attacks first
    for bi in order:
        bt = float(b_times[int(bi)])
        best_j = -1
        best_abs = float(max_lag_seconds) + 1.0
        for j, rt in enumerate(r_times):
            if j in used_r:
                continue
            d = float(rt - bt)
            ad = abs(d)
            if ad <= max_lag_seconds and ad < best_abs:
                best_abs = ad
                best_j = j
        if best_j < 0:
            continue
        # Mutual: recon peak's nearest base peak should be this one.
        rt = float(r_times[best_j])
        back_i = int(np.argmin(np.abs(b_times - rt)))
        if abs(float(b_times[back_i]) - bt) > max(hop * 2.0, 0.05):
            continue
        lag = rt - bt
        if abs(lag) >= edge:
            continue
        zero_sc = _window_corr(
            base,
            recon,
            hop=hop,
            center_seconds=bt,
            lag_seconds=0.0,
            window_seconds=1.5,
        )
        refined = lag
        best_sc = _window_corr(
            base,
            recon,
            hop=hop,
            center_seconds=bt,
            lag_seconds=lag,
            window_seconds=1.5,
        )
        for dh in range(-refine_hops, refine_hops + 1):
            cand = lag + dh * hop
            if abs(cand) >= edge:
                continue
            sc = _window_corr(
                base,
                recon,
                hop=hop,
                center_seconds=bt,
                lag_seconds=cand,
                window_seconds=1.5,
            )
            if sc > best_sc:
                best_sc = sc
                refined = cand
        if abs(refined) >= edge:
            continue
        if best_sc < float(min_landmark_score):
            continue
        if best_sc - float(zero_sc) < float(min_score_improvement):
            continue
        used_r.add(best_j)
        landmarks.append(
            SharedOnsetLandmark(
                time_seconds=bt,
                lag_seconds=float(refined),
                score=float(best_sc),
                prominence=float(b_prom[int(bi)]),
            )
        )
        if len(landmarks) >= int(max_landmarks):
            break

    landmarks.sort(key=lambda lm: lm.time_seconds)
    return landmarks


def filter_landmarks_by_local_consensus(
    landmarks: list[SharedOnsetLandmark],
    *,
    window_seconds: float = 90.0,
    max_deviation_seconds: float = 0.22,
    min_neighbors: int = 2,
) -> list[SharedOnsetLandmark]:
    """Drop isolated landmark lags that disagree with nearby landmarks.

    Cross-language peak pairing still produces occasional ±0.6–0.9 s false
    locks. A clear shared-FX chain should be locally coherent; outliers are
    not used as pillars.
    """
    if not landmarks:
        return []
    if window_seconds <= 0 or max_deviation_seconds <= 0:
        return list(landmarks)

    kept: list[SharedOnsetLandmark] = []
    times = np.asarray([lm.time_seconds for lm in landmarks], dtype=np.float64)
    lags = np.asarray([lm.lag_seconds for lm in landmarks], dtype=np.float64)
    half = float(window_seconds)
    for i, lm in enumerate(landmarks):
        sel = np.abs(times - float(lm.time_seconds)) <= half
        # Exclude self from neighbor count, but include in median for stability.
        n_others = int(np.count_nonzero(sel)) - 1
        if n_others < int(min_neighbors):
            # Sparse region: keep only small polish lags (large isolated locks
            # are the usual false matches).
            if abs(float(lm.lag_seconds)) <= float(max_deviation_seconds):
                kept.append(lm)
            continue
        local_med = float(np.median(lags[sel]))
        if abs(float(lm.lag_seconds) - local_med) <= float(max_deviation_seconds):
            kept.append(lm)
    return kept


def estimate_dense_lag_field(
    base_env: NDArray[np.floating],
    recon_env: NDArray[np.floating],
    *,
    hop: float,
    duration_seconds: float,
    window_seconds: float = 4.0,
    step_seconds: float = 2.0,
    max_lag_seconds: float = 0.45,
    context_window_seconds: float = 10.0,
    prior_weight: float = 0.02,
    smooth_seconds: float = 20.0,
    confidence_tau: float = 0.08,
    min_pillar_score: float = 0.4,
    max_interp_gap_seconds: float = 120.0,
    onset_peak_weight: float = 0.45,
    extrapolate_seconds: float = 45.0,
    landmark_min_prominence: float = 0.35,
    break_intervals: list[tuple[float, float]] | None = None,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    list[LagKnot],
    float,
    list[str],
    list[SharedOnsetLandmark],
]:
    """Dense lag grid from **clear shared onset landmarks**, then interpolate.

    Strategy (general, not title-specific):
    1. Find strong coincident attacks (landmarks) — the real magnet.
    2. Those landmarks are the only pillars (dense window correlation is not).
    3. Interpolate between consecutive landmarks when the gap is bounded and
       no structural break (missing-base / seam) sits between them.
    4. Extrapolate with inertia (hold) beyond landmarks for a bounded span.

    ``onset_peak_weight`` / ``confidence_tau`` / ``min_pillar_score`` remain for
    API compatibility; pillars come from landmarks. Returns
    ``(times, lags, knots, global_lag, notes, landmarks)``.
    """
    del window_seconds, context_window_seconds, prior_weight, smooth_seconds
    del confidence_tau, min_pillar_score, onset_peak_weight  # landmark-first

    notes: list[str] = []
    empty_lm: list[SharedOnsetLandmark] = []
    if hop <= 0 or duration_seconds <= 0 or step_seconds <= 0:
        return (
            np.zeros(0),
            np.zeros(0),
            [],
            0.0,
            ["Invalid envelope timing for lag-field estimation."],
            empty_lm,
        )

    pad = max(1.0, float(max_lag_seconds) + 0.5)
    t0 = pad
    t1 = duration_seconds - pad
    if t1 <= t0:
        return (
            np.zeros(0),
            np.zeros(0),
            [],
            0.0,
            ["Timeline too short for fine-warp."],
            empty_lm,
        )

    centers = np.arange(t0, t1 + 0.5 * step_seconds, step_seconds, dtype=np.float64)
    raw_landmarks = find_clear_shared_landmarks(
        base_env,
        recon_env,
        hop=hop,
        max_lag_seconds=max_lag_seconds,
        min_prominence_ratio=landmark_min_prominence,
    )
    landmarks = filter_landmarks_by_local_consensus(raw_landmarks)
    notes.append(
        f"Clear shared onset landmarks={len(raw_landmarks)} "
        f"(prominence≥{float(landmark_min_prominence):.2f}); "
        f"after local consensus={len(landmarks)}."
    )

    pillars = np.zeros(centers.size, dtype=bool)
    pillar_lags = np.zeros(centers.size, dtype=np.float64)
    conf = np.zeros(centers.size, dtype=np.float64)
    scores = np.zeros(centers.size, dtype=np.float64)
    improves = np.zeros(centers.size, dtype=np.float64)

    # Snap each landmark onto the nearest dense knot as a pillar.
    for lm in landmarks:
        idx = int(np.argmin(np.abs(centers - lm.time_seconds)))
        # Prefer the stronger landmark if two snap to the same knot.
        if pillars[idx] and conf[idx] >= float(lm.score) * float(lm.prominence):
            continue
        pillars[idx] = True
        pillar_lags[idx] = float(lm.lag_seconds)
        scores[idx] = float(lm.score)
        conf[idx] = float(max(lm.score, 0.0) * max(lm.prominence, 0.0))
        improves[idx] = float(lm.score)

    n_pillars = int(np.count_nonzero(pillars))
    if n_pillars:
        global_lag = float(np.median(pillar_lags[pillars]))
    else:
        global_lag = 0.0
    notes.append(
        f"Lag pillars={n_pillars}/{centers.size} (landmark-sourced); "
        f"median pillar lag={global_lag:+.3f}s."
    )
    if break_intervals:
        notes.append(
            f"Structural break intervals respected: {len(break_intervals)} "
            "(no interp across missing-base / seams)."
        )

    blended = interpolate_from_pillars(
        centers,
        pillar_lags,
        pillars,
        fallback_lag=0.0,
        max_gap_seconds=max_interp_gap_seconds,
        extrapolate_seconds=extrapolate_seconds,
        break_intervals=break_intervals,
    )
    notes.append(
        "Interpolate between clear landmarks within "
        f"{float(max_interp_gap_seconds):.0f}s when no structural break; "
        f"extrapolate/hold up to {float(extrapolate_seconds):.0f}s (inertia)."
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
    return centers, blended, knots, float(global_lag), notes, landmarks


def lag_curve_from_dense(
    times: NDArray[np.floating],
    lags: NDArray[np.floating],
    *,
    duration_seconds: float,
    sample_rate: int,
) -> NDArray[np.float64]:
    """Interpolate a dense step grid onto every audio sample (no zero gaps)."""
    n = max(1, int(round(duration_seconds * sample_rate)))
    if times.size == 0:
        return np.zeros(n, dtype=np.float64)
    sample_t = np.arange(n, dtype=np.float64) / float(sample_rate)
    # Hold endpoints outside the estimated range.
    return np.interp(
        sample_t,
        np.asarray(times, dtype=np.float64),
        np.asarray(lags, dtype=np.float64),
        left=float(lags[0]),
        right=float(lags[-1]),
    )


def apply_lag_curve(
    recon_samples: NDArray[np.floating],
    sample_rate: int,
    lag_curve: NDArray[np.floating],
) -> NDArray[np.floating]:
    """Resample reconstructed audio with ``out[t] = recon[t + L(t)]``."""
    recon = np.asarray(recon_samples, dtype=np.float64)
    mono = recon.ndim == 1
    recon_2d = recon[np.newaxis, :] if mono else recon
    channels, n = int(recon_2d.shape[0]), int(recon_2d.shape[-1])
    if lag_curve.size != n:
        curve = np.zeros(n, dtype=np.float64)
        m = min(n, int(lag_curve.size))
        curve[:m] = np.asarray(lag_curve[:m], dtype=np.float64)
    else:
        curve = np.asarray(lag_curve, dtype=np.float64)

    if float(np.max(np.abs(curve))) < 1e-9:
        return np.asarray(recon_samples)

    out = np.empty((channels, n), dtype=np.float64)
    sample_t = np.arange(n, dtype=np.float64) / float(sample_rate)
    src_index = np.clip((sample_t + curve) * sample_rate, 0.0, float(n - 1))

    for start in range(0, n, _WARP_BLOCK):
        end = min(n, start + _WARP_BLOCK)
        pos = src_index[start:end]
        i0 = np.floor(pos).astype(np.int64)
        i1 = np.minimum(i0 + 1, n - 1)
        frac = pos - i0.astype(np.float64)
        for c in range(channels):
            out[c, start:end] = recon_2d[c, i0] * (1.0 - frac) + recon_2d[c, i1] * frac

    if mono:
        return out[0]
    return out


def plan_lag_field(
    base_samples: NDArray[np.floating],
    recon_samples: NDArray[np.floating],
    sample_rate: int,
    *,
    max_lag_seconds: float = 0.45,
    window_seconds: float = 4.0,
    step_seconds: float = 2.0,
    context_window_seconds: float = 10.0,
    prior_weight: float = 0.02,
    smooth_seconds: float = 20.0,
    confidence_tau: float = 0.08,
    min_pillar_score: float = 0.4,
    max_interp_gap_seconds: float = 120.0,
    onset_peak_weight: float = 0.45,
    extrapolate_seconds: float = 45.0,
    landmark_min_prominence: float = 0.35,
    break_intervals: list[tuple[float, float]] | None = None,
    hop_seconds: float = 0.01,
    frame_seconds: float = 0.04,
    band_low_hz: float = 300.0,
    band_high_hz: float = 6000.0,
) -> tuple[NDArray[np.float64], FineWarpPlan]:
    """Estimate a dense lag curve from clear shared onset landmarks."""
    base_mono = _to_mono(base_samples)
    recon_arr = np.asarray(recon_samples, dtype=np.float64)
    recon_mono = _to_mono(recon_arr)
    n = min(base_mono.size, recon_mono.size)
    base_mono = base_mono[:n]
    recon_mono = recon_mono[:n]
    duration = float(n / sample_rate) if sample_rate else 0.0

    base_env, hop = comparable_onset_envelope(
        base_mono,
        sample_rate,
        hop_seconds=hop_seconds,
        frame_seconds=frame_seconds,
        low_hz=band_low_hz,
        high_hz=band_high_hz,
    )
    recon_env, _ = comparable_onset_envelope(
        recon_mono,
        sample_rate,
        hop_seconds=hop_seconds,
        frame_seconds=frame_seconds,
        low_hz=band_low_hz,
        high_hz=band_high_hz,
    )
    hop = float(hop) if hop > 0 else hop_seconds

    times, lags, knots, global_lag, notes, landmarks = estimate_dense_lag_field(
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
        max_interp_gap_seconds=max_interp_gap_seconds,
        onset_peak_weight=onset_peak_weight,
        extrapolate_seconds=extrapolate_seconds,
        landmark_min_prominence=landmark_min_prominence,
        break_intervals=break_intervals,
    )
    plan = FineWarpPlan(
        knots=knots,
        global_lag_seconds=global_lag,
        skipped_notes=notes,
        landmarks=landmarks,
    )
    curve = lag_curve_from_dense(
        times,
        lags,
        duration_seconds=duration,
        sample_rate=sample_rate,
    )
    return curve, plan


def plan_and_apply_fine_warp(
    base_samples: NDArray[np.floating],
    recon_samples: NDArray[np.floating],
    sample_rate: int,
    *,
    max_lag_seconds: float = 0.45,
    window_seconds: float = 4.0,
    step_seconds: float = 2.0,
    context_window_seconds: float = 10.0,
    prior_weight: float = 0.02,
    smooth_seconds: float = 20.0,
    confidence_tau: float = 0.08,
    min_pillar_score: float = 0.4,
    max_interp_gap_seconds: float = 120.0,
    onset_peak_weight: float = 0.45,
    extrapolate_seconds: float = 45.0,
    landmark_min_prominence: float = 0.35,
    break_intervals: list[tuple[float, float]] | None = None,
    band_low_hz: float = 300.0,
    band_high_hz: float = 6000.0,
) -> tuple[NDArray[np.floating], FineWarpPlan]:
    """Build a landmark-based lag field and apply it to reconstructed audio."""
    recon_arr = np.asarray(recon_samples, dtype=np.float64)
    base_mono = _to_mono(base_samples)
    n = min(
        base_mono.size,
        recon_arr.shape[-1] if recon_arr.ndim >= 1 else 0,
    )
    if recon_arr.ndim == 2:
        recon_work = recon_arr[:, :n]
    else:
        recon_work = recon_arr[:n]

    curve, plan = plan_lag_field(
        base_mono[:n],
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
        max_interp_gap_seconds=max_interp_gap_seconds,
        onset_peak_weight=onset_peak_weight,
        extrapolate_seconds=extrapolate_seconds,
        landmark_min_prominence=landmark_min_prominence,
        break_intervals=break_intervals,
        band_low_hz=band_low_hz,
        band_high_hz=band_high_hz,
    )
    warped = apply_lag_curve(recon_work, sample_rate, curve)
    return warped, plan
