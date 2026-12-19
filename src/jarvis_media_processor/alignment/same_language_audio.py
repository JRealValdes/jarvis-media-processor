"""Same-language audio evidence constrained to a global speed/offset prior.

Unconstrained Cartesian landmark products often lock onto wrong monotonic
chains when music/ambience repeats. RMS argmax along the diagonal can also
overshoot perceptual onsets. This module builds pairs near
``donor ≈ speed * base + offset`` and prefers onset-flux correlation with a
continuity penalty and simple uncertainty gates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from jarvis_media_processor.alignment.evidence import TimePair
from jarvis_media_processor.alignment.models import (
    AlignmentDocument,
    AlignmentSegment,
    SyncStrategyLevel,
    TimelineInterval,
)
from jarvis_media_processor.audio.models import AcousticLandmark, AudioAnalysisArtifact


@dataclass(frozen=True)
class SpeedOffsetPrior:
    """Global affine prior ``donor ≈ speed * base + offset``."""

    speed: float
    offset_seconds: float
    method: str


@dataclass(frozen=True)
class OnsetResidualSample:
    """One local residual measurement along the prior diagonal."""

    base_time: float
    donor_time: float
    residual_seconds: float
    score: float
    second_score: float
    uncertain: bool


def estimate_speed_offset_prior(
    *,
    base_duration: float | None,
    donor_duration: float | None,
    seed_speeds: tuple[float, ...] = (1.0, 0.96, 1.04, 0.92, 1.08),
) -> SpeedOffsetPrior:
    """Cheap global prior from duration ratio (fallback speed=1, offset=0)."""
    if (
        base_duration is not None
        and donor_duration is not None
        and base_duration > 1.0
        and donor_duration > 1.0
    ):
        ratio = float(donor_duration / base_duration)
        # Snap to nearest seed when close (PAL/film family); else use raw ratio.
        nearest = min(seed_speeds, key=lambda s: abs(s - ratio))
        if abs(nearest - ratio) <= 0.02:
            speed = float(nearest)
        elif 0.85 <= ratio <= 1.2:
            speed = ratio
        else:
            speed = 1.0
        # Prefer covering from t≈0: offset≈0 when durations compatible.
        offset = 0.0
        # If donor is shorter than speed*base, keep offset 0 (missing tail).
        return SpeedOffsetPrior(speed=speed, offset_seconds=offset, method="duration_ratio")
    return SpeedOffsetPrior(speed=1.0, offset_seconds=0.0, method="identity")


def refine_prior_from_landmark_votes(
    base: list[AcousticLandmark],
    donor: list[AcousticLandmark],
    prior: SpeedOffsetPrior,
    *,
    window_seconds: float = 12.0,
    max_landmarks: int = 80,
) -> SpeedOffsetPrior:
    """Refine offset (and lightly speed) using nearest-neighbor landmark votes."""
    if not base or not donor:
        return prior
    base_sorted = sorted(base, key=lambda lm: lm.strength, reverse=True)[:max_landmarks]
    donor_times = np.asarray([lm.time_seconds for lm in donor], dtype=np.float64)
    residuals: list[float] = []
    weights: list[float] = []
    for b in base_sorted:
        predicted = prior.speed * b.time_seconds + prior.offset_seconds
        idx = int(np.argmin(np.abs(donor_times - predicted)))
        d_t = float(donor_times[idx])
        if abs(d_t - predicted) > window_seconds:
            continue
        # residual in offset space at fixed speed: d - speed*b
        residuals.append(d_t - prior.speed * b.time_seconds)
        weights.append(float(max(b.strength, 1e-6)))
    if len(residuals) < 3:
        return prior
    res = np.asarray(residuals, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    offset = float(np.average(res, weights=w))
    return SpeedOffsetPrior(
        speed=prior.speed,
        offset_seconds=offset,
        method=f"{prior.method}+landmark_offset",
    )


def constrained_landmark_time_pairs(
    base: list[AcousticLandmark],
    donor: list[AcousticLandmark],
    prior: SpeedOffsetPrior,
    *,
    window_seconds: float = 12.0,
    max_base_landmarks: int = 80,
    max_donor_per_base: int = 3,
) -> list[TimePair]:
    """Pair base landmarks only to donor landmarks near the prior diagonal."""
    if not base or not donor:
        return []
    base_sorted = sorted(base, key=lambda lm: lm.strength, reverse=True)[
        :max_base_landmarks
    ]
    donor_sorted = sorted(donor, key=lambda lm: lm.time_seconds)
    donor_times = np.asarray([lm.time_seconds for lm in donor_sorted], dtype=np.float64)
    pairs: list[TimePair] = []
    for b in base_sorted:
        predicted = prior.speed * b.time_seconds + prior.offset_seconds
        # Candidates within window
        deltas = np.abs(donor_times - predicted)
        order = np.argsort(deltas)
        added = 0
        for j in order:
            delta = float(deltas[j])
            if delta > window_seconds:
                break
            d = donor_sorted[int(j)]
            # Closer to prior → higher weight
            proximity = max(0.0, 1.0 - delta / max(window_seconds, 1e-6))
            weight = float(min(b.strength, d.strength)) * (0.25 + 0.75 * proximity)
            pairs.append(
                TimePair(
                    base_time=b.time_seconds,
                    donor_time=d.time_seconds,
                    weight=max(weight, 1e-6),
                    source="audio_landmark_constrained",
                )
            )
            added += 1
            if added >= max_donor_per_base:
                break
    return pairs


def onset_flux_from_energy_envelope(
    energy: list[float] | NDArray[np.floating],
) -> NDArray[np.float64]:
    """Half-wave-rectified log-energy flux from a stored RMS envelope."""
    env = np.asarray(energy, dtype=np.float64)
    if env.size == 0:
        return env
    # Energy artifacts are often already peak-normalized; keep positive.
    env = np.maximum(env, 0.0)
    log_e = np.log1p(env * 1e4)
    flux = np.diff(log_e, prepend=log_e[0])
    return np.maximum(flux, 0.0)


def _normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
    y = x - float(np.mean(x))
    norm = float(np.linalg.norm(y))
    if norm < 1e-12:
        return y
    return y / norm


def _window_score(
    base_onset: NDArray[np.float64],
    donor_onset: NDArray[np.float64],
    *,
    hop: float,
    base_center: float,
    donor_center: float,
    window_seconds: float,
) -> float:
    if hop <= 0 or window_seconds <= 0:
        return 0.0
    half = 0.5 * window_seconds
    b0 = int(round((base_center - half) / hop))
    b1 = int(round((base_center + half) / hop)) + 1
    d0 = int(round((donor_center - half) / hop))
    d1 = d0 + (b1 - b0)
    if b0 < 0 or b1 > base_onset.size or d0 < 0 or d1 > donor_onset.size:
        return 0.0
    if b1 - b0 < 8:
        return 0.0
    a = _normalize(base_onset[b0:b1])
    b = _normalize(donor_onset[d0:d1])
    if a.size != b.size:
        return 0.0
    return float(np.dot(a, b))


def constrained_onset_residual_pairs(
    base_audio: AudioAnalysisArtifact,
    donor_audio: AudioAnalysisArtifact,
    prior: SpeedOffsetPrior,
    *,
    window_seconds: float = 20.0,
    step_seconds: float = 10.0,
    search_seconds: float = 10.0,
    continuity_penalty_per_second: float = 0.04,
    min_score: float = 0.25,
    max_second_peak_ratio: float = 0.92,
) -> tuple[list[TimePair], list[OnsetResidualSample], list[str]]:
    """Dense onset-flux pairs along the prior with continuity + uncertainty.

    Returns ``(pairs, samples, notes)``. Uncertain samples are omitted from
    ``pairs`` (soft) but still listed in ``samples`` for diagnostics.
    """
    notes: list[str] = []
    hop = float(base_audio.energy_hop_seconds or donor_audio.energy_hop_seconds or 0.01)
    if hop <= 0:
        hop = 0.01
    if not base_audio.energy_envelope or not donor_audio.energy_envelope:
        notes.append("Same-language onset residual skipped: missing energy envelopes.")
        return [], [], notes

    base_onset = onset_flux_from_energy_envelope(base_audio.energy_envelope)
    donor_onset = onset_flux_from_energy_envelope(donor_audio.energy_envelope)
    base_dur = float(base_audio.duration_seconds)
    donor_dur = float(donor_audio.duration_seconds)

    samples: list[OnsetResidualSample] = []
    pairs: list[TimePair] = []
    prev_residual: float | None = None

    half_w = 0.5 * window_seconds
    grid: list[float] = []
    t = half_w
    while t < base_dur - half_w:
        grid.append(float(t))
        t += step_seconds
    # Also probe near base landmarks so sparse events are not missed by the grid phase.
    for lm in base_audio.landmarks:
        bt = float(lm.time_seconds)
        if half_w <= bt <= base_dur - half_w:
            grid.append(bt)
    # Deduplicate nearby probes (landmarks may land on the grid).
    grid = sorted(set(round(x, 3) for x in grid))

    for t in grid:
        predicted = prior.speed * t + prior.offset_seconds
        if predicted < half_w or predicted > donor_dur - half_w:
            continue
        # Search residual r where donor_center = predicted + r
        search_hops = max(1, int(round(search_seconds / hop)))
        scored: list[tuple[float, float]] = []  # (score, residual)
        for h in range(-search_hops, search_hops + 1):
            residual = h * hop
            donor_center = predicted + residual
            score = _window_score(
                base_onset,
                donor_onset,
                hop=hop,
                base_center=t,
                donor_center=donor_center,
                window_seconds=window_seconds,
            )
            if prev_residual is not None:
                score -= continuity_penalty_per_second * abs(residual - prev_residual)
            scored.append((score, residual))
        scored.sort(key=lambda item: item[0], reverse=True)
        best_score, best_residual = scored[0]
        # Second peak must be a distinct lag (not an adjacent hop twin); otherwise
        # dense search always looks multi-modal and nothing is accepted.
        peak_sep = max(0.25, 4.0 * hop)
        second_score = -1.0
        for score, residual in scored[1:]:
            if abs(residual - best_residual) >= peak_sep:
                second_score = float(score)
                break
        uncertain = (
            best_score < min_score
            or (
                second_score > 0
                and best_score > 0
                and (second_score / max(best_score, 1e-9)) >= max_second_peak_ratio
            )
        )
        donor_time = predicted + best_residual
        sample = OnsetResidualSample(
            base_time=float(t),
            donor_time=float(donor_time),
            residual_seconds=float(best_residual),
            score=float(best_score),
            second_score=float(second_score),
            uncertain=bool(uncertain),
        )
        samples.append(sample)
        if not uncertain:
            # Weight by score; mild downweight when residual is large
            weight = max(best_score, 1e-6) * max(
                0.2, 1.0 - abs(best_residual) / max(search_seconds, 1e-6)
            )
            pairs.append(
                TimePair(
                    base_time=float(t),
                    donor_time=float(donor_time),
                    weight=float(weight),
                    source="audio_onset_constrained",
                )
            )
            prev_residual = float(best_residual)
        # If uncertain, do not update continuity anchor (avoid locking onto noise)

    n_ok = sum(1 for s in samples if not s.uncertain)
    notes.append(
        "Same-language onset residual: "
        f"samples={len(samples)} accepted={n_ok} "
        f"prior_speed={prior.speed:.5f} prior_offset={prior.offset_seconds:.3f}."
    )
    return pairs, samples, notes


def resample_onset_envelope_to_base(
    donor_onset: NDArray[np.float64],
    *,
    hop: float,
    speed: float,
    offset_seconds: float,
    base_length: int,
) -> NDArray[np.float64]:
    """Sample donor onset flux onto the base timeline under an affine map."""
    if hop <= 0 or base_length <= 0 or donor_onset.size == 0:
        return np.zeros(max(base_length, 0), dtype=np.float64)
    base_t = np.arange(base_length, dtype=np.float64) * hop
    donor_t = speed * base_t + offset_seconds
    donor_idx = donor_t / hop
    # Linear sample; out-of-range → 0 (silence / missing).
    return np.interp(
        donor_idx,
        np.arange(donor_onset.size, dtype=np.float64),
        donor_onset,
        left=0.0,
        right=0.0,
    ).astype(np.float64)


def estimate_coarse_base_lag_for_affine(
    base_audio: AudioAnalysisArtifact,
    donor_audio: AudioAnalysisArtifact,
    *,
    speed: float,
    offset_seconds: float,
    dense_max_lag_seconds: float = 1.0,
    coarse_max_lag_seconds: float = 3.0,
    step_seconds: float = 30.0,
) -> tuple[float, list[str]]:
    """Sparse coarse lag of base vs donor warped by ``donor≈speed*base+offset``.

    Lag uses the fine-warp convention ``out[t] = recon[t + L]`` (positive L
    advances late reconstructed audio). Returns ``(lag, notes)``; lag is 0 when
    envelopes are missing or the probe finds nothing trustworthy.
    """
    from jarvis_media_processor.reconstruct.fine_warp import (
        probe_coarse_constant_lag,
        should_escalate_coarse_bias,
    )

    notes: list[str] = []
    hop = float(base_audio.energy_hop_seconds or donor_audio.energy_hop_seconds or 0.01)
    if hop <= 0:
        hop = 0.01
    if not base_audio.energy_envelope or not donor_audio.energy_envelope:
        notes.append("Same-language coarse lag skipped: missing energy envelopes.")
        return 0.0, notes

    base_onset = onset_flux_from_energy_envelope(base_audio.energy_envelope)
    donor_onset = onset_flux_from_energy_envelope(donor_audio.energy_envelope)
    warped = resample_onset_envelope_to_base(
        donor_onset,
        hop=hop,
        speed=speed,
        offset_seconds=offset_seconds,
        base_length=base_onset.size,
    )
    duration = float(base_onset.size * hop)
    lag, outside_frac, n_trusted, probe_notes = probe_coarse_constant_lag(
        base_onset,
        warped,
        hop=hop,
        duration_seconds=duration,
        dense_max_lag_seconds=dense_max_lag_seconds,
        coarse_max_lag_seconds=coarse_max_lag_seconds,
        step_seconds=step_seconds,
        min_score=0.12,
    )
    notes.extend(probe_notes)
    escalate = should_escalate_coarse_bias(
        coarse_lag_seconds=lag,
        outside_fraction=outside_frac,
        n_trusted=n_trusted,
        dense_max_lag_seconds=dense_max_lag_seconds,
    )
    if not escalate or abs(lag) < 1e-3:
        notes.append(
            "Same-language coarse lag not applied "
            f"(escalate={escalate}, lag={lag:+.3f}s)."
        )
        return 0.0, notes
    notes.append(
        f"Same-language coarse lag accepted: L0={lag:+.3f}s "
        f"(will bump offset by speed*L0)."
    )
    return float(lag), notes


def apply_base_lag_to_constant_speed(
    doc: AlignmentDocument,
    *,
    base_lag_seconds: float,
    base_duration: float | None,
    donor_duration: float | None,
) -> AlignmentDocument:
    """Bake a base-timeline fine-warp lag into a constant-speed affine.

    Fine-warp uses ``out[t] = recon[t + L]``. For ``donor ≈ speed * base + offset``
    that is equivalent to ``offset' = offset + speed * L``.
    """
    if abs(base_lag_seconds) < 1e-4:
        return doc
    if doc.strategy not in {
        SyncStrategyLevel.CONSTANT_SPEED,
        SyncStrategyLevel.CONSTANT_OFFSET,
        SyncStrategyLevel.ALREADY_SYNCED,
    }:
        return doc
    speed = float(doc.global_speed if doc.global_speed is not None else 1.0)
    offset = float(doc.global_offset_seconds or 0.0)
    new_offset = offset + speed * float(base_lag_seconds)
    from jarvis_media_processor.alignment.estimate import _full_span_segment

    segment = _full_span_segment(
        [],
        speed=speed,
        offset=new_offset,
        confidence=float(doc.confidence),
        base_duration=base_duration,
        donor_duration=donor_duration,
    )
    # Preserve confidence/reliable from the accepted model.
    segment = AlignmentSegment(
        base_start=segment.base_start,
        base_end=segment.base_end,
        donor_start=segment.donor_start,
        donor_end=segment.donor_end,
        speed=speed,
        offset_seconds=new_offset,
        confidence=float(doc.confidence),
        reliable=bool(doc.segments[0].reliable) if doc.segments else True,
    )
    notes = list(doc.notes) + [
        f"Same-language coarse lag baked into affine: "
        f"L0={base_lag_seconds:+.3f}s → offset {offset:.3f}→{new_offset:.3f} "
        f"(speed={speed:.5f})."
    ]
    evidence = dict(doc.evidence)
    evidence["same_language_coarse_lag"] = float(base_lag_seconds)
    evidence["same_language_offset_before_lag"] = float(offset)
    return doc.model_copy(
        update={
            "global_offset_seconds": new_offset,
            "global_speed": speed,
            "segments": [segment],
            "notes": notes,
            "evidence": evidence,
        }
    )


@dataclass(frozen=True)
class LocalBaseLagSample:
    """Local fine-warp-sense lag of base vs affine-warped donor onset."""

    base_time: float
    lag_seconds: float
    score: float


@dataclass(frozen=True)
class LagStepBreak:
    """Sustained step in local lag (same speed, new offset after a base gap)."""

    pre_end_base: float
    post_start_base: float
    lag_before: float
    lag_after: float
    lag_delta: float


@dataclass(frozen=True)
class LinearLagDrift:
    """Linear fit ``lag ≈ intercept + slope * base_time`` (fine-warp L)."""

    intercept: float
    slope: float
    n_samples: int
    t_span: float
    rmse: float


def _onset_pair_for_affine(
    base_audio: AudioAnalysisArtifact,
    donor_audio: AudioAnalysisArtifact,
    *,
    speed: float,
    offset_seconds: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float] | None:
    hop = float(base_audio.energy_hop_seconds or donor_audio.energy_hop_seconds or 0.01)
    if hop <= 0:
        hop = 0.01
    if not base_audio.energy_envelope or not donor_audio.energy_envelope:
        return None
    base_onset = onset_flux_from_energy_envelope(base_audio.energy_envelope)
    donor_onset = onset_flux_from_energy_envelope(donor_audio.energy_envelope)
    warped = resample_onset_envelope_to_base(
        donor_onset,
        hop=hop,
        speed=speed,
        offset_seconds=offset_seconds,
        base_length=base_onset.size,
    )
    return base_onset, warped, hop


def _best_lag_in_band(
    base_onset: NDArray[np.float64],
    warped: NDArray[np.float64],
    *,
    hop: float,
    center_seconds: float,
    window_seconds: float,
    lag_center: float,
    search_radius: float,
    lag_step: float = 0.02,
) -> tuple[float, float]:
    """Return ``(best_lag, best_score)`` searching only near ``lag_center``."""
    half = 0.5 * window_seconds
    i = int(round(center_seconds / hop))
    i0 = i - int(round(half / hop))
    i1 = i + int(round(half / hop))
    if i0 < 0 or i1 > base_onset.size or i1 > warped.size or i1 - i0 < 8:
        return float(lag_center), -1.0
    a = _normalize(base_onset[i0:i1])
    if float(np.linalg.norm(a)) < 1e-12:
        return float(lag_center), -1.0
    step_h = max(1, int(round(lag_step / hop)))
    radius_h = max(step_h, int(round(search_radius / hop)))
    center_h = int(round(lag_center / hop))
    best_score = -1.0
    best_lag = float(lag_center)
    for h in range(center_h - radius_h, center_h + radius_h + 1, step_h):
        j0 = i0 + h
        j1 = i1 + h
        if j0 < 0 or j1 > warped.size:
            continue
        b = _normalize(warped[j0:j1])
        if a.size != b.size:
            continue
        score = float(np.dot(a, b))
        if score > best_score:
            best_score = score
            best_lag = h * hop
    return float(best_lag), float(best_score)


def walk_local_base_lags_along_affine(
    base_audio: AudioAnalysisArtifact,
    donor_audio: AudioAnalysisArtifact,
    *,
    speed: float,
    offset_seconds: float,
    step_seconds: float = 20.0,
    window_seconds: float = 12.0,
    search_seconds: float = 8.0,
    min_score: float = 0.25,
    base_start: float | None = None,
    base_end: float | None = None,
) -> list[LocalBaseLagSample]:
    """Dense-enough local lag samples of base onset vs affine-warped donor onset."""
    pair = _onset_pair_for_affine(
        base_audio, donor_audio, speed=speed, offset_seconds=offset_seconds
    )
    if pair is None:
        return []
    base_onset, warped, hop = pair
    half = 0.5 * window_seconds
    t_lo = half + search_seconds
    t_hi = float(base_onset.size * hop) - half - search_seconds
    if base_start is not None:
        t_lo = max(t_lo, float(base_start) + half)
    if base_end is not None:
        t_hi = min(t_hi, float(base_end) - half)
    samples: list[LocalBaseLagSample] = []
    t = t_lo
    while t < t_hi:
        lag, score = _best_lag_in_band(
            base_onset,
            warped,
            hop=hop,
            center_seconds=t,
            window_seconds=window_seconds,
            lag_center=0.0,
            search_radius=search_seconds,
        )
        if score >= min_score:
            samples.append(
                LocalBaseLagSample(
                    base_time=float(t),
                    lag_seconds=float(lag),
                    score=float(score),
                )
            )
        t += step_seconds
    return samples


def _continuity_lag_walk_directed(
    base_onset: NDArray[np.float64],
    warped: NDArray[np.float64],
    *,
    hop: float,
    t_start: float,
    t_stop: float,
    step_seconds: float,
    window_seconds: float,
    seed_search_seconds: float,
    narrow_radius_seconds: float,
    expand_radii_seconds: tuple[float, ...],
    min_score: float,
    seed_lag_seconds: float,
    backward: bool,
) -> list[LocalBaseLagSample]:
    """Walk ``t_start → t_stop`` (or reverse) with continuity-constrained lag search."""
    half = 0.5 * window_seconds
    step = abs(float(step_seconds))
    if step < 1e-6:
        return []
    samples: list[LocalBaseLagSample] = []
    prev_lag = float(seed_lag_seconds)
    t = float(t_start)
    first = True
    # Inclusive-ish march toward stop.
    def _done(cur: float) -> bool:
        return cur < t_stop + 1e-9 if backward else cur > t_stop - 1e-9

    while not _done(t):
        if first:
            lag, score = _best_lag_in_band(
                base_onset,
                warped,
                hop=hop,
                center_seconds=t,
                window_seconds=window_seconds,
                lag_center=prev_lag,
                search_radius=seed_search_seconds,
            )
            first = False
        else:
            lag, score = prev_lag, -1.0
            for radius in expand_radii_seconds:
                lag, score = _best_lag_in_band(
                    base_onset,
                    warped,
                    hop=hop,
                    center_seconds=t,
                    window_seconds=window_seconds,
                    lag_center=prev_lag,
                    search_radius=max(narrow_radius_seconds, float(radius)),
                )
                if score >= min_score:
                    break
        if score >= min_score:
            samples.append(
                LocalBaseLagSample(
                    base_time=float(t),
                    lag_seconds=float(lag),
                    score=float(score),
                )
            )
            prev_lag = float(lag)
        t = t - step if backward else t + step
    return samples


def walk_local_base_lags_with_continuity(
    base_audio: AudioAnalysisArtifact,
    donor_audio: AudioAnalysisArtifact,
    *,
    speed: float,
    offset_seconds: float,
    base_start: float,
    base_end: float,
    step_seconds: float = 10.0,
    window_seconds: float = 8.0,
    seed_search_seconds: float = 2.0,
    narrow_radius_seconds: float = 0.35,
    expand_radii_seconds: tuple[float, ...] = (0.35, 0.7, 1.2, 2.0),
    min_score: float = 0.30,
    seed_lag_seconds: float = 0.0,
    direction: str = "both",
    lock_base_time: float | None = None,
) -> list[LocalBaseLagSample]:
    """Continuity lag walk forward and/or backward (maintain sync from a lock).

    Wide independent searches latch onto false peaks once residual grows.
    Continuity keeps the track on the same match chain so small drift or an
    early step can be corrected before it cascades.

    ``direction``: ``\"forward\"``, ``\"backward\"``, or ``\"both\"`` (default).
    When ``both``, seed at ``lock_base_time`` (or mid-segment), walk toward
    both ends, and merge samples by time.
    """
    pair = _onset_pair_for_affine(
        base_audio, donor_audio, speed=speed, offset_seconds=offset_seconds
    )
    if pair is None:
        return []
    base_onset, warped, hop = pair
    half = 0.5 * window_seconds
    t_lo = max(float(base_start) + half, half)
    t_hi = min(float(base_end) - half, float(base_onset.size * hop) - half)
    if t_hi <= t_lo + abs(step_seconds):
        return []

    dir_norm = (direction or "both").strip().lower()
    if dir_norm not in {"forward", "backward", "both"}:
        dir_norm = "both"

    common = dict(
        hop=hop,
        step_seconds=step_seconds,
        window_seconds=window_seconds,
        seed_search_seconds=seed_search_seconds,
        narrow_radius_seconds=narrow_radius_seconds,
        expand_radii_seconds=expand_radii_seconds,
        min_score=min_score,
        seed_lag_seconds=seed_lag_seconds,
    )

    if dir_norm == "forward":
        return _continuity_lag_walk_directed(
            base_onset,
            warped,
            t_start=t_lo,
            t_stop=t_hi,
            backward=False,
            **common,
        )
    if dir_norm == "backward":
        return _continuity_lag_walk_directed(
            base_onset,
            warped,
            t_start=t_hi,
            t_stop=t_lo,
            backward=True,
            **common,
        )

    # both: seed near a lock (default mid-span), walk outward.
    lock = float(lock_base_time) if lock_base_time is not None else 0.5 * (t_lo + t_hi)
    lock = min(max(lock, t_lo), t_hi)
    # Stronger seed search at the lock so both legs share the same chain.
    lock_lag, lock_score = _best_lag_in_band(
        base_onset,
        warped,
        hop=hop,
        center_seconds=lock,
        window_seconds=window_seconds,
        lag_center=seed_lag_seconds,
        search_radius=max(seed_search_seconds, 1.5),
    )
    if lock_score < min_score:
        # Fall back to forward-only if the lock cannot be established.
        return _continuity_lag_walk_directed(
            base_onset,
            warped,
            t_start=t_lo,
            t_stop=t_hi,
            backward=False,
            **common,
        )
    seed = float(lock_lag)
    forward = _continuity_lag_walk_directed(
        base_onset,
        warped,
        t_start=lock,
        t_stop=t_hi,
        backward=False,
        **{**common, "seed_lag_seconds": seed, "seed_search_seconds": narrow_radius_seconds},
    )
    backward = _continuity_lag_walk_directed(
        base_onset,
        warped,
        t_start=lock,
        t_stop=t_lo,
        backward=True,
        **{**common, "seed_lag_seconds": seed, "seed_search_seconds": narrow_radius_seconds},
    )
    # Merge by time; prefer higher score on collisions.
    by_t: dict[float, LocalBaseLagSample] = {}
    for s in backward + forward:
        key = round(s.base_time, 3)
        prev = by_t.get(key)
        if prev is None or s.score > prev.score:
            by_t[key] = s
    return [by_t[k] for k in sorted(by_t)]


def estimate_linear_lag_drift(
    samples: list[LocalBaseLagSample],
    *,
    min_samples: int = 6,
    min_t_span: float = 60.0,
    min_score: float = 0.35,
    outlier_sigma: float = 2.5,
) -> LinearLagDrift | None:
    """Fit ``lag ≈ intercept + slope * t`` on trusted continuity samples.

    One round of residual outlier rejection keeps a later offset step from
    washing out a clear early speed drift.
    """
    trusted = [s for s in samples if s.score >= min_score]
    if len(trusted) < min_samples:
        return None
    ts = np.asarray([s.base_time for s in trusted], dtype=np.float64)
    ls = np.asarray([s.lag_seconds for s in trusted], dtype=np.float64)
    t_span = float(ts.max() - ts.min())
    if t_span < min_t_span:
        return None
    slope, intercept = np.polyfit(ts, ls, 1)
    pred = intercept + slope * ts
    resid = ls - pred
    mad = float(np.median(np.abs(resid - np.median(resid)))) + 1e-9
    keep = np.abs(resid) <= (outlier_sigma * 1.4826 * mad)
    if int(np.count_nonzero(keep)) >= min_samples and int(np.count_nonzero(keep)) < ls.size:
        ts = ts[keep]
        ls = ls[keep]
        t_span = float(ts.max() - ts.min())
        if t_span < min_t_span:
            return None
        slope, intercept = np.polyfit(ts, ls, 1)
        pred = intercept + slope * ts
    rmse = float(np.sqrt(np.mean((ls - pred) ** 2)))
    return LinearLagDrift(
        intercept=float(intercept),
        slope=float(slope),
        n_samples=int(ts.size),
        t_span=t_span,
        rmse=rmse,
    )


def speed_offset_from_lag_drift(
    *,
    speed: float,
    offset_seconds: float,
    drift: LinearLagDrift,
) -> tuple[float, float]:
    """Map linear fine-warp lag drift into a corrected affine.

    With ``L(t) = a + b t``, effective donor time is
    ``s*(t+L)+o = s(1+b)*t + (o + s*a)``.
    """
    s = float(speed)
    b = float(drift.slope)
    a = float(drift.intercept)
    # Guard absurd corrections (keep near-PAL / near-1.0 maps stable).
    b = float(max(-0.05, min(0.05, b)))
    s_new = s * (1.0 + b)
    if s_new <= 0.05:
        s_new = s
    o_new = float(offset_seconds) + s * a
    return float(s_new), float(o_new)


def _segment_with_speed_offset(
    seg: AlignmentSegment,
    *,
    speed: float,
    offset_seconds: float,
    donor_duration: float | None,
) -> AlignmentSegment:
    """Build a segment that keeps ``speed`` exact (trim base if donor runs out)."""
    s = float(speed)
    if s <= 1e-9:
        s = 1.0
    b0 = float(seg.base_start)
    b1 = float(seg.base_end)
    off = float(offset_seconds)
    d0 = s * b0 + off
    d1 = s * b1 + off
    if donor_duration is not None:
        donor_hi = float(donor_duration)
        # Trim base bounds so donor endpoints stay in-range without changing s.
        if d0 < 0.0:
            b0 = (0.0 - off) / s
            d0 = 0.0
        if d1 > donor_hi:
            b1 = (donor_hi - off) / s
            d1 = donor_hi
        if d0 > donor_hi:
            d0 = max(0.0, donor_hi - 1e-3)
            b0 = (d0 - off) / s
        if d1 < 0.0:
            d1 = 1e-3
            b1 = (d1 - off) / s
    if b1 <= b0 + 1e-6:
        b1 = b0 + 1e-3
        d1 = s * b1 + off
        if donor_duration is not None:
            d1 = min(max(d1, d0 + 1e-3), float(donor_duration))
    if d1 <= d0:
        d1 = d0 + 1e-3
    return AlignmentSegment(
        base_start=max(0.0, b0),
        base_end=max(b0 + 1e-3, b1),
        donor_start=max(0.0, d0),
        donor_end=max(d0 + 1e-3, d1),
        speed=s,
        offset_seconds=off,
        confidence=float(seg.confidence),
        reliable=bool(seg.reliable),
    )


def detect_lag_step_break(
    samples: list[LocalBaseLagSample],
    *,
    min_abs_delta: float = 3.0,
    side_window: int = 4,
    min_side_score: float = 0.30,
    max_side_lag_std: float = 1.0,
) -> LagStepBreak | None:
    """Find the earliest sustained lag step large enough for a dual-offset split.

    Prefer the first break (not the largest): later apparent jumps are often
    cascading artifacts of an earlier unmodeled gap. Each side must be
    internally stable (low lag std) so quiet/noisy edges do not false-trigger.
    """
    if len(samples) < 2 * side_window + 2:
        return None
    for i in range(side_window, len(samples) - side_window):
        pre = samples[i - side_window : i]
        post = samples[i : i + side_window]
        if (
            float(np.median([s.score for s in pre])) < min_side_score
            or float(np.median([s.score for s in post])) < min_side_score
        ):
            continue
        pre_lags = np.asarray([s.lag_seconds for s in pre], dtype=np.float64)
        post_lags = np.asarray([s.lag_seconds for s in post], dtype=np.float64)
        if float(np.std(pre_lags)) > max_side_lag_std:
            continue
        if float(np.std(post_lags)) > max_side_lag_std:
            continue
        lag_before = float(np.median(pre_lags))
        lag_after = float(np.median(post_lags))
        delta = lag_after - lag_before
        if abs(delta) < min_abs_delta:
            continue
        # Gap on base absorbs the step so donor stays continuous at the seam.
        pre_end = float(pre[-1].base_time)
        post_start = float(pre_end - delta)  # if delta<0, post starts later
        if post_start <= pre_end + 1e-6 and delta > 0:
            post_start = float(pre_end + delta)
        return LagStepBreak(
            pre_end_base=pre_end,
            post_start_base=max(pre_end + 0.5, post_start),
            lag_before=lag_before,
            lag_after=lag_after,
            lag_delta=float(delta),
        )
    return None


def detect_lag_reacquisition_break(
    samples: list[LocalBaseLagSample],
    *,
    min_abs_delta: float = 2.0,
    min_gap_seconds: float = 20.0,
    side_window: int = 3,
    min_side_score: float = 0.50,
    max_side_lag_std: float = 0.6,
    weak_score: float = 0.45,
) -> LagStepBreak | None:
    """Detect lock-loss then reacquisition at a new lag (curve-walk resume).

    Continuity walks often go quiet across ads/surplus; when a new stable lag
    plateaus later, treat it as an offset step with a base gap.
    """
    if len(samples) < 2 * side_window + 2:
        return None
    # Scan for a strong pre plateeau, a temporal gap / weak run, then a strong
    # post plateau at a different lag.
    for i in range(side_window, len(samples) - side_window):
        pre = samples[i - side_window : i]
        if float(np.median([s.score for s in pre])) < min_side_score:
            continue
        pre_lags = np.asarray([s.lag_seconds for s in pre], dtype=np.float64)
        if float(np.std(pre_lags)) > max_side_lag_std:
            continue
        lag_before = float(np.median(pre_lags))
        pre_end = float(pre[-1].base_time)
        # Find the next strong plateau after a gap.
        for j in range(i, len(samples) - side_window + 1):
            post = samples[j : j + side_window]
            post_start_t = float(post[0].base_time)
            if post_start_t - pre_end < min_gap_seconds:
                continue
            # Require the intervening samples (if any) to be weak on average.
            mid = samples[i:j]
            if mid:
                mid_sc = float(np.median([s.score for s in mid]))
                if mid_sc >= min_side_score:
                    continue
            if float(np.median([s.score for s in post])) < min_side_score:
                continue
            post_lags = np.asarray([s.lag_seconds for s in post], dtype=np.float64)
            if float(np.std(post_lags)) > max_side_lag_std:
                continue
            lag_after = float(np.median(post_lags))
            delta = lag_after - lag_before
            if abs(delta) < min_abs_delta:
                continue
            # Ignore tiny weak-score noise islands.
            if float(np.median([s.score for s in post])) < weak_score:
                continue
            post_start = float(pre_end - delta) if delta < 0 else float(pre_end + delta)
            return LagStepBreak(
                pre_end_base=pre_end,
                post_start_base=max(pre_end + 0.5, post_start),
                lag_before=lag_before,
                lag_after=lag_after,
                lag_delta=float(delta),
            )
    return None


def split_constant_speed_at_lag_step(
    doc: AlignmentDocument,
    break_: LagStepBreak,
    *,
    base_duration: float | None,
    donor_duration: float | None,
) -> AlignmentDocument:
    """Turn a global affine into two same-speed segments around a lag step."""
    speed = float(doc.global_speed if doc.global_speed is not None else 1.0)
    offset = float(doc.global_offset_seconds or 0.0)
    # Apply local residual on each side (fine-warp L → offset += speed*L).
    off1 = offset + speed * break_.lag_before
    off2 = offset + speed * break_.lag_after
    base_hi = float(base_duration) if base_duration is not None else (
        doc.segments[-1].base_end if doc.segments else break_.post_start_base + 1.0
    )

    conf = float(doc.confidence)
    # Start from existing span start when present.
    base_lo = float(doc.segments[0].base_start) if doc.segments else 0.0
    template = AlignmentSegment(
        base_start=0.0,
        base_end=1.0,
        donor_start=0.0,
        donor_end=1.0,
        speed=speed,
        offset_seconds=0.0,
        confidence=conf,
        reliable=conf >= 0.5,
    )
    seg1 = _segment_with_speed_offset(
        template.model_copy(update={"base_start": base_lo, "base_end": break_.pre_end_base}),
        speed=speed,
        offset_seconds=off1,
        donor_duration=donor_duration,
    )
    seg2 = _segment_with_speed_offset(
        template.model_copy(
            update={"base_start": break_.post_start_base, "base_end": base_hi}
        ),
        speed=speed,
        offset_seconds=off2,
        donor_duration=donor_duration,
    )
    gap = TimelineInterval(
        start=seg1.base_end,
        end=seg2.base_start,
        timeline="base",
        reason="same_language_lag_step_gap",
    )
    notes = list(doc.notes) + [
        "Same-language lag step split: "
        f"pre_end={break_.pre_end_base:.1f}s post_start={break_.post_start_base:.1f}s "
        f"lag {break_.lag_before:+.2f}→{break_.lag_after:+.2f} "
        f"(delta={break_.lag_delta:+.2f}s); "
        f"offsets {off1:.3f} / {off2:.3f}."
    ]
    evidence = dict(doc.evidence)
    evidence["same_language_lag_step_delta"] = float(break_.lag_delta)
    evidence["same_language_lag_step_pre_end"] = float(break_.pre_end_base)
    evidence["same_language_lag_step_post_start"] = float(break_.post_start_base)
    uncertain = list(doc.uncertain_intervals)
    if gap.end > gap.start + 1e-6:
        # Leave as uncertain only — do not auto-mark missing_base. Filling from
        # base audio into a dub track injects the wrong language at the seam.
        uncertain.append(gap)
    return doc.model_copy(
        update={
            "strategy": SyncStrategyLevel.PIECEWISE,
            "global_offset_seconds": None,
            "global_speed": speed,
            "segments": [seg1, seg2],
            "notes": notes,
            "evidence": evidence,
            "uncertain_intervals": uncertain,
        }
    )


def split_piecewise_segment_at_lag_step(
    doc: AlignmentDocument,
    segment_index: int,
    break_: LagStepBreak,
    *,
    donor_duration: float | None,
) -> AlignmentDocument:
    """Split one piecewise segment at a continuity lag step (same speed)."""
    if segment_index < 0 or segment_index >= len(doc.segments):
        return doc
    seg = doc.segments[segment_index]
    speed = float(seg.speed)
    offset = float(seg.offset_seconds)
    off1 = offset + speed * break_.lag_before
    off2 = offset + speed * break_.lag_after
    pre_end = min(float(seg.base_end), max(float(seg.base_start) + 1.0, break_.pre_end_base))
    post_start = max(pre_end + 0.5, float(break_.post_start_base))
    post_start = min(post_start, float(seg.base_end) - 1e-3)
    if post_start <= pre_end + 1e-6:
        return doc

    left = _segment_with_speed_offset(
        AlignmentSegment(
            base_start=float(seg.base_start),
            base_end=pre_end,
            donor_start=0.0,
            donor_end=1.0,
            speed=speed,
            offset_seconds=off1,
            confidence=float(seg.confidence),
            reliable=bool(seg.reliable),
        ),
        speed=speed,
        offset_seconds=off1,
        donor_duration=donor_duration,
    )
    right = _segment_with_speed_offset(
        AlignmentSegment(
            base_start=post_start,
            base_end=float(seg.base_end),
            donor_start=0.0,
            donor_end=1.0,
            speed=speed,
            offset_seconds=off2,
            confidence=float(seg.confidence),
            reliable=bool(seg.reliable),
        ),
        speed=speed,
        offset_seconds=off2,
        donor_duration=donor_duration,
    )
    new_segments = (
        list(doc.segments[:segment_index])
        + [left, right]
        + list(doc.segments[segment_index + 1 :])
    )
    uncertain = list(doc.uncertain_intervals)
    if right.base_start > left.base_end + 1e-6:
        # Uncertain only — no auto missing_base fill (wrong-language bleed on dubs).
        uncertain.append(
            TimelineInterval(
                start=left.base_end,
                end=right.base_start,
                timeline="base",
                reason="same_language_continuity_lag_step_gap",
            )
        )
    notes = list(doc.notes) + [
        "Same-language continuity lag step: "
        f"seg@{seg.base_start:.1f}-{seg.base_end:.1f}s → "
        f"{left.base_end:.1f}/{right.base_start:.1f}s "
        f"lag {break_.lag_before:+.2f}→{break_.lag_after:+.2f} "
        f"(delta={break_.lag_delta:+.2f}s)."
    ]
    evidence = dict(doc.evidence)
    evidence["same_language_continuity_step_count"] = float(
        evidence.get("same_language_continuity_step_count", 0.0) + 1.0
    )
    return doc.model_copy(
        update={
            "strategy": SyncStrategyLevel.PIECEWISE,
            "global_offset_seconds": None,
            "segments": new_segments,
            "notes": notes,
            "evidence": evidence,
            "uncertain_intervals": uncertain,
        }
    )


def refine_segment_by_continuity_lag_walk(
    doc: AlignmentDocument,
    segment_index: int,
    base_audio: AudioAnalysisArtifact,
    donor_audio: AudioAnalysisArtifact,
    *,
    min_abs_drift_slope: float = 0.003,
    min_abs_step_delta: float = 0.8,
    max_rmse_for_drift: float = 0.55,
) -> AlignmentDocument:
    """Maintain sync on one segment: correct linear speed drift, else small steps."""
    if segment_index < 0 or segment_index >= len(doc.segments):
        return doc
    seg = doc.segments[segment_index]
    if float(seg.base_end) - float(seg.base_start) < 45.0:
        return doc

    # Bidirectional walk: seed ~2 min into the segment (or mid if shorter) so
    # the pre-lock shoulder (e.g. cut → 01:01:40) is covered by a backward leg.
    span = float(seg.base_end) - float(seg.base_start)
    lock_t = float(seg.base_start) + min(120.0, 0.5 * span)
    samples = walk_local_base_lags_with_continuity(
        base_audio,
        donor_audio,
        speed=float(seg.speed),
        offset_seconds=float(seg.offset_seconds),
        base_start=float(seg.base_start),
        base_end=float(seg.base_end),
        direction="both",
        lock_base_time=lock_t,
    )
    if len(samples) < 5:
        return doc.model_copy(
            update={
                "notes": list(doc.notes)
                + [
                    f"Same-language continuity walk: seg {seg.base_start:.1f}-"
                    f"{seg.base_end:.1f}s samples={len(samples)} (skip)."
                ]
            }
        )

    # Prefer speed-drift correction when the residual climbs/falls steadily.
    # A later offset step is handled on the next pass after speed is fixed.
    drift = estimate_linear_lag_drift(samples)
    # Also try the first ~4 minutes of samples — early drift after a lock
    # should not wait for a far-downstream step to settle.
    head = [s for s in samples if s.base_time <= float(seg.base_start) + 240.0]
    drift_head = estimate_linear_lag_drift(head, min_t_span=45.0)
    candidates = [d for d in (drift, drift_head) if d is not None]
    chosen: LinearLagDrift | None = None
    for cand in candidates:
        if abs(cand.slope) < min_abs_drift_slope:
            continue
        if cand.rmse > max_rmse_for_drift and abs(cand.slope) < 2.0 * min_abs_drift_slope:
            continue
        if chosen is None or abs(cand.slope) > abs(chosen.slope):
            chosen = cand

    if chosen is not None and abs(chosen.slope) >= min_abs_drift_slope:
        s_new, o_new = speed_offset_from_lag_drift(
            speed=float(seg.speed),
            offset_seconds=float(seg.offset_seconds),
            drift=chosen,
        )
        # Ignore tiny no-op corrections.
        if abs(s_new - float(seg.speed)) >= 5e-4 or abs(o_new - float(seg.offset_seconds)) >= 0.05:
            new_seg = _segment_with_speed_offset(
                seg,
                speed=s_new,
                offset_seconds=o_new,
                donor_duration=donor_audio.duration_seconds,
            )
            segments = list(doc.segments)
            segments[segment_index] = new_seg
            notes = list(doc.notes) + [
                "Same-language continuity speed correction: "
                f"seg {seg.base_start:.1f}-{seg.base_end:.1f}s "
                f"slope={chosen.slope:+.5f}/s rmse={chosen.rmse:.3f} n={chosen.n_samples} "
                f"speed {seg.speed:.5f}→{s_new:.5f} "
                f"offset {seg.offset_seconds:.3f}→{o_new:.3f}."
            ]
            evidence = dict(doc.evidence)
            evidence["same_language_continuity_speed_fix"] = float(
                evidence.get("same_language_continuity_speed_fix", 0.0) + 1.0
            )
            evidence["same_language_continuity_last_slope"] = float(chosen.slope)
            return doc.model_copy(
                update={
                    "strategy": SyncStrategyLevel.PIECEWISE
                    if len(segments) > 1
                    else doc.strategy,
                    "global_speed": None if len(segments) > 1 else s_new,
                    "global_offset_seconds": None if len(segments) > 1 else o_new,
                    "segments": segments,
                    "notes": notes,
                    "evidence": evidence,
                }
            )

    # No stable linear drift → look for a sustained offset step, or a
    # lock-loss → reacquisition (ads / surplus) across a quiet gap.
    break_ = detect_lag_step_break(
        samples,
        min_abs_delta=min_abs_step_delta,
        side_window=3,
        min_side_score=0.30,
        max_side_lag_std=0.45,
    )
    if break_ is None:
        break_ = detect_lag_reacquisition_break(
            samples,
            min_abs_delta=max(2.0, min_abs_step_delta),
            min_gap_seconds=20.0,
            side_window=3,
            min_side_score=0.50,
            max_side_lag_std=0.6,
        )
        if break_ is not None:
            notes_prefix = "Same-language continuity reacquisition: "
        else:
            notes_prefix = ""
    else:
        notes_prefix = ""
    if break_ is None:
        return doc.model_copy(
            update={
                "notes": list(doc.notes)
                + [
                    f"Same-language continuity walk: seg {seg.base_start:.1f}-"
                    f"{seg.base_end:.1f}s samples={len(samples)}; "
                    "no drift/step to apply."
                ]
            }
        )
    # Only split if the break falls inside this segment with room on both sides.
    if not (
        float(seg.base_start) + 20.0
        < break_.pre_end_base
        < float(seg.base_end) - 20.0
    ):
        return doc
    if notes_prefix:
        doc = doc.model_copy(
            update={
                "notes": list(doc.notes)
                + [
                    f"{notes_prefix}lag {break_.lag_before:+.2f}→{break_.lag_after:+.2f} "
                    f"at {break_.pre_end_base:.1f}s (gap→{break_.post_start_base:.1f}s)."
                ]
            }
        )
    return split_piecewise_segment_at_lag_step(
        doc,
        segment_index,
        break_,
        donor_duration=donor_audio.duration_seconds,
    )


def refine_same_language_segments_by_lag_walk(
    doc: AlignmentDocument,
    base_audio: AudioAnalysisArtifact,
    donor_audio: AudioAnalysisArtifact,
    *,
    max_passes: int = 4,
    max_segments: int = 10,
) -> AlignmentDocument:
    """Walk each keep segment with continuity; correct speed drift or split steps."""
    if not doc.segments:
        return doc
    for _ in range(max_passes):
        if len(doc.segments) > max_segments:
            break
        changed = False
        # Snapshot length; refining may insert segments — walk current indices once.
        n = len(doc.segments)
        for idx in range(n):
            before = doc.segments[idx]
            doc = refine_segment_by_continuity_lag_walk(
                doc, idx, base_audio, donor_audio
            )
            if idx >= len(doc.segments):
                changed = True
                break
            after = doc.segments[idx]
            if (
                abs(after.speed - before.speed) > 1e-6
                or abs(after.offset_seconds - before.offset_seconds) > 1e-6
                or len(doc.segments) != n
            ):
                changed = True
                break
        if not changed:
            break
    return doc


def refine_same_language_constant_speed(
    doc: AlignmentDocument,
    base_audio: AudioAnalysisArtifact,
    donor_audio: AudioAnalysisArtifact,
) -> AlignmentDocument:
    """Bake coarse lag, split large lag steps, then continuity-walk each segment."""
    if doc.strategy in {
        SyncStrategyLevel.CONSTANT_SPEED,
        SyncStrategyLevel.CONSTANT_OFFSET,
        SyncStrategyLevel.ALREADY_SYNCED,
    }:
        speed = float(doc.global_speed if doc.global_speed is not None else 1.0)
        offset = float(doc.global_offset_seconds or 0.0)
        lag, lag_notes = estimate_coarse_base_lag_for_affine(
            base_audio,
            donor_audio,
            speed=speed,
            offset_seconds=offset,
        )
        doc = doc.model_copy(update={"notes": list(doc.notes) + list(lag_notes)})
        if abs(lag) >= 1e-3:
            doc = apply_base_lag_to_constant_speed(
                doc,
                base_lag_seconds=lag,
                base_duration=base_audio.duration_seconds,
                donor_duration=donor_audio.duration_seconds,
            )
            speed = float(doc.global_speed if doc.global_speed is not None else speed)
            offset = float(doc.global_offset_seconds or offset)

        samples = walk_local_base_lags_along_affine(
            base_audio,
            donor_audio,
            speed=speed,
            offset_seconds=offset,
        )
        break_ = detect_lag_step_break(samples)
        if break_ is None:
            doc = doc.model_copy(
                update={
                    "notes": list(doc.notes)
                    + [
                        f"Same-language lag walk: samples={len(samples)}; "
                        "no sustained step ≥3s."
                    ]
                }
            )
        else:
            doc = split_constant_speed_at_lag_step(
                doc,
                break_,
                base_duration=base_audio.duration_seconds,
                donor_duration=donor_audio.duration_seconds,
            )

    if not doc.segments:
        return doc
    return refine_same_language_segments_by_lag_walk(
        doc, base_audio, donor_audio
    )


def build_same_language_audio_pairs(
    base_audio: AudioAnalysisArtifact,
    donor_audio: AudioAnalysisArtifact,
    *,
    window_seconds: float = 12.0,
    onset_search_seconds: float = 10.0,
) -> tuple[list[TimePair], SpeedOffsetPrior, list[str]]:
    """Full same-language audio evidence: constrained landmarks + onset pairs."""
    prior = estimate_speed_offset_prior(
        base_duration=base_audio.duration_seconds,
        donor_duration=donor_audio.duration_seconds,
    )
    prior = refine_prior_from_landmark_votes(
        base_audio.landmarks,
        donor_audio.landmarks,
        prior,
        window_seconds=window_seconds,
    )
    landmark_pairs = constrained_landmark_time_pairs(
        base_audio.landmarks,
        donor_audio.landmarks,
        prior,
        window_seconds=window_seconds,
    )
    onset_pairs, _samples, onset_notes = constrained_onset_residual_pairs(
        base_audio,
        donor_audio,
        prior,
        search_seconds=onset_search_seconds,
    )
    notes = [
        f"Same-language audio prior: speed={prior.speed:.5f} "
        f"offset={prior.offset_seconds:.3f} method={prior.method}.",
        f"Constrained landmark pairs={len(landmark_pairs)}.",
        *onset_notes,
    ]
    return landmark_pairs + onset_pairs, prior, notes
