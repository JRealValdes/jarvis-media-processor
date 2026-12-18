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
