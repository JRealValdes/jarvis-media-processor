"""Cheap head/tail content lock: start/end sequences, then a linear map.

Strategy-0 prototype. Locates the first and last shared picture content,
fits ``donor ≈ speed × base + offset``, and probes the interior. Titles that
fail the probes are left for the current dense pipeline.

This module does not emit production ``AlignmentDocument`` recipes and does
not replace curve-walk, reconstruct, or fine-warp.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample

from jarvis_media_processor.video.activity import (
    ActivityEnvelope,
    build_activity_envelope,
    normalize_activity,
)
from jarvis_media_processor.video.confirm import frame_distance_at
from jarvis_media_processor.video.models import SampledFrame

_DEFAULT_SPEED_SEEDS = (1.0, 0.96, 0.959, 24.0 / 23.976, 25.0 / 24.0)


@dataclass(frozen=True)
class ContentLock:
    """One shared-content lock between the base and donor timelines."""

    base_time: float
    donor_time: float
    speed: float
    mean_distance: float
    runner_up_distance: float
    unique: bool
    bidirectional_ok: bool
    window_seconds: float
    activity_score: float = 0.0


@dataclass(frozen=True)
class InteriorProbe:
    """One interior check of the head/tail lock linear hypothesis."""

    base_time: float
    predicted_donor_time: float
    matched_donor_time: float | None
    mean_distance: float | None
    residual_seconds: float | None
    ok: bool


@dataclass
class HeadTailLockResult:
    """Accept / reject report for the head/tail lock strategy."""

    start: ContentLock | None
    end: ContentLock | None
    speed: float | None
    offset_seconds: float | None
    accepted: bool
    status: str
    probes: list[InteriorProbe] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    probe_ok_ratio: float = 0.0
    median_residual_seconds: float | None = None


@dataclass(frozen=True)
class _UniformEnvelope:
    times: NDArray[np.float64]
    values: NDArray[np.float64]
    period: float


def _uniform_envelope(envelope: ActivityEnvelope, period: float = 1.0) -> _UniformEnvelope:
    if envelope.times.size == 0:
        empty = np.zeros(0, dtype=np.float64)
        return _UniformEnvelope(times=empty, values=empty, period=period)
    t0 = float(envelope.times[0])
    t1 = float(envelope.times[-1])
    grid = np.arange(t0, t1 + period * 0.5, period, dtype=np.float64)
    values = np.interp(grid, envelope.times, envelope.values)
    return _UniformEnvelope(times=grid, values=np.asarray(values, dtype=np.float64), period=period)


def _ensure_activity(
    frames: Sequence[SampledFrame],
    envelope: ActivityEnvelope | None,
) -> ActivityEnvelope:
    if envelope is not None and envelope.times.size:
        return envelope
    return build_activity_envelope(list(frames))


def _warp_donor_values(values: NDArray[np.float64], speed: float) -> NDArray[np.float64]:
    n = max(8, int(round(values.size / max(speed, 1e-6))))
    return np.asarray(resample(values, n), dtype=np.float64)


def _warped_index_to_time(
    index: int,
    donor: _UniformEnvelope,
    warped_len: int,
) -> float:
    if warped_len <= 1 or donor.times.size <= 1:
        return float(donor.times[0]) if donor.times.size else 0.0
    frac = float(index) / float(warped_len - 1)
    return float(donor.times[0] + frac * (donor.times[-1] - donor.times[0]))


def _slide_scores(
    query: NDArray[np.float64],
    target: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    a = normalize_activity(query)
    b = normalize_activity(target)
    if a.size < 8 or b.size < a.size:
        return None
    if float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return None
    corr = np.correlate(b, a, mode="valid")
    energy = np.sqrt(np.convolve(b * b, np.ones(a.size, dtype=np.float64), mode="valid"))
    return corr / (float(np.linalg.norm(a)) * energy + 1e-12)


def _best_and_runner_up(
    scores: NDArray[np.float64],
    *,
    exclude_radius: int = 8,
) -> tuple[int, float, float]:
    idx = int(np.argmax(scores))
    peak = float(scores[idx])
    masked = scores.copy()
    lo = max(0, idx - exclude_radius)
    hi = min(masked.size, idx + exclude_radius + 1)
    masked[lo:hi] = -1.0e9
    runner = float(np.max(masked)) if masked.size else 0.0
    return idx, peak, runner


def _frame_votes(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_time: float,
    donor_time: float,
    speed: float,
    window_seconds: float,
    max_distance: int = 14,
    samples: int = 6,
) -> tuple[int, int, float]:
    if samples <= 0 or window_seconds <= 0:
        return 0, 0, 64.0
    step = window_seconds / max(samples, 1)
    votes = 0
    checked = 0
    distances: list[int] = []
    for i in range(samples):
        bt = base_time + i * step
        dt = donor_time + speed * (i * step)
        dist = frame_distance_at(
            base_frames,
            donor_frames,
            base_time=bt,
            donor_time=dt,
        )
        if dist is None:
            continue
        checked += 1
        distances.append(int(dist))
        if dist <= max_distance:
            votes += 1
    mean_d = float(np.mean(distances)) if distances else 64.0
    return votes, checked, mean_d


def _refine_donor_time_by_frames(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_time: float,
    donor_time: float,
    speed: float,
    window_seconds: float,
    radius: float = 1.5,
) -> tuple[float, int, int, float]:
    best_t = donor_time
    best_votes = -1
    best_checked = 0
    best_mean = 64.0
    t = donor_time - radius
    while t <= donor_time + radius + 1e-9:
        votes, checked, mean_d = _frame_votes(
            base_frames,
            donor_frames,
            base_time=base_time,
            donor_time=t,
            speed=speed,
            window_seconds=window_seconds,
        )
        if (votes, -mean_d) > (best_votes, -best_mean):
            best_t = t
            best_votes = votes
            best_checked = checked
            best_mean = mean_d
        t += 0.25
    return best_t, best_votes, best_checked, best_mean


def _donor_time_to_warped_index(
    donor_time: float,
    donor: _UniformEnvelope,
    warped_len: int,
) -> int:
    if donor.times.size <= 1 or warped_len <= 1:
        return 0
    span = float(donor.times[-1] - donor.times[0])
    if span <= 0:
        return 0
    frac = (donor_time - float(donor.times[0])) / span
    idx = int(round(frac * (warped_len - 1)))
    return min(max(idx, 0), warped_len - 1)


def _search_near_prediction(
    base_env: _UniformEnvelope,
    donor_env: _UniformEnvelope,
    *,
    base_index: int,
    window_samples: int,
    speed: float,
    predicted_donor_time: float,
    radius_seconds: float,
    min_activity_score: float,
) -> tuple[float, float] | None:
    """Local activity lock around a predicted donor time. Returns (donor_time, score)."""
    if base_index < 0 or base_index + window_samples > base_env.values.size:
        return None
    query = base_env.values[base_index : base_index + window_samples]
    warped = _warp_donor_values(donor_env.values, float(speed))
    scores = _slide_scores(query, warped)
    if scores is None or scores.size == 0:
        return None
    center = _donor_time_to_warped_index(predicted_donor_time, donor_env, int(warped.size))
    radius = max(1, int(round(radius_seconds / max(donor_env.period, 1e-6))))
    lo = max(0, center - radius)
    hi = min(scores.size, center + radius + 1)
    if hi <= lo:
        return None
    local = scores[lo:hi]
    rel = int(np.argmax(local))
    peak = float(local[rel])
    if peak < min_activity_score:
        return None
    donor_time = _warped_index_to_time(lo + rel, donor_env, int(warped.size))
    return donor_time, peak


def _search_activity_window(
    base_env: _UniformEnvelope,
    donor_env: _UniformEnvelope,
    *,
    base_index: int,
    window_samples: int,
    speed_seeds: Sequence[float],
    min_activity_score: float,
) -> tuple[float, float, float, float] | None:
    """Return ``(donor_time, speed, score, runner_up)`` for a base window."""
    ranked = _rank_activity_windows(
        base_env,
        donor_env,
        base_index=base_index,
        window_samples=window_samples,
        speed_seeds=speed_seeds,
        min_activity_score=min_activity_score,
    )
    return ranked[0] if ranked else None


def _rank_activity_windows(
    base_env: _UniformEnvelope,
    donor_env: _UniformEnvelope,
    *,
    base_index: int,
    window_samples: int,
    speed_seeds: Sequence[float],
    min_activity_score: float,
) -> list[tuple[float, float, float, float]]:
    """Return activity candidates ``(donor_time, speed, score, runner_up)``."""
    if base_index < 0 or base_index + window_samples > base_env.values.size:
        return []
    query = base_env.values[base_index : base_index + window_samples]
    if float(np.std(query)) < 1e-4:
        return []
    ranked: list[tuple[float, float, float, float]] = []
    for speed in speed_seeds:
        warped = _warp_donor_values(donor_env.values, float(speed))
        scores = _slide_scores(query, warped)
        if scores is None or scores.size == 0:
            continue
        idx, peak, runner = _best_and_runner_up(scores)
        if peak < min_activity_score:
            continue
        donor_time = _warped_index_to_time(idx, donor_env, int(warped.size))
        ranked.append((donor_time, float(speed), peak, runner))
    ranked.sort(key=lambda c: (-c[2], abs(c[1] - 1.0)))
    return ranked


def _activity_bidirectional_ok(
    base_env: _UniformEnvelope,
    donor_env: _UniformEnvelope,
    *,
    base_time: float,
    donor_time: float,
    speed: float,
    window_seconds: float,
    time_tol: float,
) -> bool:
    donor_index = int(np.searchsorted(donor_env.times, donor_time, side="left"))
    window_samples = max(8, int(round(window_seconds / donor_env.period)))
    # Search the donor window back onto the base envelope at inverse speed.
    inv = 1.0 / speed if speed else 1.0
    found = _search_activity_window(
        donor_env,
        base_env,
        base_index=min(donor_index, max(0, donor_env.values.size - window_samples)),
        window_samples=window_samples,
        speed_seeds=(inv,),
        min_activity_score=0.35,
    )
    if found is None:
        return False
    recovered_base, _spd, score, _runner = found
    return score >= 0.35 and abs(recovered_base - base_time) <= time_tol


def find_content_lock(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    reverse: bool = False,
    base_activity: ActivityEnvelope | None = None,
    donor_activity: ActivityEnvelope | None = None,
    window_seconds: float = 48.0,
    head_search_seconds: float = 120.0,
    hop_seconds: float = 2.0,
    min_activity_score: float = 0.55,
    uniqueness_margin: float = 0.06,
    min_frame_votes: int = 3,
    speed_seeds: Sequence[float] = _DEFAULT_SPEED_SEEDS,
    donor_hint: float | None = None,
    donor_hint_radius: float = 24.0,
) -> ContentLock | None:
    """Find a start (or end) content lock by activity sequence search."""
    if len(base_frames) < 8 or len(donor_frames) < 8:
        return None
    base_act = _uniform_envelope(_ensure_activity(base_frames, base_activity))
    donor_act = _uniform_envelope(_ensure_activity(donor_frames, donor_activity))
    if base_act.values.size < 16 or donor_act.values.size < 16:
        return None

    window_samples = max(8, int(round(window_seconds / base_act.period)))
    hop = max(1, int(round(hop_seconds / base_act.period)))
    search_span = int(round(head_search_seconds / base_act.period))

    if reverse:
        last_start = base_act.values.size - window_samples
        # Search only the tail of the timeline so a mid-film lock cannot
        # masquerade as the tail lock after a recut or long credits miss.
        min_start_time = float(base_act.times[-1]) - head_search_seconds
        first_start = int(np.searchsorted(base_act.times, min_start_time, side="left"))
        first_start = min(max(0, first_start), last_start)
        indices = list(range(last_start, first_start - 1, -hop))
    else:
        last_start = min(search_span, base_act.values.size - window_samples)
        indices = list(range(0, last_start + 1, hop))

    fallback: ContentLock | None = None
    for base_index in indices:
        ranked = _rank_activity_windows(
            base_act,
            donor_act,
            base_index=base_index,
            window_samples=window_samples,
            speed_seeds=speed_seeds,
            min_activity_score=min_activity_score,
        )
        if not ranked:
            continue
        base_time = float(base_act.times[base_index])
        picked: tuple[float, float, float, float, int, int, float] | None = None
        for donor_time, speed, score, runner in ranked:
            refined_t, votes, checked, mean_d = _refine_donor_time_by_frames(
                base_frames,
                donor_frames,
                base_time=base_time,
                donor_time=donor_time,
                speed=speed,
                window_seconds=window_seconds,
            )
            if checked == 0 or votes < min_frame_votes or mean_d > 12.0:
                continue
            if refined_t < 0:
                continue
            if donor_hint is not None and abs(refined_t - donor_hint) > donor_hint_radius:
                continue
            cand = (refined_t, speed, score, runner, votes, checked, mean_d)
            if picked is None or (votes, score, -mean_d) > (picked[4], picked[2], -picked[6]):
                picked = cand
        if picked is None:
            continue
        donor_time, speed, score, runner, _votes, _checked, mean_d = picked
        unique = (score - runner) >= uniqueness_margin or votes >= max(min_frame_votes + 1, 4)
        bidir = _activity_bidirectional_ok(
            base_act,
            donor_act,
            base_time=base_time,
            donor_time=donor_time,
            speed=speed,
            window_seconds=window_seconds,
            time_tol=4.0,
        )
        lock = ContentLock(
            base_time=base_time,
            donor_time=float(donor_time),
            speed=float(speed),
            mean_distance=mean_d,
            runner_up_distance=float(runner),
            unique=unique,
            bidirectional_ok=bidir,
            window_seconds=window_seconds,
            activity_score=float(score),
        )
        # Earliest start / latest end that confirms is preferred over a later
        # louder peak, matching curve-walk's chronological head lock.
        if unique and bidir:
            return lock
        if fallback is None:
            fallback = lock
        elif (lock.unique, lock.bidirectional_ok, lock.activity_score) > (
            fallback.unique,
            fallback.bidirectional_ok,
            fallback.activity_score,
        ):
            fallback = lock
    return fallback


def two_point_map(start: ContentLock, end: ContentLock) -> tuple[float, float] | None:
    """Fit ``donor ≈ speed × base + offset`` from head and tail locks."""
    base_span = end.base_time - start.base_time
    donor_span = end.donor_time - start.donor_time
    if base_span < 30.0 or donor_span <= 0:
        return None
    speed = donor_span / base_span
    offset = start.donor_time - speed * start.base_time
    return float(speed), float(offset)


def _probe_interior(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    base_act: _UniformEnvelope,
    donor_act: _UniformEnvelope,
    *,
    speed: float,
    offset: float,
    start_base: float,
    end_base: float,
    probe_count: int,
    window_seconds: float,
    search_radius: float,
    residual_ok: float,
    min_frame_votes: int,
) -> list[InteriorProbe]:
    probes: list[InteriorProbe] = []
    span = end_base - start_base
    if span < 60.0:
        return probes
    lo = start_base + 0.12 * span
    hi = end_base - 0.12 * span
    window_samples = max(8, int(round(window_seconds / base_act.period)))
    for bt in np.linspace(lo, hi, probe_count):
        base_time = float(bt)
        predicted = speed * base_time + offset
        base_index = int(np.searchsorted(base_act.times, base_time, side="left"))
        found = _search_near_prediction(
            base_act,
            donor_act,
            base_index=base_index,
            window_samples=window_samples,
            speed=speed,
            predicted_donor_time=predicted,
            radius_seconds=search_radius,
            min_activity_score=0.40,
        )
        matched = None if found is None else float(found[0])
        probe_donor = predicted if matched is None else matched
        refined_t, votes, checked, mean_d = _refine_donor_time_by_frames(
            base_frames,
            donor_frames,
            base_time=base_time,
            donor_time=probe_donor,
            speed=speed,
            window_seconds=window_seconds,
            radius=1.25,
        )
        if matched is not None:
            matched = refined_t
        if matched is None or checked == 0 or votes < min_frame_votes:
            probes.append(
                InteriorProbe(
                    base_time=base_time,
                    predicted_donor_time=predicted,
                    matched_donor_time=matched,
                    mean_distance=None if checked == 0 else mean_d,
                    residual_seconds=None if matched is None else abs(matched - predicted),
                    ok=False,
                )
            )
            continue
        residual = abs(matched - predicted)
        probes.append(
            InteriorProbe(
                base_time=base_time,
                predicted_donor_time=predicted,
                matched_donor_time=matched,
                mean_distance=mean_d,
                residual_seconds=residual,
                ok=residual <= residual_ok and votes >= min_frame_votes,
            )
        )
    return probes


def evaluate_head_tail_lock_alignment(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_activity: ActivityEnvelope | None = None,
    donor_activity: ActivityEnvelope | None = None,
    window_seconds: float = 48.0,
    probe_count: int = 12,
    probe_search_radius: float = 4.0,
    min_probe_ok_ratio: float = 0.7,
    max_median_residual: float = 2.5,
    speed_min: float = 0.85,
    speed_max: float = 1.2,
    end_consistency_seconds: float = 6.0,
) -> HeadTailLockResult:
    """Locate head/tail locks, fit a line, and accept or reject via probes."""
    notes: list[str] = []
    base_env = _ensure_activity(base_frames, base_activity)
    donor_env = _ensure_activity(donor_frames, donor_activity)
    start = find_content_lock(
        base_frames,
        donor_frames,
        reverse=False,
        base_activity=base_env,
        donor_activity=donor_env,
        window_seconds=window_seconds,
    )
    end = None
    if start is not None:
        base_end_guess = max(f.time_seconds for f in base_frames) - window_seconds
        for seed in (start.speed, 1.0, 0.96, 0.959, 25.0 / 24.0):
            hint = start.donor_time + float(seed) * (base_end_guess - start.base_time)
            hinted = find_content_lock(
                base_frames,
                donor_frames,
                reverse=True,
                base_activity=base_env,
                donor_activity=donor_env,
                window_seconds=window_seconds,
                head_search_seconds=120.0,
                donor_hint=hint,
                donor_hint_radius=30.0,
            )
            if hinted is None:
                continue
            if end is None or hinted.activity_score > end.activity_score:
                end = hinted
    if end is None:
        end = find_content_lock(
            base_frames,
            donor_frames,
            reverse=True,
            base_activity=base_env,
            donor_activity=donor_env,
            window_seconds=window_seconds,
            head_search_seconds=120.0,
        )
    if start is None or end is None:
        notes.append("Could not lock both the head and the tail of shared content.")
        return HeadTailLockResult(
            start=start,
            end=end,
            speed=None,
            offset_seconds=None,
            accepted=False,
            status="missing_lock",
            notes=notes,
        )
    if not start.unique or not end.unique:
        notes.append("Start or end sequence lock is not unique.")
    if not start.bidirectional_ok or not end.bidirectional_ok:
        notes.append("Start or end lock failed bidirectional confirmation.")

    fitted = two_point_map(start, end)
    if fitted is None:
        notes.append("Head/tail locks do not span enough timeline to fit a map.")
        return HeadTailLockResult(
            start=start,
            end=end,
            speed=None,
            offset_seconds=None,
            accepted=False,
            status="degenerate_span",
            notes=notes,
        )
    speed, offset = fitted
    if not (speed_min <= speed <= speed_max):
        notes.append(f"Two-point speed {speed:.4f} is outside [{speed_min}, {speed_max}].")
        return HeadTailLockResult(
            start=start,
            end=end,
            speed=speed,
            offset_seconds=offset,
            accepted=False,
            status="speed_out_of_range",
            notes=notes,
        )

    if abs(start.speed - speed) > 0.03:
        notes.append(
            f"Start-window speed {start.speed:.4f} disagrees with endpoint slope {speed:.4f}."
        )

    start_map_end = start.donor_time + speed * (end.base_time - start.base_time)
    start_map_residual = abs(start_map_end - end.donor_time)
    if start_map_residual > end_consistency_seconds:
        notes.append(f"Tail lock is {start_map_residual:.2f}s off the fitted map.")

    probes = _probe_interior(
        base_frames,
        donor_frames,
        _uniform_envelope(base_env),
        _uniform_envelope(donor_env),
        speed=speed,
        offset=offset,
        start_base=start.base_time,
        end_base=end.base_time,
        probe_count=probe_count,
        window_seconds=min(24.0, window_seconds),
        search_radius=probe_search_radius,
        residual_ok=max_median_residual,
        min_frame_votes=2,
    )
    ok_n = sum(1 for p in probes if p.ok)
    ratio = (ok_n / len(probes)) if probes else 0.0
    residuals = [p.residual_seconds for p in probes if p.residual_seconds is not None]
    median_res = float(np.median(residuals)) if residuals else None

    accepted = (
        start.unique
        and end.unique
        and start.bidirectional_ok
        and end.bidirectional_ok
        and ratio >= min_probe_ok_ratio
        and median_res is not None
        and median_res <= max_median_residual
        and start_map_residual <= max(end_consistency_seconds, 12.0)
    )
    if accepted:
        status = "accepted_linear"
        notes.append(
            f"Accepted head/tail lock map speed={speed:.4f} offset={offset:.3f}s "
            f"probes={ok_n}/{len(probes)}."
        )
    elif ratio >= 0.5 and median_res is not None and median_res <= max_median_residual * 1.5:
        status = "linear_with_cuts"
        notes.append(
            "Interior mostly follows a line, but head/tail locks or probes are not "
            "clean enough for a single-segment accept."
        )
    else:
        status = "rejected"
        notes.append("Head/tail lock hypothesis rejected; escalate to the dense pipeline.")

    return HeadTailLockResult(
        start=start,
        end=end,
        speed=speed,
        offset_seconds=offset,
        accepted=accepted,
        status=status,
        probes=probes,
        notes=notes,
        probe_ok_ratio=ratio,
        median_residual_seconds=median_res,
    )


def evaluate_head_tail_lock_from_walk_fixture(fixture: object) -> HeadTailLockResult:
    """Run strategy-0 against a packed curve-walk fixture (frames + envelopes)."""
    from jarvis_media_processor.regression.walk import (
        CurveWalkFixture,
        report_from_walk_fixture,
    )

    if not isinstance(fixture, CurveWalkFixture):
        raise TypeError("fixture must be a CurveWalkFixture")
    report = report_from_walk_fixture(fixture)
    period = float(fixture.activity_sample_period)
    base_env = ActivityEnvelope(
        times=np.asarray(fixture.base_activity_times, dtype=np.float64),
        values=np.asarray(fixture.base_activity_values, dtype=np.float64),
        sample_period=period,
    )
    donor_env = ActivityEnvelope(
        times=np.asarray(fixture.donor_activity_times, dtype=np.float64),
        values=np.asarray(fixture.donor_activity_values, dtype=np.float64),
        sample_period=period,
    )
    return evaluate_head_tail_lock_alignment(
        report.base_frames,
        report.donor_frames,
        base_activity=base_env,
        donor_activity=donor_env,
    )


def find_head_lock(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_activity: ActivityEnvelope | None = None,
    donor_activity: ActivityEnvelope | None = None,
    window_seconds: float = 48.0,
    head_search_seconds: float = 120.0,
    hop_seconds: float = 2.0,
    min_activity_score: float = 0.55,
    uniqueness_margin: float = 0.06,
    min_frame_votes: int = 3,
    speed_seeds: Sequence[float] = _DEFAULT_SPEED_SEEDS,
    donor_hint: float | None = None,
    donor_hint_radius: float = 24.0,
) -> ContentLock | None:
    """Find the shared-content head lock."""
    return find_content_lock(
        base_frames,
        donor_frames,
        reverse=False,
        base_activity=base_activity,
        donor_activity=donor_activity,
        window_seconds=window_seconds,
        head_search_seconds=head_search_seconds,
        hop_seconds=hop_seconds,
        min_activity_score=min_activity_score,
        uniqueness_margin=uniqueness_margin,
        min_frame_votes=min_frame_votes,
        speed_seeds=speed_seeds,
        donor_hint=donor_hint,
        donor_hint_radius=donor_hint_radius,
    )


def find_tail_lock(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_activity: ActivityEnvelope | None = None,
    donor_activity: ActivityEnvelope | None = None,
    window_seconds: float = 48.0,
    head_search_seconds: float = 120.0,
    hop_seconds: float = 2.0,
    min_activity_score: float = 0.55,
    uniqueness_margin: float = 0.06,
    min_frame_votes: int = 3,
    speed_seeds: Sequence[float] = _DEFAULT_SPEED_SEEDS,
    donor_hint: float | None = None,
    donor_hint_radius: float = 24.0,
) -> ContentLock | None:
    """Find the shared-content tail lock."""
    return find_content_lock(
        base_frames,
        donor_frames,
        reverse=True,
        base_activity=base_activity,
        donor_activity=donor_activity,
        window_seconds=window_seconds,
        head_search_seconds=head_search_seconds,
        hop_seconds=hop_seconds,
        min_activity_score=min_activity_score,
        uniqueness_margin=uniqueness_margin,
        min_frame_votes=min_frame_votes,
        speed_seeds=speed_seeds,
        donor_hint=donor_hint,
        donor_hint_radius=donor_hint_radius,
    )
