"""Line-first automatic head/tail lock from activity coincidence.

Finds ``donor ≈ speed × base + offset`` by correlating activity envelopes,
then places head and tail locks on that prediction. Cross-version pHash is
optional support: a high Hamming distance must not veto a strong activity
lock when the two copies do not look alike.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample

from jarvis_media_processor.alignment.activity_sync import _resample_to_period
from jarvis_media_processor.alignment.head_tail_lock import (
    ContentLock,
    HeadTailLockResult,
    InteriorProbe,
    _activity_bidirectional_ok,
    _ensure_activity,
    _frame_votes,
    _search_near_prediction,
    _uniform_envelope,
    recover_linear_cuts,
    trailing_credits_seconds,
    two_point_map,
)
from jarvis_media_processor.video.activity import ActivityEnvelope, normalize_activity
from jarvis_media_processor.video.confirm import frame_distance_at
from jarvis_media_processor.video.models import SampledFrame
from jarvis_media_processor.video.shots import shot_boundary_times

_SPEED_SEEDS = (1.0, 0.96, 0.959, 24.0 / 23.976, 25.0 / 24.0, 24.0 / 25.0)
_APPEARANCE_MEDIAN_MAX = 16.0


@dataclass(frozen=True)
class LinearActivityMap:
    """Best global activity coincidence line."""

    speed: float
    offset_seconds: float
    score: float


def _parabolic_peak(corr: NDArray[np.float64], idx: int) -> float:
    if idx <= 0 or idx >= int(corr.size) - 1:
        return float(idx)
    y0 = float(corr[idx - 1])
    y1 = float(corr[idx])
    y2 = float(corr[idx + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < 1e-12:
        return float(idx)
    delta = 0.5 * (y0 - y2) / denom
    return float(idx) + max(-1.0, min(1.0, delta))


def _overlap_score(
    base_times: NDArray[np.float64],
    base_values: NDArray[np.float64],
    donor_times: NDArray[np.float64],
    donor_values: NDArray[np.float64],
    *,
    speed: float,
    offset: float,
) -> float:
    """Normalized activity correlation on the mapped overlap only."""
    if base_times.size < 8 or donor_times.size < 8:
        return 0.0
    mapped = speed * base_times + offset
    valid = (mapped >= float(donor_times[0])) & (mapped <= float(donor_times[-1]))
    if int(np.count_nonzero(valid)) < 16:
        return 0.0
    donor_hat = np.interp(mapped[valid], donor_times, donor_values)
    a = normalize_activity(np.asarray(base_values[valid], dtype=np.float64))
    b = normalize_activity(np.asarray(donor_hat, dtype=np.float64))
    if a.size < 8 or float(np.std(a)) < 1e-9 or float(np.std(b)) < 1e-9:
        return 0.0
    return float(max(0.0, min(1.0, np.dot(a, b) / float(a.size))))


def _score_speed(
    base_times: NDArray[np.float64],
    base_values: NDArray[np.float64],
    donor_times: NDArray[np.float64],
    donor_values: NDArray[np.float64],
    *,
    speed: float,
    period: float,
    origin_shift: float,
) -> tuple[float, float]:
    n = max(4, int(round(len(donor_values) / max(speed, 1e-6))))
    warped = np.asarray(resample(donor_values, n), dtype=np.float64)
    if warped.size < 4 or base_values.size < 4:
        return 0.0, 0.0
    a = normalize_activity(base_values)
    b = normalize_activity(warped)
    corr = np.correlate(a, b, mode="full")
    lags = np.arange(-(len(b) - 1), len(a), dtype=np.float64)
    best_i = int(np.argmax(corr))
    peak_i = _parabolic_peak(np.asarray(corr, dtype=np.float64), best_i)
    lag = float(lags[0] + peak_i)
    offset = origin_shift - lag * period
    best_offset = float(offset)
    best_score = _overlap_score(
        base_times,
        base_values,
        donor_times,
        donor_values,
        speed=speed,
        offset=best_offset,
    )
    for step, radius in ((0.25, 3.0), (0.05, 0.30)):
        center = best_offset
        delta = -radius
        while delta <= radius + 1e-9:
            cand = center + delta
            score = _overlap_score(
                base_times,
                base_values,
                donor_times,
                donor_values,
                speed=speed,
                offset=cand,
            )
            if score > best_score + 1e-9:
                best_score = score
                best_offset = cand
            delta += step
    return best_score, float(best_offset)


def _trim_envelope(
    envelope: ActivityEnvelope,
    start: float,
    end: float,
) -> ActivityEnvelope:
    mask = (envelope.times >= start) & (envelope.times <= end)
    if int(np.count_nonzero(mask)) < 16:
        return envelope
    return ActivityEnvelope(
        times=np.asarray(envelope.times[mask], dtype=np.float64),
        values=np.asarray(envelope.values[mask], dtype=np.float64),
        sample_period=envelope.sample_period,
    )


def estimate_best_linear_activity_map(
    base: ActivityEnvelope,
    donor: ActivityEnvelope,
    *,
    speed_min: float = 0.85,
    speed_max: float = 1.2,
) -> LinearActivityMap:
    """Search a fine speed grid and return the max-coincidence activity line."""
    period = float(np.median([base.sample_period, donor.sample_period]))
    if period <= 0:
        period = 1.0
    base_t, base_v = _resample_to_period(base, period)
    donor_t, donor_v = _resample_to_period(donor, period)
    if base_v.size < 8 or donor_v.size < 8:
        return LinearActivityMap(speed=1.0, offset_seconds=0.0, score=0.0)
    origin_shift = (
        float(donor.times[0] - base.times[0]) if base.times.size and donor.times.size else 0.0
    )

    candidates = list(_SPEED_SEEDS)
    candidates.extend(float(s) for s in np.linspace(speed_min, speed_max, 71))
    best = LinearActivityMap(speed=1.0, offset_seconds=0.0, score=-1.0)
    for speed in candidates:
        if not (speed_min <= float(speed) <= speed_max):
            continue
        score, offset = _score_speed(
            base_t,
            base_v,
            donor_t,
            donor_v,
            speed=float(speed),
            period=period,
            origin_shift=origin_shift,
        )
        tie = (score, -abs(float(speed) - 1.0))
        best_tie = (best.score, -abs(best.speed - 1.0))
        if tie > best_tie:
            best = LinearActivityMap(speed=float(speed), offset_seconds=offset, score=score)

    refine_lo = max(speed_min, best.speed - 0.012)
    refine_hi = min(speed_max, best.speed + 0.012)
    for speed in np.linspace(refine_lo, refine_hi, 49):
        score, offset = _score_speed(
            base_t,
            base_v,
            donor_t,
            donor_v,
            speed=float(speed),
            period=period,
            origin_shift=origin_shift,
        )
        if score > best.score + 1e-9:
            best = LinearActivityMap(
                speed=float(speed), offset_seconds=offset, score=score
            )
    return best


def _best_frame_votes(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_time: float,
    donor_time: float,
    speed: float,
    window_seconds: float,
    samples: int = 4,
) -> tuple[int, int, float]:
    """Vote nearby donor times so 1 fps sampling does not miss a match."""
    best = (0, 0, 64.0)
    for delta in (-1.0, 0.0, 1.0):
        votes, checked, mean_d = _frame_votes(
            base_frames,
            donor_frames,
            base_time=base_time,
            donor_time=donor_time + delta,
            speed=speed,
            window_seconds=window_seconds,
            samples=samples,
        )
        if (votes, -mean_d) > (best[0], -best[2]):
            best = (votes, checked, mean_d)
    return best


def appearance_along_map(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    speed: float,
    offset: float,
    start_base: float,
    end_base: float,
    samples: int = 12,
) -> tuple[float | None, float]:
    """Median sequence pHash distance and fraction of agreeing windows."""
    if end_base - start_base < 8.0 or samples <= 0:
        return None, 0.0
    distances: list[float] = []
    close = 0
    checked_n = 0
    for bt in np.linspace(start_base, end_base, samples):
        votes, checked, mean_d = _best_frame_votes(
            base_frames,
            donor_frames,
            base_time=float(bt),
            donor_time=float(speed) * float(bt) + float(offset),
            speed=float(speed),
            window_seconds=8.0,
            samples=4,
        )
        if checked <= 0:
            continue
        checked_n += 1
        distances.append(float(mean_d))
        if votes >= 2:
            close += 1
    if not distances:
        return None, 0.0
    return float(np.median(distances)), (close / float(checked_n) if checked_n else 0.0)


def median_phash_along_map(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    speed: float,
    offset: float,
    start_base: float,
    end_base: float,
    samples: int = 12,
) -> float | None:
    """Median cross-version pHash distance along a linear map."""
    median, _close = appearance_along_map(
        base_frames,
        donor_frames,
        speed=speed,
        offset=offset,
        start_base=start_base,
        end_base=end_base,
        samples=samples,
    )
    return median


def snap_unique_shot_cut_near(
    shot_times: Sequence[float],
    time_seconds: float,
    *,
    radius: float = 1.0,
) -> float:
    """Snap to a unique nearby shot cut; otherwise keep the given time."""
    hits = sorted({float(t) for t in shot_times if abs(float(t) - float(time_seconds)) <= radius})
    if len(hits) == 1:
        return hits[0]
    return float(time_seconds)


def _shot_times(frames: Sequence[SampledFrame], listed: Sequence[float] | None) -> list[float]:
    if listed:
        return [float(t) for t in listed]
    return sorted(shot_boundary_times(list(frames)))


def find_lock_on_predicted_line(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    reverse: bool,
    speed: float,
    offset: float,
    base_activity: ActivityEnvelope,
    donor_activity: ActivityEnvelope,
    window_seconds: float = 24.0,
    search_seconds: float = 480.0,
    hop_seconds: float = 2.0,
    radius_seconds: float = 6.0,
    min_activity_score: float = 0.40,
    skip_after_time: float | None = None,
    base_shot_times: Sequence[float] | None = None,
    donor_shot_times: Sequence[float] | None = None,
) -> ContentLock | None:
    """Place a head or tail lock on a predicted linear map."""
    base_u = _uniform_envelope(base_activity)
    donor_u = _uniform_envelope(donor_activity)
    window_samples = max(8, int(round(window_seconds / base_u.period)))
    hop = max(1, int(round(hop_seconds / base_u.period)))
    if base_u.values.size < window_samples + 2:
        return None

    if reverse:
        last_start = base_u.values.size - window_samples
        min_start_time = float(base_u.times[-1]) - search_seconds
        if skip_after_time is not None:
            min_start_time = max(min_start_time, float(skip_after_time) - search_seconds)
        first_start = int(np.searchsorted(base_u.times, min_start_time, side="left"))
        first_start = min(max(0, first_start), last_start)
        indices = list(range(last_start, first_start - 1, -hop))
    else:
        last_start = min(
            int(round(search_seconds / base_u.period)),
            base_u.values.size - window_samples,
        )
        indices = list(range(0, last_start + 1, hop))

    base_shots = _shot_times(base_frames, base_shot_times)
    donor_shots = _shot_times(donor_frames, donor_shot_times)
    fallback: ContentLock | None = None
    candidates: list[ContentLock] = []
    for base_index in indices:
        base_time = float(base_u.times[base_index])
        if skip_after_time is not None and base_time > skip_after_time:
            continue
        predicted = float(speed) * base_time + float(offset)
        if predicted < float(donor_u.times[0]) - 1.0:
            continue
        if predicted > float(donor_u.times[-1]) + 1.0:
            continue
        found = _search_near_prediction(
            base_u,
            donor_u,
            base_index=base_index,
            window_samples=window_samples,
            speed=speed,
            predicted_donor_time=predicted,
            radius_seconds=radius_seconds,
            min_activity_score=min_activity_score,
        )
        if found is None:
            continue
        donor_time, score = found
        if abs(float(donor_time) - predicted) > 1.5:
            continue
        bidir = _activity_bidirectional_ok(
            base_u,
            donor_u,
            base_time=base_time,
            donor_time=donor_time,
            speed=speed,
            window_seconds=window_seconds,
            time_tol=4.0,
        )
        snapped_base = snap_unique_shot_cut_near(base_shots, base_time)
        snapped_donor = snap_unique_shot_cut_near(donor_shots, donor_time)
        snapped_pred = float(speed) * float(snapped_base) + float(offset)
        if abs(float(snapped_donor) - snapped_pred) > 1.5:
            snapped_base = base_time
            snapped_donor = donor_time
        dist = frame_distance_at(
            base_frames,
            donor_frames,
            base_time=snapped_base,
            donor_time=snapped_donor,
        )
        unique = score >= min_activity_score + 0.08 or bidir
        lock = ContentLock(
            base_time=float(snapped_base),
            donor_time=float(snapped_donor),
            speed=float(speed),
            mean_distance=float(dist if dist is not None else 64.0),
            runner_up_distance=0.0,
            unique=unique,
            bidirectional_ok=bidir,
            window_seconds=window_seconds,
            activity_score=float(score),
        )
        if unique and bidir:
            candidates.append(lock)
        elif fallback is None or (lock.bidirectional_ok, lock.activity_score) > (
            fallback.bidirectional_ok,
            fallback.activity_score,
        ):
            fallback = lock
    if candidates:
        best_score = max(item.activity_score for item in candidates)
        strong = [
            item for item in candidates if item.activity_score >= best_score - 0.08
        ]
        if reverse:
            return max(strong, key=lambda item: item.base_time)
        return min(strong, key=lambda item: item.base_time)
    return fallback


def _probe_activity_interior(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    base_act: ActivityEnvelope,
    donor_act: ActivityEnvelope,
    *,
    speed: float,
    offset: float,
    start_base: float,
    end_base: float,
    probe_count: int,
    window_seconds: float,
    search_radius: float,
    residual_ok: float,
    require_frames: bool,
) -> list[InteriorProbe]:
    probes: list[InteriorProbe] = []
    span = end_base - start_base
    if span < 60.0:
        return probes
    base_u = _uniform_envelope(base_act)
    donor_u = _uniform_envelope(donor_act)
    lo = start_base + 0.12 * span
    hi = end_base - 0.12 * span
    window_samples = max(8, int(round(window_seconds / base_u.period)))
    for bt in np.linspace(lo, hi, probe_count):
        base_time = float(bt)
        predicted = speed * base_time + offset
        base_index = int(np.searchsorted(base_u.times, base_time, side="left"))
        found = _search_near_prediction(
            base_u,
            donor_u,
            base_index=base_index,
            window_samples=window_samples,
            speed=speed,
            predicted_donor_time=predicted,
            radius_seconds=search_radius,
            min_activity_score=0.35,
        )
        matched = None if found is None else float(found[0])
        mean_d = None
        if matched is not None:
            votes, checked, mean_d = _best_frame_votes(
                base_frames,
                donor_frames,
                base_time=base_time,
                donor_time=matched,
                speed=speed,
                window_seconds=min(8.0, window_seconds),
                samples=4,
            )
            if require_frames and (checked == 0 or votes < 2):
                probes.append(
                    InteriorProbe(
                        base_time=base_time,
                        predicted_donor_time=predicted,
                        matched_donor_time=matched,
                        mean_distance=mean_d,
                        residual_seconds=abs(matched - predicted),
                        ok=False,
                    )
                )
                continue
        if matched is None:
            probes.append(
                InteriorProbe(
                    base_time=base_time,
                    predicted_donor_time=predicted,
                    matched_donor_time=None,
                    mean_distance=mean_d,
                    residual_seconds=None,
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
                ok=residual <= residual_ok,
            )
        )
    return probes


def evaluate_auto_linear_lock_alignment(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_activity: ActivityEnvelope | None = None,
    donor_activity: ActivityEnvelope | None = None,
    base_shot_times: Sequence[float] | None = None,
    donor_shot_times: Sequence[float] | None = None,
    window_seconds: float = 24.0,
    probe_count: int = 12,
    probe_search_radius: float = 4.0,
    min_probe_ok_ratio: float = 0.7,
    max_median_residual: float = 2.5,
    speed_min: float = 0.85,
    speed_max: float = 1.2,
) -> HeadTailLockResult:
    """Fit the max-coincidence line, place locks on it, and accept or reject."""
    notes: list[str] = [
        "Automatic linear lock: activity coincidence first, then head/tail placement."
    ]
    if len(base_frames) < 16 or len(donor_frames) < 16:
        notes.append("Could not lock both the head and the tail of shared content.")
        return HeadTailLockResult(
            start=None,
            end=None,
            speed=None,
            offset_seconds=None,
            accepted=False,
            status="auto_linear_missing_lock",
            notes=notes,
        )

    base_env = _ensure_activity(base_frames, base_activity)
    donor_env = _ensure_activity(donor_frames, donor_activity)
    base_credits = trailing_credits_seconds(base_frames, base_env)
    donor_credits = trailing_credits_seconds(donor_frames, donor_env)
    base_end = float(base_frames[-1].time_seconds)
    donor_end = float(donor_frames[-1].time_seconds)
    base_trim = _trim_envelope(
        base_env,
        float(base_frames[0].time_seconds),
        max(float(base_frames[0].time_seconds) + 16.0, base_end - base_credits),
    )
    donor_trim = _trim_envelope(
        donor_env,
        float(donor_frames[0].time_seconds),
        max(float(donor_frames[0].time_seconds) + 16.0, donor_end - donor_credits),
    )
    line = estimate_best_linear_activity_map(base_trim, donor_trim)
    notes.append(
        f"Activity coincidence line speed={line.speed:.4f} "
        f"offset={line.offset_seconds:.3f}s score={line.score:.3f}."
    )
    if line.score < 0.25 or not (speed_min <= line.speed <= speed_max):
        notes.append("Activity coincidence line is too weak to place locks.")
        return HeadTailLockResult(
            start=None,
            end=None,
            speed=line.speed if speed_min <= line.speed <= speed_max else None,
            offset_seconds=line.offset_seconds,
            accepted=False,
            status="auto_linear_missing_lock",
            notes=notes,
        )

    picture_tail = max(0.0, base_end - base_credits) if base_credits >= 24.0 else None
    start = find_lock_on_predicted_line(
        base_frames,
        donor_frames,
        reverse=False,
        speed=line.speed,
        offset=line.offset_seconds,
        base_activity=base_env,
        donor_activity=donor_env,
        window_seconds=window_seconds,
        base_shot_times=base_shot_times,
        donor_shot_times=donor_shot_times,
    )
    end = find_lock_on_predicted_line(
        base_frames,
        donor_frames,
        reverse=True,
        speed=line.speed,
        offset=line.offset_seconds,
        base_activity=base_env,
        donor_activity=donor_env,
        window_seconds=window_seconds,
        skip_after_time=picture_tail,
        base_shot_times=base_shot_times,
        donor_shot_times=donor_shot_times,
    )
    if start is None or end is None:
        notes.append("Could not lock both the head and the tail of shared content.")
        return HeadTailLockResult(
            start=start,
            end=end,
            speed=line.speed,
            offset_seconds=line.offset_seconds,
            accepted=False,
            status="auto_linear_missing_lock",
            notes=notes,
        )

    if end.base_time <= start.base_time + 30.0:
        notes.append("Head/tail locks do not span enough timeline to fit a map.")
        return HeadTailLockResult(
            start=start,
            end=end,
            speed=line.speed,
            offset_seconds=line.offset_seconds,
            accepted=False,
            status="auto_linear_degenerate_span",
            notes=notes,
        )

    fitted = two_point_map(start, end)
    if fitted is None:
        notes.append("Head/tail locks do not span enough timeline to fit a map.")
        return HeadTailLockResult(
            start=start,
            end=end,
            speed=line.speed,
            offset_seconds=line.offset_seconds,
            accepted=False,
            status="auto_linear_degenerate_span",
            notes=notes,
        )
    speed, offset = fitted
    if abs(speed - line.speed) > 0.004 or abs(offset - line.offset_seconds) > 0.25:
        notes.append(
            "Two-point map drifted from the activity coincidence line "
            f"(speed {speed:.4f} vs {line.speed:.4f}, "
            f"offset {offset:.3f}s vs {line.offset_seconds:.3f}s); "
            "keeping the activity line."
        )
        speed, offset = line.speed, line.offset_seconds
    if not (speed_min <= speed <= speed_max):
        notes.append(f"Linear map speed {speed:.4f} is outside [{speed_min}, {speed_max}].")
        return HeadTailLockResult(
            start=start,
            end=end,
            speed=speed,
            offset_seconds=offset,
            accepted=False,
            status="auto_linear_speed_out_of_range",
            notes=notes,
        )

    appearance, close_frac = appearance_along_map(
        base_frames,
        donor_frames,
        speed=speed,
        offset=offset,
        start_base=start.base_time,
        end_base=end.base_time,
    )
    require_frames = close_frac >= 0.35 and (
        appearance is None or appearance <= _APPEARANCE_MEDIAN_MAX
    )
    if appearance is not None:
        notes.append(
            f"Median pHash along the line is {appearance:.1f} "
            f"(agreeing windows {close_frac:.2f}); "
            + (
                "frame confirmation required."
                if require_frames
                else "activity lock trusted without appearance veto."
            )
        )

    probes = _probe_activity_interior(
        base_frames,
        donor_frames,
        base_env,
        donor_env,
        speed=speed,
        offset=offset,
        start_base=start.base_time,
        end_base=end.base_time,
        probe_count=probe_count,
        window_seconds=window_seconds,
        search_radius=probe_search_radius,
        residual_ok=max_median_residual,
        require_frames=require_frames,
    )
    ok_n = sum(1 for p in probes if p.ok)
    ratio = (ok_n / len(probes)) if probes else 0.0
    residuals = [p.residual_seconds for p in probes if p.residual_seconds is not None]
    median_res = float(np.median(residuals)) if residuals else None
    accepted = (
        start.bidirectional_ok
        and end.bidirectional_ok
        and ratio >= min_probe_ok_ratio
        and median_res is not None
        and median_res <= max_median_residual
    )
    if accepted:
        status = "auto_linear"
        notes.append(
            f"Accepted automatic linear map speed={speed:.4f} offset={offset:.3f}s "
            f"probes={ok_n}/{len(probes)}."
        )
    else:
        status = "auto_linear_rejected"
        notes.append("Automatic linear lock rejected; escalate to the dense pipeline.")

    result = HeadTailLockResult(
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
    if accepted:
        result.keep_segments = []
    if require_frames:
        recovered = recover_linear_cuts(
            result,
            base_frames,
            donor_frames,
            base_activity=base_env,
            donor_activity=donor_env,
            window_seconds=window_seconds,
            max_median_residual=max_median_residual,
            min_probe_ok_ratio=min_probe_ok_ratio,
        )
        if recovered.accepted and recovered.status == "accepted_linear_with_cuts":
            recovered.status = "auto_linear_with_cuts"
        elif recovered.accepted:
            recovered.status = "auto_linear"
        return recovered
    return result


def evaluate_auto_linear_lock_from_report(report: object) -> HeadTailLockResult:
    """Run the line-first lock against a visual perception report."""
    from jarvis_media_processor.video.models import VisualMatchReport

    if not isinstance(report, VisualMatchReport):
        raise TypeError("report must be a VisualMatchReport")
    period = float(report.params.get("activity_sample_period", 1.0) or 1.0)
    base_env = None
    donor_env = None
    if report.base_activity_times and report.donor_activity_times:
        base_env = ActivityEnvelope(
            times=np.asarray(report.base_activity_times, dtype=np.float64),
            values=np.asarray(report.base_activity_values, dtype=np.float64),
            sample_period=period,
        )
        donor_env = ActivityEnvelope(
            times=np.asarray(report.donor_activity_times, dtype=np.float64),
            values=np.asarray(report.donor_activity_values, dtype=np.float64),
            sample_period=period,
        )
    return evaluate_auto_linear_lock_alignment(
        report.base_frames,
        report.donor_frames,
        base_activity=base_env,
        donor_activity=donor_env,
        base_shot_times=report.base_shot_times,
        donor_shot_times=report.donor_shot_times,
    )
