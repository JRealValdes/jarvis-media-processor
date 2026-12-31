"""Cheap head/tail content lock: start/end sequences, then a linear map.

Strategy-0 locates the first and last shared picture content, fits
``donor ≈ speed × base + offset``, probes the interior, and recovers
surplus/missing cuts when the background map stays linear. Titles that fail
are left for the current dense pipeline.

Fine-warp, reconstruct, mux, and post-export audit stay on the cheap path.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.signal import resample

from jarvis_media_processor.alignment.models import (
    AlignmentDocument,
    AlignmentSegment,
    SyncStrategyLevel,
    TimelineInterval,
)
from jarvis_media_processor.video.activity import (
    ActivityEnvelope,
    build_activity_envelope,
    normalize_activity,
)
from jarvis_media_processor.video.confirm import frame_distance_at
from jarvis_media_processor.video.hashing import phash_distance
from jarvis_media_processor.video.models import SampledFrame

_DEFAULT_SPEED_SEEDS = (1.0, 0.96, 0.959, 24.0 / 23.976, 25.0 / 24.0)
_HEAD_SEARCH_SECONDS = 120.0
_HEAD_SEARCH_EXPAND_SECONDS = 480.0


class HeadTailLockError(ValueError):
    """User-pinned or shot-cut head/tail lock could not be resolved."""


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
class UserHeadTailLockSpec:
    """User-pinned head and tail lock times (second precision)."""

    head_base: float
    head_donor: float
    tail_base: float
    tail_donor: float
    shot_cut: bool = False
    shot_window_seconds: float = 1.0

    def validate(self) -> None:
        times = (self.head_base, self.head_donor, self.tail_base, self.tail_donor)
        if any(t < 0 for t in times):
            raise HeadTailLockError("Head/tail lock times must be >= 0.")
        if self.tail_base <= self.head_base:
            raise HeadTailLockError("Tail base lock must be after the head base lock.")
        if self.tail_donor <= self.head_donor:
            raise HeadTailLockError("Tail donor lock must be after the head donor lock.")
        if self.shot_cut and float(self.shot_window_seconds) not in {1.0, 2.0}:
            raise HeadTailLockError(
                "Shot-cut lock windows must be 1 or 2 seconds."
            )


def parse_user_head_tail_locks(
    *,
    head_base: float | None,
    head_donor: float | None,
    tail_base: float | None,
    tail_donor: float | None,
    shot_cut: bool = False,
    shot_window_seconds: float = 1.0,
) -> UserHeadTailLockSpec | None:
    """Build a user lock spec, or ``None`` when no lock times were given."""
    values = (head_base, head_donor, tail_base, tail_donor)
    if all(v is None for v in values):
        if shot_cut:
            raise HeadTailLockError(
                "--lock-by-shot-cut requires --head-lock-base/donor and "
                "--tail-lock-base/donor."
            )
        return None
    if any(v is None for v in values):
        raise HeadTailLockError(
            "User head/tail locks need all four times: "
            "head/tail on base and donor."
        )
    spec = UserHeadTailLockSpec(
        head_base=float(head_base),
        head_donor=float(head_donor),
        tail_base=float(tail_base),
        tail_donor=float(tail_donor),
        shot_cut=bool(shot_cut),
        shot_window_seconds=float(shot_window_seconds),
    )
    spec.validate()
    return spec


def second_window(
    named_second: float, *, window_seconds: float = 1.0
) -> tuple[float, float]:
    """Half-open window for a user-named lock second.

    ``window_seconds`` is 1 for a normal exact second, or 2 when the user
    marks a doubtful range that still contains exactly one shot cut.
    """
    start = float(math.floor(float(named_second)))
    width = float(window_seconds)
    if width not in {1.0, 2.0}:
        raise HeadTailLockError("Shot-cut lock windows must be 1 or 2 seconds.")
    return start, start + width


def resolve_unique_shot_cut(
    shot_times: Sequence[float],
    named_second: float,
    *,
    timeline: str,
    window_seconds: float = 1.0,
) -> float:
    """Return the unique shot-cut timestamp in the named window.

    Shot cuts are detected per timeline. Appearance is not compared across
    versions: a unique cut in that window is trusted as the lock time.
    """
    lo, hi = second_window(named_second, window_seconds=window_seconds)
    hits = sorted({round(float(t), 3) for t in shot_times if lo <= float(t) < hi})
    if len(hits) == 1:
        return hits[0]
    if not hits:
        raise HeadTailLockError(
            f"No shot cut on the {timeline} timeline in "
            f"[{lo:.0f}, {hi:.0f}). Pick a window with exactly one cut."
        )
    shown = ", ".join(f"{t:.3f}" for t in hits)
    raise HeadTailLockError(
        f"{len(hits)} shot cuts on the {timeline} timeline in "
        f"[{lo:.0f}, {hi:.0f}) ({shown}). Pick a window with exactly one cut."
    )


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
    surplus_donor: list[tuple[float, float]] = field(default_factory=list)
    missing_base: list[tuple[float, float]] = field(default_factory=list)
    keep_segments: list[AlignmentSegment] = field(default_factory=list)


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
    """Locally normalized sliding correlation.

    Global z-score of the full donor envelope collapses when a long flat
    credits tail changes the title mean/std. Score each window on its own.
    """
    a = normalize_activity(query)
    b = np.asarray(target, dtype=np.float64)
    if a.size < 8 or b.size < a.size:
        return None
    if float(np.std(a)) < 1e-9:
        return None
    n = int(a.size)
    windows = np.lib.stride_tricks.sliding_window_view(b, n)
    mean = windows.mean(axis=1, keepdims=True)
    std = windows.std(axis=1, keepdims=True)
    safe = np.maximum(std, 1e-9)
    normed = (windows - mean) / safe
    scores = (normed @ a) / float(n)
    scores = np.asarray(scores, dtype=np.float64)
    scores[std[:, 0] < 1e-9] = 0.0
    return scores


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
    skip_before_time: float | None = None,
    skip_after_time: float | None = None,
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
        base_time_preview = float(base_act.times[base_index])
        if skip_before_time is not None and base_time_preview < skip_before_time:
            continue
        if skip_after_time is not None and base_time_preview > skip_after_time:
            continue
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
    base_duration = max(f.time_seconds for f in base_frames)
    start = find_content_lock(
        base_frames,
        donor_frames,
        reverse=False,
        base_activity=base_env,
        donor_activity=donor_env,
        window_seconds=window_seconds,
        head_search_seconds=_HEAD_SEARCH_SECONDS,
    )
    if start is None:
        expanded_head = min(_HEAD_SEARCH_EXPAND_SECONDS, float(base_duration))
        if expanded_head > _HEAD_SEARCH_SECONDS + 1.0:
            notes.append(
                f"Head lock missed in {_HEAD_SEARCH_SECONDS:.0f}s; "
                f"expanding search to {expanded_head:.0f}s."
            )
            start = find_content_lock(
                base_frames,
                donor_frames,
                reverse=False,
                base_activity=base_env,
                donor_activity=donor_env,
                window_seconds=window_seconds,
                head_search_seconds=expanded_head,
            )
    end = None
    credits_seconds = trailing_credits_seconds(base_frames, base_env)
    tail_search_seconds = max(120.0, min(480.0, credits_seconds + window_seconds + 36.0))
    picture_tail_limit = max(0.0, base_duration - credits_seconds)
    if credits_seconds >= 24.0:
        notes.append(
            f"Trailing credits-like span {credits_seconds:.1f}s; "
            f"tail search window {tail_search_seconds:.1f}s."
        )
    if start is not None:
        base_end_guess = picture_tail_limit - window_seconds
        if base_end_guess <= start.base_time:
            base_end_guess = base_duration - window_seconds
        for seed in (start.speed, 1.0, 0.96, 0.959, 25.0 / 24.0):
            hint = start.donor_time + float(seed) * (base_end_guess - start.base_time)
            hinted = find_content_lock(
                base_frames,
                donor_frames,
                reverse=True,
                base_activity=base_env,
                donor_activity=donor_env,
                window_seconds=window_seconds,
                head_search_seconds=tail_search_seconds,
                donor_hint=hint,
                donor_hint_radius=30.0,
                skip_after_time=picture_tail_limit if credits_seconds >= 24.0 else None,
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
            head_search_seconds=tail_search_seconds,
            skip_after_time=picture_tail_limit if credits_seconds >= 24.0 else None,
        )
    if end is None and credits_seconds >= 24.0:
        # Shared credits may still lock if picture content did not.
        end = find_content_lock(
            base_frames,
            donor_frames,
            reverse=True,
            base_activity=base_env,
            donor_activity=donor_env,
            window_seconds=window_seconds,
            head_search_seconds=tail_search_seconds,
        )
    if end is None:
        expanded = min(480.0, max(tail_search_seconds, 0.12 * base_duration))
        if expanded > tail_search_seconds + 1.0:
            notes.append(
                f"Tail lock missed in {tail_search_seconds:.0f}s; "
                f"expanding search to {expanded:.0f}s."
            )
            end = find_content_lock(
                base_frames,
                donor_frames,
                reverse=True,
                base_activity=base_env,
                donor_activity=donor_env,
                window_seconds=window_seconds,
                head_search_seconds=expanded,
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
    recovered = recover_linear_cuts(
        result,
        base_frames,
        donor_frames,
        base_activity=base_env,
        donor_activity=donor_env,
        window_seconds=min(24.0, window_seconds),
        max_median_residual=max_median_residual,
        min_probe_ok_ratio=min_probe_ok_ratio,
    )
    return recovered


def trailing_credits_seconds(
    frames: Sequence[SampledFrame],
    envelope: ActivityEnvelope | None = None,
    *,
    max_lookback: float = 420.0,
    window_seconds: float = 24.0,
    hop_seconds: float = 8.0,
) -> float:
    """Estimate a trailing credits-like span from hash uniqueness and activity."""
    if len(frames) < 12:
        return 0.0
    end_t = float(frames[-1].time_seconds)
    start_limit = max(float(frames[0].time_seconds), end_t - max_lookback)
    credits = 0.0
    t = end_t
    while t - window_seconds >= start_limit:
        t0 = t - window_seconds
        if not _window_looks_like_credits(frames, envelope, t0, t):
            break
        credits = end_t - t0
        t -= hop_seconds
    return float(credits)


def _window_looks_like_credits(
    frames: Sequence[SampledFrame],
    envelope: ActivityEnvelope | None,
    start: float,
    end: float,
) -> bool:
    window = [f for f in frames if start - 1e-6 <= f.time_seconds <= end + 1e-6]
    if len(window) < 6:
        return False
    hashes = [f.phash for f in window]
    unique_ratio = len(set(hashes)) / float(len(hashes))
    steps = [phash_distance(hashes[i], hashes[i + 1]) for i in range(len(hashes) - 1)]
    median_step = float(np.median(steps)) if steps else 64.0
    low_activity = False
    if envelope is not None and envelope.times.size:
        mask = (envelope.times >= start) & (envelope.times <= end)
        if int(np.count_nonzero(mask)) >= 4:
            vals = np.asarray(envelope.values[mask], dtype=np.float64)
            title = np.asarray(envelope.values, dtype=np.float64)
            low_activity = float(np.std(vals)) < 0.35 * max(float(np.std(title)), 1e-6)
    return unique_ratio < 0.55 or median_step <= 10.0 or (unique_ratio < 0.75 and low_activity)


def recover_linear_cuts(
    result: HeadTailLockResult,
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_activity: ActivityEnvelope | None = None,
    donor_activity: ActivityEnvelope | None = None,
    window_seconds: float = 24.0,
    hop_seconds: float = 6.0,
    max_surplus_seconds: float = 180.0,
    max_missing_seconds: float = 90.0,
    jump_seconds: float = 8.0,
    max_median_residual: float = 2.5,
    min_probe_ok_ratio: float = 0.7,
) -> HeadTailLockResult:
    """Recover surplus/missing cuts on a linear background map."""
    if (
        result.start is None
        or result.end is None
        or result.speed is None
        or result.offset_seconds is None
    ):
        return result
    if result.status in {"missing_lock", "degenerate_span", "speed_out_of_range"}:
        return result

    original_accepted = bool(result.accepted)
    original_status = str(result.status)
    original_speed = float(result.speed)
    original_offset = float(result.offset_seconds)
    original_ratio = float(result.probe_ok_ratio)
    original_median = result.median_residual_seconds

    def _restore_original() -> HeadTailLockResult:
        result.accepted = original_accepted
        result.status = original_status
        result.speed = original_speed
        result.offset_seconds = original_offset
        result.probe_ok_ratio = original_ratio
        result.median_residual_seconds = original_median
        result.surplus_donor = []
        result.missing_base = []
        if original_accepted:
            result.keep_segments = _keeps_from_linear_cuts(
                start_base=0.0,
                end_base=float(base_frames[-1].time_seconds) if base_frames else 0.0,
                start_donor=max(0.0, original_offset),
                speed=original_speed,
                offset=original_offset,
                surplus=[],
                missing=[],
                donor_end=float(donor_frames[-1].time_seconds) if donor_frames else 0.0,
                confidence=max(0.55, original_ratio),
            )
        return result

    speed = float(result.speed)
    # Prefer the head-window speed when the two-point slope was biased by cuts.
    if abs(float(result.start.speed) - speed) > 0.02:
        speed = float(result.start.speed)
        offset = float(result.start.donor_time) - speed * float(result.start.base_time)
        result.notes.append(
            f"Using head-window speed {speed:.4f} for cut recovery "
            f"(endpoint slope was {result.speed:.4f})."
        )
    else:
        offset = float(result.offset_seconds)

    base_env = _uniform_envelope(_ensure_activity(base_frames, base_activity))
    donor_env = _uniform_envelope(_ensure_activity(donor_frames, donor_activity))
    surplus: list[tuple[float, float]] = []
    missing: list[tuple[float, float]] = []
    samples: list[tuple[float, float, float]] = []
    offset_now = offset
    base_t = float(result.start.base_time)
    end_t = float(result.end.base_time)
    lost = 0
    attempts = 0
    hits = 0
    while base_t <= end_t + 1e-6:
        predicted = speed * base_t + offset_now
        attempts += 1
        matched = _match_donor_at(
            base_frames,
            donor_frames,
            base_env,
            donor_env,
            base_time=base_t,
            predicted=predicted,
            speed=speed,
            window_seconds=window_seconds,
            radius=5.0,
        )
        if matched is None and lost >= 1:
            ahead = _match_donor_ahead(
                base_frames,
                donor_frames,
                base_time=base_t,
                predicted=predicted,
                speed=speed,
                window_seconds=window_seconds,
                max_ahead=max_surplus_seconds,
            )
            if ahead is not None and 8.0 <= (ahead - predicted) <= max_surplus_seconds:
                surplus.append((predicted, ahead))
                result.notes.append(
                    f"Surplus donor {predicted:.1f}-{ahead:.1f}s near base {base_t:.1f}s."
                )
                offset_now += ahead - predicted
                matched = ahead
            else:
                skipped = _match_after_missing_base(
                    base_frames,
                    donor_frames,
                    base_time=base_t,
                    predicted=predicted,
                    speed=speed,
                    window_seconds=window_seconds,
                    max_missing=max_missing_seconds,
                    hop_seconds=1.0,
                )
                if skipped is not None and (skipped[0] - base_t) >= 8.0:
                    resume_base, matched = skipped
                    missing.append((base_t, resume_base))
                    result.notes.append(f"Missing base {base_t:.1f}-{resume_base:.1f}s.")
                    base_t = resume_base
                    offset_now = matched - speed * base_t
        if matched is not None:
            new_offset = matched - speed * base_t
            if abs(new_offset - offset_now) >= jump_seconds:
                if new_offset > offset_now:
                    surplus.append((speed * base_t + offset_now, matched))
                else:
                    missing.append((base_t, base_t + (offset_now - new_offset) / speed))
                offset_now = new_offset
            samples.append((base_t, matched, matched - (speed * base_t + offset)))
            hits += 1
            lost = 0
        else:
            lost += 1
        base_t += hop_seconds
    if attempts and hits / attempts < 0.45:
        result.notes.append("Cut recovery matched too few hops; keeping the pre-recovery decision.")
        if original_accepted:
            result.accepted = False
            result.status = "linear_with_cuts"
            result.notes.append(
                "Strategy-0 fallback: linear probes passed but cut scan was inconclusive."
            )
            return result
        return _restore_original()

    base_end = float(base_frames[-1].time_seconds) if base_frames else float(result.end.base_time)
    donor_end = float(donor_frames[-1].time_seconds) if donor_frames else 0.0
    keeps = _keeps_from_linear_cuts(
        start_base=0.0,
        end_base=base_end,
        start_donor=max(0.0, offset),
        speed=speed,
        offset=offset,
        surplus=surplus,
        missing=missing,
        donor_end=donor_end,
        confidence=max(0.55, float(result.probe_ok_ratio)),
    )
    result.speed = speed
    result.offset_seconds = offset
    result.surplus_donor = surplus
    result.missing_base = missing
    result.keep_segments = keeps

    if not surplus and not missing:
        if result.accepted:
            result.keep_segments = keeps
        return result

    post_ok, post_ratio, post_median = _probe_keeps(
        keeps,
        base_frames,
        donor_frames,
        base_env,
        donor_env,
        window_seconds=window_seconds,
        residual_ok=max_median_residual,
    )
    result.probe_ok_ratio = post_ratio
    result.median_residual_seconds = post_median
    locks_ok = (
        result.start.unique
        and result.end.unique
        and result.start.bidirectional_ok
        and result.end.bidirectional_ok
    )
    if (
        locks_ok
        and post_ok
        and post_ratio >= min_probe_ok_ratio
        and post_median is not None
        and post_median <= max_median_residual
        and len(surplus) + len(missing) <= 8
    ):
        result.accepted = True
        result.status = "accepted_linear_with_cuts"
        result.notes.append(
            f"Accepted linear background with {len(surplus)} surplus and "
            f"{len(missing)} missing cuts; probes={post_ratio:.2f}."
        )
        return result
    result.notes.append(
        "Surplus/missing recovery did not confirm; keeping the pre-recovery decision."
    )
    return _restore_original()


def _match_donor_at(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    base_env: _UniformEnvelope,
    donor_env: _UniformEnvelope,
    *,
    base_time: float,
    predicted: float,
    speed: float,
    window_seconds: float,
    radius: float,
) -> float | None:
    base_index = int(np.searchsorted(base_env.times, base_time, side="left"))
    window_samples = max(8, int(round(window_seconds / base_env.period)))
    found = _search_near_prediction(
        base_env,
        donor_env,
        base_index=base_index,
        window_samples=window_samples,
        speed=speed,
        predicted_donor_time=predicted,
        radius_seconds=radius,
        min_activity_score=0.40,
    )
    probe = predicted if found is None else float(found[0])
    refined_t, votes, checked, mean_d = _refine_donor_time_by_frames(
        base_frames,
        donor_frames,
        base_time=base_time,
        donor_time=probe,
        speed=speed,
        window_seconds=window_seconds,
        radius=1.25,
    )
    if checked == 0 or votes < 2 or mean_d > 18.0:
        return None
    if abs(refined_t - predicted) > radius + 1.0:
        return None
    return float(refined_t)


def _match_donor_ahead(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_time: float,
    predicted: float,
    speed: float,
    window_seconds: float,
    max_ahead: float,
) -> float | None:
    best_t: float | None = None
    best_score = (-1, 64.0)
    t = predicted + 2.0
    while t <= predicted + max_ahead + 1e-9:
        votes, checked, mean_d = _frame_votes(
            base_frames,
            donor_frames,
            base_time=base_time,
            donor_time=t,
            speed=speed,
            window_seconds=min(12.0, window_seconds),
            samples=4,
        )
        if checked and votes >= 2 and mean_d <= 12.0 and (votes, -mean_d) > best_score:
            best_score = (votes, -mean_d)
            best_t = t
        t += 1.0
    return best_t


def _match_after_missing_base(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_time: float,
    predicted: float,
    speed: float,
    window_seconds: float,
    max_missing: float,
    hop_seconds: float,
) -> tuple[float, float] | None:
    t = base_time + hop_seconds
    while t <= base_time + max_missing + 1e-9:
        votes, checked, mean_d = _frame_votes(
            base_frames,
            donor_frames,
            base_time=t,
            donor_time=predicted,
            speed=speed,
            window_seconds=min(12.0, window_seconds),
            samples=4,
        )
        if checked and votes >= 2 and mean_d <= 12.0:
            return float(t), float(predicted)
        t += hop_seconds
    return None


def _keeps_from_linear_cuts(
    *,
    start_base: float,
    end_base: float,
    start_donor: float,
    speed: float,
    offset: float,
    surplus: list[tuple[float, float]],
    missing: list[tuple[float, float]],
    donor_end: float,
    confidence: float,
) -> list[AlignmentSegment]:
    cuts: list[tuple[str, float, float]] = [("surplus", a, b) for a, b in surplus] + [
        ("missing", a, b) for a, b in missing
    ]
    offset_now = offset
    if offset >= 0.0:
        base_cursor = max(0.0, start_base)
        donor_cursor = offset
    else:
        base_cursor = max(0.0, -offset / speed if speed else 0.0)
        donor_cursor = 0.0
    keeps: list[AlignmentSegment] = []

    def _emit(base_end: float) -> None:
        nonlocal base_cursor, donor_cursor
        if base_end - base_cursor < 1.0:
            return
        donor_end_seg = speed * base_end + offset_now
        donor_start_seg = max(0.0, donor_cursor)
        donor_end_seg = min(donor_end, max(donor_start_seg + 0.5, donor_end_seg))
        # Keep donor ≈ speed * base + offset when the donor file ends first.
        # Clamping only donor_end and stretching later would drift the whole title.
        if speed > 1e-9 and donor_end_seg + 1e-6 < speed * base_end + offset_now:
            base_end = (donor_end_seg - offset_now) / speed
        if base_end - base_cursor < 1.0:
            return
        keeps.append(
            AlignmentSegment(
                base_start=base_cursor,
                base_end=base_end,
                donor_start=donor_start_seg,
                donor_end=donor_end_seg,
                speed=speed,
                offset_seconds=offset_now,
                confidence=min(1.0, max(0.0, confidence)),
            )
        )
        base_cursor = base_end
        donor_cursor = donor_end_seg

    events: list[tuple[float, str, float, float]] = []
    for kind, a, b in cuts:
        if kind == "surplus":
            # Surplus donor interval maps back to the current base time.
            base_at = (a - offset_now) / speed if speed else a
            events.append((base_at, kind, a, b))
        else:
            events.append((a, kind, a, b))
    events.sort(key=lambda item: item[0])
    for base_at, kind, a, b in events:
        _emit(max(base_cursor, min(end_base, base_at)))
        if kind == "surplus":
            donor_cursor = b
            offset_now += b - a
        else:
            base_cursor = b
            offset_now = donor_cursor - speed * base_cursor
    _emit(end_base)
    return keeps


def _probe_keeps(
    keeps: Sequence[AlignmentSegment],
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    base_env: _UniformEnvelope,
    donor_env: _UniformEnvelope,
    *,
    window_seconds: float,
    residual_ok: float,
) -> tuple[bool, float, float | None]:
    probes: list[InteriorProbe] = []
    for seg in keeps:
        if seg.base_end - seg.base_start < 20.0:
            continue
        probes.extend(
            _probe_interior(
                base_frames,
                donor_frames,
                base_env,
                donor_env,
                speed=float(seg.speed),
                offset=float(seg.offset_seconds),
                start_base=float(seg.base_start),
                end_base=float(seg.base_end),
                probe_count=4,
                window_seconds=window_seconds,
                search_radius=4.0,
                residual_ok=residual_ok,
                min_frame_votes=2,
            )
        )
    if not probes:
        return False, 0.0, None
    ok_n = sum(1 for p in probes if p.ok)
    ratio = ok_n / len(probes)
    residuals = [p.residual_seconds for p in probes if p.residual_seconds is not None]
    median_res = float(np.median(residuals)) if residuals else None
    return ratio >= 0.7, ratio, median_res


def alignment_from_head_tail_lock(
    result: HeadTailLockResult,
    *,
    base_duration: float,
    donor_duration: float,
    base_path: Path | None = None,
    donor_path: Path | None = None,
    force: bool = False,
) -> AlignmentDocument | None:
    """Build a production alignment document from a strategy-0 result.

    By default only accepted locks emit a recipe. ``force=True`` keeps the
    head/tail linear map even when accept/reject would normally fall back,
    as long as speed and offset are available.
    """
    if result.speed is None or result.offset_seconds is None:
        return None
    if not result.accepted and not force:
        return None
    segments = list(result.keep_segments)
    if not segments:
        segments = _keeps_from_linear_cuts(
            start_base=0.0,
            end_base=float(base_duration),
            start_donor=max(0.0, float(result.offset_seconds)),
            speed=float(result.speed),
            offset=float(result.offset_seconds),
            surplus=list(result.surplus_donor),
            missing=list(result.missing_base),
            donor_end=float(donor_duration),
            confidence=max(0.55, float(result.probe_ok_ratio)),
        )
    if not segments:
        return None
    user_pinned = str(result.status).startswith("user_")
    if user_pinned:
        # User locks assert one linear map. Keep the extrapolated audio;
        # do not carve donor head/tail or interior spans as surplus.
        segments = _keeps_from_linear_cuts(
            start_base=0.0,
            end_base=float(base_duration),
            start_donor=max(0.0, float(result.offset_seconds)),
            speed=float(result.speed),
            offset=float(result.offset_seconds),
            surplus=[],
            missing=[],
            donor_end=float(donor_duration),
            confidence=max(0.55, float(result.probe_ok_ratio)),
        )
        unrelated = []
        missing = []
    else:
        unrelated = [
            TimelineInterval(
                start=max(0.0, a),
                end=min(donor_duration, b),
                timeline="donor",
                reason="head_tail_surplus",
            )
            for a, b in result.surplus_donor
            if b > a
        ]
        missing = [
            TimelineInterval(
                start=max(0.0, a),
                end=min(base_duration, b),
                timeline="base",
                reason="head_tail_missing",
            )
            for a, b in result.missing_base
            if b > a
        ]
    strategy = (
        SyncStrategyLevel.PIECEWISE
        if len(segments) > 1 or unrelated or missing
        else SyncStrategyLevel.CONSTANT_SPEED
    )
    auto_linear = str(result.status).startswith("auto_linear")
    notes = [
        (
            "User-pinned head/tail lock; dense curve-walk skipped."
            if user_pinned
            else (
                "Automatic linear head/tail lock; dense curve-walk skipped."
                if auto_linear and (result.accepted or force)
                else (
                    "Strategy-0 head/tail lock forced; dense curve-walk skipped."
                    if force and not result.accepted
                    else "Strategy-0 head/tail lock accepted; dense curve-walk skipped."
                )
            )
        ),
        *result.notes,
        "Head/tail line extrapolated to the base start and end.",
        (
            "User-pinned head/tail lock keeps extrapolated donor audio; "
            "no surplus carve."
            if user_pinned
            else "Head/tail donor head is kept on the extrapolated line."
        ),
        "Jobs run fine-warp after this recipe unless --skip-fine-warp is set.",
    ]
    if force and not result.accepted:
        notes.insert(
            1,
            f"Forced despite strategy-0 status {result.status}.",
        )
    return AlignmentDocument(
        base_path=base_path,
        donor_path=donor_path,
        strategy=strategy,
        confidence=min(1.0, max(0.55, float(result.probe_ok_ratio))),
        global_offset_seconds=float(result.offset_seconds),
        global_speed=float(result.speed),
        segments=segments,
        missing_base_intervals=missing,
        unrelated_donor_intervals=unrelated,
        notes=notes,
        evidence={
            "head_tail_lock": 1,
            "head_tail_forced": int(bool(force and not result.accepted)),
            "head_tail_user_pinned": int(user_pinned),
            "head_tail_auto_linear": int(auto_linear),
            "head_tail_status": result.status,
            "head_tail_probe_ok_ratio": float(result.probe_ok_ratio),
            "head_tail_surplus_spans": len(result.surplus_donor),
            "head_tail_missing_spans": len(result.missing_base),
            **(
                {
                    "head_lock_base": float(result.start.base_time),
                    "head_lock_donor": float(result.start.donor_time),
                }
                if result.start is not None
                else {}
            ),
            **(
                {
                    "tail_lock_base": float(result.end.base_time),
                    "tail_lock_donor": float(result.end.donor_time),
                }
                if result.end is not None
                else {}
            ),
        },
    )


def _trusted_user_lock(*, base_time: float, donor_time: float, speed: float) -> ContentLock:
    return ContentLock(
        base_time=float(base_time),
        donor_time=float(donor_time),
        speed=float(speed),
        mean_distance=0.0,
        runner_up_distance=64.0,
        unique=True,
        bidirectional_ok=True,
        window_seconds=1.0,
        activity_score=1.0,
    )


def _shot_times_from_report(report: object, *, role: str) -> list[float]:
    from jarvis_media_processor.video.models import VisualMatchReport
    from jarvis_media_processor.video.shots import shot_boundary_times

    if not isinstance(report, VisualMatchReport):
        raise TypeError("report must be a VisualMatchReport")
    listed = report.base_shot_times if role == "base" else report.donor_shot_times
    if listed:
        return [float(t) for t in listed]
    frames = report.base_frames if role == "base" else report.donor_frames
    min_distance = int(report.params.get("shot_min_distance", 20) or 20)
    return sorted(shot_boundary_times(frames, min_distance=min_distance))


def evaluate_user_head_tail_locks(
    spec: UserHeadTailLockSpec,
    *,
    base_shot_times: Sequence[float] | None = None,
    donor_shot_times: Sequence[float] | None = None,
) -> HeadTailLockResult:
    """Build a trusted linear map from user-pinned head/tail times."""
    spec.validate()
    notes: list[str] = []
    head_base = float(spec.head_base)
    head_donor = float(spec.head_donor)
    tail_base = float(spec.tail_base)
    tail_donor = float(spec.tail_donor)
    if spec.shot_cut:
        if base_shot_times is None or donor_shot_times is None:
            raise HeadTailLockError("Shot-cut locks need detected shot times on both timelines.")
        window = float(spec.shot_window_seconds)
        head_base = resolve_unique_shot_cut(
            base_shot_times,
            spec.head_base,
            timeline="base head",
            window_seconds=window,
        )
        head_donor = resolve_unique_shot_cut(
            donor_shot_times,
            spec.head_donor,
            timeline="donor head",
            window_seconds=window,
        )
        tail_base = resolve_unique_shot_cut(
            base_shot_times,
            spec.tail_base,
            timeline="base tail",
            window_seconds=window,
        )
        tail_donor = resolve_unique_shot_cut(
            donor_shot_times,
            spec.tail_donor,
            timeline="donor tail",
            window_seconds=window,
        )
        notes.append(
            "Shot-cut locks trusted unique cuts in the named windows; "
            "cross-version appearance was not compared."
        )
        notes.append(
            f"Resolved shot cuts: head base={head_base:.3f}s donor={head_donor:.3f}s; "
            f"tail base={tail_base:.3f}s donor={tail_donor:.3f}s."
        )
    else:
        notes.append(
            "User-pinned lock times used as given (second precision); "
            "no shot-cut snap."
        )

    resolved = UserHeadTailLockSpec(
        head_base=head_base,
        head_donor=head_donor,
        tail_base=tail_base,
        tail_donor=tail_donor,
        shot_cut=spec.shot_cut,
        shot_window_seconds=spec.shot_window_seconds,
    )
    resolved.validate()
    start = _trusted_user_lock(base_time=head_base, donor_time=head_donor, speed=1.0)
    end = _trusted_user_lock(base_time=tail_base, donor_time=tail_donor, speed=1.0)
    fitted = two_point_map(start, end)
    if fitted is None:
        raise HeadTailLockError("User head/tail locks do not span enough timeline to fit a map.")
    speed, offset = fitted
    start = _trusted_user_lock(base_time=head_base, donor_time=head_donor, speed=speed)
    end = _trusted_user_lock(base_time=tail_base, donor_time=tail_donor, speed=speed)
    notes.append(
        f"User head/tail map speed={speed:.6f} offset={offset:.3f}s; "
        "interior uses the same line and edges are extrapolated."
    )
    return HeadTailLockResult(
        start=start,
        end=end,
        speed=speed,
        offset_seconds=offset,
        accepted=True,
        status="user_shot_cut" if spec.shot_cut else "user_pinned",
        notes=notes,
        probe_ok_ratio=1.0,
        median_residual_seconds=0.0,
    )


def _dense_shot_times_for_locks(
    report: object,
    spec: UserHeadTailLockSpec,
    *,
    role: str,
    workspace: Path | None,
    settings: object | None,
) -> list[float]:
    """Detect shot cuts in each named lock window at frame precision."""
    from jarvis_media_processor.video.models import VisualMatchReport
    from jarvis_media_processor.video.shots import detect_shot_times_in_span

    if not isinstance(report, VisualMatchReport):
        raise TypeError("report must be a VisualMatchReport")
    media = report.base_path if role == "base" else report.donor_path
    if workspace is None or not Path(media).is_file():
        return _shot_times_from_report(report, role=role)
    named = (
        (spec.head_base, spec.tail_base)
        if role == "base"
        else (spec.head_donor, spec.tail_donor)
    )
    times: list[float] = []
    window = float(spec.shot_window_seconds)
    for index, named_second in enumerate(named):
        lo, hi = second_window(named_second, window_seconds=window)
        span_dir = Path(workspace) / f"{role}_{index}"
        times.extend(
            detect_shot_times_in_span(
                str(media),
                str(span_dir),
                start_seconds=lo,
                end_seconds=hi,
                role=role,
                settings=settings,
            )
        )
    return sorted(set(times))


def evaluate_user_head_tail_locks_from_report(
    report: object,
    spec: UserHeadTailLockSpec,
    *,
    workspace: Path | None = None,
    settings: object | None = None,
) -> HeadTailLockResult:
    """Resolve user locks against a visual perception report."""
    if spec.shot_cut:
        base_shots = _dense_shot_times_for_locks(
            report,
            spec,
            role="base",
            workspace=workspace,
            settings=settings,
        )
        donor_shots = _dense_shot_times_for_locks(
            report,
            spec,
            role="donor",
            workspace=workspace,
            settings=settings,
        )
    else:
        base_shots = None
        donor_shots = None
    return evaluate_user_head_tail_locks(
        spec,
        base_shot_times=base_shots,
        donor_shot_times=donor_shots,
    )


def evaluate_head_tail_lock_from_report(report: object) -> HeadTailLockResult:
    """Run strategy-0 against a visual match report."""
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
    return evaluate_head_tail_lock_alignment(
        report.base_frames,
        report.donor_frames,
        base_activity=base_env,
        donor_activity=donor_env,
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
