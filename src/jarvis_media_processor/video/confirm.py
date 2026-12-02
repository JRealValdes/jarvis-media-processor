"""Confirm hypothesized timeline pairs by comparing actual frame content."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Callable, Sequence

from jarvis_media_processor.video.hashing import phash_distance
from jarvis_media_processor.video.models import SampledFrame


def nearest_frame(
    frames: Sequence[SampledFrame],
    time_seconds: float,
) -> SampledFrame | None:
    """Return the sampled frame closest to ``time_seconds``.

    ``frames`` must be sorted by non-decreasing ``time_seconds`` (visual
    extract order). Uses binary search so curve-walk confirmation stays cheap.
    """
    n = len(frames)
    if n == 0:
        return None
    if n == 1:
        return frames[0]
    times = [f.time_seconds for f in frames]
    idx = bisect_left(times, time_seconds)
    candidates: list[SampledFrame] = []
    if idx < n:
        candidates.append(frames[idx])
    if idx > 0:
        candidates.append(frames[idx - 1])
    return min(candidates, key=lambda f: abs(f.time_seconds - time_seconds))


def frame_distance_at(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_time: float,
    donor_time: float,
) -> int | None:
    """pHash Hamming distance between nearest frames at the given times."""
    base = nearest_frame(base_frames, base_time)
    donor = nearest_frame(donor_frames, donor_time)
    if base is None or donor is None:
        return None
    return phash_distance(base.phash, donor.phash)


def frames_match_at(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    base_time: float,
    donor_time: float,
    max_distance: int = 12,
    max_time_delta: float = 2.0,
) -> bool:
    """True when nearest frames look alike and are close to the requested times."""
    base = nearest_frame(base_frames, base_time)
    donor = nearest_frame(donor_frames, donor_time)
    if base is None or donor is None:
        return False
    if abs(base.time_seconds - base_time) > max_time_delta:
        return False
    if abs(donor.time_seconds - donor_time) > max_time_delta:
        return False
    return phash_distance(base.phash, donor.phash) <= max_distance


def make_frame_confirmer(
    base_frames: Sequence[SampledFrame],
    donor_frames: Sequence[SampledFrame],
    *,
    max_distance: int = 12,
    max_time_delta: float = 2.0,
) -> Callable[[float, float], bool]:
    """Build ``(base_time, donor_time) -> bool`` using sampled frame pHashes.

    Indexes sample times once so each probe is O(log n) instead of scanning
    the full frame list (important for title-length curve walks).
    """
    base_list = list(base_frames)
    donor_list = list(donor_frames)
    base_times = [f.time_seconds for f in base_list]
    donor_times = [f.time_seconds for f in donor_list]

    def _nearest(
        frames: list[SampledFrame],
        times: list[float],
        t: float,
    ) -> SampledFrame | None:
        if not frames:
            return None
        idx = bisect_left(times, t)
        candidates: list[SampledFrame] = []
        if idx < len(frames):
            candidates.append(frames[idx])
        if idx > 0:
            candidates.append(frames[idx - 1])
        return min(candidates, key=lambda f: abs(f.time_seconds - t))

    def _confirm(base_time: float, donor_time: float) -> bool:
        base = _nearest(base_list, base_times, base_time)
        donor = _nearest(donor_list, donor_times, donor_time)
        if base is None or donor is None:
            return False
        if abs(base.time_seconds - base_time) > max_time_delta:
            return False
        if abs(donor.time_seconds - donor_time) > max_time_delta:
            return False
        return phash_distance(base.phash, donor.phash) <= max_distance

    return _confirm
