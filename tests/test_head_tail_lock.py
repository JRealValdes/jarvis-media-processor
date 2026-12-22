"""Synthetic tests for the head/tail content-lock prototype."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jarvis_media_processor.alignment.head_tail_lock import (
    ContentLock,
    evaluate_head_tail_lock_alignment,
    find_head_lock,
    find_tail_lock,
    two_point_map,
)
from jarvis_media_processor.video.models import SampledFrame


def _hash_for(index: int) -> str:
    # Spread bits so consecutive indices are far apart in Hamming space.
    value = (0x9E3779B97F4A7C15 * (index + 1)) & 0xFFFFFFFFFFFFFFFF
    # Avoid degenerate all-zero / all-ones patterns.
    if value in {0, 0xFFFFFFFFFFFFFFFF}:
        value = 0xA5A5A5A5A5A5A5A5
    return f"{value:016x}"


def _frames(times: list[float], hashes: list[str], *, role: str) -> list[SampledFrame]:
    return [
        SampledFrame(
            time_seconds=t,
            path=Path(f"{role}_{i}.png"),
            phash=h,
            role=role,
        )
        for i, (t, h) in enumerate(zip(times, hashes, strict=True))
    ]


def _linear_pair(
    *,
    base_duration: int = 180,
    speed: float = 1.0,
    donor_head: int = 0,
    base_head: int = 0,
    logo_prefix: int = 0,
) -> tuple[list[SampledFrame], list[SampledFrame]]:
    content = base_duration
    base_times = [float(i) for i in range(base_head + logo_prefix + content)]
    base_hashes: list[str] = []
    for i in range(base_head + logo_prefix):
        base_hashes.append(
            "0000000000000000" if i < logo_prefix or base_head else _hash_for(10_000 + i)
        )
    for i in range(content):
        base_hashes.append(_hash_for(i))

    donor_content_times = [donor_head + speed * i for i in range(content)]
    donor_times = [float(i) for i in range(donor_head)] + donor_content_times
    donor_hashes = [_hash_for(20_000 + i) for i in range(donor_head)]
    donor_hashes.extend(_hash_for(i) for i in range(content))
    # Pad donor to 1 fps-like samples when speed != 1 by nearest content hash.
    if abs(speed - 1.0) > 1e-6:
        donor_end = int(np.ceil(donor_times[-1]))
        sampled_t = [float(t) for t in range(donor_end + 1)]
        sampled_h: list[str] = []
        for t in sampled_t:
            if t < donor_head:
                sampled_h.append(_hash_for(20_000 + int(t)))
                continue
            content_i = int(round((t - donor_head) / speed))
            content_i = min(max(content_i, 0), content - 1)
            sampled_h.append(_hash_for(content_i))
        donor_times = sampled_t
        donor_hashes = sampled_h
    return (
        _frames(base_times, base_hashes, role="base"),
        _frames(donor_times, donor_hashes, role="donor"),
    )


def test_two_point_map_recovers_speed_and_offset() -> None:
    start = ContentLock(10.0, 4.0, 1.0, 0.0, 20.0, True, True, 16.0)
    end = ContentLock(110.0, 104.0, 1.0, 0.0, 20.0, True, True, 16.0)
    fitted = two_point_map(start, end)
    assert fitted is not None
    speed, offset = fitted
    assert speed == 1.0
    assert offset == -6.0


def test_head_lock_skips_degenerate_logo_and_finds_shared_content() -> None:
    base, donor = _linear_pair(logo_prefix=8, donor_head=0)
    lock = find_head_lock(base, donor, window_seconds=32.0)
    assert lock is not None
    assert lock.base_time >= 6.0
    assert abs((lock.donor_time - lock.base_time) + 8.0) <= 3.0
    assert lock.unique


def test_head_lock_finds_donor_with_long_unrelated_head() -> None:
    base, donor = _linear_pair(donor_head=40)
    lock = find_head_lock(base, donor, window_seconds=32.0)
    assert lock is not None
    assert abs(lock.donor_time - (lock.base_time + 40.0)) <= 3.0


def test_tail_lock_locks_shared_tail() -> None:
    base, donor = _linear_pair(base_duration=240, donor_head=12)
    lock = find_tail_lock(base, donor, window_seconds=32.0)
    assert lock is not None
    assert abs((lock.donor_time - lock.base_time) - 12.0) <= 3.0


def test_linear_title_is_accepted() -> None:
    base, donor = _linear_pair(base_duration=200, donor_head=15)
    result = evaluate_head_tail_lock_alignment(base, donor, window_seconds=32.0, probe_count=8)
    assert result.start is not None and result.end is not None
    assert result.speed is not None
    assert abs(result.speed - 1.0) < 0.02
    assert result.accepted
    assert result.status == "accepted_linear"
    assert result.probe_ok_ratio >= 0.7


def test_pal_speed_title_is_accepted() -> None:
    speed = 0.96
    base, donor = _linear_pair(base_duration=220, speed=speed, donor_head=5)
    result = evaluate_head_tail_lock_alignment(base, donor, window_seconds=32.0, probe_count=8)
    assert result.speed is not None
    assert abs(result.speed - speed) < 0.03
    assert result.status in {"accepted_linear", "linear_with_cuts"}
    assert result.probe_ok_ratio >= 0.6


def test_recut_title_is_rejected() -> None:
    base_times = [float(i) for i in range(240)]
    base_hashes = [_hash_for(i) for i in range(240)]
    # Donor plays first half, then a different edit of the second half.
    donor_hashes = [_hash_for(i) for i in range(120)] + [_hash_for(500 + i) for i in range(120)]
    donor_times = [float(i) for i in range(240)]
    result = evaluate_head_tail_lock_alignment(
        _frames(base_times, base_hashes, role="base"),
        _frames(donor_times, donor_hashes, role="donor"),
        window_seconds=32.0,
        probe_count=8,
    )
    assert result.accepted is False
    assert result.status in {"rejected", "missing_lock", "linear_with_cuts"}
    if result.status == "linear_with_cuts":
        assert result.probe_ok_ratio < 0.7
