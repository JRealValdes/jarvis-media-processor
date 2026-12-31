"""Synthetic tests for the head/tail content-lock prototype."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from jarvis_media_processor.alignment.head_tail_lock import (
    ContentLock,
    HeadTailLockError,
    HeadTailLockResult,
    UserHeadTailLockSpec,
    alignment_from_head_tail_lock,
    evaluate_head_tail_lock_alignment,
    evaluate_user_head_tail_locks,
    find_head_lock,
    find_tail_lock,
    parse_user_head_tail_locks,
    resolve_unique_shot_cut,
    trailing_credits_seconds,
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


def _append_credits(
    frames: list[SampledFrame],
    *,
    seconds: int,
    role: str,
    hash_value: str = "f0f0f0f0f0f0f0f0",
) -> list[SampledFrame]:
    start = int(frames[-1].time_seconds) + 1
    extra = _frames(
        [float(t) for t in range(start, start + seconds)],
        [hash_value] * seconds,
        role=role,
    )
    return [*frames, *extra]


def test_trailing_credits_are_detected() -> None:
    base, _donor = _linear_pair(base_duration=180)
    credited = _append_credits(base, seconds=80, role="base")
    assert trailing_credits_seconds(credited) >= 48.0


def test_tail_lock_skips_unshared_credits() -> None:
    base, donor = _linear_pair(base_duration=220, donor_head=10)
    base = _append_credits(base, seconds=150, role="base", hash_value="aaaaaaaaaaaaaaaa")
    donor = _append_credits(donor, seconds=150, role="donor", hash_value="bbbbbbbbbbbbbbbb")
    lock = find_tail_lock(base, donor, window_seconds=32.0, head_search_seconds=200.0)
    result = evaluate_head_tail_lock_alignment(base, donor, window_seconds=32.0, probe_count=8)
    assert lock is not None
    assert lock.base_time < 220.0
    assert result.end is not None
    assert result.end.base_time < 230.0
    assert result.status in {
        "accepted_linear",
        "accepted_linear_with_cuts",
        "linear_with_cuts",
    }


def test_midroll_surplus_is_recovered() -> None:
    base_times = [float(i) for i in range(300)]
    base_hashes = [_hash_for(i) for i in range(300)]
    donor_hashes = (
        [_hash_for(i) for i in range(120)]
        + [_hash_for(800 + i) for i in range(24)]
        + [_hash_for(i) for i in range(120, 300)]
    )
    donor_times = [float(i) for i in range(len(donor_hashes))]
    result = evaluate_head_tail_lock_alignment(
        _frames(base_times, base_hashes, role="base"),
        _frames(donor_times, donor_hashes, role="donor"),
        window_seconds=32.0,
        probe_count=8,
    )
    assert result.accepted
    assert result.status == "accepted_linear_with_cuts"
    assert result.surplus_donor
    surplus_len = sum(b - a for a, b in result.surplus_donor)
    assert 16.0 <= surplus_len <= 36.0
    doc = alignment_from_head_tail_lock(
        result, base_duration=299.0, donor_duration=float(len(donor_hashes) - 1)
    )
    assert doc is not None
    assert len(doc.segments) >= 2
    assert doc.evidence.get("head_tail_lock") == 1


def test_missing_base_span_is_recovered() -> None:
    # Base inserts 20s of unique picture that the donor never had.
    base_hashes = (
        [_hash_for(i) for i in range(120)]
        + [_hash_for(900 + i) for i in range(20)]
        + [_hash_for(i) for i in range(120, 280)]
    )
    donor_hashes = [_hash_for(i) for i in range(280)]
    result = evaluate_head_tail_lock_alignment(
        _frames([float(i) for i in range(len(base_hashes))], base_hashes, role="base"),
        _frames([float(i) for i in range(len(donor_hashes))], donor_hashes, role="donor"),
        window_seconds=32.0,
        probe_count=8,
    )
    assert result.accepted
    assert result.status == "accepted_linear_with_cuts"
    assert result.missing_base
    missing_len = sum(b - a for a, b in result.missing_base)
    assert 12.0 <= missing_len <= 36.0


def test_linear_accept_emits_alignment_document() -> None:
    base, donor = _linear_pair(base_duration=200, donor_head=15)
    result = evaluate_head_tail_lock_alignment(base, donor, window_seconds=32.0, probe_count=8)
    doc = alignment_from_head_tail_lock(result, base_duration=214.0, donor_duration=214.0)
    assert result.accepted
    assert doc is not None
    assert doc.segments
    assert "Jobs run fine-warp after this recipe unless --skip-fine-warp is set." in doc.notes


def test_rejected_lock_emits_recipe_only_when_forced() -> None:
    result = HeadTailLockResult(
        start=ContentLock(
            base_time=10.0,
            donor_time=12.0,
            speed=1.0,
            mean_distance=4.0,
            runner_up_distance=20.0,
            unique=False,
            bidirectional_ok=True,
            window_seconds=24.0,
        ),
        end=ContentLock(
            base_time=190.0,
            donor_time=192.0,
            speed=1.0,
            mean_distance=4.0,
            runner_up_distance=20.0,
            unique=False,
            bidirectional_ok=True,
            window_seconds=24.0,
        ),
        speed=1.0,
        offset_seconds=2.0,
        accepted=False,
        status="linear_with_cuts",
        probe_ok_ratio=0.6,
    )
    assert (
        alignment_from_head_tail_lock(result, base_duration=200.0, donor_duration=202.0)
        is None
    )
    forced = alignment_from_head_tail_lock(
        result, base_duration=200.0, donor_duration=202.0, force=True
    )
    assert forced is not None
    assert forced.segments
    assert forced.evidence.get("head_tail_forced") == 1
    assert any("Forced despite strategy-0 status linear_with_cuts" in n for n in forced.notes)


def test_unique_shot_cut_in_named_second_is_trusted() -> None:
    assert resolve_unique_shot_cut([10.0, 119.4, 200.0], 119.0, timeline="base") == 119.4


def test_empty_or_ambiguous_shot_cut_second_is_rejected() -> None:
    try:
        resolve_unique_shot_cut([10.0, 200.0], 119.0, timeline="base")
        raise AssertionError("expected empty second to fail")
    except HeadTailLockError as exc:
        assert "No shot cut" in str(exc)
    try:
        resolve_unique_shot_cut([119.1, 119.8], 119.0, timeline="donor")
        raise AssertionError("expected ambiguous second to fail")
    except HeadTailLockError as exc:
        assert "2 shot cuts" in str(exc)


def test_user_shot_cut_locks_fit_line_and_extrapolate_edges() -> None:
    spec = UserHeadTailLockSpec(
        head_base=300.0,
        head_donor=384.0,
        tail_base=5300.0,
        tail_donor=5381.0,
        shot_cut=True,
    )
    result = evaluate_user_head_tail_locks(
        spec,
        base_shot_times=[12.0, 300.2, 5300.7, 5400.0],
        donor_shot_times=[80.0, 384.1, 5381.4],
    )
    assert result.accepted
    assert result.status == "user_shot_cut"
    assert result.start is not None and result.end is not None
    assert result.start.base_time == 300.2
    assert result.start.donor_time == 384.1
    assert result.end.base_time == 5300.7
    assert result.speed is not None and result.offset_seconds is not None
    # Interior interpolation: midpoint stays on the fitted line.
    mid_base = 0.5 * (result.start.base_time + result.end.base_time)
    predicted = result.speed * mid_base + result.offset_seconds
    mid_donor = 0.5 * (result.start.donor_time + result.end.donor_time)
    assert abs(predicted - mid_donor) < 1e-6

    doc = alignment_from_head_tail_lock(
        result, base_duration=5451.0, donor_duration=5534.0
    )
    assert doc is not None
    assert doc.evidence.get("head_tail_user_pinned") == 1
    assert doc.segments[0].base_start == 0.0
    assert doc.segments[-1].base_end == 5451.0
    # Same line extrapolated to t=0: donor ≈ offset.
    assert abs(doc.segments[0].donor_start - max(0.0, result.offset_seconds)) < 0.05
    assert abs(doc.segments[0].speed - result.speed) < 1e-9
    assert any("extrapolated" in note.lower() for note in doc.notes)
    assert doc.unrelated_donor_intervals == []
    assert doc.segments[0].base_start == 0.0


def test_user_pinned_lock_does_not_mark_donor_head_as_surplus() -> None:
    spec = UserHeadTailLockSpec(
        head_base=42.0,
        head_donor=40.0,
        tail_base=5646.0,
        tail_donor=5414.0,
        shot_cut=False,
    )
    result = evaluate_user_head_tail_locks(spec)
    doc = alignment_from_head_tail_lock(
        result, base_duration=5867.795, donor_duration=5626.4
    )
    assert doc is not None
    assert doc.unrelated_donor_intervals == []
    assert len(doc.segments) == 1
    assert doc.segments[0].base_start < 1.0
    assert doc.segments[0].donor_start < 1.0
    assert doc.segments[0].donor_end <= 5626.4 + 1e-6
    base_span = doc.segments[0].base_end - doc.segments[0].base_start
    donor_span = doc.segments[0].donor_end - doc.segments[0].donor_start
    assert donor_span == pytest.approx(doc.segments[0].speed * base_span, abs=0.05)
    assert doc.segments[0].base_end <= 5867.795 + 1e-6


def test_two_second_shot_window_accepts_one_cut() -> None:
    assert (
        resolve_unique_shot_cut([43.2], 42.0, timeline="base", window_seconds=2.0)
        == 43.2
    )
    try:
        resolve_unique_shot_cut([43.2], 42.0, timeline="base", window_seconds=1.0)
        raise AssertionError("expected 1s window to miss a cut in the next second")
    except HeadTailLockError as exc:
        assert "No shot cut" in str(exc)


def test_user_pinned_times_do_not_snap_to_cuts() -> None:
    spec = parse_user_head_tail_locks(
        head_base=100.0,
        head_donor=185.0,
        tail_base=400.0,
        tail_donor=485.0,
        shot_cut=False,
    )
    assert spec is not None
    result = evaluate_user_head_tail_locks(spec)
    assert result.start is not None
    assert result.start.base_time == 100.0
    assert result.start.donor_time == 185.0
    assert result.status == "user_pinned"


def test_head_lock_search_expands_past_first_120s() -> None:
    prefix = 180
    content = 200
    base_hashes = [_hash_for(30_000 + i) for i in range(prefix)] + [
        _hash_for(i) for i in range(content)
    ]
    donor_hashes = [_hash_for(40_000 + i) for i in range(16)] + [
        _hash_for(i) for i in range(content)
    ]
    result = evaluate_head_tail_lock_alignment(
        _frames([float(i) for i in range(len(base_hashes))], base_hashes, role="base"),
        _frames([float(i) for i in range(len(donor_hashes))], donor_hashes, role="donor"),
        window_seconds=32.0,
        probe_count=8,
    )
    assert result.start is not None
    assert result.start.base_time >= 170.0
    assert any("expanding search" in note for note in result.notes)
