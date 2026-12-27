"""Tests for line-first automatic head/tail locks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from jarvis_media_processor.alignment.auto_linear_lock import (
    estimate_best_linear_activity_map,
    evaluate_auto_linear_lock_alignment,
    snap_unique_shot_cut_near,
)
from jarvis_media_processor.alignment.detect import _automatic_head_tail_lock
from jarvis_media_processor.alignment.head_tail_lock import (
    alignment_from_head_tail_lock,
    evaluate_head_tail_lock_alignment,
)
from jarvis_media_processor.video.activity import (
    ActivityEnvelope,
    build_activity_envelope,
)
from jarvis_media_processor.video.models import SampledFrame, VisualMatchReport


def _hash_for(index: int) -> str:
    value = (0x9E3779B97F4A7C15 * (index + 1)) & 0xFFFFFFFFFFFFFFFF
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
) -> tuple[list[SampledFrame], list[SampledFrame]]:
    content = base_duration
    base_times = [float(i) for i in range(content)]
    base_hashes = [_hash_for(i) for i in range(content)]
    donor_content_times = [donor_head + speed * i for i in range(content)]
    donor_times = [float(i) for i in range(donor_head)] + donor_content_times
    donor_hashes = [_hash_for(20_000 + i) for i in range(donor_head)]
    donor_hashes.extend(_hash_for(i) for i in range(content))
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


def _invert_hash(value: str) -> str:
    return f"{int(value, 16) ^ 0xFFFFFFFFFFFFFFFF:016x}"


def _invert_frames(frames):
    return [
        frame.model_copy(update={"phash": _invert_hash(frame.phash)})
        for frame in frames
    ]


def test_activity_line_recovers_pal_speed_and_offset() -> None:
    speed = 0.959
    donor_head = 12
    base, donor = _linear_pair(base_duration=320, speed=speed, donor_head=donor_head)
    line = estimate_best_linear_activity_map(
        build_activity_envelope(base),
        build_activity_envelope(donor),
    )
    assert abs(line.speed - speed) < 0.008
    assert abs(line.offset_seconds - float(donor_head)) < 3.0
    assert line.score >= 0.25


def test_auto_linear_lock_accepts_matching_linear_title() -> None:
    base, donor = _linear_pair(base_duration=320, donor_head=10)
    result = evaluate_auto_linear_lock_alignment(base, donor, probe_count=8)
    assert result.accepted
    assert result.status.startswith("auto_linear")
    assert result.speed is not None
    assert abs(result.speed - 1.0) < 0.02
    doc = alignment_from_head_tail_lock(
        result, base_duration=329.0, donor_duration=329.0
    )
    assert doc is not None
    assert doc.evidence.get("head_tail_auto_linear") == 1
    assert any("Automatic linear" in note for note in doc.notes)


def test_auto_linear_lock_accepts_high_phash_distance_copies() -> None:
    base, donor = _linear_pair(base_duration=320, speed=0.96, donor_head=24)
    donor = _invert_frames(donor)
    appearance = evaluate_head_tail_lock_alignment(
        base, donor, window_seconds=32.0, probe_count=8
    )
    assert appearance.accepted is False
    result = evaluate_auto_linear_lock_alignment(base, donor, probe_count=8)
    assert result.accepted
    assert result.speed is not None
    assert abs(result.speed - 0.96) < 0.02
    assert any("without appearance veto" in note for note in result.notes)


def test_auto_linear_lock_rejects_recut_title() -> None:
    base_times = [float(i) for i in range(320)]
    base_hashes = [_hash_for(i) for i in range(320)]
    donor_hashes = [_hash_for(i) for i in range(160)] + [_hash_for(500 + i) for i in range(160)]
    donor_times = [float(i) for i in range(320)]
    result = evaluate_auto_linear_lock_alignment(
        _frames(base_times, base_hashes, role="base"),
        _frames(donor_times, donor_hashes, role="donor"),
        probe_count=8,
    )
    assert result.accepted is False


def test_auto_linear_lock_accepts_pal_title() -> None:
    base, donor = _linear_pair(base_duration=320, speed=0.959, donor_head=12)
    result = evaluate_auto_linear_lock_alignment(base, donor, probe_count=8)
    assert result.accepted
    assert result.speed is not None
    assert abs(result.speed - 0.959) < 0.02
    assert result.offset_seconds is not None
    assert abs(result.offset_seconds - 12.0) < 3.0


def test_auto_linear_lock_ignores_false_tail_peak() -> None:
    donor_head = 10
    base, donor = _linear_pair(base_duration=320, donor_head=donor_head)
    base_env = build_activity_envelope(base)
    donor_env = build_activity_envelope(donor)
    false_values = np.array(donor_env.values, dtype=np.float64, copy=True)
    tail_window = 24
    true_tail_start = donor_head + 320 - tail_window
    false_start = 40
    false_values[false_start : false_start + tail_window] = (
        donor_env.values[true_tail_start : true_tail_start + tail_window] + 0.2
    )
    false_donor = ActivityEnvelope(
        times=np.asarray(donor_env.times, dtype=np.float64),
        values=false_values,
        sample_period=donor_env.sample_period,
    )
    result = evaluate_auto_linear_lock_alignment(
        base,
        donor,
        base_activity=base_env,
        donor_activity=false_donor,
        probe_count=8,
    )
    assert result.accepted
    assert result.end is not None
    predicted_tail = float(result.end.base_time) + float(donor_head)
    assert abs(result.end.donor_time - predicted_tail) < 4.0
    assert result.end.donor_time > 280.0
    assert abs(result.end.donor_time - float(false_start)) > 20.0


def test_automatic_fallback_uses_linear_when_appearance_misses() -> None:
    base, donor = _linear_pair(base_duration=320, speed=0.96, donor_head=24)
    donor = _invert_frames(donor)
    report = VisualMatchReport(
        base_path=Path("base.mkv"),
        donor_path=Path("donor.mkv"),
        base_frames=base,
        donor_frames=donor,
        matches=[],
        params={"activity_sample_period": 1.0, "match_method": "perception_only"},
    )
    appearance = evaluate_head_tail_lock_alignment(
        base, donor, window_seconds=32.0, probe_count=8
    )
    assert appearance.accepted is False
    result = _automatic_head_tail_lock(report, auto_linear_lock=False)
    assert result.accepted
    assert str(result.status).startswith("auto_linear")
    assert any("fallback" in note.lower() for note in result.notes)


def test_snap_unique_shot_cut_near_keeps_time_when_ambiguous() -> None:
    assert snap_unique_shot_cut_near([10.0, 84.2, 200.0], 84.0) == 84.2
    assert snap_unique_shot_cut_near([83.4, 84.6], 84.0) == 84.0
    assert snap_unique_shot_cut_near([10.0, 200.0], 84.0) == 84.0
