"""Tests for pHash frame confirmation helpers."""

from __future__ import annotations

from pathlib import Path

from jarvis_media_processor.video.confirm import make_frame_confirmer, nearest_frame
from jarvis_media_processor.video.models import SampledFrame


def _frame(t: float, phash: str = "aaaaaaaaaaaaaaaa") -> SampledFrame:
    return SampledFrame(time_seconds=t, path=Path(f"{t}.png"), phash=phash)


def test_nearest_frame_bisect_on_sorted_times() -> None:
    frames = [_frame(float(i)) for i in range(0, 100)]
    hit = nearest_frame(frames, 37.4)
    assert hit is not None
    assert hit.time_seconds == 37.0


def test_make_frame_confirmer_matches_identical_phash() -> None:
    base = [_frame(float(i), "abcdabcdabcdabcd") for i in range(0, 20)]
    donor = [_frame(float(i) + 1.0, "abcdabcdabcdabcd") for i in range(0, 20)]
    confirm = make_frame_confirmer(base, donor, max_distance=0, max_time_delta=1.5)
    assert confirm(5.0, 6.0) is True
    assert confirm(5.0, 50.0) is False
