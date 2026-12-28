"""CI regression: replay frozen title skeletons without media files."""

from __future__ import annotations

import pytest

from jarvis_media_processor.alignment.estimate import _map_keep_to_segment
from jarvis_media_processor.regression import (
    load_skeleton,
    plan_placements_from_skeleton,
    replay_alignment_from_skeleton,
)
from jarvis_media_processor.regression.replay import (
    regression_fixtures_root,
    skeleton_path,
)

_DURATION_TOL = 0.05
_SPEED_RATIO_TOL = 0.01


def _catalog_slugs() -> list[str]:
    root = regression_fixtures_root()
    if not root.is_dir():
        return []
    return sorted(p.parent.name for p in root.glob("*/skeleton.json"))


def _duration_compatible(base_span: float, donor_span: float, *, speed: float) -> bool:
    if base_span <= 0:
        return False
    return abs((donor_span / base_span) - speed) <= _SPEED_RATIO_TOL


def _assert_segments_close(actual, expected, *, time_tol: float = 0.05) -> None:
    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        assert got.base_start == pytest.approx(want.base_start, abs=time_tol)
        assert got.base_end == pytest.approx(want.base_end, abs=time_tol)
        assert got.donor_start == pytest.approx(want.donor_start, abs=time_tol)
        assert got.donor_end == pytest.approx(want.donor_end, abs=time_tol)
        assert got.speed == pytest.approx(want.speed, abs=1e-4)
        assert got.offset_seconds == pytest.approx(want.offset_seconds, abs=time_tol)


@pytest.mark.parametrize("slug", _catalog_slugs())
def test_align_replay_matches_expected_segments(slug: str) -> None:
    skeleton = load_skeleton(slug)
    if skeleton.head_tail_lock is None:
        assert skeleton.matches, f"{slug}: skeleton must include visual matches"
    else:
        assert skeleton.head_tail_lock.tail_base > skeleton.head_tail_lock.head_base
    assert skeleton.expected_segments, f"{slug}: missing expected segments"

    doc = replay_alignment_from_skeleton(skeleton)
    _assert_segments_close(doc.segments, skeleton.expected_segments)

    for seg in doc.segments:
        assert _duration_compatible(
            seg.base_end - seg.base_start,
            seg.donor_end - seg.donor_start,
            speed=seg.speed,
        )


@pytest.mark.parametrize("slug", _catalog_slugs())
def test_reconstruct_plan_from_expected_recipe(slug: str) -> None:
    skeleton = load_skeleton(slug)
    placements = plan_placements_from_skeleton(skeleton, use_expected=True)
    assert placements
    assert len(placements) == len(skeleton.expected_segments)
    for place, seg in zip(placements, skeleton.expected_segments, strict=True):
        assert place.base_start == pytest.approx(seg.base_start, abs=_DURATION_TOL)
        assert place.donor_start == pytest.approx(seg.donor_start, abs=_DURATION_TOL)
        assert place.speed == pytest.approx(seg.speed, abs=1e-4)
        assert _duration_compatible(
            place.base_end - place.base_start,
            place.donor_end - place.donor_start,
            speed=place.speed,
        )


def test_regression_catalog_nonempty() -> None:
    assert _catalog_slugs(), "expected at least one tests/fixtures/regression/*/skeleton.json"


@pytest.mark.skipif(
    not skeleton_path("anchor-03").is_file(),
    reason="anchor-03 skeleton missing",
)
def test_anchor_03_head_segment_is_clamped_not_chipmunk() -> None:
    """Large positive offset: donor_start must re-derive to offset (no chipmunk)."""
    skeleton = load_skeleton("anchor-03")
    head = skeleton.expected_segments[0]
    assert head.base_start == pytest.approx(0.0, abs=1e-6)
    assert head.offset_seconds == pytest.approx(1477.666, abs=0.05)
    assert head.donor_start == pytest.approx(head.offset_seconds, abs=0.05)
    ratio = (head.donor_end - head.donor_start) / (head.base_end - head.base_start)
    assert ratio == pytest.approx(head.speed, abs=_SPEED_RATIO_TOL)

    seg = _map_keep_to_segment(
        169.92,
        head.donor_end,
        speed=head.speed,
        offset=head.offset_seconds,
        confidence=0.91,
        base_duration=skeleton.base.duration_seconds,
        donor_duration=skeleton.donor.duration_seconds,
    )
    assert seg is not None
    assert seg.donor_start == pytest.approx(head.offset_seconds, abs=0.05)
    assert _duration_compatible(
        seg.base_end - seg.base_start,
        seg.donor_end - seg.donor_start,
        speed=head.speed,
    )
