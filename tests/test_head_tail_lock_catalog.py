"""Catalog replay for the head/tail lock strategy-0 prototype (walk fixtures)."""

from __future__ import annotations

import pytest

from jarvis_media_processor.alignment.head_tail_lock import (
    evaluate_head_tail_lock_from_walk_fixture,
)
from jarvis_media_processor.regression import load_skeleton
from jarvis_media_processor.regression.replay import regression_fixtures_root
from jarvis_media_processor.regression.walk import load_walk_fixture


def _walk_slugs() -> list[str]:
    root = regression_fixtures_root()
    if not root.is_dir():
        return []
    return sorted(p.parent.name for p in root.glob("*/walk.json"))


@pytest.mark.slow
@pytest.mark.parametrize("slug", _walk_slugs())
def test_head_tail_lock_catalog_replay_is_consistent(slug: str) -> None:
    fixture = load_walk_fixture(slug)
    skeleton = load_skeleton(slug)
    result = evaluate_head_tail_lock_from_walk_fixture(fixture)

    assert result.status in {
        "accepted_linear",
        "accepted_linear_with_cuts",
        "linear_with_cuts",
        "rejected",
        "missing_lock",
        "degenerate_span",
        "speed_out_of_range",
    }
    if slug == "anchor-10":
        assert result.accepted is False
        return
    if not result.accepted:
        return

    assert result.speed is not None
    assert result.start is not None and result.end is not None
    golden_speeds = sorted(seg.speed for seg in skeleton.expected_segments)
    golden_speed = golden_speeds[len(golden_speeds) // 2]
    assert result.speed == pytest.approx(golden_speed, abs=0.015)
    assert result.probe_ok_ratio >= 0.7
    assert result.offset_seconds is not None

    def _map(segments: list, base_t: float) -> float | None:
        for seg in segments:
            if seg.base_start - 1e-6 <= base_t <= seg.base_end + 1e-6:
                return float(seg.speed) * base_t + float(seg.offset_seconds)
        return None

    # Listen-OK recipes are the reference, not walk surplus/missing labels.
    residuals: list[float] = []
    golden = list(skeleton.expected_segments)
    cheap = list(result.keep_segments)
    t = golden[0].base_start
    t_end = golden[-1].base_end
    while t <= t_end + 1e-9:
        golden_donor = _map(golden, t)
        if golden_donor is not None:
            if cheap:
                cheap_donor = _map(cheap, t)
            else:
                cheap_donor = float(result.speed) * t + float(result.offset_seconds)
            if cheap_donor is not None:
                residuals.append(abs(cheap_donor - golden_donor))
        t += 5.0
    assert residuals
    residuals.sort()
    p90 = residuals[min(len(residuals) - 1, int(round(0.9 * (len(residuals) - 1))))]
    assert p90 <= 2.0
