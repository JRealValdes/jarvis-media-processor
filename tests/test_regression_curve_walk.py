"""Slow/nightly: re-run title curve-walk from frozen envelopes + pHashes."""

from __future__ import annotations

import pytest

from jarvis_media_processor.regression.replay import regression_fixtures_root
from jarvis_media_processor.regression.walk import (
    intervals_close,
    load_walk_fixture,
    replay_curve_walk,
)


def _walk_slugs() -> list[str]:
    root = regression_fixtures_root()
    if not root.is_dir():
        return []
    return sorted(p.parent.name for p in root.glob("*/walk.json"))


@pytest.mark.slow
@pytest.mark.parametrize("slug", _walk_slugs())
def test_title_curve_walk_matches_frozen_exclusions(slug: str) -> None:
    fixture = load_walk_fixture(slug)
    assert fixture.base_activity_values, f"{slug}: missing activity envelopes"
    assert fixture.base_frames and fixture.donor_frames, f"{slug}: missing pHash frames"
    if fixture.curve_walk_skipped:
        assert not fixture.expected_unrelated_donor_intervals
        assert not fixture.expected_missing_base_intervals
        return

    _pairs, _sync, unrelated, missing, _locks, _notes = replay_curve_walk(fixture)

    assert intervals_close(
        unrelated,
        fixture.expected_unrelated_donor_intervals,
        time_tol=0.5,
    ), (
        f"{slug}: unrelated mismatch\n"
        f" got={[ (u.start, u.end) for u in unrelated ]}\n"
        f" want={[ (u.start, u.end) for u in fixture.expected_unrelated_donor_intervals ]}"
    )
    assert intervals_close(
        missing,
        fixture.expected_missing_base_intervals,
        time_tol=0.5,
    ), (
        f"{slug}: missing-base mismatch\n"
        f" got={[ (u.start, u.end) for u in missing ]}\n"
        f" want={[ (u.start, u.end) for u in fixture.expected_missing_base_intervals ]}"
    )
