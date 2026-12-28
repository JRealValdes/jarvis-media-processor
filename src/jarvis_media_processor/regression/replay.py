"""Load and replay regression skeletons in CI."""

from __future__ import annotations

from pathlib import Path

from jarvis_media_processor.alignment.models import AlignmentDocument, SyncStrategyLevel
from jarvis_media_processor.reconstruct.models import Placement
from jarvis_media_processor.reconstruct.plan import plan_placements
from jarvis_media_processor.regression.pack import (
    replay_from_pack_inputs,
    replay_head_tail_lock,
)
from jarvis_media_processor.regression.skeleton import RegressionSkeleton

# Bundled fixtures live next to tests when installed from the repo checkout.
_REPO_FIXTURES = (
    Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "regression"
)


def regression_fixtures_root() -> Path:
    """Return ``tests/fixtures/regression`` for this checkout."""
    return _REPO_FIXTURES


def skeleton_path(slug: str, *, root: Path | None = None) -> Path:
    """Path to ``<root>/<slug>/skeleton.json``."""
    base = root or regression_fixtures_root()
    return base / slug / "skeleton.json"


def load_skeleton(slug: str, *, root: Path | None = None) -> RegressionSkeleton:
    """Load a bundled (or custom-root) skeleton by slug."""
    path = skeleton_path(slug, root=root)
    if not path.is_file():
        raise FileNotFoundError(f"Regression skeleton not found: {path}")
    return RegressionSkeleton.read_json(path)


def replay_alignment_from_skeleton(skeleton: RegressionSkeleton) -> AlignmentDocument:
    """Re-run visual-first artifact align from frozen evidence."""
    if skeleton.head_tail_lock is not None:
        return replay_head_tail_lock(
            skeleton.head_tail_lock,
            base_duration=skeleton.base.duration_seconds,
            donor_duration=skeleton.donor.duration_seconds,
        )
    return replay_from_pack_inputs(
        base=skeleton.base,
        donor=skeleton.donor,
        matches=skeleton.matches,
        unrelated=skeleton.unrelated_donor_intervals,
        missing=skeleton.missing_base_intervals,
    )


def plan_placements_from_skeleton(
    skeleton: RegressionSkeleton,
    *,
    use_expected: bool = True,
) -> list[Placement]:
    """Build reconstruct placements from expected (or freshly replayed) segments."""
    if use_expected:
        # Expected segments are already post-bridge; do not re-apply raw
        # activity_sync exclusions (those are align-replay inputs only).
        doc = AlignmentDocument(
            strategy=SyncStrategyLevel.PIECEWISE,
            confidence=1.0,
            segments=list(skeleton.expected_segments),
            unrelated_donor_intervals=[],
            missing_base_intervals=[],
        )
    else:
        doc = replay_alignment_from_skeleton(skeleton)
    placements, _skipped = plan_placements(doc)
    return placements
