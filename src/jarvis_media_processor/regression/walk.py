"""Title curve-walk fixtures (slow / nightly) — no media required."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from jarvis_media_processor.alignment.detect import _activity_pairs_from_report
from jarvis_media_processor.alignment.models import TimelineInterval
from jarvis_media_processor.video.models import SampledFrame, VisualMatchReport


class CompactFrame(BaseModel):
    """pHash sample without PNG path."""

    time_seconds: float = Field(ge=0)
    phash: str


class CurveWalkFixture(BaseModel):
    """Activity envelopes + pHashes + expected walk exclusions for one title."""

    slug: str
    label: str
    schema_version: int = 1
    activity_sample_period: float = Field(default=1.0, gt=0)
    base_activity_times: list[float] = Field(default_factory=list)
    base_activity_values: list[float] = Field(default_factory=list)
    donor_activity_times: list[float] = Field(default_factory=list)
    donor_activity_values: list[float] = Field(default_factory=list)
    base_frames: list[CompactFrame] = Field(default_factory=list)
    donor_frames: list[CompactFrame] = Field(default_factory=list)
    expected_unrelated_donor_intervals: list[TimelineInterval] = Field(
        default_factory=list
    )
    expected_missing_base_intervals: list[TimelineInterval] = Field(
        default_factory=list
    )
    curve_walk_skipped: bool = False
    notes: list[str] = Field(default_factory=list)

    def write_json(self, path: Path | str) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def read_json(cls, path: Path | str) -> CurveWalkFixture:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


def walk_fixture_path(slug: str, *, root: Path | None = None) -> Path:
    from jarvis_media_processor.regression.replay import regression_fixtures_root

    base = root or regression_fixtures_root()
    return base / slug / "walk.json"


def load_walk_fixture(slug: str, *, root: Path | None = None) -> CurveWalkFixture:
    path = walk_fixture_path(slug, root=root)
    if not path.is_file():
        raise FileNotFoundError(f"Curve-walk fixture not found: {path}")
    return CurveWalkFixture.read_json(path)


def _sampled(frames: list[CompactFrame], *, role: str) -> list[SampledFrame]:
    return [
        SampledFrame(
            time_seconds=f.time_seconds,
            path=Path(f"{role}_{i}.png"),
            phash=f.phash,
            role=role,
        )
        for i, f in enumerate(frames)
    ]


def report_from_walk_fixture(fixture: CurveWalkFixture) -> VisualMatchReport:
    """Build a VisualMatchReport suitable for ``_activity_pairs_from_report``."""
    return VisualMatchReport(
        base_path=Path("base.media"),
        donor_path=Path("donor.media"),
        base_frames=_sampled(fixture.base_frames, role="base"),
        donor_frames=_sampled(fixture.donor_frames, role="donor"),
        matches=[],
        base_activity_times=list(fixture.base_activity_times),
        base_activity_values=list(fixture.base_activity_values),
        donor_activity_times=list(fixture.donor_activity_times),
        donor_activity_values=list(fixture.donor_activity_values),
        params={"activity_sample_period": fixture.activity_sample_period},
    )


def replay_curve_walk(
    fixture: CurveWalkFixture,
):
    """Re-run title curve-walk from frozen envelopes + pHashes."""
    report = report_from_walk_fixture(fixture)
    return _activity_pairs_from_report(report)


def intervals_close(
    actual: list[TimelineInterval],
    expected: list[TimelineInterval],
    *,
    time_tol: float = 0.5,
) -> bool:
    """True when interval sets match within ``time_tol`` (order-independent)."""
    if len(actual) != len(expected):
        return False
    unused = list(expected)
    for got in actual:
        match_i = None
        for i, want in enumerate(unused):
            if (
                got.timeline == want.timeline
                and abs(got.start - want.start) <= time_tol
                and abs(got.end - want.end) <= time_tol
            ):
                match_i = i
                break
        if match_i is None:
            return False
        unused.pop(match_i)
    return True
