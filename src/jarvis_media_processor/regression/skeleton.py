"""Serializable graft regression skeleton (no media blobs)."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, Field

from jarvis_media_processor.alignment.models import (
    AlignmentSegment,
    TimelineInterval,
)
from jarvis_media_processor.audio.models import AcousticLandmark


class CompactMatch(BaseModel):
    """pHash correspondence without frame file paths."""

    base_time: float = Field(ge=0)
    donor_time: float = Field(ge=0)
    distance: int = Field(ge=0)
    confidence: float = Field(ge=0, le=1)
    shot_anchor: bool = False


class SlimAudio(BaseModel):
    """Landmarks + duration metadata (energy envelope omitted for CI size)."""

    duration_seconds: float = Field(gt=0)
    sample_rate: int = Field(gt=0)
    channels: int = Field(ge=1)
    landmarks: list[AcousticLandmark] = Field(default_factory=list)
    energy_hop_seconds: float = Field(default=0.01, gt=0)


class HeadTailLockGolden(BaseModel):
    """Resolved head/tail lock times frozen from a listen-OK recipe."""

    head_base: float = Field(ge=0)
    head_donor: float = Field(ge=0)
    tail_base: float = Field(ge=0)
    tail_donor: float = Field(ge=0)


class RegressionSkeleton(BaseModel):
    """Frozen evidence + expected recipe for one title.

    Enough to replay ``detect_alignment_from_artifacts`` (without audio-envelope
    refine) and ``plan_placements`` in CI after the MKVs are deleted.
    Head/tail lock recipes store resolved lock times instead of dense matches.
    """

    slug: str
    label: str
    schema_version: int = 1
    base: SlimAudio
    donor: SlimAudio
    matches: list[CompactMatch] = Field(default_factory=list)
    unrelated_donor_intervals: list[TimelineInterval] = Field(default_factory=list)
    missing_base_intervals: list[TimelineInterval] = Field(default_factory=list)
    expected_segments: list[AlignmentSegment] = Field(default_factory=list)
    head_tail_lock: HeadTailLockGolden | None = None
    notes: list[str] = Field(default_factory=list)

    def write_json(self, path: Path | str) -> Path:
        """Write pretty JSON (UTF-8)."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def read_json(cls, path: Path | str) -> RegressionSkeleton:
        """Load a skeleton from disk."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
