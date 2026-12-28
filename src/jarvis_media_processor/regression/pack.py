"""Pack an align workspace into a CI-friendly regression skeleton."""

from __future__ import annotations

import json
import re
from pathlib import Path

from jarvis_media_processor.alignment.detect import detect_alignment_from_artifacts
from jarvis_media_processor.alignment.head_tail_lock import (
    alignment_from_head_tail_lock,
    evaluate_user_head_tail_locks,
    parse_user_head_tail_locks,
)
from jarvis_media_processor.alignment.models import AlignmentDocument, TimelineInterval
from jarvis_media_processor.audio.models import AcousticLandmark, AudioAnalysisArtifact
from jarvis_media_processor.regression.skeleton import (
    CompactMatch,
    HeadTailLockGolden,
    RegressionSkeleton,
    SlimAudio,
)
from jarvis_media_processor.regression.walk import CompactFrame, CurveWalkFixture
from jarvis_media_processor.video.models import FrameCorrespondence

_RESOLVED_SHOT_CUTS = re.compile(
    r"Resolved shot cuts: head base=([0-9.]+)s donor=([0-9.]+)s; "
    r"tail base=([0-9.]+)s donor=([0-9.]+)s"
)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _first_analysis(dir_path: Path) -> dict:
    matches = sorted(dir_path.glob("*_audio_analysis.json"))
    if not matches:
        matches = sorted(dir_path.glob("*analysis.json"))
    if not matches:
        raise FileNotFoundError(f"No audio analysis JSON under {dir_path}")
    return _load_json(matches[0])


def _slim_audio(payload: dict) -> SlimAudio:
    return SlimAudio(
        duration_seconds=float(payload["duration_seconds"]),
        sample_rate=int(payload["sample_rate"]),
        channels=int(payload["channels"]),
        landmarks=[AcousticLandmark.model_validate(lm) for lm in payload.get("landmarks", [])],
        energy_hop_seconds=float(payload.get("energy_hop_seconds") or 0.01),
    )


def _audio_artifact(slim: SlimAudio, *, role: str) -> AudioAnalysisArtifact:
    return AudioAnalysisArtifact(
        source_path=Path(f"{role}.media"),
        role=role,
        sample_rate=slim.sample_rate,
        channels=slim.channels,
        duration_seconds=slim.duration_seconds,
        landmarks=list(slim.landmarks),
        energy_hop_seconds=slim.energy_hop_seconds,
        energy_envelope=[],
        params={},
    )


def _matches_from_visual(visual: dict) -> list[CompactMatch]:
    return [
        CompactMatch(
            base_time=float(m["base_time"]),
            donor_time=float(m["donor_time"]),
            distance=int(m["distance"]),
            confidence=float(m["confidence"]),
            shot_anchor=bool(m.get("shot_anchor", False)),
        )
        for m in visual.get("matches", [])
    ]


def _intervals_from_activity(
    activity: dict,
    key: str,
    *,
    timeline: str,
) -> list[TimelineInterval]:
    items: list[TimelineInterval] = []
    for raw in activity.get(key, []) or []:
        items.append(
            TimelineInterval(
                start=float(raw["start"]),
                end=float(raw["end"]),
                timeline=str(raw.get("timeline") or timeline),
                reason=str(raw.get("reason") or "frozen"),
            )
        )
    return items


def replay_from_pack_inputs(
    *,
    base: SlimAudio,
    donor: SlimAudio,
    matches: list[CompactMatch],
    unrelated: list[TimelineInterval],
    missing: list[TimelineInterval],
) -> AlignmentDocument:
    """Run artifact align with frozen exclusions (no media, no audio refine)."""
    visual_matches = [
        FrameCorrespondence(
            base_time=m.base_time,
            donor_time=m.donor_time,
            distance=m.distance,
            confidence=m.confidence,
            shot_anchor=m.shot_anchor,
        )
        for m in matches
    ]
    return detect_alignment_from_artifacts(
        _audio_artifact(base, role="base"),
        _audio_artifact(donor, role="donor"),
        visual_matches=visual_matches,
        activity_pairs=[],
        unrelated_donor_intervals=unrelated,
        missing_base_intervals=missing,
        walk_locks=None,
        refine_audio_offset=False,
    )


def head_tail_lock_from_alignment(payload: dict) -> HeadTailLockGolden | None:
    """Read frozen head/tail lock times from an ``alignment.json`` payload."""
    evidence = payload.get("evidence") if isinstance(payload, dict) else None
    if not isinstance(evidence, dict) or not evidence.get("head_tail_lock"):
        return None
    keys = ("head_lock_base", "head_lock_donor", "tail_lock_base", "tail_lock_donor")
    if all(key in evidence for key in keys):
        return HeadTailLockGolden(
            head_base=float(evidence["head_lock_base"]),
            head_donor=float(evidence["head_lock_donor"]),
            tail_base=float(evidence["tail_lock_base"]),
            tail_donor=float(evidence["tail_lock_donor"]),
        )
    for note in payload.get("notes") or []:
        match = _RESOLVED_SHOT_CUTS.search(str(note))
        if match:
            return HeadTailLockGolden(
                head_base=float(match.group(1)),
                head_donor=float(match.group(2)),
                tail_base=float(match.group(3)),
                tail_donor=float(match.group(4)),
            )
    raise ValueError(
        "Head/tail alignment.json is missing resolved lock times "
        "(evidence head_lock_* / tail_lock_* or shot-cut notes)."
    )


def replay_head_tail_lock(
    locks: HeadTailLockGolden,
    *,
    base_duration: float,
    donor_duration: float,
) -> AlignmentDocument:
    """Re-fit a user-pinned linear map from frozen resolved lock times."""
    spec = parse_user_head_tail_locks(
        head_base=locks.head_base,
        head_donor=locks.head_donor,
        tail_base=locks.tail_base,
        tail_donor=locks.tail_donor,
        shot_cut=False,
    )
    if spec is None:
        raise ValueError("Head/tail golden is missing lock times.")
    result = evaluate_user_head_tail_locks(spec)
    doc = alignment_from_head_tail_lock(
        result,
        base_duration=float(base_duration),
        donor_duration=float(donor_duration),
    )
    if doc is None:
        raise ValueError("Head/tail golden did not emit an alignment recipe.")
    return doc


def pack_align_workspace(
    align_workspace: Path | str,
    *,
    slug: str,
    label: str,
    output_path: Path | str,
    notes: list[str] | None = None,
) -> RegressionSkeleton:
    """Build a skeleton from an ``align`` workspace (visual + audio + activity_sync).

    Curve-walk exclusions come from ``activity_sync.json`` (frozen). Segment
    expectations are re-derived with current ``detect_alignment_from_artifacts``
    so the golden recipe matches today's clamp / bridge / seam logic.

    Head/tail lock jobs skip dense matching and curve-walk. Those packs freeze
    resolved lock times from ``alignment.json`` and re-fit the linear map.
    """
    work = Path(align_workspace)
    visual_path = work / "visual" / "visual_match_report.json"
    if not visual_path.is_file():
        # Some jobs nest visual report at workspace/visual_match_report.json
        alt = work / "visual_match_report.json"
        if alt.is_file():
            visual_path = alt
        else:
            raise FileNotFoundError(f"Missing visual match report under {work}")

    visual = _load_json(visual_path)
    alignment_path = work / "alignment.json"
    alignment_payload = _load_json(alignment_path) if alignment_path.is_file() else {}
    head_tail = (
        head_tail_lock_from_alignment(alignment_payload) if alignment_payload else None
    )

    activity_path = work / "activity_sync.json"
    if activity_path.is_file():
        activity = _load_json(activity_path)
    elif head_tail is not None:
        activity = {}
    else:
        raise FileNotFoundError(f"Missing activity_sync.json under {work}")

    base_raw = _first_analysis(work / "audio_base")
    donor_raw = _first_analysis(work / "audio_donor")

    base = _slim_audio(base_raw)
    donor = _slim_audio(donor_raw)
    matches = _matches_from_visual(visual)
    unrelated = _intervals_from_activity(
        activity, "unrelated_donor_intervals", timeline="donor"
    )
    missing = _intervals_from_activity(
        activity, "missing_base_intervals", timeline="base"
    )

    if head_tail is not None:
        doc = replay_head_tail_lock(
            head_tail,
            base_duration=base.duration_seconds,
            donor_duration=donor.duration_seconds,
        )
        pack_notes = [
            "Packed from head/tail lock workspace; expected_segments from "
            "current linear map (refine_audio_offset=False).",
            "Dense visual matches and curve-walk were skipped on this recipe.",
        ]
    else:
        doc = replay_from_pack_inputs(
            base=base,
            donor=donor,
            matches=matches,
            unrelated=unrelated,
            missing=missing,
        )
        pack_notes = [
            "Packed from align workspace; expected_segments from current "
            "detect_alignment_from_artifacts (refine_audio_offset=False).",
            "unrelated/missing on the skeleton are replay *inputs* "
            "(activity_sync); expected_segments are post-bridge outputs.",
        ]

    # Exclusions on the skeleton are **inputs** to replay (raw activity_sync).
    # expected_segments are the post-bridge/seam outputs. plan_placements tests
    # should use expected segments without re-carving raw exclusions.
    skeleton = RegressionSkeleton(
        slug=slug,
        label=label,
        base=base,
        donor=donor,
        matches=matches,
        unrelated_donor_intervals=unrelated,
        missing_base_intervals=missing,
        expected_segments=list(doc.segments),
        head_tail_lock=head_tail,
        notes=list(notes or [])
        + pack_notes
        + [
            f"visual_pairs_in={len(matches)}",
            f"replay_segments={len(doc.segments)}",
            f"replay_confidence={doc.confidence:.6f}",
            f"replay_unrelated_out={len(doc.unrelated_donor_intervals)}",
        ],
    )
    out = Path(output_path)
    skeleton.write_json(out)

    period = float(visual.get("params", {}).get("activity_sample_period") or 1.0)
    walk_skipped = head_tail is not None
    walk = CurveWalkFixture(
        slug=slug,
        label=label,
        activity_sample_period=period,
        base_activity_times=[float(x) for x in visual.get("base_activity_times", [])],
        base_activity_values=[float(x) for x in visual.get("base_activity_values", [])],
        donor_activity_times=[float(x) for x in visual.get("donor_activity_times", [])],
        donor_activity_values=[float(x) for x in visual.get("donor_activity_values", [])],
        base_frames=[
            CompactFrame(time_seconds=float(f["time_seconds"]), phash=str(f["phash"]))
            for f in visual.get("base_frames", [])
        ],
        donor_frames=[
            CompactFrame(time_seconds=float(f["time_seconds"]), phash=str(f["phash"]))
            for f in visual.get("donor_frames", [])
        ],
        expected_unrelated_donor_intervals=unrelated,
        expected_missing_base_intervals=missing,
        curve_walk_skipped=walk_skipped,
        notes=[
            (
                "Head/tail lock recipe skipped curve-walk; slow replay is skipped."
                if walk_skipped
                else "Packed alongside skeleton.json for slow/nightly curve-walk replay."
            ),
            "expected_* intervals match activity_sync inputs (pre-bridge).",
        ],
    )
    walk.write_json(out.parent / "walk.json")
    return skeleton
