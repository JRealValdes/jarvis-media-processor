"""Lazy visual perception: strategy-0 can run before dense matching."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageDraw

from jarvis_media_processor.alignment.detect import detect_alignment
from jarvis_media_processor.alignment.head_tail_lock import (
    HeadTailLockResult,
    UserHeadTailLockSpec,
)
from jarvis_media_processor.alignment.models import (
    AlignmentDocument,
    AlignmentSegment,
    SyncStrategyLevel,
)
from jarvis_media_processor.audio.models import AudioAnalysisArtifact
from jarvis_media_processor.config import Settings
from jarvis_media_processor.video.analyze import (
    match_media_visuals,
    perceive_media_visuals,
)
from jarvis_media_processor.video.hashing import compute_phash
from jarvis_media_processor.video.models import SampledFrame, VisualMatchReport


def _stripe(phase: int) -> Image.Image:
    img = Image.new("RGB", (64, 64), (10, 10, 10))
    draw = ImageDraw.Draw(img)
    for x in range(phase % 4, 64, 8):
        draw.rectangle([x, 0, x + 3, 63], fill=(200, 200, 200))
    return img


def _fake_extract(source, output_dir, *, role=None, settings=None, fps=None):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames: list[SampledFrame] = []
    for i in range(12):
        img = _stripe(0) if i < 6 else Image.new("RGB", (64, 64), (200, 40, 40))
        path = out / f"frame_{i:04d}.png"
        img.save(path)
        frames.append(
            SampledFrame(
                time_seconds=float(i),
                path=path.resolve(),
                phash=str(compute_phash(img)),
                role=role,
            )
        )
    return frames


def _audio(path: Path, *, role: str) -> AudioAnalysisArtifact:
    return AudioAnalysisArtifact(
        source_path=path,
        role=role,
        sample_rate=16000,
        channels=1,
        duration_seconds=12.0,
        energy_hop_seconds=0.05,
    )


def _cheap_alignment() -> AlignmentDocument:
    return AlignmentDocument(
        strategy=SyncStrategyLevel.CONSTANT_SPEED,
        confidence=0.9,
        global_speed=1.0,
        global_offset_seconds=0.0,
        segments=[
            AlignmentSegment(
                base_start=0.0,
                base_end=12.0,
                donor_start=0.0,
                donor_end=12.0,
                speed=1.0,
                offset_seconds=0.0,
                confidence=0.9,
            )
        ],
        notes=["Strategy-0 head/tail lock accepted; dense curve-walk skipped."],
        evidence={"head_tail_lock": 1},
    )


def test_perceive_media_visuals_skips_matching(tmp_path: Path) -> None:
    base_media = tmp_path / "base.mkv"
    donor_media = tmp_path / "donor.mkv"
    base_media.write_bytes(b"fake")
    donor_media.write_bytes(b"fake")
    work = tmp_path / "visual"
    settings = Settings(_env_file=None)

    with (
        patch(
            "jarvis_media_processor.video.analyze.extract_sampled_frames",
            side_effect=_fake_extract,
        ),
        patch(
            "jarvis_media_processor.video.analyze.match_frames_two_phase"
        ) as two_phase,
        patch("jarvis_media_processor.video.analyze.match_frames") as brute,
    ):
        report = perceive_media_visuals(
            base_media, donor_media, work, settings=settings
        )

    assert report.matches == []
    assert report.params.get("match_method") == "perception_only"
    assert len(report.base_frames) == 12
    two_phase.assert_not_called()
    brute.assert_not_called()


def test_match_media_visuals_still_matches_after_perception(tmp_path: Path) -> None:
    base_media = tmp_path / "base.mkv"
    donor_media = tmp_path / "donor.mkv"
    base_media.write_bytes(b"fake")
    donor_media.write_bytes(b"fake")
    settings = Settings(_env_file=None)

    with patch(
        "jarvis_media_processor.video.analyze.extract_sampled_frames",
        side_effect=_fake_extract,
    ):
        report = match_media_visuals(
            base_media, donor_media, tmp_path / "visual", settings=settings
        )

    assert report.params.get("match_method") != "perception_only"
    assert report.base_activity_values


def test_detect_alignment_skips_dense_match_when_strategy0_accepts(
    tmp_path: Path,
) -> None:
    base_media = tmp_path / "base.mkv"
    donor_media = tmp_path / "donor.mkv"
    base_media.write_bytes(b"fake")
    donor_media.write_bytes(b"fake")
    work = tmp_path / "align"
    frames = _fake_extract(base_media, tmp_path / "frames", role="base")
    report = VisualMatchReport(
        base_path=base_media,
        donor_path=donor_media,
        base_frames=frames,
        donor_frames=frames,
        matches=[],
        params={"activity_sample_period": 1.0, "match_method": "perception_only"},
    )
    lock = HeadTailLockResult(
        start=None,
        end=None,
        speed=1.0,
        offset_seconds=0.0,
        accepted=True,
        status="accepted_linear",
    )

    with (
        patch(
            "jarvis_media_processor.alignment.detect.analyze_media_audio",
            side_effect=[_audio(base_media, role="base"), _audio(donor_media, role="donor")],
        ),
        patch(
            "jarvis_media_processor.alignment.detect.perceive_media_visuals",
            return_value=report,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.evaluate_head_tail_lock_from_report",
            return_value=lock,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.alignment_from_head_tail_lock",
            return_value=_cheap_alignment(),
        ),
        patch(
            "jarvis_media_processor.alignment.detect.match_perceived_visuals"
        ) as match_dense,
        patch(
            "jarvis_media_processor.alignment.detect.refine_alignment_audio_offset",
            side_effect=lambda doc, *args, **kwargs: (doc, type("R", (), {"applied": False})()),
        ),
    ):
        doc = detect_alignment(
            base_media,
            donor_media,
            work,
            settings=Settings(_env_file=None),
        )

    match_dense.assert_not_called()
    assert doc.evidence.get("head_tail_lock") == 1
    assert any("Dense visual matching skipped" in note for note in doc.notes)
    written = AlignmentDocument.model_validate_json(
        (work / "alignment.json").read_text(encoding="utf-8")
    )
    assert written.strategy == SyncStrategyLevel.CONSTANT_SPEED


def test_detect_alignment_matches_only_after_strategy0_fallback(
    tmp_path: Path,
) -> None:
    base_media = tmp_path / "base.mkv"
    donor_media = tmp_path / "donor.mkv"
    base_media.write_bytes(b"fake")
    donor_media.write_bytes(b"fake")
    work = tmp_path / "align"
    frames = _fake_extract(base_media, tmp_path / "frames", role="base")
    perceived = VisualMatchReport(
        base_path=base_media,
        donor_path=donor_media,
        base_frames=frames,
        donor_frames=frames,
        matches=[],
        base_activity_times=[float(i) for i in range(12)],
        base_activity_values=[0.1] * 12,
        donor_activity_times=[float(i) for i in range(12)],
        donor_activity_values=[0.1] * 12,
        params={"activity_sample_period": 1.0, "match_method": "perception_only"},
    )
    matched = perceived.model_copy(
        update={"params": {**perceived.params, "match_method": "activity_then_frames"}}
    )
    lock = HeadTailLockResult(
        start=None,
        end=None,
        speed=None,
        offset_seconds=None,
        accepted=False,
        status="rejected",
        notes=["Head/tail lock hypothesis rejected; escalate to the dense pipeline."],
    )
    dense_doc = AlignmentDocument(
        strategy=SyncStrategyLevel.PIECEWISE,
        confidence=0.4,
        segments=[],
        notes=["dense"],
    )

    with (
        patch(
            "jarvis_media_processor.alignment.detect.analyze_media_audio",
            side_effect=[_audio(base_media, role="base"), _audio(donor_media, role="donor")],
        ),
        patch(
            "jarvis_media_processor.alignment.detect.perceive_media_visuals",
            return_value=perceived,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.evaluate_head_tail_lock_from_report",
            return_value=lock,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.alignment_from_head_tail_lock",
            return_value=None,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.match_perceived_visuals",
            return_value=matched,
        ) as match_dense,
        patch(
            "jarvis_media_processor.alignment.detect._activity_pairs_from_report",
            return_value=([], None, [], [], [], []),
        ),
        patch(
            "jarvis_media_processor.alignment.detect.detect_alignment_from_artifacts",
            return_value=dense_doc,
        ),
    ):
        doc = detect_alignment(
            base_media,
            donor_media,
            work,
            settings=Settings(_env_file=None),
        )

    match_dense.assert_called_once()
    assert doc.notes[0].startswith("Strategy-0 head/tail lock fallback")


def test_detect_alignment_force_head_tail_lock_skips_dense_on_reject(
    tmp_path: Path,
) -> None:
    base_media = tmp_path / "base.mkv"
    donor_media = tmp_path / "donor.mkv"
    base_media.write_bytes(b"fake")
    donor_media.write_bytes(b"fake")
    work = tmp_path / "align"
    frames = _fake_extract(base_media, tmp_path / "frames", role="base")
    report = VisualMatchReport(
        base_path=base_media,
        donor_path=donor_media,
        base_frames=frames,
        donor_frames=frames,
        matches=[],
        params={"activity_sample_period": 1.0, "match_method": "perception_only"},
    )
    lock = HeadTailLockResult(
        start=None,
        end=None,
        speed=1.0,
        offset_seconds=0.0,
        accepted=False,
        status="rejected",
    )
    forced_doc = _cheap_alignment()
    forced_doc.notes = [
        "Strategy-0 head/tail lock forced; dense curve-walk skipped.",
        "Forced despite strategy-0 status rejected.",
    ]
    forced_doc.evidence = {"head_tail_lock": 1, "head_tail_forced": 1}

    with (
        patch(
            "jarvis_media_processor.alignment.detect.analyze_media_audio",
            side_effect=[_audio(base_media, role="base"), _audio(donor_media, role="donor")],
        ),
        patch(
            "jarvis_media_processor.alignment.detect.perceive_media_visuals",
            return_value=report,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.evaluate_head_tail_lock_from_report",
            return_value=lock,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.alignment_from_head_tail_lock",
            return_value=forced_doc,
        ) as build_doc,
        patch(
            "jarvis_media_processor.alignment.detect.match_perceived_visuals"
        ) as match_dense,
        patch(
            "jarvis_media_processor.alignment.detect.refine_alignment_audio_offset",
            side_effect=lambda doc, *args, **kwargs: (doc, type("R", (), {"applied": False})()),
        ),
    ):
        doc = detect_alignment(
            base_media,
            donor_media,
            work,
            settings=Settings(_env_file=None),
            force_head_tail_lock=True,
        )

    match_dense.assert_not_called()
    assert build_doc.call_args.kwargs.get("force") is True
    assert doc.evidence.get("head_tail_forced") == 1
    assert any("forced head/tail lock" in note for note in doc.notes)


def test_detect_alignment_auto_linear_skips_appearance_and_dense(
    tmp_path: Path,
) -> None:
    base_media = tmp_path / "base.mkv"
    donor_media = tmp_path / "donor.mkv"
    base_media.write_bytes(b"fake")
    donor_media.write_bytes(b"fake")
    work = tmp_path / "align"
    frames = _fake_extract(base_media, tmp_path / "frames", role="base")
    report = VisualMatchReport(
        base_path=base_media,
        donor_path=donor_media,
        base_frames=frames,
        donor_frames=frames,
        matches=[],
        params={"activity_sample_period": 1.0, "match_method": "perception_only"},
    )
    lock = HeadTailLockResult(
        start=None,
        end=None,
        speed=1.0,
        offset_seconds=0.0,
        accepted=True,
        status="auto_linear",
    )

    with (
        patch(
            "jarvis_media_processor.alignment.detect.analyze_media_audio",
            side_effect=[_audio(base_media, role="base"), _audio(donor_media, role="donor")],
        ),
        patch(
            "jarvis_media_processor.alignment.detect.perceive_media_visuals",
            return_value=report,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.evaluate_head_tail_lock_from_report",
        ) as appearance,
        patch(
            "jarvis_media_processor.alignment.detect.evaluate_auto_linear_lock_from_report",
            return_value=lock,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.alignment_from_head_tail_lock",
            return_value=_cheap_alignment(),
        ),
        patch(
            "jarvis_media_processor.alignment.detect.match_perceived_visuals"
        ) as match_dense,
        patch(
            "jarvis_media_processor.alignment.detect.refine_alignment_audio_offset",
            side_effect=lambda doc, *args, **kwargs: (doc, type("R", (), {"applied": False})()),
        ),
    ):
        doc = detect_alignment(
            base_media,
            donor_media,
            work,
            settings=Settings(_env_file=None),
            auto_linear_lock=True,
        )

    appearance.assert_not_called()
    match_dense.assert_not_called()
    assert any("automatic linear lock" in note for note in doc.notes)


def test_detect_alignment_falls_back_to_auto_linear_after_strategy0_miss(
    tmp_path: Path,
) -> None:
    base_media = tmp_path / "base.mkv"
    donor_media = tmp_path / "donor.mkv"
    base_media.write_bytes(b"fake")
    donor_media.write_bytes(b"fake")
    work = tmp_path / "align"
    frames = _fake_extract(base_media, tmp_path / "frames", role="base")
    report = VisualMatchReport(
        base_path=base_media,
        donor_path=donor_media,
        base_frames=frames,
        donor_frames=frames,
        matches=[],
        params={"activity_sample_period": 1.0, "match_method": "perception_only"},
    )
    appearance = HeadTailLockResult(
        start=None,
        end=None,
        speed=None,
        offset_seconds=None,
        accepted=False,
        status="missing_lock",
    )
    linear = HeadTailLockResult(
        start=None,
        end=None,
        speed=1.0,
        offset_seconds=0.0,
        accepted=True,
        status="auto_linear",
    )

    with (
        patch(
            "jarvis_media_processor.alignment.detect.analyze_media_audio",
            side_effect=[_audio(base_media, role="base"), _audio(donor_media, role="donor")],
        ),
        patch(
            "jarvis_media_processor.alignment.detect.perceive_media_visuals",
            return_value=report,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.evaluate_head_tail_lock_from_report",
            return_value=appearance,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.evaluate_auto_linear_lock_from_report",
            return_value=linear,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.alignment_from_head_tail_lock",
            return_value=_cheap_alignment(),
        ),
        patch(
            "jarvis_media_processor.alignment.detect.match_perceived_visuals"
        ) as match_dense,
        patch(
            "jarvis_media_processor.alignment.detect.refine_alignment_audio_offset",
            side_effect=lambda doc, *args, **kwargs: (doc, type("R", (), {"applied": False})()),
        ),
    ):
        doc = detect_alignment(
            base_media,
            donor_media,
            work,
            settings=Settings(_env_file=None),
        )

    match_dense.assert_not_called()
    assert any("automatic linear lock" in note for note in doc.notes)


def test_detect_alignment_user_locks_override_auto_linear(tmp_path: Path) -> None:
    base_media = tmp_path / "base.mkv"
    donor_media = tmp_path / "donor.mkv"
    base_media.write_bytes(b"fake")
    donor_media.write_bytes(b"fake")
    work = tmp_path / "align"
    frames = _fake_extract(base_media, tmp_path / "frames", role="base")
    report = VisualMatchReport(
        base_path=base_media,
        donor_path=donor_media,
        base_frames=frames,
        donor_frames=frames,
        matches=[],
        params={"activity_sample_period": 1.0, "match_method": "perception_only"},
    )
    lock = HeadTailLockResult(
        start=None,
        end=None,
        speed=1.0,
        offset_seconds=0.0,
        accepted=True,
        status="user_linear",
    )
    spec = UserHeadTailLockSpec(
        head_base=1.0,
        head_donor=1.0,
        tail_base=10.0,
        tail_donor=10.0,
    )

    with (
        patch(
            "jarvis_media_processor.alignment.detect.analyze_media_audio",
            side_effect=[_audio(base_media, role="base"), _audio(donor_media, role="donor")],
        ),
        patch(
            "jarvis_media_processor.alignment.detect.perceive_media_visuals",
            return_value=report,
        ),
        patch(
            "jarvis_media_processor.alignment.detect.evaluate_user_head_tail_locks_from_report",
            return_value=lock,
        ) as user_lock,
        patch(
            "jarvis_media_processor.alignment.detect.evaluate_head_tail_lock_from_report",
        ) as appearance,
        patch(
            "jarvis_media_processor.alignment.detect.evaluate_auto_linear_lock_from_report",
        ) as linear,
        patch(
            "jarvis_media_processor.alignment.detect.alignment_from_head_tail_lock",
            return_value=_cheap_alignment(),
        ),
        patch(
            "jarvis_media_processor.alignment.detect.match_perceived_visuals"
        ) as match_dense,
        patch(
            "jarvis_media_processor.alignment.detect.refine_alignment_audio_offset",
            side_effect=lambda doc, *args, **kwargs: (doc, type("R", (), {"applied": False})()),
        ),
    ):
        doc = detect_alignment(
            base_media,
            donor_media,
            work,
            settings=Settings(_env_file=None),
            auto_linear_lock=True,
            user_head_tail_locks=spec,
        )

    user_lock.assert_called_once()
    appearance.assert_not_called()
    linear.assert_not_called()
    match_dense.assert_not_called()
    assert any("user-pinned head/tail lock" in note for note in doc.notes)
