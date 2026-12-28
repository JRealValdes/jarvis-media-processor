"""Head/tail lock recipes can be packed and replayed without dense matches."""

from __future__ import annotations

import json
from pathlib import Path

from jarvis_media_processor.regression.pack import (
    head_tail_lock_from_alignment,
    pack_align_workspace,
)
from jarvis_media_processor.regression.replay import replay_alignment_from_skeleton
from jarvis_media_processor.regression.skeleton import RegressionSkeleton
from jarvis_media_processor.regression.walk import load_walk_fixture


def _write_audio(dir_path: Path, *, duration: float) -> None:
    dir_path.mkdir(parents=True, exist_ok=True)
    (dir_path / "clip_audio_analysis.json").write_text(
        json.dumps(
            {
                "duration_seconds": duration,
                "sample_rate": 16000,
                "channels": 1,
                "landmarks": [],
            }
        ),
        encoding="utf-8",
    )


def test_head_tail_lock_from_alignment_reads_notes() -> None:
    locks = head_tail_lock_from_alignment(
        {
            "evidence": {"head_tail_lock": 1},
            "notes": [
                "Resolved shot cuts: head base=42.751s donor=40.790s; "
                "tail base=5646.167s donor=5414.510s."
            ],
        }
    )
    assert locks is not None
    assert locks.head_base == 42.751
    assert locks.tail_donor == 5414.510


def test_pack_and_replay_head_tail_workspace(tmp_path: Path) -> None:
    work = tmp_path / "align"
    visual = work / "visual"
    visual.mkdir(parents=True)
    (visual / "visual_match_report.json").write_text(
        json.dumps(
            {
                "matches": [],
                "base_frames": [{"time_seconds": 0.0, "phash": "aa"}],
                "donor_frames": [{"time_seconds": 0.0, "phash": "bb"}],
                "base_activity_times": [0.0, 1.0],
                "base_activity_values": [0.1, 0.2],
                "donor_activity_times": [0.0, 1.0],
                "donor_activity_values": [0.1, 0.2],
                "params": {"activity_sample_period": 1.0},
            }
        ),
        encoding="utf-8",
    )
    _write_audio(work / "audio_base", duration=100.0)
    _write_audio(work / "audio_donor", duration=96.0)
    (work / "alignment.json").write_text(
        json.dumps(
            {
                "evidence": {
                    "head_tail_lock": 1,
                    "head_lock_base": 10.0,
                    "head_lock_donor": 9.5,
                    "tail_lock_base": 90.0,
                    "tail_lock_donor": 86.2,
                },
                "notes": [],
            }
        ),
        encoding="utf-8",
    )

    out = tmp_path / "anchor-xx" / "skeleton.json"
    skeleton = pack_align_workspace(
        work,
        slug="anchor-xx",
        label="Regression anchor XX",
        output_path=out,
    )
    assert skeleton.head_tail_lock is not None
    assert skeleton.matches == []
    assert len(skeleton.expected_segments) == 1
    seg = skeleton.expected_segments[0]
    assert seg.donor_end <= 96.0 + 1e-6
    span_ok = abs((seg.donor_end - seg.donor_start) - seg.speed * (seg.base_end - seg.base_start))
    assert span_ok < 0.05

    loaded = RegressionSkeleton.read_json(out)
    replayed = replay_alignment_from_skeleton(loaded)
    assert replayed.segments[0].speed == skeleton.expected_segments[0].speed
    walk = load_walk_fixture("anchor-xx", root=tmp_path)
    assert walk.curve_walk_skipped is True
