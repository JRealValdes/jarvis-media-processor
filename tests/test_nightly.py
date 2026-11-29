"""Tests for nightly Phase 1: cache, ranking, soft window, pending cap."""

from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from jarvis_media_processor.config import Settings
from jarvis_media_processor.nightly.assess import build_assess_record, estimated_saving_bytes
from jarvis_media_processor.nightly.models import FileFingerprint, ProposalStatus
from jarvis_media_processor.nightly.scan import asset_id_for, fingerprint_file, scan_movie_files
from jarvis_media_processor.nightly.service import (
    plan_nightly_tick,
    run_nightly_tick,
    select_winner,
)
from jarvis_media_processor.nightly.store import NightlyStore
from jarvis_media_processor.nightly.window import (
    is_within_window,
    parse_hhmm,
    should_start_new_unit,
)
from jarvis_media_processor.output.optimize import (
    OptimizePotentialAssessment,
    OptimizePotentialLevel,
)


def _touch(path: Path, data: bytes = b"media") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _assessment(
    *,
    recommend: bool,
    score: int = 70,
    red_min: int = 20,
    red_max: int = 40,
) -> OptimizePotentialAssessment:
    return OptimizePotentialAssessment(
        score=score,
        level=OptimizePotentialLevel.HIGH if score >= 65 else OptimizePotentialLevel.LOW,
        recommend_optimize=recommend,
        estimated_reduction_min_percent=red_min,
        estimated_reduction_max_percent=red_max,
        reason="test",
        video_codec="h264",
        video_bitrate_bps=8_000_000,
        bits_per_pixel_frame=0.2,
    )


def test_window_start_default_is_0230() -> None:
    settings = Settings()
    assert settings.nightly_window_start == "02:30"
    assert settings.nightly_max_pending == 3


def test_parse_and_same_day_window() -> None:
    start = parse_hhmm("02:30")
    finish = parse_hhmm("07:00")
    inside = datetime(2026, 3, 1, 3, 0, 0)
    outside = datetime(2026, 3, 1, 8, 0, 0)
    assert is_within_window(inside, start=start, finish=finish)
    assert not is_within_window(outside, start=start, finish=finish)
    assert should_start_new_unit(inside, start=start, finish=finish)
    assert not should_start_new_unit(outside, start=start, finish=finish)


def test_window_crosses_midnight() -> None:
    start = parse_hhmm("22:00")
    finish = parse_hhmm("06:00")
    assert is_within_window(datetime(2026, 3, 1, 23, 0, 0), start=start, finish=finish)
    assert is_within_window(datetime(2026, 3, 2, 5, 0, 0), start=start, finish=finish)
    assert not is_within_window(datetime(2026, 3, 1, 12, 0, 0), start=start, finish=finish)


def test_scan_movie_files(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    _touch(movies / "A" / "film.mkv")
    _touch(movies / "B" / "note.txt", b"nope")
    _touch(movies / "B" / "cut.mp4")
    found = scan_movie_files(movies)
    assert [p.name for p in found] == ["film.mkv", "cut.mp4"] or {p.name for p in found} == {
        "film.mkv",
        "cut.mp4",
    }
    assert asset_id_for(movies, movies / "A" / "film.mkv") == "A/film.mkv"


def test_estimated_saving_bytes_midpoint() -> None:
    assessment = _assessment(recommend=True, red_min=20, red_max=40)
    assert estimated_saving_bytes(1000, assessment) == 300


def test_cache_hit_skips_reassess(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    path = _touch(movies / "big.mkv", b"x" * 5000)
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=False,
    )
    store = NightlyStore(settings=settings)
    calls: list[Path] = []

    def assessor(p: Path) -> OptimizePotentialAssessment:
        calls.append(p)
        return _assessment(recommend=True, score=80, red_min=30, red_max=50)

    first = run_nightly_tick(settings=settings, store=store, assessor=assessor)
    assert first.assessed_fresh == 1
    assert first.reused_cache == 0
    assert len(calls) == 1
    assert store.load_assess("big.mkv") is not None

    second = run_nightly_tick(settings=settings, store=store, assessor=assessor)
    assert second.assessed_fresh == 0
    assert second.reused_cache == 1
    assert len(calls) == 1
    assert second.winner_asset_id == "big.mkv"
    assert fingerprint_file(path).size_bytes == 5000


def test_ranking_picks_highest_estimated_saving(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    _touch(movies / "small.mkv", b"a" * 1000)
    _touch(movies / "large.mkv", b"b" * 10_000)
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=False,
    )
    store = NightlyStore(settings=settings)

    def assessor(p: Path) -> OptimizePotentialAssessment:
        # Same percent range → larger file wins on absolute saving.
        return _assessment(recommend=True, score=70, red_min=20, red_max=40)

    summary = run_nightly_tick(settings=settings, store=store, assessor=assessor)
    assert summary.winner_asset_id == "large.mkv"
    assert summary.winner_estimated_saving_bytes == estimated_saving_bytes(
        10_000, _assessment(recommend=True, red_min=20, red_max=40)
    )


def test_pending_cap_blocks_winner(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    path = _touch(movies / "film.mkv", b"z" * 8000)
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_max_pending=2,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=False,
    )
    store = NightlyStore(settings=settings)
    fp = fingerprint_file(path)
    for i in range(2):
        store.create_proposal(
            asset_id=f"other/{i}.mkv",
            source_path=movies / f"other{i}.mkv",
            fingerprint=FileFingerprint(
                path=movies / f"other{i}.mkv",
                size_bytes=1,
                mtime_ns=i,
            ),
            status=ProposalStatus.PENDING,
        )

    summary = run_nightly_tick(
        settings=settings,
        store=store,
        assessor=lambda _p: _assessment(recommend=True),
    )
    assert summary.pending_count == 2
    assert summary.winner_asset_id is None
    assert summary.stop_reason.value == "pending_full"
    assert fp.size_bytes == 8000


def test_rejected_unchanged_excluded_from_winner(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    path = _touch(movies / "nope.mkv", b"n" * 9000)
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=False,
    )
    store = NightlyStore(settings=settings)
    fp = fingerprint_file(path)
    store.create_proposal(
        asset_id="nope.mkv",
        source_path=path,
        fingerprint=fp,
        status=ProposalStatus.REJECTED,
    )
    record = build_assess_record(movies, path, _assessment(recommend=True), fingerprint=fp)
    store.save_assess(record)
    winner, reason = select_winner([record], store, max_pending=3)
    assert winner is None
    assert "No eligible" in reason


def test_soft_finish_stops_before_next_assess(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    _touch(movies / "a.mkv", b"a" * 100)
    _touch(movies / "b.mkv", b"b" * 100)
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_window_start="02:30",
        nightly_window_finish="07:00",
        nightly_create_proposal=False,
    )
    store = NightlyStore(settings=settings)
    # Start inside window; after first assess unit check, jump past FINISH.
    times = [
        datetime(2026, 3, 1, 3, 0, 0),  # tick start + first unit gate
        datetime(2026, 3, 1, 3, 0, 0),  # first file gate
        datetime(2026, 3, 1, 8, 0, 0),  # second file gate → stop
    ]
    idx = {"i": 0}

    def clock() -> datetime:
        value = times[min(idx["i"], len(times) - 1)]
        idx["i"] += 1
        return value

    calls: list[str] = []

    def assessor(p: Path) -> OptimizePotentialAssessment:
        calls.append(p.name)
        return _assessment(recommend=True)

    summary = run_nightly_tick(
        settings=settings,
        store=store,
        assessor=assessor,
        clock=clock,
    )
    assert summary.stop_reason.value == "window_finish"
    assert summary.assessed_fresh == 1
    assert len(calls) == 1


def test_pipeline_disabled_noops(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    _touch(movies / "x.mkv")
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_pipeline_enabled=False,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=False,
    )
    summary = run_nightly_tick(
        settings=settings,
        store=NightlyStore(settings=settings),
        assessor=lambda _p: _assessment(recommend=True),
    )
    assert summary.stop_reason.value == "pipeline_disabled"
    assert summary.scanned == 0


def test_plan_reuses_cache_rows(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    path = _touch(movies / "cached.mkv", b"c" * 2000)
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=False,
    )
    store = NightlyStore(settings=settings)
    run_nightly_tick(
        settings=settings,
        store=store,
        assessor=lambda _p: _assessment(recommend=True),
    )
    # Ensure mtime stable for plan
    _ = fingerprint_file(path)
    plan = plan_nightly_tick(settings=settings, store=store, now=datetime(2026, 3, 1, 4, 0, 0))
    assert plan.counts()["reuse_cache"] == 1
    assert plan.counts()["assess"] == 0
    assert plan.winner_asset_id == "cached.mkv"


def test_modified_file_reassessed(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    path = _touch(movies / "film.mkv", b"v1")
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=False,
    )
    store = NightlyStore(settings=settings)
    calls: list[int] = []

    def assessor(p: Path) -> OptimizePotentialAssessment:
        calls.append(p.stat().st_size)
        return _assessment(recommend=True)

    run_nightly_tick(settings=settings, store=store, assessor=assessor)
    # Bump size + mtime
    path.write_bytes(b"v2-longer")
    # Ensure mtime differs on coarse FS: touch via utime if needed
    newer = path.stat().st_mtime + 5
    import os

    os.utime(path, (newer, newer))
    run_nightly_tick(settings=settings, store=store, assessor=assessor)
    assert len(calls) == 2
    assert calls[1] != calls[0]


def test_worthy_false_not_selected(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    _touch(movies / "efficient.mkv", b"e" * 5000)
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=False,
    )
    summary = run_nightly_tick(
        settings=settings,
        store=NightlyStore(settings=settings),
        assessor=lambda _p: _assessment(recommend=False, score=10, red_min=0, red_max=5),
    )
    assert summary.worthy_count == 0
    assert summary.winner_asset_id is None
    assert summary.stop_reason.value == "no_candidates"


def test_clock_advances_past_finish_mid_loop_uses_timedelta_helper() -> None:
    # Sanity: window helper around boundary
    start = parse_hhmm("02:30")
    finish = parse_hhmm("07:00")
    almost = datetime(2026, 3, 1, 6, 59, 0)
    done = almost + timedelta(minutes=2)
    assert should_start_new_unit(almost, start=start, finish=finish)
    assert not should_start_new_unit(done, start=start, finish=finish)
