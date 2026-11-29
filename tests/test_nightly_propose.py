"""Tests for nightly Phase 2: health, demo planning, proposal build."""

from __future__ import annotations

from pathlib import Path

from jarvis_media_processor.config import Settings
from jarvis_media_processor.media.models import FormatInfo, MediaInfo, StreamInfo, StreamKind
from jarvis_media_processor.nightly.demo import (
    build_concat_command,
    build_split_screen_segment_command,
    plan_demo_segments,
)
from jarvis_media_processor.nightly.health import compare_media_health, track_identity
from jarvis_media_processor.nightly.models import (
    HealthCheckResult,
    ProposalStatus,
    StopReason,
)
from jarvis_media_processor.nightly.propose import build_proposal_for_winner
from jarvis_media_processor.nightly.service import run_nightly_tick
from jarvis_media_processor.nightly.store import NightlyStore
from jarvis_media_processor.output.optimize import (
    OptimizePotentialAssessment,
    OptimizePotentialLevel,
)


def _touch(path: Path, data: bytes = b"media") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _stream(
    index: int,
    kind: StreamKind,
    *,
    language: str | None = None,
    title: str | None = None,
    codec_name: str | None = "aac",
) -> StreamInfo:
    return StreamInfo(
        index=index,
        kind=kind,
        codec_name=codec_name,
        language=language,
        title=title,
    )


def _media(
    *streams: StreamInfo,
    duration: float = 100.0,
    path: Path | None = None,
) -> MediaInfo:
    return MediaInfo(
        path=path or Path("sample.mkv"),
        format=FormatInfo(duration_seconds=duration),
        streams=list(streams),
        video_streams=[s for s in streams if s.kind == StreamKind.VIDEO],
        audio_streams=[s for s in streams if s.kind == StreamKind.AUDIO],
    )


def _assessment(*, recommend: bool = True) -> OptimizePotentialAssessment:
    return OptimizePotentialAssessment(
        score=80,
        level=OptimizePotentialLevel.HIGH,
        recommend_optimize=recommend,
        estimated_reduction_min_percent=30,
        estimated_reduction_max_percent=50,
        reason="test",
        video_codec="h264",
        video_bitrate_bps=8_000_000,
        bits_per_pixel_frame=0.2,
    )


def test_plan_demo_segments_spreads_across_runtime() -> None:
    # 300s demo / 30s segments => 10 slices across a 7200s film
    segments = plan_demo_segments(7200.0, demo_seconds=300.0, segment_seconds=30.0)
    assert len(segments) == 10
    assert segments[0].start_seconds == 0.0
    assert segments[0].duration_seconds == 30.0
    assert abs(segments[1].start_seconds - 720.0) < 1e-9
    assert abs(segments[-1].start_seconds - 6480.0) < 1e-9


def test_plan_demo_segments_clamps_short_films() -> None:
    segments = plan_demo_segments(50.0, demo_seconds=300.0, segment_seconds=30.0)
    assert len(segments) >= 1
    assert all(s.duration_seconds <= 30.0 for s in segments)
    assert sum(s.duration_seconds for s in segments) <= 50.0 + 1e-6


def test_health_passes_when_tracks_and_duration_match() -> None:
    original = _media(
        _stream(0, StreamKind.VIDEO, codec_name="h264"),
        _stream(1, StreamKind.AUDIO, language="eng", title="English"),
        _stream(2, StreamKind.AUDIO, language="spa", title="Spanish"),
        _stream(3, StreamKind.SUBTITLE, language="spa", codec_name="subrip"),
        duration=120.0,
    )
    compressed = _media(
        _stream(0, StreamKind.VIDEO, codec_name="hevc"),
        _stream(1, StreamKind.AUDIO, language="eng", title="English", codec_name="opus"),
        _stream(2, StreamKind.AUDIO, language="spa", title="Spanish", codec_name="opus"),
        _stream(3, StreamKind.SUBTITLE, language="spa", codec_name="subrip"),
        duration=120.2,
    )
    result = compare_media_health(original, compressed, duration_tolerance_seconds=1.0)
    assert result.passed
    assert not result.missing_audio
    assert not result.missing_subtitles


def test_health_fails_when_subtitle_missing() -> None:
    original = _media(
        _stream(0, StreamKind.VIDEO, codec_name="h264"),
        _stream(1, StreamKind.AUDIO, language="eng"),
        _stream(2, StreamKind.SUBTITLE, language="spa", codec_name="subrip"),
        duration=60.0,
    )
    compressed = _media(
        _stream(0, StreamKind.VIDEO, codec_name="hevc"),
        _stream(1, StreamKind.AUDIO, language="eng"),
        duration=60.0,
    )
    result = compare_media_health(original, compressed, duration_tolerance_seconds=1.0)
    assert not result.passed
    assert result.missing_subtitles
    assert "subtitle" in result.reasons[0].lower() or "Missing" in result.reasons[0]


def test_health_fails_on_duration_mismatch() -> None:
    original = _media(
        _stream(0, StreamKind.VIDEO, codec_name="h264"),
        _stream(1, StreamKind.AUDIO, language="eng"),
        duration=100.0,
    )
    compressed = _media(
        _stream(0, StreamKind.VIDEO, codec_name="hevc"),
        _stream(1, StreamKind.AUDIO, language="eng"),
        duration=110.0,
    )
    result = compare_media_health(original, compressed, duration_tolerance_seconds=1.0)
    assert not result.passed
    assert any("Duration" in r for r in result.reasons)


def test_track_identity_normalizes_case() -> None:
    stream = _stream(1, StreamKind.AUDIO, language="ENG", title=" English ")
    identity = track_identity(stream)
    assert identity.language == "eng"
    assert identity.title == "english"


def test_split_screen_command_labels_sides() -> None:
    cmd = build_split_screen_segment_command(
        "ffmpeg",
        Path("a.mkv"),
        Path("b.mkv"),
        Path("out.mp4"),
        start_seconds=10.0,
        duration_seconds=30.0,
    )
    joined = " ".join(cmd)
    assert "ORIGINAL" in joined
    assert "COMPRESSED" in joined
    assert "hstack" in joined
    assert cmd.count("-ss") == 2


def test_concat_command_uses_concat_demuxer(tmp_path: Path) -> None:
    list_file = tmp_path / "list.txt"
    out = tmp_path / "demo.mp4"
    cmd = build_concat_command("ffmpeg", list_file, out)
    assert "-f" in cmd and "concat" in cmd
    assert str(out) == cmd[-1]


def test_build_proposal_success_with_injected_deps(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    source = _touch(movies / "film.mkv", b"x" * 5000)
    settings = Settings(work_dir=work, nightly_movies_dir=movies)
    store = NightlyStore(settings=settings)

    # Seed assess via a tick without proposal, then build explicitly.
    settings_rank = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=False,
    )
    summary = run_nightly_tick(
        settings=settings_rank,
        store=store,
        assessor=lambda _p: _assessment(recommend=True),
    )
    assert summary.winner_asset_id == "film.mkv"
    winner = store.load_assess("film.mkv")
    assert winner is not None

    def compressor(src: Path, dst: Path) -> Path:
        dst.write_bytes(b"y" * 2000)
        return dst

    def health(_src: Path, _dst: Path) -> HealthCheckResult:
        return HealthCheckResult(
            passed=True,
            original_duration_seconds=120.0,
            compressed_duration_seconds=120.0,
            original_audio_count=1,
            compressed_audio_count=1,
        )

    def demo(original: Path, compressed: Path, output: Path, duration: float) -> Path:
        assert duration == 120.0
        assert original == source
        assert compressed.is_file()
        output.write_bytes(b"demo")
        return output

    built = build_proposal_for_winner(
        winner,
        store,
        settings=settings,
        compressor=compressor,
        health_checker=health,
        demo_builder=demo,
    )
    assert built.health_passed
    assert built.proposal.status == ProposalStatus.PENDING
    assert built.proposal.demo_path is not None
    assert built.proposal.demo_path.is_file()
    assert built.proposal.actual_saving_bytes == 3000
    assert store.pending_count() == 1


def test_build_proposal_health_failure_skips_demo(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    _touch(movies / "film.mkv", b"x" * 4000)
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
    winner = store.load_assess("film.mkv")
    assert winner is not None

    demo_calls: list[Path] = []

    built = build_proposal_for_winner(
        winner,
        store,
        settings=settings,
        compressor=lambda _s, d: d.write_bytes(b"z" * 1000) or d,
        health_checker=lambda _a, _b: HealthCheckResult(
            passed=False,
            reasons=["Missing subtitle"],
        ),
        demo_builder=lambda o, c, out, dur: demo_calls.append(out) or out,
    )
    assert not built.health_passed
    assert built.proposal.status == ProposalStatus.FAILED_HEALTH
    assert built.proposal.demo_path is None
    assert demo_calls == []
    assert store.pending_count() == 0


def test_tick_builds_proposal_when_enabled(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    _touch(movies / "film.mkv", b"x" * 8000)
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=True,
    )
    store = NightlyStore(settings=settings)
    summary = run_nightly_tick(
        settings=settings,
        store=store,
        assessor=lambda _p: _assessment(recommend=True),
        compressor=lambda _s, d: d.write_bytes(b"c" * 3000) or d,
        health_checker=lambda _a, _b: HealthCheckResult(
            passed=True,
            original_duration_seconds=90.0,
            compressed_duration_seconds=90.0,
        ),
        demo_builder=lambda _o, _c, out, _d: out.write_bytes(b"demo") or out,
    )
    assert summary.stop_reason == StopReason.PROPOSAL_BUILT
    assert summary.proposal_id is not None
    assert summary.health_passed is True
    assert summary.demo_path is not None
    assert summary.actual_saving_bytes == 5000
    assert store.pending_count() == 1
    report = store.runs_dir / summary.id / "report.md"
    assert report.is_file()
    assert "Stop reason" in report.read_text(encoding="utf-8")


def test_failed_health_blocks_rerank_until_change(tmp_path: Path) -> None:
    movies = tmp_path / "movies"
    work = tmp_path / "work"
    _touch(movies / "film.mkv", b"x" * 5000)
    settings = Settings(
        work_dir=work,
        nightly_movies_dir=movies,
        nightly_window_start="00:00",
        nightly_window_finish="23:59",
        nightly_create_proposal=True,
    )
    store = NightlyStore(settings=settings)
    first = run_nightly_tick(
        settings=settings,
        store=store,
        assessor=lambda _p: _assessment(recommend=True),
        compressor=lambda _s, d: d.write_bytes(b"c" * 2000) or d,
        health_checker=lambda _a, _b: HealthCheckResult(
            passed=False,
            reasons=["bad"],
        ),
        demo_builder=lambda _o, _c, out, _d: out,
    )
    assert first.stop_reason == StopReason.HEALTH_FAILED

    second = run_nightly_tick(
        settings=settings,
        store=store,
        assessor=lambda _p: _assessment(recommend=True),
        compressor=lambda _s, d: d.write_bytes(b"c" * 2000) or d,
        health_checker=lambda _a, _b: HealthCheckResult(passed=True),
        demo_builder=lambda _o, _c, out, _d: out.write_bytes(b"d") or out,
    )
    # Same fingerprint failed_health → no new winner/proposal
    assert second.winner_asset_id is None
    assert second.proposal_id is None
    assert second.stop_reason == StopReason.NO_CANDIDATES
