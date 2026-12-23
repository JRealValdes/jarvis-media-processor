"""Tests for optimize / compress command construction and stream selection."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from jarvis_media_processor.config import Settings
from jarvis_media_processor.media.models import FormatInfo, MediaInfo, StreamInfo, StreamKind
from jarvis_media_processor.output import (
    OptimizeProfile,
    OptimizeSpecError,
    OptimizePotentialLevel,
    OutputPathError,
    assess_optimize_potential,
    build_optimize_command,
    compact_target_video_bitrate_bps,
    format_optimize_progress_line,
    optimize_mkv,
    parse_ffmpeg_speed,
    parse_ffmpeg_timestamp,
    parse_language_list,
    progress_from_ffmpeg_fields,
    select_streams,
    should_optimize_output,
)
from jarvis_media_processor.testing import requires_ffmpeg


def _stream(
    index: int,
    kind: StreamKind,
    *,
    language: str | None = None,
    codec_name: str | None = "aac",
) -> StreamInfo:
    return StreamInfo(
        index=index,
        kind=kind,
        codec_name=codec_name,
        language=language,
    )


def _media(*streams: StreamInfo) -> MediaInfo:
    return MediaInfo(
        path=Path("sample.mkv"),
        format=FormatInfo(),
        streams=list(streams),
        video_streams=[s for s in streams if s.kind == StreamKind.VIDEO],
        audio_streams=[s for s in streams if s.kind == StreamKind.AUDIO],
    )


def test_should_optimize_disabled() -> None:
    path = Path("missing-but-unused.mkv")
    info = _media(_stream(0, StreamKind.VIDEO, codec_name="h264"))
    decision = should_optimize_output(
        path,
        info,
        enabled=False,
        size_threshold_bytes=1,
        skip_efficient_max_bitrate_bps=15_000_000,
    )
    assert decision.should_run is False
    assert "disabled" in decision.reason


def test_should_optimize_skips_under_threshold(tmp_path: Path) -> None:
    path = tmp_path / "small.mkv"
    path.write_bytes(b"x" * 100)
    info = _media(
        _stream(0, StreamKind.VIDEO, codec_name="h264"),
        _stream(1, StreamKind.AUDIO, language="eng"),
    )
    decision = should_optimize_output(
        path,
        info,
        enabled=True,
        size_threshold_bytes=1000,
        skip_efficient_max_bitrate_bps=15_000_000,
    )
    assert decision.should_run is False
    assert "threshold" in decision.reason


def test_should_optimize_runs_for_fat_h264(tmp_path: Path) -> None:
    path = tmp_path / "fat.mkv"
    path.write_bytes(b"x" * 2000)
    info = MediaInfo(
        path=path,
        format=FormatInfo(duration_seconds=1.0),
        streams=[
            _stream(0, StreamKind.VIDEO, codec_name="h264"),
            _stream(1, StreamKind.AUDIO, language="eng"),
        ],
        video_streams=[_stream(0, StreamKind.VIDEO, codec_name="h264")],
        audio_streams=[_stream(1, StreamKind.AUDIO, language="eng")],
    )
    decision = should_optimize_output(
        path,
        info,
        enabled=True,
        size_threshold_bytes=1000,
        skip_efficient_max_bitrate_bps=15_000_000,
    )
    assert decision.should_run is True
    assert "h264" in decision.reason


def test_should_optimize_skips_efficient_hevc(tmp_path: Path) -> None:
    path = tmp_path / "hevc.mkv"
    path.write_bytes(b"x" * 2000)
    video = StreamInfo(
        index=0,
        kind=StreamKind.VIDEO,
        codec_name="hevc",
        bitrate=8_000_000,
    )
    info = MediaInfo(
        path=path,
        format=FormatInfo(duration_seconds=10.0),
        streams=[video],
        video_streams=[video],
        audio_streams=[],
    )
    decision = should_optimize_output(
        path,
        info,
        enabled=True,
        size_threshold_bytes=1000,
        skip_efficient_max_bitrate_bps=15_000_000,
    )
    assert decision.should_run is False
    assert "efficient" in decision.reason


def test_should_optimize_runs_for_fat_hevc_remux(tmp_path: Path) -> None:
    path = tmp_path / "hevc-fat.mkv"
    path.write_bytes(b"x" * 2000)
    video = StreamInfo(
        index=0,
        kind=StreamKind.VIDEO,
        codec_name="hevc",
        bitrate=40_000_000,
    )
    info = MediaInfo(
        path=path,
        format=FormatInfo(duration_seconds=10.0),
        streams=[video],
        video_streams=[video],
        audio_streams=[],
    )
    decision = should_optimize_output(
        path,
        info,
        enabled=True,
        size_threshold_bytes=1000,
        skip_efficient_max_bitrate_bps=15_000_000,
    )
    assert decision.should_run is True
    assert "warrants" in decision.reason


def test_assess_optimize_potential_high_for_large_h264(tmp_path: Path) -> None:
    path = tmp_path / "fat-h264.mkv"
    path.write_bytes(b"x" * (8 * 1024 * 1024))
    video = StreamInfo(
        index=0,
        kind=StreamKind.VIDEO,
        codec_name="h264",
        bitrate=20_000_000,
        width=3840,
        height=2160,
        avg_frame_rate="24/1",
        avg_frame_rate_fps=24.0,
    )
    info = MediaInfo(
        path=path,
        format=FormatInfo(duration_seconds=1200.0, size_bytes=path.stat().st_size),
        streams=[video],
        video_streams=[video],
        audio_streams=[],
    )
    assessment = assess_optimize_potential(
        path,
        info,
        size_threshold_bytes=6 * 1024 * 1024,
        skip_efficient_max_bitrate_bps=15_000_000,
    )
    assert assessment.level is OptimizePotentialLevel.HIGH
    assert assessment.recommend_optimize is True
    assert assessment.estimated_reduction_max_percent >= 30


def test_assess_optimize_potential_low_for_efficient_hevc(tmp_path: Path) -> None:
    path = tmp_path / "lean-hevc.mkv"
    path.write_bytes(b"x" * (2 * 1024 * 1024))
    video = StreamInfo(
        index=0,
        kind=StreamKind.VIDEO,
        codec_name="hevc",
        bitrate=6_000_000,
        width=3840,
        height=2160,
        avg_frame_rate="24/1",
        avg_frame_rate_fps=24.0,
    )
    info = MediaInfo(
        path=path,
        format=FormatInfo(duration_seconds=1200.0, size_bytes=path.stat().st_size),
        streams=[video],
        video_streams=[video],
        audio_streams=[],
    )
    assessment = assess_optimize_potential(
        path,
        info,
        size_threshold_bytes=6 * 1024 * 1024,
        skip_efficient_max_bitrate_bps=15_000_000,
    )
    assert assessment.level is OptimizePotentialLevel.LOW
    assert assessment.recommend_optimize is False
    assert assessment.estimated_reduction_max_percent <= 12
    assert assessment.profile == "archive"


def test_assess_compact_recommends_fat_hevc_multiplex(tmp_path: Path) -> None:
    path = tmp_path / "fat-hevc.mkv"
    path.write_bytes(b"x" * (8 * 1024 * 1024))
    video = StreamInfo(
        index=0,
        kind=StreamKind.VIDEO,
        codec_name="hevc",
        bitrate=18_000_000,
        width=3840,
        height=1608,
        avg_frame_rate="24/1",
        avg_frame_rate_fps=24.0,
        pix_fmt="yuv420p10le",
    )
    info = MediaInfo(
        path=path,
        format=FormatInfo(duration_seconds=1200.0, size_bytes=path.stat().st_size),
        streams=[video],
        video_streams=[video],
        audio_streams=[],
    )
    assessment = assess_optimize_potential(
        path,
        info,
        size_threshold_bytes=6 * 1024 * 1024,
        skip_efficient_max_bitrate_bps=15_000_000,
        profile=OptimizeProfile.COMPACT,
    )
    assert assessment.profile == "compact"
    assert assessment.recommend_optimize is True
    assert assessment.estimated_reduction_max_percent >= 30
    assert "compact target" in assessment.reason


def test_assess_compact_keeps_already_compact_hevc(tmp_path: Path) -> None:
    path = tmp_path / "compact-hevc.mkv"
    path.write_bytes(b"x" * (2 * 1024 * 1024))
    video = StreamInfo(
        index=0,
        kind=StreamKind.VIDEO,
        codec_name="hevc",
        bitrate=5_100_000,
        width=3840,
        height=1608,
        avg_frame_rate="24/1",
        avg_frame_rate_fps=24.0,
    )
    info = MediaInfo(
        path=path,
        format=FormatInfo(duration_seconds=1200.0, size_bytes=path.stat().st_size),
        streams=[video],
        video_streams=[video],
        audio_streams=[],
    )
    assessment = assess_optimize_potential(
        path,
        info,
        size_threshold_bytes=6 * 1024 * 1024,
        skip_efficient_max_bitrate_bps=15_000_000,
        profile="compact",
    )
    assert assessment.recommend_optimize is False
    assert "keep source" in assessment.reason
    assert compact_target_video_bitrate_bps(video) == 6_000_000


def test_parse_language_list_none_keeps_all() -> None:
    assert parse_language_list(None) is None


def test_parse_language_list_tags() -> None:
    assert parse_language_list("spa, eng") == frozenset({"spa", "eng"})


@pytest.mark.parametrize("spec", ["", "  ", "english", "spa,", ",eng"])
def test_parse_language_list_rejects_invalid(spec: str) -> None:
    with pytest.raises(OptimizeSpecError):
        parse_language_list(spec)


def test_select_streams_keeps_all_by_default() -> None:
    info = _media(
        _stream(0, StreamKind.VIDEO, codec_name="h264"),
        _stream(1, StreamKind.AUDIO, language="eng"),
        _stream(2, StreamKind.AUDIO, language="spa"),
        _stream(3, StreamKind.SUBTITLE, language="eng", codec_name="subrip"),
        _stream(4, StreamKind.SUBTITLE, language="spa", codec_name="subrip"),
    )
    selected = select_streams(info)
    assert selected.video == (0,)
    assert selected.audio == (1, 2)
    assert selected.subtitle == (3, 4)


def test_select_streams_filters_by_language() -> None:
    info = _media(
        _stream(0, StreamKind.VIDEO, codec_name="h264"),
        _stream(1, StreamKind.AUDIO, language="eng"),
        _stream(2, StreamKind.AUDIO, language="spa"),
        _stream(3, StreamKind.AUDIO, language=None),
        _stream(4, StreamKind.SUBTITLE, language="eng", codec_name="subrip"),
        _stream(5, StreamKind.SUBTITLE, language="fre", codec_name="subrip"),
    )
    selected = select_streams(
        info,
        keep_audio=frozenset({"spa"}),
        keep_subs=frozenset({"eng"}),
    )
    assert selected.audio == (2,)
    assert selected.subtitle == (4,)


def test_select_streams_rejects_empty_audio_after_filter() -> None:
    info = _media(
        _stream(0, StreamKind.VIDEO, codec_name="h264"),
        _stream(1, StreamKind.AUDIO, language="eng"),
    )
    with pytest.raises(OptimizeSpecError, match="No audio streams selected"):
        select_streams(info, keep_audio=frozenset({"spa"}))


def test_parse_ffmpeg_timestamp_and_speed() -> None:
    assert parse_ffmpeg_timestamp("01:02:03.5") == pytest.approx(3723.5)
    assert parse_ffmpeg_speed("1.25x") == pytest.approx(1.25)
    assert parse_ffmpeg_speed("N/A") is None


def test_progress_from_ffmpeg_fields_prefers_out_time_us() -> None:
    progress = progress_from_ffmpeg_fields(
        {
            "out_time_us": "30000000",
            "out_time_ms": "999999999",  # ignored when out_time_us is present
            "out_time": "99:99:99.9",  # ignored when out_time_us is present
            "speed": "2.0x",
        },
        total_seconds=120.0,
    )
    assert progress is not None
    assert progress.percent == pytest.approx(25.0)
    assert progress.out_time_seconds == pytest.approx(30.0)
    assert progress.eta_seconds == pytest.approx(45.0)
    line = format_optimize_progress_line(progress)
    assert "25.0%" in line
    assert "ETA" in line


def test_progress_from_ffmpeg_fields_uses_out_time_timestamp() -> None:
    progress = progress_from_ffmpeg_fields(
        {
            "out_time": "00:00:30.0",
            "out_time_ms": "999999999",  # ignored when out_time parses
            "speed": "1.0x",
        },
        total_seconds=120.0,
    )
    assert progress is not None
    assert progress.out_time_seconds == pytest.approx(30.0)
    assert progress.percent == pytest.approx(25.0)


def test_progress_from_ffmpeg_fields_treats_out_time_ms_as_microseconds() -> None:
    # FFmpeg's out_time_ms is microseconds despite the name (30s → 30_000_000).
    progress = progress_from_ffmpeg_fields(
        {
            "out_time_ms": "30000000",
            "speed": "2.0x",
        },
        total_seconds=120.0,
    )
    assert progress is not None
    assert progress.out_time_seconds == pytest.approx(30.0)
    assert progress.percent == pytest.approx(25.0)
    assert progress.eta_seconds == pytest.approx(45.0)


def test_progress_from_ffmpeg_fields_rejects_invalid_time_fields() -> None:
    assert (
        progress_from_ffmpeg_fields(
            {"out_time_us": "nope", "out_time": "N/A", "out_time_ms": "x"},
            total_seconds=60.0,
        )
        is None
    )


def test_build_optimize_command_includes_progress_flags() -> None:
    settings = Settings(_env_file=None)
    selected = select_streams(
        _media(
            _stream(0, StreamKind.VIDEO, codec_name="h264"),
            _stream(1, StreamKind.AUDIO, language="eng"),
        )
    )
    cmd = build_optimize_command(
        "ffmpeg",
        Path("in.mkv"),
        Path("out.mkv"),
        selected,
        profile=OptimizeProfile.REMUX,
        settings=settings,
        with_progress=True,
    )
    assert "-progress" in cmd and cmd[cmd.index("-progress") + 1] == "pipe:1"
    assert "-nostats" in cmd


def test_build_optimize_command_remux_copies() -> None:
    settings = Settings(_env_file=None)
    selected = select_streams(
        _media(
            _stream(0, StreamKind.VIDEO, codec_name="h264"),
            _stream(1, StreamKind.AUDIO, language="spa"),
            _stream(2, StreamKind.SUBTITLE, language="spa", codec_name="subrip"),
        )
    )
    cmd = build_optimize_command(
        "ffmpeg",
        Path("in.mkv"),
        Path("out.mkv"),
        selected,
        profile=OptimizeProfile.REMUX,
        settings=settings,
    )
    assert cmd[0] == "ffmpeg"
    assert "-map" in cmd and "0:0" in cmd and "0:1" in cmd and "0:2" in cmd
    assert cmd[cmd.index("-c:v") + 1] == "copy"
    assert cmd[cmd.index("-c:a") + 1] == "copy"
    assert cmd[cmd.index("-c:s") + 1] == "copy"
    assert "-vf" not in cmd
    assert "subtitles=" not in " ".join(cmd)


def test_build_optimize_command_balanced_uses_x265() -> None:
    settings = Settings(
        _env_file=None,
        optimize_balanced_crf=22,
        optimize_x265_preset="fast",
        optimize_audio_codec="libopus",
        optimize_audio_bitrate="160k",
    )
    selected = select_streams(
        _media(
            _stream(0, StreamKind.VIDEO, codec_name="h264"),
            _stream(1, StreamKind.AUDIO, language="eng"),
        )
    )
    cmd = build_optimize_command(
        "ffmpeg",
        Path("in.mkv"),
        Path("out.mkv"),
        selected,
        profile=OptimizeProfile.BALANCED,
        settings=settings,
    )
    assert cmd[cmd.index("-c:v") + 1] == "libx265"
    assert cmd[cmd.index("-crf") + 1] == "22"
    assert cmd[cmd.index("-preset") + 1] == "fast"
    assert cmd[cmd.index("-c:a") + 1] == "libopus"
    assert cmd[cmd.index("-b:a") + 1] == "160k"
    assert "aformat=channel_layouts=7.1|5.1|stereo|mono" in cmd
    assert cmd[cmd.index("-mapping_family") + 1] == "1"


def test_build_optimize_command_archive_crf() -> None:
    settings = Settings(_env_file=None, optimize_archive_crf=18)
    selected = select_streams(
        _media(
            _stream(0, StreamKind.VIDEO, codec_name="h264"),
            _stream(1, StreamKind.AUDIO, language="eng"),
        )
    )
    cmd = build_optimize_command(
        "ffmpeg",
        Path("in.mkv"),
        Path("out.mkv"),
        selected,
        profile=OptimizeProfile.ARCHIVE,
        settings=settings,
    )
    assert cmd[cmd.index("-c:v") + 1] == "libx265"
    assert cmd[cmd.index("-crf") + 1] == "18"


def test_build_optimize_command_compact_uses_crf_and_uhd_maxrate() -> None:
    settings = Settings(_env_file=None, optimize_compact_crf=26)
    video = StreamInfo(
        index=0,
        kind=StreamKind.VIDEO,
        codec_name="hevc",
        width=3840,
        height=1608,
        pix_fmt="yuv420p10le",
        profile="Main 10",
        color_primaries="bt2020",
        color_transfer="smpte2084",
        color_space="bt2020nc",
        color_range="tv",
        dolby_vision=True,
    )
    selected = select_streams(
        _media(
            _stream(0, StreamKind.VIDEO, codec_name="hevc"),
            _stream(1, StreamKind.AUDIO, language="eng"),
        )
    )
    cmd = build_optimize_command(
        "ffmpeg",
        Path("in.mkv"),
        Path("out.mkv"),
        selected,
        profile=OptimizeProfile.COMPACT,
        settings=settings,
        video=video,
    )
    joined = " ".join(cmd)
    assert cmd[cmd.index("-c:v") + 1] == "libx265"
    assert cmd[cmd.index("-crf") + 1] == "26"
    assert cmd[cmd.index("-maxrate") + 1] == "10M"
    assert cmd[cmd.index("-bufsize") + 1] == "20000000"
    assert cmd[cmd.index("-pix_fmt") + 1] == "yuv420p10le"
    assert cmd[cmd.index("-color_primaries") + 1] == "bt2020"
    assert cmd[cmd.index("-color_trc") + 1] == "smpte2084"
    assert cmd[cmd.index("-colorspace") + 1] == "bt2020nc"
    assert "hdr10-opt=1" in joined
    assert "-vf" not in cmd
    assert "subtitles=" not in joined


def test_build_optimize_command_audio_slim() -> None:
    settings = Settings(_env_file=None)
    selected = select_streams(
        _media(
            _stream(0, StreamKind.VIDEO, codec_name="h264"),
            _stream(1, StreamKind.AUDIO, language="eng"),
        )
    )
    cmd = build_optimize_command(
        "ffmpeg",
        Path("in.mkv"),
        Path("out.mkv"),
        selected,
        profile=OptimizeProfile.AUDIO_SLIM,
        settings=settings,
    )
    assert cmd[cmd.index("-c:v") + 1] == "copy"
    assert cmd[cmd.index("-c:a") + 1] == "libopus"
    assert "-mapping_family" in cmd


def _write_tiny_srt(path: Path, text: str = "Hello") -> None:
    path.write_text(
        "1\n00:00:00,000 --> 00:00:00,400\n" + text + "\n",
        encoding="utf-8",
    )


def _build_multi_track_fixture(tmp_path: Path) -> Path:
    """Create a short MKV with eng+spa audio and eng+spa softsubs."""
    source = tmp_path / "source.mkv"
    eng_srt = tmp_path / "en.srt"
    spa_srt = tmp_path / "es.srt"
    _write_tiny_srt(eng_srt, "Hello")
    _write_tiny_srt(spa_srt, "Hola")

    completed = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=64x64:d=0.5",
            "-f",
            "lavfi",
            "-i",
            "sine=f=440:d=0.5",
            "-f",
            "lavfi",
            "-i",
            "sine=f=880:d=0.5",
            "-i",
            str(eng_srt),
            "-i",
            str(spa_srt),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:a:0",
            "-map",
            "3:0",
            "-map",
            "4:0",
            "-c:v",
            "libx264",
            "-c:a",
            "aac",
            "-c:s",
            "srt",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:a:1",
            "language=spa",
            "-metadata:s:s:0",
            "language=eng",
            "-metadata:s:s:1",
            "language=spa",
            "-shortest",
            str(source),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        pytest.skip(f"ffmpeg multi-track fixture failed: {completed.stderr}")
    return source


@requires_ffmpeg
def test_optimize_remux_keep_filters_integration(tmp_path: Path) -> None:
    from jarvis_media_processor.media import inspect_media

    source = _build_multi_track_fixture(tmp_path)
    out = tmp_path / "out.mkv"
    settings = Settings(_env_file=None)

    result = optimize_mkv(
        source,
        out,
        profile=OptimizeProfile.REMUX,
        keep_audio="spa",
        keep_subs="spa",
        settings=settings,
    )
    assert result == out
    assert out.is_file()
    info = inspect_media(out, settings=settings)
    assert len(info.video_streams) == 1
    assert len(info.audio_streams) == 1
    assert info.audio_streams[0].language == "spa"
    subs = [s for s in info.streams if s.kind == StreamKind.SUBTITLE]
    assert len(subs) == 1
    assert subs[0].language == "spa"


@requires_ffmpeg
def test_optimize_compact_reencodes_hevc(tmp_path: Path) -> None:
    from jarvis_media_processor.media import inspect_media

    source = _build_multi_track_fixture(tmp_path)
    out = tmp_path / "compact.mkv"
    settings = Settings(
        _env_file=None,
        optimize_audio_codec="aac",
        optimize_audio_bitrate="128k",
        optimize_x265_preset="ultrafast",
    )
    optimize_mkv(
        source,
        out,
        profile=OptimizeProfile.COMPACT,
        keep_audio="spa",
        keep_subs="spa",
        settings=settings,
    )
    info = inspect_media(out, settings=settings)
    assert info.video_streams[0].codec_name in {"hevc", "h265"}
    assert len(info.audio_streams) == 1
    assert info.audio_streams[0].language == "spa"
    subs = [s for s in info.streams if s.kind == StreamKind.SUBTITLE]
    assert len(subs) == 1
    assert subs[0].language == "spa"


@requires_ffmpeg
def test_optimize_audio_slim_reencodes_audio(tmp_path: Path) -> None:
    from jarvis_media_processor.media import inspect_media

    source = _build_multi_track_fixture(tmp_path)
    out = tmp_path / "slim.mkv"
    # Use AAC in the integration fixture — widely available; Opus is covered
    # by unit tests of the command builder / settings defaults.
    settings = Settings(
        _env_file=None,
        optimize_audio_codec="aac",
        optimize_audio_bitrate="128k",
    )

    optimize_mkv(
        source,
        out,
        profile=OptimizeProfile.AUDIO_SLIM,
        keep_audio="eng,spa",
        settings=settings,
    )
    info = inspect_media(out, settings=settings)
    assert info.video_streams[0].codec_name in {"h264", "libx264"}
    assert all(a.codec_name == "aac" for a in info.audio_streams)
    assert {a.language for a in info.audio_streams} == {"eng", "spa"}


@requires_ffmpeg
def test_optimize_reports_progress_callback(tmp_path: Path) -> None:
    source = _build_multi_track_fixture(tmp_path)
    out = tmp_path / "progress.mkv"
    settings = Settings(
        _env_file=None,
        optimize_audio_codec="aac",
        optimize_audio_bitrate="128k",
    )
    seen: list[float] = []

    def _cb(progress: object) -> None:
        from jarvis_media_processor.output import OptimizeProgress

        assert isinstance(progress, OptimizeProgress)
        seen.append(progress.percent)

    optimize_mkv(
        source,
        out,
        profile=OptimizeProfile.AUDIO_SLIM,
        settings=settings,
        on_progress=_cb,
    )
    assert out.is_file()
    assert seen, "expected at least one progress callback"


@requires_ffmpeg
def test_optimize_dry_run_returns_command(tmp_path: Path) -> None:
    source = _build_multi_track_fixture(tmp_path)
    out = tmp_path / "dry.mkv"
    settings = Settings(_env_file=None)
    cmd = optimize_mkv(
        source,
        out,
        profile=OptimizeProfile.REMUX,
        settings=settings,
        dry_run=True,
    )
    assert isinstance(cmd, list)
    assert Path(cmd[0]).name.lower() in {"ffmpeg", "ffmpeg.exe"}
    assert not out.exists()


@requires_ffmpeg
def test_optimize_refuses_overwrite_input(tmp_path: Path) -> None:
    source = _build_multi_track_fixture(tmp_path)
    with pytest.raises(OutputPathError):
        optimize_mkv(
            source,
            source,
            profile=OptimizeProfile.REMUX,
            settings=Settings(_env_file=None),
        )
