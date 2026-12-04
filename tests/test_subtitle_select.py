"""Subtitle stream selection helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis_media_processor.media.models import FormatInfo, MediaInfo, StreamInfo, StreamKind
from jarvis_media_processor.subtitles.select import (
    SubtitleStreamSelectError,
    resolve_subtitle_stream_index,
)


def _info(*subs: StreamInfo) -> MediaInfo:
    streams = list(subs)
    return MediaInfo(
        path=Path("episode.mkv"),
        format=FormatInfo(),
        streams=streams,
        video_streams=[],
        audio_streams=[],
    )


def test_resolve_by_language() -> None:
    info = _info(
        StreamInfo(index=2, kind=StreamKind.SUBTITLE, codec_name="subrip", language="eng"),
        StreamInfo(index=3, kind=StreamKind.SUBTITLE, codec_name="ass", language="spa"),
    )
    assert resolve_subtitle_stream_index(info, language="eng") == 0


def test_resolve_rejects_bitmap() -> None:
    info = _info(
        StreamInfo(
            index=2,
            kind=StreamKind.SUBTITLE,
            codec_name="hdmv_pgs_subtitle",
            language="eng",
        ),
    )
    with pytest.raises(SubtitleStreamSelectError):
        resolve_subtitle_stream_index(info, language="eng")


def test_resolve_auto_single_text() -> None:
    info = _info(
        StreamInfo(index=2, kind=StreamKind.SUBTITLE, codec_name="subrip", language="eng"),
    )
    assert resolve_subtitle_stream_index(info, language=None) == 0


def test_resolve_ambiguous_without_language() -> None:
    info = _info(
        StreamInfo(index=2, kind=StreamKind.SUBTITLE, codec_name="subrip", language="eng"),
        StreamInfo(index=3, kind=StreamKind.SUBTITLE, codec_name="subrip", language="spa"),
    )
    with pytest.raises(SubtitleStreamSelectError):
        resolve_subtitle_stream_index(info, language=None)


def test_resolve_pgs_prefers_dialogue_title() -> None:
    from jarvis_media_processor.subtitles.select import resolve_pgs_subtitle_stream_index

    info = _info(
        StreamInfo(
            index=3,
            kind=StreamKind.SUBTITLE,
            codec_name="hdmv_pgs_subtitle",
            language="eng",
            title="Signs / Songs",
        ),
        StreamInfo(
            index=4,
            kind=StreamKind.SUBTITLE,
            codec_name="hdmv_pgs_subtitle",
            language="eng",
            title="Dialogue",
        ),
    )
    assert resolve_pgs_subtitle_stream_index(info, language="eng", title_prefer="dialogue") == 1


def test_resolve_text_prefers_dialogue_title() -> None:
    info = _info(
        StreamInfo(
            index=3,
            kind=StreamKind.SUBTITLE,
            codec_name="ass",
            language="eng",
            title="Signs",
        ),
        StreamInfo(
            index=4,
            kind=StreamKind.SUBTITLE,
            codec_name="ass",
            language="eng",
            title="Dialogue",
        ),
    )
    assert resolve_subtitle_stream_index(info, language="eng", title_prefer="dialogue") == 1


def test_has_text_subtitle_with_signs_and_dialogue() -> None:
    from jarvis_media_processor.subtitles.select import has_text_subtitle

    info = _info(
        StreamInfo(
            index=3,
            kind=StreamKind.SUBTITLE,
            codec_name="ass",
            language="eng",
            title="Signs",
        ),
        StreamInfo(
            index=4,
            kind=StreamKind.SUBTITLE,
            codec_name="ass",
            language="eng",
            title="Dialogue",
        ),
    )
    assert has_text_subtitle(info, language="eng", title_prefer="dialogue") is True


def test_build_extract_pgs_command() -> None:
    from jarvis_media_processor.subtitles.pgs_ocr import build_extract_pgs_command

    cmd = build_extract_pgs_command(
        "ffmpeg",
        Path("ep.mkv"),
        Path("ep.en.sup"),
        subtitle_stream_index=1,
    )
    assert "0:s:1" in cmd
    assert "copy" in cmd
    assert str(Path("ep.en.sup")) == cmd[-1]
