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
