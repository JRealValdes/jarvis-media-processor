"""Tests for audio stream language/index resolution."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis_media_processor.media.audio_select import (
    match_languages_equal,
    normalize_language_tag,
    resolve_audio_stream_index,
)
from jarvis_media_processor.media.errors import AudioStreamSelectError
from jarvis_media_processor.media.models import FormatInfo, MediaInfo, StreamInfo, StreamKind


def _info(*langs: str | None) -> MediaInfo:
    streams = [
        StreamInfo(index=i + 1, kind=StreamKind.AUDIO, language=lang)
        for i, lang in enumerate(langs)
    ]
    return MediaInfo(
        path=Path("sample.mkv"),
        format=FormatInfo(),
        streams=streams,
        audio_streams=streams,
    )


def test_normalize_language_tag() -> None:
    assert normalize_language_tag(" ENG ") == "eng"
    assert normalize_language_tag("") is None
    assert normalize_language_tag(None) is None


def test_resolve_by_language() -> None:
    info = _info("ita", "eng", "spa")
    assert resolve_audio_stream_index(info, language="eng") == 1
    assert resolve_audio_stream_index(info, language="SPA") == 2


def test_resolve_default_none() -> None:
    info = _info("ita", "eng")
    assert resolve_audio_stream_index(info) is None


def test_resolve_explicit_index_overrides_language() -> None:
    info = _info("ita", "eng")
    assert resolve_audio_stream_index(info, language="eng", stream_index=0) == 0


def test_resolve_missing_language() -> None:
    info = _info("ita", "eng")
    with pytest.raises(AudioStreamSelectError, match="No audio stream"):
        resolve_audio_stream_index(info, language="spa")


def test_resolve_ambiguous_language() -> None:
    info = _info("eng", "eng")
    with pytest.raises(AudioStreamSelectError, match="Ambiguous"):
        resolve_audio_stream_index(info, language="eng")


def test_resolve_index_out_of_range() -> None:
    info = _info("eng")
    with pytest.raises(AudioStreamSelectError, match="out of range"):
        resolve_audio_stream_index(info, stream_index=3)


def test_match_languages_equal() -> None:
    assert match_languages_equal("eng", "ENG")
    assert not match_languages_equal("eng", "spa")
    assert not match_languages_equal("eng", None)
    assert not match_languages_equal(None, None)
