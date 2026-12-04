"""Resolve which subtitle stream to extract from a media file."""

from __future__ import annotations

from jarvis_media_processor.media.audio_select import normalize_language_tag
from jarvis_media_processor.media.errors import MediaError
from jarvis_media_processor.media.models import MediaInfo, StreamInfo, StreamKind

# Codecs FFmpeg can typically dump to text SRT.
_TEXT_SUBTITLE_CODECS = frozenset(
    {
        "subrip",
        "srt",
        "ass",
        "ssa",
        "webvtt",
        "mov_text",
        "text",
        "ttml",
        "dvb_teletext",
    }
)


class SubtitleStreamSelectError(MediaError):
    """Subtitle stream could not be resolved by language or index."""


def subtitle_streams(info: MediaInfo) -> list[StreamInfo]:
    """Return subtitle streams in container order."""
    return [s for s in info.streams if s.kind == StreamKind.SUBTITLE]


def is_text_subtitle_codec(codec_name: str | None) -> bool:
    """True when the codec is likely convertible to SRT text."""
    if not codec_name:
        return False
    return codec_name.strip().lower() in _TEXT_SUBTITLE_CODECS


def has_text_subtitle(
    info: MediaInfo,
    *,
    language: str | None = None,
) -> bool:
    """True when a text softsub matching ``language`` (or any text track) exists."""
    try:
        resolve_subtitle_stream_index(info, language=language, stream_index=None)
    except SubtitleStreamSelectError:
        return False
    return True


def resolve_subtitle_stream_index(
    info: MediaInfo,
    *,
    language: str | None = None,
    stream_index: int | None = None,
) -> int:
    """Resolve a 0-based subtitle-stream index for FFmpeg ``0:s:N`` mapping.

    Selection rules:
    - If ``stream_index`` is set, validate it and return it (overrides language).
    - Else if ``language`` is set, return the unique subtitle stream with that tag.
    - Else if exactly one text subtitle exists, return it.
    - Else error (ambiguous or missing).

    Raises:
        SubtitleStreamSelectError: Missing, out of range, bitmap-only, or ambiguous.
    """
    subs = subtitle_streams(info)
    if stream_index is not None:
        if stream_index < 0 or stream_index >= len(subs):
            raise SubtitleStreamSelectError(
                f"Subtitle stream index {stream_index} out of range "
                f"(file has {len(subs)} subtitle stream(s)): {info.path}"
            )
        stream = subs[stream_index]
        if not is_text_subtitle_codec(stream.codec_name):
            raise SubtitleStreamSelectError(
                f"Subtitle stream {stream_index} codec {stream.codec_name!r} "
                f"is not a text format convertible to SRT: {info.path}"
            )
        return stream_index

    tag = normalize_language_tag(language)
    if tag is not None:
        matches = [
            i
            for i, stream in enumerate(subs)
            if normalize_language_tag(stream.language) == tag
        ]
        if not matches:
            available = _available_languages(subs)
            raise SubtitleStreamSelectError(
                f"No subtitle stream with language {tag!r} in {info.path} "
                f"(available: {available})"
            )
        if len(matches) > 1:
            raise SubtitleStreamSelectError(
                f"Ambiguous language {tag!r}: {len(matches)} subtitle streams "
                f"in {info.path}; pass an explicit stream index"
            )
        chosen = matches[0]
        if not is_text_subtitle_codec(subs[chosen].codec_name):
            raise SubtitleStreamSelectError(
                f"Subtitle language {tag!r} uses codec {subs[chosen].codec_name!r}, "
                f"which is not convertible to SRT: {info.path}"
            )
        return chosen

    text_indexes = [
        i for i, stream in enumerate(subs) if is_text_subtitle_codec(stream.codec_name)
    ]
    if not text_indexes:
        raise SubtitleStreamSelectError(
            f"No text subtitle streams found in {info.path}"
        )
    if len(text_indexes) > 1:
        available = _available_languages([subs[i] for i in text_indexes])
        raise SubtitleStreamSelectError(
            f"Multiple text subtitle streams in {info.path} "
            f"(languages: {available}); pass --source-language or --stream-index"
        )
    return text_indexes[0]


def _available_languages(streams: list[StreamInfo]) -> str:
    tags = [normalize_language_tag(s.language) or "?" for s in streams]
    return ", ".join(tags) if tags else "(none)"
