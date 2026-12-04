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

# Blu-ray / UHD bitmap subtitle codecs (need OCR to become SRT).
_PGS_SUBTITLE_CODECS = frozenset(
    {
        "hdmv_pgs_subtitle",
        "pgssub",
        "pgs",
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


def is_pgs_subtitle_codec(codec_name: str | None) -> bool:
    """True when the codec is a PGS/bitmap softsub (OCR required)."""
    if not codec_name:
        return False
    return codec_name.strip().lower() in _PGS_SUBTITLE_CODECS


def has_text_subtitle(
    info: MediaInfo,
    *,
    language: str | None = None,
    title_prefer: str | None = "dialogue",
) -> bool:
    """True when a text softsub matching ``language`` (or any text track) exists."""
    try:
        resolve_subtitle_stream_index(
            info,
            language=language,
            title_prefer=title_prefer,
            stream_index=None,
        )
    except SubtitleStreamSelectError:
        return False
    return True


def has_pgs_subtitle(
    info: MediaInfo,
    *,
    language: str | None = None,
    title_prefer: str | None = "dialogue",
) -> bool:
    """True when a PGS softsub can be resolved (optional title preference)."""
    try:
        resolve_pgs_subtitle_stream_index(
            info,
            language=language,
            title_prefer=title_prefer,
            stream_index=None,
        )
    except SubtitleStreamSelectError:
        return False
    return True


def resolve_pgs_subtitle_stream_index(
    info: MediaInfo,
    *,
    language: str | None = None,
    title_prefer: str | None = "dialogue",
    stream_index: int | None = None,
) -> int:
    """Resolve a 0-based PGS subtitle index for FFmpeg ``0:s:N``.

    Selection rules:
    - Explicit ``stream_index`` wins (must be PGS).
    - Among PGS tracks (optionally filtered by ``language``), prefer a track
      whose title contains ``title_prefer`` (case-insensitive), e.g. ``Dialogue``.
    - If no title match, require a unique remaining PGS candidate.

    Raises:
        SubtitleStreamSelectError: Missing / ambiguous / not PGS.
    """
    subs = subtitle_streams(info)
    if stream_index is not None:
        if stream_index < 0 or stream_index >= len(subs):
            raise SubtitleStreamSelectError(
                f"Subtitle stream index {stream_index} out of range "
                f"(file has {len(subs)} subtitle stream(s)): {info.path}"
            )
        stream = subs[stream_index]
        if not is_pgs_subtitle_codec(stream.codec_name):
            raise SubtitleStreamSelectError(
                f"Subtitle stream {stream_index} codec {stream.codec_name!r} "
                f"is not PGS: {info.path}"
            )
        return stream_index

    tag = normalize_language_tag(language)
    if tag is not None:
        candidates = [
            i
            for i, stream in enumerate(subs)
            if is_pgs_subtitle_codec(stream.codec_name)
            and normalize_language_tag(stream.language) == tag
        ]
    else:
        candidates = [
            i for i, stream in enumerate(subs) if is_pgs_subtitle_codec(stream.codec_name)
        ]

    if not candidates:
        available = _available_languages(subs)
        raise SubtitleStreamSelectError(
            "No PGS subtitle stream"
            + (f" with language {tag!r}" if tag else "")
            + f" in {info.path} (available: {available})"
        )

    prefer = (title_prefer or "").strip().lower()
    if prefer:
        titled = [
            i
            for i in candidates
            if prefer in ((subs[i].title or "").strip().lower())
        ]
        if len(titled) == 1:
            return titled[0]
        if len(titled) > 1:
            raise SubtitleStreamSelectError(
                f"Ambiguous PGS title preference {title_prefer!r}: "
                f"{len(titled)} matches in {info.path}; pass --stream-index"
            )

    if len(candidates) == 1:
        return candidates[0]

    titles = [subs[i].title or "?" for i in candidates]
    raise SubtitleStreamSelectError(
        f"Ambiguous PGS subtitle streams in {info.path} "
        f"(titles: {', '.join(titles)}); pass --stream-index or "
        f"--pgs-title-prefer matching one track"
    )


def resolve_subtitle_stream_index(
    info: MediaInfo,
    *,
    language: str | None = None,
    title_prefer: str | None = "dialogue",
    stream_index: int | None = None,
) -> int:
    """Resolve a 0-based subtitle-stream index for FFmpeg ``0:s:N`` mapping.

    Selection rules:
    - If ``stream_index`` is set, validate it and return it (overrides language).
    - Else collect text tracks (optionally filtered by ``language``).
    - If several remain, prefer a track whose title contains ``title_prefer``
      (case-insensitive), e.g. ``Dialogue`` over ``Signs`` (same as PGS).
    - Else require a unique remaining candidate.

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
        candidates = [
            i
            for i, stream in enumerate(subs)
            if is_text_subtitle_codec(stream.codec_name)
            and normalize_language_tag(stream.language) == tag
        ]
        if not candidates:
            # Distinguish "no track for language" vs "language is bitmap-only".
            lang_any = [
                i
                for i, stream in enumerate(subs)
                if normalize_language_tag(stream.language) == tag
            ]
            available = _available_languages(subs)
            if lang_any and not any(
                is_text_subtitle_codec(subs[i].codec_name) for i in lang_any
            ):
                raise SubtitleStreamSelectError(
                    f"Subtitle language {tag!r} uses codec "
                    f"{subs[lang_any[0]].codec_name!r}, "
                    f"which is not convertible to SRT: {info.path}"
                )
            raise SubtitleStreamSelectError(
                f"No subtitle stream with language {tag!r} in {info.path} "
                f"(available: {available})"
            )
    else:
        candidates = [
            i for i, stream in enumerate(subs) if is_text_subtitle_codec(stream.codec_name)
        ]
        if not candidates:
            raise SubtitleStreamSelectError(
                f"No text subtitle streams found in {info.path}"
            )

    prefer = (title_prefer or "").strip().lower()
    if prefer and len(candidates) > 1:
        titled = [
            i
            for i in candidates
            if prefer in ((subs[i].title or "").strip().lower())
        ]
        if len(titled) == 1:
            return titled[0]
        if len(titled) > 1:
            raise SubtitleStreamSelectError(
                f"Ambiguous text title preference {title_prefer!r}: "
                f"{len(titled)} matches in {info.path}; pass --stream-index"
            )

    if len(candidates) == 1:
        return candidates[0]

    if tag is not None:
        raise SubtitleStreamSelectError(
            f"Ambiguous language {tag!r}: {len(candidates)} text subtitle streams "
            f"in {info.path}; pass an explicit stream index or "
            f"--pgs-title-prefer matching one track"
        )
    available = _available_languages([subs[i] for i in candidates])
    raise SubtitleStreamSelectError(
        f"Multiple text subtitle streams in {info.path} "
        f"(languages: {available}); pass --source-language or --stream-index"
    )


def _available_languages(streams: list[StreamInfo]) -> str:
    tags = [normalize_language_tag(s.language) or "?" for s in streams]
    return ", ".join(tags) if tags else "(none)"
