"""Resolve which audio stream to use for match or graft roles."""

from __future__ import annotations

from jarvis_media_processor.media.errors import AudioStreamSelectError
from jarvis_media_processor.media.models import MediaInfo, StreamInfo


def normalize_language_tag(language: str | None) -> str | None:
    """Lowercase / strip a BCP-47-ish language tag; empty → None."""
    if language is None:
        return None
    tag = language.strip().lower()
    return tag or None


def resolve_audio_stream_index(
    info: MediaInfo,
    *,
    language: str | None = None,
    stream_index: int | None = None,
) -> int | None:
    """Resolve a 0-based audio-stream index for FFmpeg ``0:a:N`` mapping.

    Selection rules:
    - If ``stream_index`` is set, validate it and return it (overrides language).
    - Else if ``language`` is set, return the unique audio stream with that tag.
    - Else return ``None`` (caller uses container default / first audio).

    Args:
        info: Inspected media metadata.
        language: Optional language tag (e.g. ``eng``, ``spa``).
        stream_index: Optional explicit 0-based index among audio streams.

    Returns:
        Audio stream index, or ``None`` for default first-audio behavior.

    Raises:
        AudioStreamSelectError: Missing stream, out of range, or ambiguous language.
    """
    audios = list(info.audio_streams)
    if stream_index is not None:
        if stream_index < 0 or stream_index >= len(audios):
            raise AudioStreamSelectError(
                f"Audio stream index {stream_index} out of range "
                f"(file has {len(audios)} audio stream(s)): {info.path}"
            )
        return stream_index

    tag = normalize_language_tag(language)
    if tag is None:
        return None

    matches = [
        i
        for i, stream in enumerate(audios)
        if normalize_language_tag(stream.language) == tag
    ]
    if not matches:
        available = _available_languages(audios)
        raise AudioStreamSelectError(
            f"No audio stream with language {tag!r} in {info.path} "
            f"(available: {available})"
        )
    if len(matches) > 1:
        raise AudioStreamSelectError(
            f"Ambiguous language {tag!r}: {len(matches)} audio streams in {info.path}; "
            "pass an explicit stream index"
        )
    return matches[0]


def match_languages_equal(
    base_language: str | None,
    donor_language: str | None,
) -> bool:
    """True when both sides name the same non-empty language tag."""
    left = normalize_language_tag(base_language)
    right = normalize_language_tag(donor_language)
    return left is not None and left == right


def _available_languages(audios: list[StreamInfo]) -> str:
    tags = [normalize_language_tag(s.language) or "?" for s in audios]
    return ", ".join(tags) if tags else "(none)"
