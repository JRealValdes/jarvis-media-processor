"""Health checks for nightly compressed proposals."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.errors import MediaError
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.media.models import MediaInfo, StreamInfo, StreamKind
from jarvis_media_processor.nightly.models import HealthCheckResult, TrackIdentity


def track_identity(stream: StreamInfo) -> TrackIdentity:
    """Build a comparable identity for an audio/subtitle stream."""
    return TrackIdentity(
        kind=stream.kind.value,
        language=(stream.language or "").strip().lower(),
        title=(stream.title or "").strip().lower(),
        codec_name=(stream.codec_name or "").strip().lower(),
    )


def _identity_key(identity: TrackIdentity) -> tuple[str, str, str]:
    """Match on kind/language/title only — codecs often change during optimize."""
    return (identity.kind, identity.language, identity.title)


def _stream_identities(info: MediaInfo, kind: StreamKind) -> list[TrackIdentity]:
    return [track_identity(s) for s in info.streams if s.kind == kind]


def _missing_identities(
    original: list[TrackIdentity],
    compressed: list[TrackIdentity],
) -> list[TrackIdentity]:
    """Multiset difference: identities present in original but not covered in compressed."""
    left = Counter(_identity_key(i) for i in original)
    right = Counter(_identity_key(i) for i in compressed)
    missing_keys = left - right
    by_key = {_identity_key(i): i for i in original}
    missing: list[TrackIdentity] = []
    for key, count in missing_keys.items():
        identity = by_key[key]
        missing.extend([identity] * count)
    return missing


def compare_media_health(
    original: MediaInfo,
    compressed: MediaInfo,
    *,
    duration_tolerance_seconds: float,
) -> HealthCheckResult:
    """Compare probe metadata; pass only when tracks + duration look intact."""
    reasons: list[str] = []
    orig_audio = _stream_identities(original, StreamKind.AUDIO)
    comp_audio = _stream_identities(compressed, StreamKind.AUDIO)
    orig_subs = _stream_identities(original, StreamKind.SUBTITLE)
    comp_subs = _stream_identities(compressed, StreamKind.SUBTITLE)

    missing_audio = _missing_identities(orig_audio, comp_audio)
    missing_subs = _missing_identities(orig_subs, comp_subs)
    if missing_audio:
        reasons.append(f"Missing {len(missing_audio)} audio track identity(ies) after compress.")
    if missing_subs:
        reasons.append(f"Missing {len(missing_subs)} subtitle track identity(ies) after compress.")

    if not compressed.video_streams:
        reasons.append("Compressed file has no video stream.")

    orig_dur = original.duration_seconds
    comp_dur = compressed.duration_seconds
    if orig_dur is None:
        reasons.append("Original duration unknown.")
    elif comp_dur is None:
        reasons.append("Compressed duration unknown.")
    else:
        delta = abs(float(comp_dur) - float(orig_dur))
        if delta > duration_tolerance_seconds:
            reasons.append(
                f"Duration delta {delta:.3f}s exceeds tolerance {duration_tolerance_seconds:.3f}s."
            )

    return HealthCheckResult(
        passed=not reasons,
        reasons=reasons,
        original_duration_seconds=orig_dur,
        compressed_duration_seconds=comp_dur,
        original_audio_count=len(orig_audio),
        compressed_audio_count=len(comp_audio),
        original_subtitle_count=len(orig_subs),
        compressed_subtitle_count=len(comp_subs),
        missing_audio=missing_audio,
        missing_subtitles=missing_subs,
    )


def health_check_files(
    original_path: Path,
    compressed_path: Path,
    *,
    settings: Settings | None = None,
) -> HealthCheckResult:
    """Probe both files and compare health."""
    cfg = settings or get_settings()
    try:
        original = inspect_media(original_path, settings=cfg)
        compressed = inspect_media(compressed_path, settings=cfg)
    except (MediaError, OSError, ValueError, RuntimeError) as exc:
        return HealthCheckResult(
            passed=False,
            reasons=[f"Probe failed: {exc}"],
        )
    return compare_media_health(
        original,
        compressed,
        duration_tolerance_seconds=cfg.nightly_duration_tolerance_seconds,
    )
