"""Extract a text subtitle stream from media into an SRT file via FFmpeg."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from jarvis_media_processor.audio.extract import resolve_ffmpeg
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.errors import MediaFileNotFoundError
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.subtitles.select import resolve_subtitle_stream_index

logger = logging.getLogger(__name__)


def build_extract_subtitle_command(
    ffmpeg: str,
    source: Path,
    destination: Path,
    *,
    subtitle_stream_index: int,
) -> list[str]:
    """Build FFmpeg argv that dumps ``0:s:N`` to an SRT file."""
    return [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        f"0:s:{subtitle_stream_index}",
        "-c:s",
        "srt",
        str(destination),
    ]


def extract_subtitle_srt(
    source_path: Path | str,
    destination_path: Path | str,
    *,
    settings: Settings | None = None,
    language: str | None = "eng",
    title_prefer: str | None = "dialogue",
    stream_index: int | None = None,
) -> Path:
    """Extract a text softsub track from ``source`` into ``destination`` (.srt).

    Args:
        source_path: Media containing soft subtitles.
        destination_path: Output ``.srt`` path.
        settings: Optional settings.
        language: Preferred language tag (default ``eng``). Ignored when
            ``stream_index`` is set. Pass ``None`` to auto-pick a sole text track.
        title_prefer: When several text tracks share ``language``, prefer a
            title containing this string (default ``dialogue``).
        stream_index: Explicit 0-based index among subtitle streams.

    Returns:
        Resolved destination path.
    """
    cfg = settings or get_settings()
    source = Path(source_path)
    destination = Path(destination_path)
    if not source.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    info = inspect_media(source, settings=cfg)
    prefer = (
        title_prefer
        if title_prefer is not None
        else getattr(cfg, "subtitle_pgs_title_prefer", "dialogue")
    )
    sub_index = resolve_subtitle_stream_index(
        info,
        language=language,
        title_prefer=prefer,
        stream_index=stream_index,
    )
    ffmpeg = resolve_ffmpeg(cfg.ffmpeg_path)
    cmd = build_extract_subtitle_command(
        ffmpeg,
        source,
        destination,
        subtitle_stream_index=sub_index,
    )
    logger.debug("Extracting subtitles: %s", " ".join(cmd))
    completed = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        raise RuntimeError(f"FFmpeg subtitle extract failed: {stderr}")
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"Subtitle extract produced empty file: {destination}")
    return destination.resolve()
