"""Build an English SRT from a media audio track via OpenAI Whisper."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from jarvis_media_processor.audio.extract import resolve_ffmpeg
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.audio_select import resolve_audio_stream_index
from jarvis_media_processor.media.errors import MediaFileNotFoundError
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.subtitles.translate import (
    SubtitleTranslateError,
    resolve_openai_api_key,
)

logger = logging.getLogger(__name__)

# OpenAI Whisper upload limit is 25 MiB; keep compressed speech audio smaller.
_MAX_UPLOAD_BYTES = 24 * 1024 * 1024


def build_whisper_audio_command(
    ffmpeg: str,
    source: Path,
    destination: Path,
    *,
    audio_stream_index: int,
) -> list[str]:
    """Build FFmpeg argv for a mono MP3 suitable for Whisper upload."""
    return [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        f"0:a:{audio_stream_index}",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "libmp3lame",
        "-b:a",
        "64k",
        str(destination),
    ]


def extract_whisper_audio(
    source_path: Path | str,
    destination_path: Path | str,
    *,
    settings: Settings | None = None,
    language: str | None = "eng",
    stream_index: int | None = None,
) -> Path:
    """Extract a compact mono MP3 from ``source`` for Whisper."""
    cfg = settings or get_settings()
    source = Path(source_path)
    destination = Path(destination_path)
    if not source.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)

    info = inspect_media(source, settings=cfg)
    audio_index = resolve_audio_stream_index(
        info,
        language=language,
        stream_index=stream_index,
    )
    if audio_index is None:
        if not info.audio_streams:
            raise SubtitleTranslateError(f"No audio streams in {source}")
        audio_index = 0

    ffmpeg = resolve_ffmpeg(cfg.ffmpeg_path)
    cmd = build_whisper_audio_command(
        ffmpeg,
        source,
        destination,
        audio_stream_index=audio_index,
    )
    logger.debug("Extracting Whisper audio: %s", " ".join(cmd))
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
        raise RuntimeError(f"FFmpeg Whisper audio extract failed: {stderr}")
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"Whisper audio extract produced empty file: {destination}")
    if destination.stat().st_size > _MAX_UPLOAD_BYTES:
        raise SubtitleTranslateError(
            f"Whisper audio exceeds OpenAI upload limit ({destination.stat().st_size} bytes): "
            f"{destination}. Split the media or lower bitrate."
        )
    return destination.resolve()


def transcribe_to_srt(
    audio_path: Path | str,
    srt_path: Path | str,
    *,
    settings: Settings | None = None,
    api_key: str | None = None,
    language: str = "en",
) -> Path:
    """Transcribe ``audio_path`` with OpenAI Whisper and write an SRT file."""
    from openai import OpenAI

    cfg = settings or get_settings()
    audio = Path(audio_path)
    out = Path(srt_path)
    if not audio.is_file():
        raise MediaFileNotFoundError(f"Audio file not found: {audio}")
    out.parent.mkdir(parents=True, exist_ok=True)

    key = (api_key or "").strip() or resolve_openai_api_key(cfg)
    client = OpenAI(api_key=key)
    model = cfg.subtitle_whisper_model
    with audio.open("rb") as handle:
        result = client.audio.transcriptions.create(
            model=model,
            file=handle,
            language=language,
            response_format="srt",
        )
    # SDK may return str for srt response_format.
    text = result if isinstance(result, str) else str(result)
    if not text.strip():
        raise SubtitleTranslateError(f"Whisper returned empty SRT for {audio}")
    out.write_text(text if text.endswith("\n") else text + "\n", encoding="utf-8")
    return out.resolve()


def english_srt_from_whisper(
    source_path: Path | str,
    srt_path: Path | str,
    *,
    settings: Settings | None = None,
    work_dir: Path | str | None = None,
    audio_language: str | None = "eng",
    audio_stream_index: int | None = None,
) -> Path:
    """Extract English audio and Whisper-transcribe it to ``srt_path``."""
    cfg = settings or get_settings()
    source = Path(source_path)
    out = Path(srt_path)
    root = Path(work_dir) if work_dir is not None else cfg.work_dir / "subtitles"
    root.mkdir(parents=True, exist_ok=True)
    audio_path = root / f"{source.stem}.whisper.mp3"
    extract_whisper_audio(
        source,
        audio_path,
        settings=cfg,
        language=audio_language,
        stream_index=audio_stream_index,
    )
    try:
        return transcribe_to_srt(audio_path, out, settings=cfg)
    finally:
        audio_path.unlink(missing_ok=True)
