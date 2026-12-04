"""End-to-end: resolve English SRT → translate → optional softsub remux."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.output.mux import SubtitleTrack, remux_softsubs
from jarvis_media_processor.subtitles.extract import extract_subtitle_srt
from jarvis_media_processor.subtitles.translate import (
    TranslateResult,
    TranslatorClient,
    sanitize_stem,
    translate_srt_file,
)

logger = logging.getLogger(__name__)

_VIDEO_SUFFIXES = frozenset(
    {".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm", ".ts", ".m2ts"}
)


@dataclass(frozen=True)
class SubtitleTranslateJobResult:
    """Artifacts from one translate (+ optional remux) run."""

    media: Path | None
    source_srt: Path
    output_srt: Path
    output_media: Path | None
    translate: TranslateResult


def is_video_path(path: Path) -> bool:
    """True when ``path`` looks like a video container."""
    return path.suffix.lower() in _VIDEO_SUFFIXES


def default_output_media_path(media: Path, output_dir: Path | None = None) -> Path:
    """``name.spa-subs.mkv`` beside the source (or under ``output_dir``)."""
    parent = output_dir if output_dir is not None else media.parent
    return parent / f"{media.stem}.spa-subs{media.suffix or '.mkv'}"


def default_output_srt_path(
    source_srt: Path,
    *,
    media: Path | None = None,
    output_dir: Path | None = None,
) -> Path:
    """Spanish SRT path derived from media stem or source SRT stem."""
    stem = media.stem if media is not None else source_srt.stem
    parent = output_dir if output_dir is not None else (
        media.parent if media is not None else source_srt.parent
    )
    return parent / f"{sanitize_stem(stem)}.spa.srt"


def translate_media_subtitles(
    input_path: Path | str,
    *,
    settings: Settings | None = None,
    client: TranslatorClient | None = None,
    source_srt: Path | str | None = None,
    source_language: str | None = "eng",
    stream_index: int | None = None,
    output_srt: Path | str | None = None,
    output_media: Path | str | None = None,
    output_dir: Path | str | None = None,
    mux: bool = True,
    copy_base_subtitles: bool = True,
    target_language: str = "spa",
    target_title: str = "Spanish",
    glossary_path: Path | str | None = None,
    glossary_out: Path | str | None = None,
    build_glossary: bool | None = None,
    work_dir: Path | str | None = None,
) -> SubtitleTranslateJobResult:
    """Translate English softsubs for one media file or standalone SRT.

    When ``input_path`` is a video and ``mux`` is True, remuxes a Spanish soft
    track into ``output_media`` (stream copy; never burn-in).
    """
    cfg = settings or get_settings()
    inp = Path(input_path)
    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    media: Path | None

    if source_srt is not None:
        eng_srt = Path(source_srt)
        media = inp if is_video_path(inp) else None
        if not eng_srt.is_file():
            raise FileNotFoundError(f"Source SRT not found: {eng_srt}")
    elif inp.suffix.lower() == ".srt":
        eng_srt = inp
        media = None
    elif is_video_path(inp):
        media = inp
        extract_root = (
            Path(work_dir)
            if work_dir is not None
            else (out_dir if out_dir is not None else cfg.work_dir / "subtitles")
        )
        extract_root.mkdir(parents=True, exist_ok=True)
        eng_srt = extract_root / f"{sanitize_stem(media.stem)}.eng.srt"
        extract_subtitle_srt(
            media,
            eng_srt,
            settings=cfg,
            language=source_language,
            stream_index=stream_index,
        )
    else:
        raise ValueError(
            f"Unsupported input {inp}; expected a video file or .srt"
        )

    spa_srt = (
        Path(output_srt)
        if output_srt is not None
        else default_output_srt_path(eng_srt, media=media, output_dir=out_dir)
    )

    translated = translate_srt_file(
        eng_srt,
        spa_srt,
        settings=cfg,
        client=client,
        glossary_path=glossary_path,
        glossary_out=glossary_out,
        build_glossary=build_glossary,
    )

    out_media: Path | None = None
    if mux:
        if media is None:
            raise ValueError("Cannot mux softsubs without a video input")
        dest = (
            Path(output_media)
            if output_media is not None
            else default_output_media_path(media, out_dir)
        )
        out_media = remux_softsubs(
            media,
            dest,
            subtitles=[
                SubtitleTrack(Path(translated.output_srt), target_language, target_title),
            ],
            settings=cfg,
            copy_base_subtitles=copy_base_subtitles,
        )

    return SubtitleTranslateJobResult(
        media=media.resolve() if media is not None else None,
        source_srt=translated.source_srt,
        output_srt=translated.output_srt,
        output_media=out_media,
        translate=translated,
    )


def iter_video_files(folder: Path) -> list[Path]:
    """List video files directly under ``folder`` (non-recursive), sorted."""
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")
    return sorted(
        p for p in folder.iterdir() if p.is_file() and is_video_path(p)
    )
