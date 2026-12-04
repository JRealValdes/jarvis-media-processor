"""End-to-end: resolve English SRT → translate → optional softsub remux.

Supports movie (single file) and series (folder) modes. Series builds one
shared glossary across episodes before translating each file.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.output.mux import SubtitleTrack, remux_softsubs
from jarvis_media_processor.subtitles.extract import extract_subtitle_srt
from jarvis_media_processor.subtitles.pgs_ocr import english_srt_from_pgs
from jarvis_media_processor.subtitles.select import has_pgs_subtitle, has_text_subtitle
from jarvis_media_processor.subtitles.srt import (
    SrtCue,
    parse_srt_file,
    write_srt_sidecar,
)
from jarvis_media_processor.subtitles.translate import (
    OpenAITranslator,
    SubtitleTranslateError,
    TranslateResult,
    TranslatorClient,
    load_glossary_file,
    merge_glossaries,
    resolve_openai_api_key,
    sanitize_stem,
    translate_srt_file,
    write_glossary_file,
)
from jarvis_media_processor.subtitles.whisper_source import english_srt_from_whisper

logger = logging.getLogger(__name__)

_VIDEO_SUFFIXES = frozenset(
    {".mkv", ".mp4", ".m4v", ".mov", ".avi", ".webm", ".ts", ".m2ts"}
)


class SubtitleMode(StrEnum):
    """High-level translate workflow."""

    AUTO = "auto"
    MOVIE = "movie"
    SERIES = "series"


class SubtitleSource(StrEnum):
    """Where English dialogue text comes from."""

    AUTO = "auto"
    TRACK = "track"
    PGS = "pgs"
    WHISPER = "whisper"
    SRT = "srt"


@dataclass(frozen=True)
class SubtitleTranslateJobResult:
    """Artifacts from one translate (+ optional remux) run."""

    media: Path | None
    source_srt: Path
    output_srt: Path
    output_media: Path | None
    translate: TranslateResult
    source_kind: str


@dataclass(frozen=True)
class SeriesTranslateResult:
    """Batch result for a series/season folder."""

    folder: Path
    glossary: dict[str, str]
    glossary_path: Path | None
    episodes: list[SubtitleTranslateJobResult]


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
    parent = (
        output_dir
        if output_dir is not None
        else (media.parent if media is not None else source_srt.parent)
    )
    return parent / f"{sanitize_stem(stem)}.spa.srt"


def iter_video_files(folder: Path) -> list[Path]:
    """List video files directly under ``folder`` (non-recursive), sorted."""
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")
    return sorted(p for p in folder.iterdir() if p.is_file() and is_video_path(p))


def resolve_mode(input_path: Path, mode: SubtitleMode | str) -> SubtitleMode:
    """Resolve ``auto`` to movie vs series from the input path."""
    requested = SubtitleMode(mode)
    if requested != SubtitleMode.AUTO:
        return requested
    if input_path.exists():
        return SubtitleMode.SERIES if input_path.is_dir() else SubtitleMode.MOVIE
    # Path may not exist yet in tests / dry paths: treat media/srt suffixes as movie.
    suffix = input_path.suffix.lower()
    if suffix in _VIDEO_SUFFIXES or suffix == ".srt":
        return SubtitleMode.MOVIE
    return SubtitleMode.SERIES


def _work_root(
    cfg: Settings,
    *,
    work_dir: Path | None,
    out_dir: Path | None,
) -> Path:
    if work_dir is not None:
        root = work_dir
    elif out_dir is not None:
        root = out_dir / ".jmp-subtitles"
    else:
        root = cfg.work_dir / "subtitles"
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_english_srt(
    media: Path,
    *,
    settings: Settings,
    source: SubtitleSource | str = SubtitleSource.AUTO,
    source_srt: Path | None = None,
    source_language: str | None = "eng",
    stream_index: int | None = None,
    pgs_title_prefer: str | None = None,
    work_dir: Path,
    client: TranslatorClient | None = None,
) -> tuple[Path, str]:
    """Produce an English ``.srt`` for ``media`` and return ``(path, kind)``.

    ``kind`` is ``srt``, ``track``, ``pgs``, or ``whisper``.

    Auto order: text softsub → PGS OCR (title prefer Dialogue) → Whisper audio.
    """
    src = SubtitleSource(source)
    if source_srt is not None:
        if not source_srt.is_file():
            raise FileNotFoundError(f"Source SRT not found: {source_srt}")
        return source_srt.resolve(), SubtitleSource.SRT.value

    if src is SubtitleSource.SRT:
        raise SubtitleTranslateError("--source-srt is required when --source srt")

    dest = work_dir / f"{sanitize_stem(media.stem)}.eng.srt"
    info = inspect_media(media, settings=settings)
    title_prefer = (
        settings.subtitle_pgs_title_prefer
        if pgs_title_prefer is None
        else pgs_title_prefer
    )
    text_ok = has_text_subtitle(
        info,
        language=source_language,
        title_prefer=title_prefer,
    )
    pgs_ok = has_pgs_subtitle(
        info,
        language=source_language,
        title_prefer=title_prefer,
    )

    if src is SubtitleSource.TRACK:
        if not text_ok:
            raise SubtitleTranslateError(
                f"No text softsub track for language {source_language!r} in {media}. "
                "Bitmap/PGS-only releases need --source pgs (OCR) or --source whisper."
            )
        extract_subtitle_srt(
            media,
            dest,
            settings=settings,
            language=source_language,
            title_prefer=title_prefer,
            stream_index=stream_index,
        )
        return dest.resolve(), SubtitleSource.TRACK.value

    if src is SubtitleSource.PGS or (
        src is SubtitleSource.AUTO and not text_ok and pgs_ok
    ):
        if not pgs_ok:
            raise SubtitleTranslateError(
                f"No PGS softsub track for language {source_language!r} in {media}."
            )
        logger.info(
            "Using PGS OCR on %s (title prefer %r)",
            media.name,
            title_prefer,
        )
        english_srt_from_pgs(
            media,
            dest,
            settings=settings,
            work_dir=work_dir,
            language=source_language,
            title_prefer=title_prefer,
            stream_index=stream_index,
        )
        return dest.resolve(), SubtitleSource.PGS.value

    use_whisper = src is SubtitleSource.WHISPER or (
        src is SubtitleSource.AUTO and not text_ok and not pgs_ok
    )
    if use_whisper:
        _ = client
        logger.info(
            "No text/PGS softsub in %s; using Whisper on %s audio",
            media.name,
            source_language or "default",
        )
        english_srt_from_whisper(
            media,
            dest,
            settings=settings,
            work_dir=work_dir,
            audio_language=source_language,
        )
        return dest.resolve(), SubtitleSource.WHISPER.value

    logger.info(
        "Using text softsub on %s (title prefer %r)",
        media.name,
        title_prefer,
    )
    extract_subtitle_srt(
        media,
        dest,
        settings=settings,
        language=source_language,
        title_prefer=title_prefer,
        stream_index=stream_index,
    )
    return dest.resolve(), SubtitleSource.TRACK.value


def _default_translator(
    settings: Settings,
    client: TranslatorClient | None,
) -> TranslatorClient:
    if client is not None:
        return client
    return OpenAITranslator(
        api_key=resolve_openai_api_key(settings),
        model=settings.subtitle_translate_model,
        temperature=settings.subtitle_translate_temperature,
    )


def translate_media_subtitles(
    input_path: Path | str,
    *,
    settings: Settings | None = None,
    client: TranslatorClient | None = None,
    source: SubtitleSource | str = SubtitleSource.AUTO,
    source_srt: Path | str | None = None,
    source_language: str | None = "eng",
    stream_index: int | None = None,
    pgs_title_prefer: str | None = None,
    output_srt: Path | str | None = None,
    output_media: Path | str | None = None,
    output_dir: Path | str | None = None,
    mux: bool = True,
    in_place: bool | None = None,
    copy_base_subtitles: bool = True,
    target_language: str = "spa",
    target_title: str = "Spanish",
    glossary_path: Path | str | None = None,
    glossary: dict[str, str] | None = None,
    glossary_out: Path | str | None = None,
    build_glossary: bool | None = None,
    work_dir: Path | str | None = None,
) -> SubtitleTranslateJobResult:
    """Translate English softsubs for one media file or standalone SRT."""
    cfg = settings or get_settings()
    inp = Path(input_path)
    out_dir = Path(output_dir) if output_dir is not None else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    work = _work_root(
        cfg,
        work_dir=Path(work_dir) if work_dir is not None else None,
        out_dir=out_dir,
    )
    translator = _default_translator(cfg, client)

    media: Path | None
    source_kind: str

    if inp.suffix.lower() == ".srt" and source_srt is None:
        eng_srt = inp
        media = None
        source_kind = SubtitleSource.SRT.value
    elif is_video_path(inp):
        media = inp
        eng_srt, source_kind = resolve_english_srt(
            media,
            settings=cfg,
            source=source,
            source_srt=Path(source_srt) if source_srt is not None else None,
            source_language=source_language,
            stream_index=stream_index,
            pgs_title_prefer=pgs_title_prefer,
            work_dir=work,
            client=translator,
        )
    else:
        raise ValueError(f"Unsupported input {inp}; expected a video file or .srt")

    spa_srt = (
        Path(output_srt)
        if output_srt is not None
        else default_output_srt_path(eng_srt, media=media, output_dir=out_dir or work)
    )

    translated = translate_srt_file(
        eng_srt,
        spa_srt,
        settings=cfg,
        client=translator,
        glossary_path=glossary_path,
        glossary=glossary,
        glossary_out=glossary_out,
        build_glossary=build_glossary,
    )

    do_in_place = cfg.subtitle_in_place_default if in_place is None else in_place
    out_media: Path | None = None
    if mux:
        if media is None:
            raise ValueError("Cannot mux softsubs without a video input")
        if do_in_place and output_media is None:
            out_media = remux_softsubs(
                media,
                None,
                subtitles=[
                    SubtitleTrack(
                        Path(translated.output_srt), target_language, target_title
                    ),
                ],
                settings=cfg,
                copy_base_subtitles=copy_base_subtitles,
                in_place=True,
            )
        else:
            dest = (
                Path(output_media)
                if output_media is not None
                else default_output_media_path(media, out_dir)
            )
            out_media = remux_softsubs(
                media,
                dest,
                subtitles=[
                    SubtitleTrack(
                        Path(translated.output_srt), target_language, target_title
                    ),
                ],
                settings=cfg,
                copy_base_subtitles=copy_base_subtitles,
                in_place=False,
            )

    if media is not None and cfg.subtitle_write_sidecar:
        sidecar_cues = parse_srt_file(translated.output_srt)
        sidecar_media = out_media if out_media is not None else media
        sidecar = write_srt_sidecar(sidecar_media, sidecar_cues)
        logger.info("Wrote VLC SRT sidecar: %s", sidecar)

    return SubtitleTranslateJobResult(
        media=media.resolve() if media is not None else None,
        source_srt=translated.source_srt,
        output_srt=translated.output_srt,
        output_media=out_media,
        translate=translated,
        source_kind=source_kind,
    )


def translate_series_folder(
    folder: Path | str,
    *,
    settings: Settings | None = None,
    client: TranslatorClient | None = None,
    source: SubtitleSource | str = SubtitleSource.AUTO,
    source_language: str | None = "eng",
    stream_index: int | None = None,
    pgs_title_prefer: str | None = None,
    output_dir: Path | str | None = None,
    mux: bool = True,
    in_place: bool | None = None,
    copy_base_subtitles: bool = True,
    target_language: str = "spa",
    target_title: str = "Spanish",
    glossary_path: Path | str | None = None,
    glossary_out: Path | str | None = None,
    build_glossary: bool | None = None,
    work_dir: Path | str | None = None,
) -> SeriesTranslateResult:
    """Translate every video in a season folder with one shared glossary."""
    cfg = settings or get_settings()
    root = Path(folder)
    videos = iter_video_files(root)
    if not videos:
        raise SubtitleTranslateError(f"No video files found in {root}")

    out_dir = Path(output_dir) if output_dir is not None else None
    work = _work_root(
        cfg,
        work_dir=Path(work_dir) if work_dir is not None else None,
        out_dir=out_dir if out_dir is not None else root / ".jmp-subtitles",
    )
    translator = _default_translator(cfg, client)
    do_glossary = (
        cfg.subtitle_glossary_enabled if build_glossary is None else build_glossary
    )

    # Phase 1: resolve English SRTs for every episode.
    prepared: list[tuple[Path, Path, str]] = []
    all_cues: list[SrtCue] = []
    for video in videos:
        eng_srt, kind = resolve_english_srt(
            video,
            settings=cfg,
            source=source,
            source_language=source_language,
            stream_index=stream_index,
            pgs_title_prefer=pgs_title_prefer,
            work_dir=work,
            client=translator,
        )
        prepared.append((video, eng_srt, kind))
        all_cues.extend(parse_srt_file(eng_srt))

    seed = load_glossary_file(glossary_path)
    if do_glossary:
        extracted = translator.extract_glossary(all_cues)
        shared = merge_glossaries(extracted, seed)
    else:
        shared = dict(seed)

    gloss_path = (
        Path(glossary_out)
        if glossary_out is not None
        else work / "series-glossary.json"
    )
    write_glossary_file(gloss_path, shared)
    logger.info(
        "Series shared glossary: %d terms → %s (%d episode(s))",
        len(shared),
        gloss_path,
        len(prepared),
    )

    # Phase 2: translate each episode with the locked glossary (no re-extract).
    results: list[SubtitleTranslateJobResult] = []
    for video, eng_srt, kind in prepared:
        result = translate_media_subtitles(
            video,
            settings=cfg,
            client=translator,
            source=SubtitleSource.SRT,
            source_srt=eng_srt,
            source_language=source_language,
            stream_index=stream_index,
            output_dir=out_dir,
            mux=mux,
            in_place=in_place,
            copy_base_subtitles=copy_base_subtitles,
            target_language=target_language,
            target_title=target_title,
            glossary=shared,
            build_glossary=False,
            work_dir=work,
        )
        # Preserve how English text was obtained (track/whisper), not "srt".
        results.append(
            SubtitleTranslateJobResult(
                media=result.media,
                source_srt=result.source_srt,
                output_srt=result.output_srt,
                output_media=result.output_media,
                translate=result.translate,
                source_kind=kind,
            )
        )
        logger.info(
            "Series episode done: %s (%s) → %s",
            video.name,
            kind,
            result.output_media or result.output_srt,
        )

    return SeriesTranslateResult(
        folder=root.resolve(),
        glossary=shared,
        glossary_path=gloss_path.resolve(),
        episodes=results,
    )
