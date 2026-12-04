"""``jmp subtitle`` commands (translate EN→ES softsubs via OpenAI)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from jarvis_media_processor.audio import FFmpegNotFoundError
from jarvis_media_processor.config import get_settings
from jarvis_media_processor.media import AudioStreamSelectError, MediaFileNotFoundError
from jarvis_media_processor.output import OutputPathError, SubtitleSpecError
from jarvis_media_processor.subtitles import (
    SubtitleMode,
    SubtitleSource,
    SubtitleStreamSelectError,
    SubtitleTranslateError,
    resolve_mode,
    translate_media_subtitles,
    translate_series_folder,
)

subtitle_app = typer.Typer(
    name="subtitle",
    help="Extract, translate (EN→ES via OpenAI), and mux soft subtitle tracks.",
    no_args_is_help=True,
)


@subtitle_app.command("translate")
def subtitle_translate_command(
    input_path: Annotated[
        Path,
        typer.Argument(
            help="Video file, .srt file, or season folder of videos (non-recursive).",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help=(
                "Optional alternate output media/dir. Default is in-place remux "
                "(same filename) when muxing."
            ),
        ),
    ] = None,
    mode: Annotated[
        SubtitleMode,
        typer.Option(
            "--mode",
            help="movie=one file; series=folder with shared glossary; auto=detect.",
        ),
    ] = SubtitleMode.AUTO,
    source: Annotated[
        SubtitleSource,
        typer.Option(
            "--source",
            help=(
                "English text source: auto (text softsub → PGS OCR → Whisper), "
                "track, pgs, whisper, or srt (--source-srt)."
            ),
        ),
    ] = SubtitleSource.AUTO,
    pgs_title_prefer: Annotated[
        str,
        typer.Option(
            "--pgs-title-prefer",
            help=(
                "When multiple Eng PGS tracks exist, prefer the title containing "
                "this text (default: dialogue)."
            ),
        ),
    ] = "dialogue",
    source_srt: Annotated[
        Path | None,
        typer.Option(
            "--source-srt",
            help="External English .srt (implies text source; movie mode only).",
        ),
    ] = None,
    source_language: Annotated[
        str | None,
        typer.Option(
            "--source-language",
            help="Language tag for softsub/audio extraction (default: eng).",
        ),
    ] = "eng",
    stream_index: Annotated[
        int | None,
        typer.Option(
            "--stream-index",
            help="0-based subtitle stream index (overrides --source-language).",
        ),
    ] = None,
    srt_out: Annotated[
        Path | None,
        typer.Option(
            "--srt-out",
            help="Path for the Spanish .srt (default: under work dir / beside source).",
        ),
    ] = None,
    no_mux: Annotated[
        bool,
        typer.Option(
            "--no-mux",
            help="Only write the Spanish .srt; do not remux into a video.",
        ),
    ] = False,
    in_place: Annotated[
        bool | None,
        typer.Option(
            "--in-place/--no-in-place",
            help=(
                "Replace each source video with a remux that adds the Spanish softsub "
                "(default: on when --output is omitted)."
            ),
        ),
    ] = None,
    no_copy_base_subtitles: Annotated[
        bool,
        typer.Option(
            "--no-copy-base-subtitles",
            help="Do not copy existing subtitle streams from the source video.",
        ),
    ] = False,
    target_language: Annotated[
        str,
        typer.Option("--target-language", help="Language tag for the new softsub."),
    ] = "spa",
    target_title: Annotated[
        str,
        typer.Option("--target-title", help="MKV track title for the new softsub."),
    ] = "Spanish",
    glossary: Annotated[
        Path | None,
        typer.Option(
            "--glossary",
            help="Optional JSON glossary {english: spanish} seeded before translate.",
        ),
    ] = None,
    glossary_out: Annotated[
        Path | None,
        typer.Option(
            "--glossary-out",
            help="Write the merged glossary JSON used for this run.",
        ),
    ] = None,
    no_glossary: Annotated[
        bool,
        typer.Option(
            "--no-glossary",
            help="Skip the LLM glossary pass (still uses --glossary if provided).",
        ),
    ] = False,
) -> None:
    """Translate English subtitles to Spanish and mux as softsubs (movie or series)."""
    settings = get_settings()
    build_glossary = False if no_glossary else None
    resolved = resolve_mode(input_path, mode)
    mux = not no_mux

    # Explicit -o disables in-place unless the user also passed --in-place.
    effective_in_place = in_place
    if output is not None and in_place is None:
        effective_in_place = False
    elif output is None and in_place is None:
        effective_in_place = settings.subtitle_in_place_default

    try:
        if resolved is SubtitleMode.SERIES:
            if not input_path.is_dir():
                typer.echo("Series mode requires a folder of videos.", err=True)
                raise typer.Exit(code=1)
            if source_srt is not None:
                typer.echo("--source-srt is not supported in series mode.", err=True)
                raise typer.Exit(code=1)
            if output is not None and output.exists() and not output.is_dir():
                typer.echo("In series mode, --output must be a directory.", err=True)
                raise typer.Exit(code=1)

            batch = translate_series_folder(
                input_path,
                settings=settings,
                source=source,
                source_language=source_language,
                stream_index=stream_index,
                pgs_title_prefer=pgs_title_prefer,
                output_dir=output,
                mux=mux,
                in_place=effective_in_place,
                copy_base_subtitles=not no_copy_base_subtitles,
                target_language=target_language,
                target_title=target_title,
                glossary_path=glossary,
                glossary_out=glossary_out,
                build_glossary=build_glossary,
            )
            typer.echo(
                f"Series glossary ({len(batch.glossary)} terms): {batch.glossary_path}"
            )
            for ep in batch.episodes:
                label = ep.media.name if ep.media is not None else ep.source_srt.name
                dest = ep.output_media or ep.output_srt
                typer.echo(f"{label} [{ep.source_kind}] → {dest}")
            return

        # Movie / single SRT
        if input_path.is_dir():
            typer.echo(
                "Input is a folder; use --mode series (or auto) for season batches.",
                err=True,
            )
            raise typer.Exit(code=1)

        out_dir: Path | None = None
        out_media = output
        if output is not None and output.exists() and output.is_dir():
            out_dir = output
            out_media = None

        want_mux = mux and (
            input_path.suffix.lower() != ".srt" or source_srt is not None
        )
        # Pure SRT input cannot mux.
        if input_path.suffix.lower() == ".srt":
            want_mux = False

        result = translate_media_subtitles(
            input_path,
            settings=settings,
            source=source if source_srt is None else SubtitleSource.SRT,
            source_srt=source_srt,
            source_language=source_language,
            stream_index=stream_index,
            pgs_title_prefer=pgs_title_prefer,
            output_srt=srt_out,
            output_media=out_media if out_dir is None else None,
            output_dir=out_dir,
            mux=want_mux,
            in_place=effective_in_place,
            copy_base_subtitles=not no_copy_base_subtitles,
            target_language=target_language,
            target_title=target_title,
            glossary_path=glossary,
            glossary_out=glossary_out,
            build_glossary=build_glossary,
        )
    except (
        MediaFileNotFoundError,
        OutputPathError,
        SubtitleSpecError,
        SubtitleStreamSelectError,
        SubtitleTranslateError,
        AudioStreamSelectError,
        FFmpegNotFoundError,
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
        RuntimeError,
    ) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    label = input_path.name
    dest = result.output_media or result.output_srt
    typer.echo(f"{label} [{result.source_kind}] → {dest}")
