"""``jmp subtitle`` commands (translate EN→ES softsubs via OpenAI)."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from jarvis_media_processor.audio import FFmpegNotFoundError
from jarvis_media_processor.config import get_settings
from jarvis_media_processor.media import MediaFileNotFoundError
from jarvis_media_processor.output import OutputPathError, SubtitleSpecError
from jarvis_media_processor.subtitles import (
    SubtitleStreamSelectError,
    SubtitleTranslateError,
    is_video_path,
    iter_video_files,
    translate_media_subtitles,
)

subtitle_app = typer.Typer(
    name="subtitle",
    help="Extract, translate (EN→ES via OpenAI), and mux soft subtitle tracks.",
    no_args_is_help=True,
)


def _echo_result(label: str, output_srt: Path, output_media: Path | None) -> None:
    if output_media is not None:
        typer.echo(f"{label}: {output_srt} → {output_media}")
    else:
        typer.echo(f"{label}: {output_srt}")


@subtitle_app.command("translate")
def subtitle_translate_command(
    input_path: Annotated[
        Path,
        typer.Argument(
            help="Video file, .srt file, or folder of videos (non-recursive).",
        ),
    ],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output",
            "-o",
            help=(
                "Output media path (single video) or output directory "
                "(folder batch / when the path is an existing directory)."
            ),
        ),
    ] = None,
    source_srt: Annotated[
        Path | None,
        typer.Option(
            "--source-srt",
            help="Use this English .srt instead of extracting from the video.",
        ),
    ] = None,
    source_language: Annotated[
        str | None,
        typer.Option(
            "--source-language",
            help="Language tag of the softsub to extract (default: eng).",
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
            help="Path for the Spanish .srt (default: derived from the source stem).",
        ),
    ] = None,
    no_mux: Annotated[
        bool,
        typer.Option(
            "--no-mux",
            help="Only write the Spanish .srt; do not remux into a video.",
        ),
    ] = False,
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
    """Translate English subtitles to Spanish and optionally mux as softsubs."""
    settings = get_settings()
    build_glossary = False if no_glossary else None

    try:
        if input_path.is_dir():
            if source_srt is not None:
                typer.echo("--source-srt is not supported with a folder input.", err=True)
                raise typer.Exit(code=1)
            videos = iter_video_files(input_path)
            if not videos:
                typer.echo(f"No video files found in {input_path}", err=True)
                raise typer.Exit(code=1)
            if output is not None and is_video_path(output):
                typer.echo(
                    "When input is a folder, --output must be a directory.",
                    err=True,
                )
                raise typer.Exit(code=1)
            folder_out = output if output is not None else input_path
            folder_out.mkdir(parents=True, exist_ok=True)
            for video in videos:
                result = translate_media_subtitles(
                    video,
                    settings=settings,
                    source_language=source_language,
                    stream_index=stream_index,
                    output_dir=folder_out,
                    mux=not no_mux,
                    copy_base_subtitles=not no_copy_base_subtitles,
                    target_language=target_language,
                    target_title=target_title,
                    glossary_path=glossary,
                    glossary_out=glossary_out,
                    build_glossary=build_glossary,
                )
                _echo_result(video.name, result.output_srt, result.output_media)
            return

        single_out_dir: Path | None = None
        out_media = output
        if output is not None and output.exists() and output.is_dir():
            single_out_dir = output
            out_media = None

        want_mux = (not no_mux) and is_video_path(input_path)

        result = translate_media_subtitles(
            input_path,
            settings=settings,
            source_srt=source_srt,
            source_language=source_language,
            stream_index=stream_index,
            output_srt=srt_out,
            output_media=out_media if single_out_dir is None else None,
            output_dir=single_out_dir,
            mux=want_mux,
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
        FFmpegNotFoundError,
        FileNotFoundError,
        NotADirectoryError,
        ValueError,
        RuntimeError,
    ) as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    label = input_path.name
    _echo_result(label, result.output_srt, result.output_media)
