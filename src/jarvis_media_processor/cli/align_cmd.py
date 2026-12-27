"""``jmp align`` command."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from jarvis_media_processor.alignment import detect_alignment
from jarvis_media_processor.audio import FFmpegNotFoundError
from jarvis_media_processor.config import get_settings
from jarvis_media_processor.media import MediaFileNotFoundError


def align_command(
    base: Annotated[Path, typer.Argument(help="Base media path (timeline authority).")],
    donor: Annotated[Path, typer.Argument(help="Donor media path (audio to add).")],
    workspace: Annotated[
        Path | None,
        typer.Option(
            "--workspace",
            "-w",
            help="Workspace for artifacts (default: JMP_WORK_DIR/alignment).",
        ),
    ] = None,
    no_video: Annotated[
        bool,
        typer.Option("--no-video", help="Skip visual matching evidence."),
    ] = False,
    base_audio_language: Annotated[
        str | None,
        typer.Option(
            "--base-audio-language",
            help="Base audio language for match analysis (e.g. eng).",
        ),
    ] = None,
    base_audio_stream: Annotated[
        int | None,
        typer.Option(
            "--base-audio-stream",
            help="Base 0-based audio stream index (overrides language).",
        ),
    ] = None,
    donor_match_language: Annotated[
        str | None,
        typer.Option(
            "--donor-match-language",
            help="Donor audio language for match analysis (e.g. eng).",
        ),
    ] = None,
    donor_match_stream: Annotated[
        int | None,
        typer.Option(
            "--donor-match-stream",
            help="Donor 0-based match stream index (overrides language).",
        ),
    ] = None,
    same_language_audio: Annotated[
        bool,
        typer.Option(
            "--same-language-audio",
            help=(
                "Force same-language audio evidence (constrained prior pairing). "
                "Also inferred when base/donor match languages are equal."
            ),
        ),
    ] = False,
    force_head_tail_lock: Annotated[
        bool,
        typer.Option(
            "--force-head-tail-lock",
            help=(
                "Force the head/tail (start/end) lock recipe even when strategy-0 "
                "would fall back. Experimental listen check."
            ),
        ),
    ] = False,
    auto_linear_lock: Annotated[
        bool,
        typer.Option(
            "--auto-linear-lock",
            help=(
                "Find the activity-coincidence line automatically and place "
                "head/tail locks on it. Skips appearance-based lock search."
            ),
        ),
    ] = False,
    head_lock_base: Annotated[
        float | None,
        typer.Option(
            "--head-lock-base",
            help="User head lock time on the base timeline (seconds).",
        ),
    ] = None,
    head_lock_donor: Annotated[
        float | None,
        typer.Option(
            "--head-lock-donor",
            help="User head lock time on the donor timeline (seconds).",
        ),
    ] = None,
    tail_lock_base: Annotated[
        float | None,
        typer.Option(
            "--tail-lock-base",
            help="User tail lock time on the base timeline (seconds).",
        ),
    ] = None,
    tail_lock_donor: Annotated[
        float | None,
        typer.Option(
            "--tail-lock-donor",
            help="User tail lock time on the donor timeline (seconds).",
        ),
    ] = None,
    lock_by_shot_cut: Annotated[
        bool,
        typer.Option(
            "--lock-by-shot-cut",
            help=(
                "Treat each named lock second as a shot cut. If that window has "
                "exactly one detected cut, trust its timestamp; do not compare "
                "appearance across versions."
            ),
        ),
    ] = False,
    lock_shot_window: Annotated[
        float,
        typer.Option(
            "--lock-shot-window",
            help=(
                "Shot-cut search window in seconds from the named lock second. "
                "Use 1 normally, or 2 when the cut is doubtful."
            ),
        ),
    ] = 1.0,
) -> None:
    """Detect escalating temporal alignment between base and donor."""
    from jarvis_media_processor.alignment.head_tail_lock import (
        HeadTailLockError,
        parse_user_head_tail_locks,
    )
    from jarvis_media_processor.media import (
        AudioStreamSelectError,
        inspect_media,
        match_languages_equal,
        resolve_audio_stream_index,
    )

    settings = get_settings()
    work = workspace or (settings.work_dir / "alignment")
    try:
        base_info = inspect_media(base, settings=settings)
        donor_info = inspect_media(donor, settings=settings)
        base_idx = resolve_audio_stream_index(
            base_info,
            language=base_audio_language,
            stream_index=base_audio_stream,
        )
        donor_idx = resolve_audio_stream_index(
            donor_info,
            language=donor_match_language,
            stream_index=donor_match_stream,
        )
        same_language = bool(same_language_audio) or match_languages_equal(
            base_audio_language, donor_match_language
        )
        if (
            not same_language
            and (
                base_audio_stream is not None
                or donor_match_stream is not None
                or base_audio_language
                or donor_match_language
            )
            and base_idx is not None
            and donor_idx is not None
        ):
            same_language = match_languages_equal(
                base_info.audio_streams[base_idx].language,
                donor_info.audio_streams[donor_idx].language,
            )
        try:
            user_locks = parse_user_head_tail_locks(
                head_base=head_lock_base,
                head_donor=head_lock_donor,
                tail_base=tail_lock_base,
                tail_donor=tail_lock_donor,
                shot_cut=lock_by_shot_cut,
                shot_window_seconds=lock_shot_window,
            )
        except HeadTailLockError as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(code=1) from exc
        doc = detect_alignment(
            base,
            donor,
            work,
            settings=settings,
            use_video=not no_video,
            base_audio_stream_index=base_idx,
            donor_match_stream_index=donor_idx,
            same_language_audio=same_language,
            force_head_tail_lock=force_head_tail_lock,
            auto_linear_lock=auto_linear_lock,
            user_head_tail_locks=user_locks,
        )
    except MediaFileNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except AudioStreamSelectError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except FFmpegNotFoundError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc
    except RuntimeError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1) from exc

    typer.echo(doc.model_dump_json(indent=2))
