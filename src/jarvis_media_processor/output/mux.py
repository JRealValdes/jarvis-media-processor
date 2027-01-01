"""MKV mux: base video/audio (stream copy) + reconstructed donor audio + softsubs."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from jarvis_media_processor.audio.extract import resolve_ffmpeg
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.errors import MediaFileNotFoundError
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.media.models import StreamKind

logger = logging.getLogger(__name__)

# Text / bitmap containers we remux as selectable soft tracks (never burn-in).
_SUBTITLE_EXTENSIONS = frozenset({".srt", ".ass", ".ssa", ".vtt", ".sup", ".sub"})


class OutputPathError(ValueError):
    """Output path is unsafe (missing parent, clobbers inputs, etc.)."""


class SubtitleSpecError(ValueError):
    """Subtitle CLI/API specification is invalid."""


class MkvmergeNotFoundError(RuntimeError):
    """mkvmerge (MKVToolNix) is required but was not found."""


@dataclass(frozen=True)
class SubtitleTrack:
    """One soft subtitle track to mux into the output MKV (never burned in)."""

    path: Path
    language: str
    title: str = ""


def validate_output_path(output: Path, *inputs: Path) -> Path:
    """Ensure ``output`` does not overwrite inputs; create parent dirs."""
    out = Path(output).resolve()
    for inp in inputs:
        if Path(inp).resolve() == out:
            raise OutputPathError(f"Refusing to overwrite input file: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


def parse_subtitle_spec(spec: str) -> SubtitleTrack:
    """Parse ``LANG=PATH`` or ``LANG:TITLE=PATH`` into a ``SubtitleTrack``.

    Examples:
        ``spa=subs/es.srt``
        ``spa:Spanish=subs/es.srt``
        ``eng:English (SDH)=C:\\subs\\en.srt``
    """
    raw = spec.strip()
    if not raw:
        raise SubtitleSpecError("Empty subtitle specification")
    if "=" not in raw:
        raise SubtitleSpecError(
            f"Subtitle spec must be LANG[:TITLE]=PATH (got {spec!r})"
        )
    left, path_s = raw.split("=", 1)
    path_s = path_s.strip()
    left = left.strip()
    if not left or not path_s:
        raise SubtitleSpecError(
            f"Subtitle spec must be LANG[:TITLE]=PATH (got {spec!r})"
        )

    if ":" in left:
        language, title = left.split(":", 1)
        language = language.strip()
        title = title.strip()
    else:
        language = left
        title = ""

    if not language:
        raise SubtitleSpecError(f"Subtitle language is required (got {spec!r})")
    if not re.fullmatch(r"[A-Za-z]{2,3}", language):
        raise SubtitleSpecError(
            f"Subtitle language must be a 2–3 letter tag (got {language!r} in {spec!r})"
        )

    path = Path(path_s)
    _validate_subtitle_path(path)
    return SubtitleTrack(path=path, language=language.lower(), title=title)


def _validate_subtitle_path(path: Path) -> None:
    suffix = path.suffix.lower()
    if suffix not in _SUBTITLE_EXTENSIONS:
        allowed = ", ".join(sorted(_SUBTITLE_EXTENSIONS))
        raise SubtitleSpecError(
            f"Unsupported subtitle extension {suffix!r} for {path}; "
            f"expected one of: {allowed}"
        )


def _append_subtitle_metadata(
    cmd: list[str],
    tracks: list[SubtitleTrack],
    *,
    subtitle_index_offset: int,
) -> None:
    """Append language/title metadata for external soft subtitle tracks."""
    for i, track in enumerate(tracks):
        out_index = subtitle_index_offset + i
        cmd.extend(
            [
                f"-metadata:s:s:{out_index}",
                f"language={track.language}",
            ]
        )
        if track.title:
            cmd.extend(
                [
                    f"-metadata:s:s:{out_index}",
                    f"title={track.title}",
                ]
            )


def build_mux_mkv_command(
    ffmpeg: str,
    base: Path,
    donor_audio: Path,
    output: Path,
    *,
    donor_language: str,
    donor_title: str,
    donor_audio_codec: str,
    base_audio_count: int = 1,
    subtitles: list[SubtitleTrack] | None = None,
    copy_base_subtitles: bool = False,
    base_subtitle_count: int = 0,
) -> list[str]:
    """Build FFmpeg mux args.

    Copies base video and base audio streams; encodes/appends donor audio as
    output audio index ``base_audio_count`` with language/title metadata.
    Optional soft subtitle tracks are mapped as selectable streams (never
    burned into the picture via filters).
    """
    tracks = list(subtitles or [])
    donor_a_index = max(0, base_audio_count)
    # When not copying base subs, ignore any probed count for metadata offsets.
    sub_offset = base_subtitle_count if copy_base_subtitles else 0

    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(base),
        "-i",
        str(donor_audio),
    ]
    for track in tracks:
        cmd.extend(["-i", str(track.path)])

    cmd.extend(
        [
            "-map",
            "0:v?",
            "-map",
            "0:a?",
            "-map",
            "1:a:0",
        ]
    )
    if copy_base_subtitles:
        cmd.extend(["-map", "0:s?"])
    for i, _track in enumerate(tracks):
        # Inputs: 0=base, 1=donor audio, 2..=external subtitle files
        cmd.extend(["-map", f"{i + 2}:0"])

    cmd.extend(
        [
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            f"-c:a:{donor_a_index}",
            donor_audio_codec,
            "-c:s",
            "copy",
            f"-metadata:s:a:{donor_a_index}",
            f"language={donor_language}",
            f"-metadata:s:a:{donor_a_index}",
            f"title={donor_title}",
        ]
    )
    _append_subtitle_metadata(cmd, tracks, subtitle_index_offset=sub_offset)

    # Guard against accidental burn-in if this builder is extended poorly.
    if "-vf" in cmd or "-filter_complex" in cmd:
        raise RuntimeError("Refusing mux command that would filter/burn video")
    joined = " ".join(cmd)
    if "subtitles=" in joined or "ass=" in joined:
        raise RuntimeError("Refusing mux command that would burn subtitles into video")

    cmd.append(str(output))
    return cmd


def mux_mkv(
    base_path: Path | str,
    donor_audio_path: Path | str,
    output_path: Path | str,
    *,
    settings: Settings | None = None,
    donor_language: str = "spa",
    donor_title: str = "Spanish (reconstructed)",
    donor_audio_codec: str = "flac",
    subtitles: list[SubtitleTrack] | None = None,
    copy_base_subtitles: bool = False,
) -> Path:
    """Create an MKV with base streams copied and donor audio appended.

    Args:
        base_path: Base media (video + existing audio). Never modified.
        donor_audio_path: Reconstructed donor audio (WAV from #8).
        output_path: Destination MKV (must not equal any input).
        settings: Optional settings.
        donor_language: Language tag for the new track (e.g. ``spa``).
        donor_title: Track title metadata.
        donor_audio_codec: Encoder for donor track (``flac`` lossless default).
        subtitles: Optional soft subtitle tracks (external files). Never burned in.
        copy_base_subtitles: When True, also map subtitle streams from ``base``.

    Returns:
        Resolved output path.
    """
    cfg = settings or get_settings()
    base = Path(base_path)
    donor_audio = Path(donor_audio_path)
    tracks = list(subtitles or [])

    if not base.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {base}")
    if not donor_audio.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {donor_audio}")
    for track in tracks:
        _validate_subtitle_path(track.path)
        if not track.path.is_file():
            raise MediaFileNotFoundError(f"Subtitle file not found: {track.path}")
        if not track.language:
            raise SubtitleSpecError(f"Subtitle language is required for {track.path}")

    out = validate_output_path(
        Path(output_path),
        base,
        donor_audio,
        *[t.path for t in tracks],
    )
    ffmpeg = resolve_ffmpeg(cfg.ffmpeg_path)

    info = inspect_media(base, settings=cfg)
    base_audio_count = len(info.audio_streams)
    if base_audio_count == 0:
        raise RuntimeError(f"Base media has no audio streams: {base}")
    base_subtitle_count = sum(1 for s in info.streams if s.kind == StreamKind.SUBTITLE)

    cmd = build_mux_mkv_command(
        ffmpeg,
        base,
        donor_audio,
        out,
        donor_language=donor_language,
        donor_title=donor_title,
        donor_audio_codec=donor_audio_codec,
        base_audio_count=base_audio_count,
        subtitles=tracks,
        copy_base_subtitles=copy_base_subtitles,
        base_subtitle_count=base_subtitle_count,
    )
    logger.debug("Muxing MKV: %s", " ".join(cmd))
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
        raise RuntimeError(f"FFmpeg mux failed: {stderr}")
    return out


def replace_audio_stream_mkv(
    media_path: Path | str,
    audio_path: Path | str,
    output_path: Path | str,
    *,
    audio_stream_index: int,
    settings: Settings | None = None,
    language: str | None = None,
    title: str | None = None,
    audio_codec: str = "flac",
) -> Path:
    """Copy ``media_path`` while replacing one audio stream with ``audio_path``."""
    cfg = settings or get_settings()
    media = Path(media_path)
    audio = Path(audio_path)
    if not media.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {media}")
    if not audio.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {audio}")
    out = validate_output_path(Path(output_path), media, audio)
    info = inspect_media(media, settings=cfg)
    n_audio = len(info.audio_streams)
    if audio_stream_index < 0 or audio_stream_index >= n_audio:
        raise ValueError(
            f"audio_stream_index {audio_stream_index} out of range for {n_audio} streams"
        )
    stream = info.audio_streams[audio_stream_index]
    ffmpeg = resolve_ffmpeg(cfg.ffmpeg_path)
    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(media),
        "-i",
        str(audio),
        "-map",
        "0:v?",
    ]
    for i in range(n_audio):
        if i == audio_stream_index:
            cmd.extend(["-map", "1:a:0"])
        else:
            cmd.extend(["-map", f"0:a:{i}"])
    cmd.extend(["-map", "0:s?", "-c:v", "copy", "-c:s", "copy", "-c:a", "copy"])
    cmd.extend([f"-c:a:{audio_stream_index}", audio_codec])
    lang = language or stream.language
    track_title = title or stream.title
    if lang:
        cmd.extend([f"-metadata:s:a:{audio_stream_index}", f"language={lang}"])
    if track_title:
        cmd.extend([f"-metadata:s:a:{audio_stream_index}", f"title={track_title}"])
    if "-vf" in cmd or "-filter_complex" in cmd:
        raise RuntimeError("Refusing mux command that would filter/burn video")
    cmd.append(str(out))
    logger.debug("Replacing audio stream: %s", " ".join(cmd))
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
        raise RuntimeError(f"FFmpeg replace-audio failed: {stderr}")
    return out


def resolve_mkvmerge(mkvmerge_path: str) -> str:
    """Resolve ``mkvmerge`` executable path or raise ``MkvmergeNotFoundError``."""
    candidate = Path(mkvmerge_path)
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(mkvmerge_path)
    if found:
        return found
    # Common Windows install location when PATH was not refreshed.
    for guess in (
        Path(r"C:\Program Files\MKVToolNix\mkvmerge.exe"),
        Path(r"C:\Program Files (x86)\MKVToolNix\mkvmerge.exe"),
    ):
        if guess.is_file():
            return str(guess)
    raise MkvmergeNotFoundError(
        f"mkvmerge not found: {mkvmerge_path!r}. Install MKVToolNix and ensure "
        "mkvmerge is on PATH, or set JMP_MKVMERGE_PATH."
    )


def mkvmerge_identify(mkvmerge: str, path: Path) -> dict[str, Any]:
    """Return ``mkvmerge -J`` JSON for ``path``."""
    completed = subprocess.run(
        [mkvmerge, "-J", str(path)],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"mkvmerge identify failed: {(completed.stderr or completed.stdout or '').strip()}"
        )
    data = json.loads(completed.stdout)
    if not isinstance(data, dict):
        raise RuntimeError("mkvmerge -J did not return a JSON object")
    return data


def mkvmerge_subtitle_track_ids_to_keep(
    identify: dict[str, Any],
    *,
    drop_languages: set[str],
) -> list[int]:
    """mkvmerge track ids for subtitle tracks whose language is not dropped."""
    from jarvis_media_processor.media.audio_select import normalize_language_tag

    keep: list[int] = []
    for track in identify.get("tracks", []):
        if not isinstance(track, dict) or track.get("type") != "subtitles":
            continue
        props = track.get("properties") or {}
        if not isinstance(props, dict):
            props = {}
        lang = normalize_language_tag(props.get("language"))
        if lang is not None and lang in drop_languages:
            continue
        tid = track.get("id")
        if isinstance(tid, int):
            keep.append(tid)
    return keep


def build_remux_softsubs_mkvmerge_command(
    mkvmerge: str,
    base: Path,
    output: Path,
    *,
    subtitles: list[SubtitleTrack],
    keep_subtitle_track_ids: list[int] | None,
    mark_new_default: bool = True,
) -> list[str]:
    """Build mkvmerge argv that copies ``base`` and appends softsubs.

    ``keep_subtitle_track_ids`` are mkvmerge track ids from ``mkvmerge -J``.
    ``None`` keeps all existing subtitle tracks; ``[]`` drops them all.
    """
    tracks = list(subtitles)
    if not tracks:
        raise SubtitleSpecError("At least one subtitle track is required for remux")

    cmd: list[str] = [mkvmerge, "-o", str(output)]
    if keep_subtitle_track_ids is None:
        pass
    elif not keep_subtitle_track_ids:
        cmd.append("--no-subtitles")
    else:
        cmd.extend(
            [
                "--subtitle-tracks",
                ",".join(str(i) for i in keep_subtitle_track_ids),
            ]
        )
    cmd.append(str(base))

    default_pending = mark_new_default
    for track in tracks:
        cmd.extend(["--language", f"0:{track.language}"])
        if track.title:
            cmd.extend(["--track-name", f"0:{track.title}"])
        cmd.extend(["--default-track-flag", f"0:{1 if default_pending else 0}"])
        default_pending = False
        if track.path.suffix.lower() == ".srt":
            cmd.extend(["--sub-charset", "0:UTF-8"])
        cmd.append(str(track.path))
    return cmd


def _softsub_encode_codec(path: Path, preferred: str) -> str:
    """Codec for a newly appended softsub input (never a burn-in filter)."""
    suffix = path.suffix.lower()
    if preferred == "copy":
        return "copy"
    if suffix in {".srt", ".vtt"}:
        # VLC is more reliable with ASS than SubRip inside Matroska.
        return preferred if preferred in {"ass", "srt"} else "ass"
    if suffix in {".ass", ".ssa"}:
        return "copy" if preferred == "copy" else preferred
    return "copy"


def build_remux_softsubs_command(
    ffmpeg: str,
    base: Path,
    output: Path,
    *,
    subtitles: list[SubtitleTrack],
    copy_base_subtitles: bool = True,
    base_subtitle_indexes: list[int] | None = None,
    default_subtitle_index: int | None = None,
    text_subtitle_codec: str = "srt",
) -> list[str]:
    """Build FFmpeg argv that stream-copies ``base`` and appends softsubs.

    No donor audio. Soft subtitle files are mapped as selectable tracks;
    never burned into video. Prefer ``remux_softsubs`` with mkvmerge for VLC.

    Args:
        base_subtitle_indexes: When copying base softsubs, map only these
            0-based subtitle indexes (among ``0:s``). ``None`` maps all.
        default_subtitle_index: Output subtitle stream index to mark default
            (typically the first newly appended track).
        text_subtitle_codec: Encoder for newly appended ``.srt``/``.vtt``
            tracks (``srt``, ``ass``, or ``copy``).
    """
    tracks = list(subtitles)
    if not tracks:
        raise SubtitleSpecError("At least one subtitle track is required for remux")

    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(base),
    ]
    for track in tracks:
        cmd.extend(["-i", str(track.path)])

    # Copy all non-subtitle base streams; optionally keep existing softsubs.
    cmd.extend(["-map", "0:v?", "-map", "0:a?"])
    kept_base = 0
    if copy_base_subtitles:
        if base_subtitle_indexes is None:
            cmd.extend(["-map", "0:s?"])
            kept_base = -1  # unknown; caller should pass indexes when excluding
        else:
            for idx in base_subtitle_indexes:
                cmd.extend(["-map", f"0:s:{idx}"])
            kept_base = len(base_subtitle_indexes)
    for i, _track in enumerate(tracks):
        cmd.extend(["-map", f"{i + 1}:0"])

    # Keep base streams as bitstream copy; encode only newly appended text subs.
    cmd.extend(["-c", "copy"])
    if kept_base < 0:
        # Legacy "map all" path: metadata offset unknown here — use 0 and
        # prefer callers that pass explicit indexes after inspect.
        sub_offset = 0
    else:
        sub_offset = kept_base if copy_base_subtitles else 0
    for i, track in enumerate(tracks):
        out_index = sub_offset + i
        codec = _softsub_encode_codec(track.path, text_subtitle_codec)
        cmd.extend([f"-c:s:{out_index}", codec])
    _append_subtitle_metadata(cmd, tracks, subtitle_index_offset=sub_offset)
    if default_subtitle_index is not None:
        cmd.extend([f"-disposition:s:{default_subtitle_index}", "default"])

    if "-vf" in cmd or "-filter_complex" in cmd:
        raise RuntimeError("Refusing remux command that would filter/burn video")
    joined = " ".join(cmd)
    # Burn-in filters look like ``subtitles=`` / ``ass=``; bare ``ass`` codec is OK.
    if "subtitles=" in joined or "ass=" in joined:
        raise RuntimeError("Refusing remux command that would burn subtitles into video")

    cmd.append(str(output))
    return cmd


def remux_softsubs(
    base_path: Path | str,
    output_path: Path | str | None = None,
    *,
    subtitles: list[SubtitleTrack],
    settings: Settings | None = None,
    copy_base_subtitles: bool = True,
    replace_subtitle_languages: list[str] | None = None,
    in_place: bool = False,
    mark_new_default: bool = True,
) -> Path:
    """Stream-copy ``base`` into ``output`` and append soft subtitle tracks.

    Args:
        base_path: Source media.
        output_path: Destination path. Required unless ``in_place`` is True.
        subtitles: External soft subtitle tracks to append.
        settings: Optional settings.
        copy_base_subtitles: When True, also map existing subtitle streams.
        replace_subtitle_languages: Language tags to drop from the base when
            copying (e.g. ``["spa"]`` so a redo does not stack duplicate spa).
        in_place: When True, remux via a temp file in the same directory and
            replace ``base`` (same path/name). Ignores ``output_path``.
        mark_new_default: Mark the first appended softsub as the default track.

    Returns:
        Resolved output path (the original path when ``in_place``).
    """
    from jarvis_media_processor.media.audio_select import normalize_language_tag

    cfg = settings or get_settings()
    base = Path(base_path)
    tracks = list(subtitles)
    if not base.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {base}")
    if not tracks:
        raise SubtitleSpecError("At least one subtitle track is required for remux")
    for track in tracks:
        _validate_subtitle_path(track.path)
        if not track.path.is_file():
            raise MediaFileNotFoundError(f"Subtitle file not found: {track.path}")
        if not track.language:
            raise SubtitleSpecError(f"Subtitle language is required for {track.path}")

    if in_place:
        tmp = base.with_name(f".{base.name}.jmp-tmp{base.suffix}")
        if tmp.exists():
            tmp.unlink()
        out = validate_output_path(tmp, base, *[t.path for t in tracks])
    else:
        if output_path is None:
            raise OutputPathError("output_path is required unless in_place=True")
        out = validate_output_path(Path(output_path), base, *[t.path for t in tracks])

    drop = {
        normalize_language_tag(tag)
        for tag in (replace_subtitle_languages or [])
        if normalize_language_tag(tag)
    }
    # Always replace languages we are about to append, so redos stay clean.
    drop.update(
        tag
        for tag in (normalize_language_tag(t.language) for t in tracks)
        if tag is not None
    )

    tool = (getattr(cfg, "subtitle_remux_tool", None) or "auto").strip().lower()
    use_mkvmerge = False
    if tool in {"mkvmerge", "auto"}:
        try:
            mkvmerge = resolve_mkvmerge(getattr(cfg, "mkvmerge_path", "mkvmerge") or "mkvmerge")
            use_mkvmerge = True
        except MkvmergeNotFoundError:
            if tool == "mkvmerge":
                raise
            logger.warning("mkvmerge not found; falling back to FFmpeg softsub remux")
    elif tool != "ffmpeg":
        raise SubtitleSpecError(
            f"Unknown subtitle remux tool {tool!r}; use auto, mkvmerge, or ffmpeg"
        )

    if use_mkvmerge:
        identify = mkvmerge_identify(mkvmerge, base)
        keep_ids: list[int] | None
        if not copy_base_subtitles:
            keep_ids = []
        else:
            keep_ids = mkvmerge_subtitle_track_ids_to_keep(identify, drop_languages=drop)
        cmd = build_remux_softsubs_mkvmerge_command(
            mkvmerge,
            base,
            out,
            subtitles=tracks,
            keep_subtitle_track_ids=keep_ids,
            mark_new_default=mark_new_default,
        )
        logger.debug("Remuxing softsubs (mkvmerge): %s", " ".join(cmd))
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        # mkvmerge: 0 = ok, 1 = warnings, >=2 = error
        if completed.returncode >= 2:
            if in_place and out.exists():
                out.unlink(missing_ok=True)
            stderr = (completed.stderr or completed.stdout or "").strip()
            raise RuntimeError(f"mkvmerge remux softsubs failed: {stderr}")
    else:
        ffmpeg = resolve_ffmpeg(cfg.ffmpeg_path)
        info = inspect_media(base, settings=cfg)
        base_subs = [s for s in info.streams if s.kind == StreamKind.SUBTITLE]
        keep_indexes = [
            i
            for i, stream in enumerate(base_subs)
            if normalize_language_tag(stream.language) not in drop
        ]
        default_index = (
            (len(keep_indexes) if copy_base_subtitles else 0) if mark_new_default else None
        )
        text_codec = getattr(cfg, "subtitle_softsub_codec", "srt") or "srt"
        cmd = build_remux_softsubs_command(
            ffmpeg,
            base,
            out,
            subtitles=tracks,
            copy_base_subtitles=copy_base_subtitles,
            base_subtitle_indexes=keep_indexes if copy_base_subtitles else [],
            default_subtitle_index=default_index,
            text_subtitle_codec=str(text_codec),
        )
        logger.debug("Remuxing softsubs (ffmpeg): %s", " ".join(cmd))
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if completed.returncode != 0:
            if in_place and out.exists():
                out.unlink(missing_ok=True)
            stderr = (completed.stderr or "").strip()
            raise RuntimeError(f"FFmpeg remux softsubs failed: {stderr}")

    if in_place:
        # Atomic replace on the same path so the "output" is the original file.
        out.replace(base)
        return base.resolve()
    return out
