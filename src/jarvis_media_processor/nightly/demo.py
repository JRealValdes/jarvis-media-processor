"""Comparative split-screen demo generation for nightly proposals."""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable
from pathlib import Path

from jarvis_media_processor.audio.extract import resolve_ffmpeg
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.nightly.models import DemoSegment

logger = logging.getLogger(__name__)

FFmpegRunner = Callable[[list[str]], None]


def plan_demo_segments(
    duration_seconds: float,
    *,
    demo_seconds: float = 300.0,
    segment_seconds: float = 30.0,
) -> list[DemoSegment]:
    """Spread segments across the full runtime.

    Divides the film into ``N = demo_seconds / segment_seconds`` slots and takes
    the first ``segment_seconds`` of each slot (clamped to remaining duration).
    """
    if duration_seconds <= 0 or segment_seconds <= 0 or demo_seconds <= 0:
        return []
    count = max(1, int(demo_seconds // segment_seconds))
    slot = duration_seconds / float(count)
    segments: list[DemoSegment] = []
    for index in range(count):
        start = index * slot
        if start >= duration_seconds - 1e-6:
            break
        # Never spill into the next slot (important for short films).
        length = min(float(segment_seconds), slot, duration_seconds - start)
        if length < 1.0:
            continue
        segments.append(DemoSegment(start_seconds=start, duration_seconds=length, index=index))
    return segments


def _default_runner(cmd: list[str]) -> None:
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
        raise RuntimeError(f"FFmpeg demo step failed: {stderr}")


def build_split_screen_segment_command(
    ffmpeg: str,
    original: Path,
    compressed: Path,
    output: Path,
    *,
    start_seconds: float,
    duration_seconds: float,
) -> list[str]:
    """Build argv for one side-by-side segment (original left, compressed right)."""
    # Scale both to same height-friendly width then hstack; mute audio for demo.
    filter_complex = (
        "[0:v]scale=960:-2:force_original_aspect_ratio=decrease,"
        "pad=960:ceil(ih/2)*2:(ow-iw)/2:(oh-ih)/2,"
        "drawtext=text='ORIGINAL':x=24:y=24:fontsize=28:fontcolor=white:"
        "box=1:boxcolor=black@0.5[left];"
        "[1:v]scale=960:-2:force_original_aspect_ratio=decrease,"
        "pad=960:ceil(ih/2)*2:(ow-iw)/2:(oh-ih)/2,"
        "drawtext=text='COMPRESSED':x=24:y=24:fontsize=28:fontcolor=white:"
        "box=1:boxcolor=black@0.5[right];"
        "[left][right]hstack=inputs=2[v]"
    )
    return [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_seconds:.3f}",
        "-t",
        f"{duration_seconds:.3f}",
        "-i",
        str(original),
        "-ss",
        f"{start_seconds:.3f}",
        "-t",
        f"{duration_seconds:.3f}",
        "-i",
        str(compressed),
        "-filter_complex",
        filter_complex,
        "-map",
        "[v]",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        str(output),
    ]


def build_concat_command(ffmpeg: str, list_file: Path, output: Path) -> list[str]:
    """Build argv to concat demuxer segment list into one demo file."""
    return [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_file),
        "-c",
        "copy",
        str(output),
    ]


def build_comparative_demo(
    original: Path,
    compressed: Path,
    output: Path,
    *,
    duration_seconds: float,
    settings: Settings | None = None,
    runner: FFmpegRunner | None = None,
    work_dir: Path | None = None,
) -> Path:
    """Create a split-screen before/after demo spanning the film runtime."""
    cfg = settings or get_settings()
    segments = plan_demo_segments(
        duration_seconds,
        demo_seconds=float(cfg.nightly_demo_seconds),
        segment_seconds=float(cfg.nightly_segment_seconds),
    )
    if not segments:
        raise ValueError("No demo segments planned (check duration / settings).")

    out = Path(output)
    out.parent.mkdir(parents=True, exist_ok=True)
    scratch = Path(work_dir) if work_dir is not None else out.parent / "_demo_work"
    scratch.mkdir(parents=True, exist_ok=True)

    ffmpeg = resolve_ffmpeg(cfg.ffmpeg_path)
    run = runner or _default_runner
    part_paths: list[Path] = []
    for segment in segments:
        part = scratch / f"seg_{segment.index:03d}.mp4"
        cmd = build_split_screen_segment_command(
            ffmpeg,
            original,
            compressed,
            part,
            start_seconds=segment.start_seconds,
            duration_seconds=segment.duration_seconds,
        )
        logger.debug("Demo segment %s: %s", segment.index, " ".join(cmd))
        run(cmd)
        part_paths.append(part)

    list_file = scratch / "concat.txt"
    # concat demuxer needs escaped single quotes in paths on some platforms;
    # write posix-ish paths in quotes.
    lines = [f"file '{p.resolve().as_posix()}'" for p in part_paths]
    list_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    concat_cmd = build_concat_command(ffmpeg, list_file, out)
    logger.debug("Demo concat: %s", " ".join(concat_cmd))
    run(concat_cmd)
    return out
