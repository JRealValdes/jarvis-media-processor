"""Extract representative frames from media via FFmpeg."""

from __future__ import annotations

import json
import logging
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.errors import MediaFileNotFoundError
from jarvis_media_processor.video.hashing import compute_phash
from jarvis_media_processor.video.models import SampledFrame

logger = logging.getLogger(__name__)

_MANIFEST_NAME = "extract_manifest.json"
_SUPPORTED_FORMATS = frozenset({"jpg", "jpeg", "png"})


class FFmpegNotFoundError(RuntimeError):
    """FFmpeg executable is missing or not runnable."""


def resolve_ffmpeg(ffmpeg_path: str) -> str:
    """Resolve an FFmpeg executable path or name on ``PATH``."""
    candidate = Path(ffmpeg_path)
    if candidate.is_file():
        return str(candidate)
    found = shutil.which(ffmpeg_path)
    if found:
        return found
    raise FFmpegNotFoundError(
        f"FFmpeg not found: {ffmpeg_path!r}. Install FFmpeg and ensure it is on PATH, "
        "or set JMP_FFMPEG_PATH."
    )


def normalize_extract_image_format(fmt: str) -> str:
    """Return canonical extension: ``jpg`` or ``png``."""
    tag = (fmt or "jpg").strip().lower()
    if tag == "jpeg":
        tag = "jpg"
    if tag not in {"jpg", "png"}:
        raise ValueError(
            f"Unsupported video extract image format {fmt!r}; use jpg or png"
        )
    return tag


def build_frame_vf_filter(
    *,
    fps: float,
    max_edge: int,
) -> str:
    """Build the ``-vf`` chain: fps sample + downscale preserving aspect ratio."""
    edge = max(64, int(max_edge))
    # force_original_aspect_ratio=decrease keeps the long edge <= edge.
    return (
        f"fps={fps},"
        f"scale={edge}:{edge}:force_original_aspect_ratio=decrease"
    )


def build_frame_extract_command(
    ffmpeg: str,
    source: Path,
    pattern: Path,
    *,
    fps: float,
    max_edge: int = 640,
    image_format: str = "jpg",
    jpeg_quality: int = 3,
) -> list[str]:
    """Build FFmpeg args to sample frames at ``fps`` into an image pattern.

    Frames are downscaled so the longer edge is at most ``max_edge`` (hash-useful
    resolution, not cinema masters).
    """
    fmt = normalize_extract_image_format(image_format)
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vf",
        build_frame_vf_filter(fps=fps, max_edge=max_edge),
    ]
    if fmt == "jpg":
        cmd.extend(["-q:v", str(int(jpeg_quality))])
    cmd.append(str(pattern))
    return cmd


def frame_glob_pattern(image_format: str) -> str:
    """Glob for extracted frames of the configured format."""
    fmt = normalize_extract_image_format(image_format)
    return f"frame_*.{fmt}"


def extract_cache_fingerprint(
    source: Path,
    *,
    fps: float,
    max_edge: int,
    image_format: str,
    jpeg_quality: int,
) -> dict[str, Any]:
    """Stable fingerprint for resume/cache of sampled frames."""
    fmt = normalize_extract_image_format(image_format)
    stat = source.stat()
    return {
        "source_path": str(source.resolve()),
        "source_size": int(stat.st_size),
        "source_mtime_ns": int(stat.st_mtime_ns),
        "fps": float(fps),
        "max_edge": int(max_edge),
        "image_format": fmt,
        "jpeg_quality": int(jpeg_quality) if fmt == "jpg" else None,
    }


def _manifest_path(output_dir: Path) -> Path:
    return output_dir / _MANIFEST_NAME


def _read_manifest(output_dir: Path) -> dict[str, Any] | None:
    path = _manifest_path(output_dir)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _write_manifest(output_dir: Path, fingerprint: dict[str, Any], *, frame_count: int) -> None:
    payload = {
        **fingerprint,
        "frame_count": int(frame_count),
        "complete": True,
    }
    _manifest_path(output_dir).write_text(
        json.dumps(payload, indent=2) + "\n",
        encoding="utf-8",
    )


def cached_frames_usable(
    output_dir: Path,
    fingerprint: dict[str, Any],
) -> bool:
    """True when ``output_dir`` has a complete extract matching ``fingerprint``."""
    manifest = _read_manifest(output_dir)
    if not manifest or not manifest.get("complete"):
        return False
    for key in (
        "source_path",
        "source_size",
        "source_mtime_ns",
        "fps",
        "max_edge",
        "image_format",
        "jpeg_quality",
    ):
        if manifest.get(key) != fingerprint.get(key):
            return False
    fmt = str(fingerprint.get("image_format") or "jpg")
    paths = sorted(output_dir.glob(frame_glob_pattern(fmt)))
    expected = manifest.get("frame_count")
    if not isinstance(expected, int) or expected <= 0:
        return False
    return len(paths) == expected


def _clear_extract_dir(output_dir: Path) -> None:
    """Remove prior sample frames/manifest before a fresh extract."""
    for path in output_dir.glob("frame_*.*"):
        if path.suffix.lower() in {".png", ".jpg", ".jpeg"}:
            path.unlink(missing_ok=True)
    _manifest_path(output_dir).unlink(missing_ok=True)


def extract_sampled_frames(
    source: Path | str,
    output_dir: Path | str,
    *,
    role: str | None = None,
    settings: Settings | None = None,
    fps: float | None = None,
) -> list[SampledFrame]:
    """Sample frames from ``source`` into ``output_dir`` and compute pHashes.

    Does not modify the original media file. When a complete extract cache for
    the same source + settings exists under ``output_dir``, FFmpeg is skipped.

    Args:
        source: Input media path.
        output_dir: Directory for ``frame_XXXX.{jpg|png}`` files.
        role: Optional ``base`` / ``donor`` label.
        settings: Optional settings override.
        fps: Override sampling rate (frames per second).

    Returns:
        List of ``SampledFrame`` with times and hashes.

    Raises:
        MediaFileNotFoundError: If ``source`` is missing.
        FFmpegNotFoundError: If FFmpeg is unavailable.
        RuntimeError: If FFmpeg fails.
    """
    cfg = settings or get_settings()
    src = Path(source)
    if not src.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {src}")

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    sample_fps = fps if fps is not None else cfg.video_sample_fps
    image_format = normalize_extract_image_format(cfg.video_extract_image_format)
    max_edge = int(cfg.video_extract_max_edge)
    jpeg_quality = int(cfg.video_extract_jpeg_quality)
    fingerprint = extract_cache_fingerprint(
        src,
        fps=sample_fps,
        max_edge=max_edge,
        image_format=image_format,
        jpeg_quality=jpeg_quality,
    )

    if cached_frames_usable(out, fingerprint):
        logger.info("Reusing cached sample frames in %s", out)
    else:
        _clear_extract_dir(out)
        pattern = out / f"frame_%04d.{image_format}"
        ffmpeg = resolve_ffmpeg(cfg.ffmpeg_path)
        cmd = build_frame_extract_command(
            ffmpeg,
            src,
            pattern,
            fps=sample_fps,
            max_edge=max_edge,
            image_format=image_format,
            jpeg_quality=jpeg_quality,
        )
        logger.debug("Extracting frames: %s", " ".join(cmd))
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
            raise RuntimeError(f"FFmpeg frame extraction failed for {src}: {stderr}")
        paths = sorted(out.glob(frame_glob_pattern(image_format)))
        _write_manifest(out, fingerprint, frame_count=len(paths))

    frames: list[SampledFrame] = []
    paths = sorted(out.glob(frame_glob_pattern(image_format)))
    for index, path in enumerate(paths):
        time_seconds = index / sample_fps if sample_fps > 0 else float(index)
        with Image.open(path) as img:
            phash = str(
                compute_phash(
                    img,
                    hash_size=cfg.video_phash_size,
                    target_size=cfg.video_normalize_size,
                    crop_bars=cfg.video_crop_letterbox,
                )
            )
        frames.append(
            SampledFrame(
                time_seconds=time_seconds,
                path=path.resolve(),
                phash=phash,
                role=role,
            )
        )
    return frames


_SHOWINFO_PTS = re.compile(r"pts_time:([0-9]+(?:\.[0-9]+)?)")


def extract_span_frames(
    source: Path | str,
    output_dir: Path | str,
    *,
    start_seconds: float,
    end_seconds: float,
    role: str | None = None,
    settings: Settings | None = None,
    pad_seconds: float = 0.25,
) -> list[SampledFrame]:
    """Extract native-rate frames covering ``[start_seconds, end_seconds)``.

    A short pad before ``start_seconds`` is included so the first in-window
    frame can be compared with its predecessor for shot-cut detection.
    Seek is placed after ``-i`` so timestamps stay accurate.
    """
    cfg = settings or get_settings()
    src = Path(source)
    if not src.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {src}")
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _clear_extract_dir(out)

    start = max(0.0, float(start_seconds))
    end = max(start + 0.04, float(end_seconds))
    seek = max(0.0, start - max(0.0, float(pad_seconds)))
    duration = (end - seek) + 0.08
    image_format = normalize_extract_image_format(cfg.video_extract_image_format)
    max_edge = int(cfg.video_extract_max_edge)
    jpeg_quality = int(cfg.video_extract_jpeg_quality)
    ffmpeg = resolve_ffmpeg(cfg.ffmpeg_path)
    pattern = out / f"frame_%04d.{image_format}"
    vf = (
        f"scale={max_edge}:{max_edge}:force_original_aspect_ratio=decrease,"
        "showinfo"
    )
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-i",
        str(src),
        "-ss",
        f"{seek:.3f}",
        "-t",
        f"{duration:.3f}",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
    ]
    if image_format == "jpg":
        cmd.extend(["-q:v", str(jpeg_quality)])
    cmd.append(str(pattern))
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
        raise RuntimeError(f"FFmpeg span extraction failed for {src}: {stderr}")

    pts_times = [float(m.group(1)) for m in _SHOWINFO_PTS.finditer(completed.stderr or "")]
    paths = sorted(out.glob(frame_glob_pattern(image_format)))
    if not paths:
        raise RuntimeError(f"No frames extracted from {src} in [{start:.3f}, {end:.3f})")
    # Accurate output seeking often resets pts_time to ~0; restore source time.
    pts_are_relative = bool(pts_times) and seek > 0.05 and pts_times[0] < seek - 0.05
    frames: list[SampledFrame] = []
    for index, path in enumerate(paths):
        if index < len(pts_times):
            time_seconds = pts_times[index] + (seek if pts_are_relative else 0.0)
        else:
            time_seconds = seek + float(index) / 25.0
        with Image.open(path) as img:
            phash = str(
                compute_phash(
                    img,
                    hash_size=cfg.video_phash_size,
                    target_size=cfg.video_normalize_size,
                    crop_bars=cfg.video_crop_letterbox,
                )
            )
        frames.append(
            SampledFrame(
                time_seconds=time_seconds,
                path=path.resolve(),
                phash=phash,
                role=role,
            )
        )
    return frames
