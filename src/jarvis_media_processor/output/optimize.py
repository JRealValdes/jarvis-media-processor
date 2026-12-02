"""Remux / re-encode oversized multi-track MKVs while keeping soft tracks."""

from __future__ import annotations

import logging
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from jarvis_media_processor.audio.extract import resolve_ffmpeg
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.errors import MediaFileNotFoundError
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.media.models import MediaInfo, StreamKind
from jarvis_media_processor.output.mux import validate_output_path

logger = logging.getLogger(__name__)

OptimizeProgressCallback = Callable[["OptimizeProgress"], None]


class OptimizeProfile(StrEnum):
    """Named quality / size trade-offs for ``jmp optimize``."""

    ARCHIVE = "archive"
    BALANCED = "balanced"
    AUDIO_SLIM = "audio-slim"
    REMUX = "remux"


class OptimizeSpecError(ValueError):
    """Invalid optimize CLI/API specification."""


# Modern codecs where a second lossy pass only pays off at high bitrates.
_EFFICIENT_VIDEO_CODECS = frozenset({"hevc", "h265", "av1", "vp9"})


@dataclass(frozen=True)
class OptimizeDecision:
    """Whether a post-mux optimize pass should run, with a human-readable reason."""

    should_run: bool
    reason: str


class OptimizePotentialLevel(StrEnum):
    """Heuristic chance of useful size reduction at near-transparent quality."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


@dataclass(frozen=True)
class OptimizeProgress:
    """Progress snapshot while FFmpeg is encoding."""

    percent: float
    out_time_seconds: float
    total_seconds: float | None
    speed: float | None
    eta_seconds: float | None


@dataclass(frozen=True)
class OptimizePotentialAssessment:
    """Heuristic preflight estimate for optimize usefulness."""

    score: int
    level: OptimizePotentialLevel
    recommend_optimize: bool
    estimated_reduction_min_percent: int
    estimated_reduction_max_percent: int
    reason: str
    video_codec: str | None
    video_bitrate_bps: int | None
    bits_per_pixel_frame: float | None


@dataclass(frozen=True)
class SelectedStreams:
    """Stream indices (absolute FFprobe indices) to map into the output."""

    video: tuple[int, ...]
    audio: tuple[int, ...]
    subtitle: tuple[int, ...]


def parse_language_list(spec: str | None) -> frozenset[str] | None:
    """Parse a comma-separated language list.

    Args:
        spec: ``None`` means keep all languages. An empty / whitespace-only
            string is rejected. Otherwise returns lowercased 2–3 letter tags.

    Returns:
        ``None`` (keep all) or a frozenset of language tags.

    Raises:
        OptimizeSpecError: Empty list or invalid language tags.
    """
    if spec is None:
        return None
    raw = spec.strip()
    if not raw:
        raise OptimizeSpecError(
            "Language list must be comma-separated tags (e.g. spa,eng); "
            "omit the option to keep all"
        )
    tags: list[str] = []
    for part in raw.split(","):
        tag = part.strip().lower()
        if not tag:
            raise OptimizeSpecError(f"Empty language tag in {spec!r}")
        if not (2 <= len(tag) <= 3 and tag.isalpha()):
            raise OptimizeSpecError(
                f"Language must be a 2–3 letter tag (got {tag!r} in {spec!r})"
            )
        tags.append(tag)
    return frozenset(tags)


def _normalize_language(language: str | None) -> str | None:
    if language is None:
        return None
    tag = language.strip().lower()
    return tag or None


def _language_matches(stream_language: str | None, keep: frozenset[str]) -> bool:
    """Return True when the stream language is in ``keep``."""
    lang = _normalize_language(stream_language)
    if lang is None:
        return False
    return lang in keep


def estimate_video_bitrate_bps(info: MediaInfo, file_size_bytes: int) -> int | None:
    """Best-effort video bitrate in bits/second.

    Prefers the first video stream's tagged bitrate; otherwise derives an
    average from file size and duration (includes audio/subs — slightly high).
    """
    if info.video_streams:
        tagged = info.video_streams[0].bitrate
        if tagged is not None and tagged > 0:
            return int(tagged)
    duration = info.duration_seconds
    if duration is not None and duration > 0 and file_size_bytes > 0:
        return int((file_size_bytes * 8) / duration)
    if info.format.bitrate is not None and info.format.bitrate > 0:
        return int(info.format.bitrate)
    return None


def _estimate_bits_per_pixel_frame(info: MediaInfo, bitrate_bps: int | None) -> float | None:
    if bitrate_bps is None or bitrate_bps <= 0 or not info.video_streams:
        return None
    video = info.video_streams[0]
    width = video.width
    height = video.height
    fps = video.avg_frame_rate_fps
    if (
        width is None
        or height is None
        or fps is None
        or width <= 0
        or height <= 0
        or fps <= 0
    ):
        return None
    return float(bitrate_bps) / (width * height * fps)


def assess_optimize_potential(
    path: Path,
    info: MediaInfo,
    *,
    size_threshold_bytes: int,
    skip_efficient_max_bitrate_bps: int,
) -> OptimizePotentialAssessment:
    """Estimate if optimize is likely to reduce size with near-transparent quality."""
    if not info.video_streams:
        return OptimizePotentialAssessment(
            score=0,
            level=OptimizePotentialLevel.LOW,
            recommend_optimize=False,
            estimated_reduction_min_percent=0,
            estimated_reduction_max_percent=0,
            reason="No video stream detected",
            video_codec=None,
            video_bitrate_bps=None,
            bits_per_pixel_frame=None,
        )

    video = info.video_streams[0]
    raw_codec = (video.codec_name or "unknown").lower()
    codec = "hevc" if raw_codec == "h265" else raw_codec
    size_bytes = path.stat().st_size if path.is_file() else (info.format.size_bytes or 0)
    bitrate_bps = estimate_video_bitrate_bps(info, size_bytes)
    bpppf = _estimate_bits_per_pixel_frame(info, bitrate_bps)

    score = 0
    reasons: list[str] = []
    efficient = codec in _EFFICIENT_VIDEO_CODECS
    if efficient:
        score += 8
        reasons.append(f"already efficient codec ({codec})")
    else:
        score += 25
        reasons.append(f"legacy/less efficient codec ({codec})")

    if bitrate_bps is not None:
        if efficient:
            if bitrate_bps > skip_efficient_max_bitrate_bps:
                score += 25
                reasons.append(
                    f"efficient codec but high bitrate ({bitrate_bps} bps > "
                    f"{skip_efficient_max_bitrate_bps} bps)"
                )
            else:
                score += 5
                reasons.append(
                    f"efficient codec at moderate bitrate ({bitrate_bps} bps)"
                )
        elif bitrate_bps >= 8_000_000:
            score += 20
            reasons.append(f"high bitrate ({bitrate_bps} bps)")
        elif bitrate_bps >= 4_000_000:
            score += 12
            reasons.append(f"moderate bitrate ({bitrate_bps} bps)")
        else:
            score += 5
            reasons.append(f"lower bitrate ({bitrate_bps} bps)")

    if bpppf is not None:
        target_bpppf = 0.055 if efficient else 0.09
        pressure = bpppf / target_bpppf
        if pressure < 0.9:
            score += 2
            reasons.append("already compact for its resolution/fps")
        elif pressure < 1.2:
            score += 8
            reasons.append("near normal density for its resolution/fps")
        elif pressure < 1.6:
            score += 18
            reasons.append("some extra bitrate density")
        elif pressure < 2.2:
            score += 30
            reasons.append("high bitrate density")
        else:
            score += 40
            reasons.append("very high bitrate density")

    if size_bytes > size_threshold_bytes:
        score += 12
        reasons.append(
            f"large file ({size_bytes} bytes > threshold {size_threshold_bytes} bytes)"
        )
    elif size_bytes > (size_threshold_bytes // 2):
        score += 6
        reasons.append(f"size approaching threshold ({size_bytes} bytes)")

    score = max(0, min(100, score))
    if score >= 65:
        level = OptimizePotentialLevel.HIGH
    elif score >= 40:
        level = OptimizePotentialLevel.MEDIUM
    else:
        level = OptimizePotentialLevel.LOW

    if efficient and bitrate_bps is not None and bitrate_bps <= skip_efficient_max_bitrate_bps:
        reduction_min, reduction_max = (0, 12)
    elif score >= 70:
        reduction_min, reduction_max = (30, 55)
    elif score >= 50:
        reduction_min, reduction_max = (15, 35)
    elif score >= 30:
        reduction_min, reduction_max = (5, 20)
    else:
        reduction_min, reduction_max = (0, 10)

    recommend = (
        score >= 45
        and reduction_max >= 15
        and (
            size_bytes > (size_threshold_bytes // 2)
            or (bpppf is not None and bpppf > (0.07 if efficient else 0.12))
        )
    )
    if efficient and bitrate_bps is not None and bitrate_bps <= skip_efficient_max_bitrate_bps:
        recommend = False

    return OptimizePotentialAssessment(
        score=score,
        level=level,
        recommend_optimize=recommend,
        estimated_reduction_min_percent=reduction_min,
        estimated_reduction_max_percent=reduction_max,
        reason="; ".join(reasons),
        video_codec=codec,
        video_bitrate_bps=bitrate_bps,
        bits_per_pixel_frame=bpppf,
    )


def should_optimize_output(
    path: Path,
    info: MediaInfo,
    *,
    enabled: bool,
    size_threshold_bytes: int,
    skip_efficient_max_bitrate_bps: int,
) -> OptimizeDecision:
    """Decide whether an archive-quality optimize pass is worth running.

    Runs only when all of the following hold:

    1. ``enabled`` is True (job/settings toggle).
    2. File size is strictly greater than ``size_threshold_bytes``.
    3. There is a video stream.
    4. Either the codec is not already modern (HEVC/AV1/VP9), or it is modern
       but still above ``skip_efficient_max_bitrate_bps`` (fat remux / 4K).

    This avoids a quality-losing second HEVC pass on files that are already
    efficiently encoded near the size target.
    """
    if not enabled:
        return OptimizeDecision(False, "optimize_after_mux disabled")
    if not path.is_file():
        return OptimizeDecision(False, f"output missing: {path}")

    size = path.stat().st_size
    if size <= size_threshold_bytes:
        return OptimizeDecision(
            False,
            f"size {size} bytes <= threshold {size_threshold_bytes} bytes",
        )
    if not info.video_streams:
        return OptimizeDecision(False, "no video stream")

    raw_codec = (info.video_streams[0].codec_name or "unknown").lower()
    codec = "hevc" if raw_codec == "h265" else raw_codec
    bitrate = estimate_video_bitrate_bps(info, size)

    if codec in _EFFICIENT_VIDEO_CODECS:
        if bitrate is not None and bitrate <= skip_efficient_max_bitrate_bps:
            return OptimizeDecision(
                False,
                (
                    f"already efficient {codec} at {bitrate} bps "
                    f"(<= {skip_efficient_max_bitrate_bps}); skip re-encode"
                ),
            )
        br_label = str(bitrate) if bitrate is not None else "unknown"
        return OptimizeDecision(
            True,
            (
                f"size {size} over threshold; {codec} bitrate {br_label} bps "
                f"warrants archive re-encode"
            ),
        )

    return OptimizeDecision(
        True,
        f"size {size} over threshold; codec {codec} benefits from HEVC archive",
    )


def select_streams(
    info: MediaInfo,
    *,
    keep_audio: frozenset[str] | None = None,
    keep_subs: frozenset[str] | None = None,
) -> SelectedStreams:
    """Pick video / audio / subtitle streams for the optimize pass.

    When a keep filter is set, only streams whose language tag matches are
    retained (unlabeled streams are dropped). When unset, all streams of that
    kind are kept.
    """
    videos = [s for s in info.streams if s.kind == StreamKind.VIDEO]
    audios = [s for s in info.streams if s.kind == StreamKind.AUDIO]
    subs = [s for s in info.streams if s.kind == StreamKind.SUBTITLE]

    if keep_audio is not None:
        audios = [s for s in audios if _language_matches(s.language, keep_audio)]
    if keep_subs is not None:
        subs = [s for s in subs if _language_matches(s.language, keep_subs)]

    if not videos:
        raise OptimizeSpecError(f"No video streams in {info.path}")
    if not audios:
        raise OptimizeSpecError(
            f"No audio streams selected for {info.path}"
            + (
                f" (keep-audio={sorted(keep_audio)})"
                if keep_audio is not None
                else ""
            )
        )

    return SelectedStreams(
        video=tuple(s.index for s in videos),
        audio=tuple(s.index for s in audios),
        subtitle=tuple(s.index for s in subs),
    )


def _video_encode_args(profile: OptimizeProfile, settings: Settings) -> list[str]:
    if profile is OptimizeProfile.REMUX or profile is OptimizeProfile.AUDIO_SLIM:
        return ["-c:v", "copy"]
    crf = (
        settings.optimize_archive_crf
        if profile is OptimizeProfile.ARCHIVE
        else settings.optimize_balanced_crf
    )
    return [
        "-c:v",
        "libx265",
        "-crf",
        str(crf),
        "-preset",
        settings.optimize_x265_preset,
    ]


def _audio_encode_args(profile: OptimizeProfile, settings: Settings) -> list[str]:
    if profile is OptimizeProfile.REMUX:
        return ["-c:a", "copy"]
    args = [
        "-c:a",
        settings.optimize_audio_codec,
        "-b:a",
        settings.optimize_audio_bitrate,
    ]
    # libopus rejects layouts like 5.1(side); rematrix + mapping_family fix it.
    if settings.optimize_audio_codec in {"libopus", "opus"}:
        args.extend(
            [
                "-af",
                "aformat=channel_layouts=7.1|5.1|stereo|mono",
                "-mapping_family",
                "1",
            ]
        )
    return args


def parse_ffmpeg_timestamp(value: str) -> float | None:
    """Parse ``HH:MM:SS.micro`` (or ``MM:SS.micro``) into seconds."""
    raw = value.strip()
    if not raw or raw == "N/A":
        return None
    parts = raw.split(":")
    try:
        if len(parts) == 3:
            hours, minutes, seconds = parts
            return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
        if len(parts) == 2:
            minutes, seconds = parts
            return int(minutes) * 60 + float(seconds)
        return float(raw)
    except ValueError:
        return None


def parse_ffmpeg_speed(value: str) -> float | None:
    """Parse FFmpeg ``speed`` field (e.g. ``1.25x``) into a float multiplier."""
    raw = value.strip().lower().rstrip("x")
    if not raw or raw in {"n/a", "nan"}:
        return None
    try:
        speed = float(raw)
    except ValueError:
        return None
    return speed if speed > 0 else None


def _out_time_seconds_from_ffmpeg_fields(fields: dict[str, str]) -> float | None:
    """Parse media clock from an FFmpeg ``-progress`` key/value block.

    Preference order (cleanest unit first):

    1. ``out_time_us`` — microseconds (correctly named)
    2. ``out_time`` — ``HH:MM:SS.micro`` timestamp
    3. ``out_time_ms`` — **also microseconds** despite the name (FFmpeg legacy);
       never treat as milliseconds
    """
    if "out_time_us" in fields:
        try:
            return max(0.0, int(fields["out_time_us"]) / 1_000_000.0)
        except ValueError:
            pass
    if "out_time" in fields:
        parsed = parse_ffmpeg_timestamp(fields["out_time"])
        if parsed is not None:
            return max(0.0, parsed)
    if "out_time_ms" in fields:
        # FFmpeg misnames this field: values are microseconds, not milliseconds.
        try:
            return max(0.0, int(fields["out_time_ms"]) / 1_000_000.0)
        except ValueError:
            pass
    return None


def progress_from_ffmpeg_fields(
    fields: dict[str, str],
    *,
    total_seconds: float | None,
) -> OptimizeProgress | None:
    """Build ``OptimizeProgress`` from one FFmpeg ``-progress`` key/value block."""
    out_time = _out_time_seconds_from_ffmpeg_fields(fields)
    if out_time is None:
        return None

    speed = parse_ffmpeg_speed(fields["speed"]) if "speed" in fields else None
    percent = 0.0
    eta: float | None = None
    if total_seconds is not None and total_seconds > 0:
        percent = min(100.0, max(0.0, (out_time / total_seconds) * 100.0))
        remaining = max(0.0, total_seconds - out_time)
        if speed is not None and speed > 0:
            eta = remaining / speed
    return OptimizeProgress(
        percent=percent,
        out_time_seconds=out_time,
        total_seconds=total_seconds,
        speed=speed,
        eta_seconds=eta,
    )


def format_optimize_progress_line(progress: OptimizeProgress) -> str:
    """Human-readable one-line progress for CLI / logs."""
    parts = [f"{progress.percent:5.1f}%"]
    if progress.total_seconds and progress.total_seconds > 0:
        parts.append(
            f"{progress.out_time_seconds:,.0f}s/{progress.total_seconds:,.0f}s"
        )
    else:
        parts.append(f"{progress.out_time_seconds:,.0f}s")
    if progress.speed is not None:
        parts.append(f"{progress.speed:.2f}x")
    if progress.eta_seconds is not None:
        eta = int(progress.eta_seconds)
        hours, rem = divmod(eta, 3600)
        minutes, seconds = divmod(rem, 60)
        if hours:
            parts.append(f"ETA {hours:d}:{minutes:02d}:{seconds:02d}")
        else:
            parts.append(f"ETA {minutes:d}:{seconds:02d}")
    return " | ".join(parts)


def build_optimize_command(
    ffmpeg: str,
    source: Path,
    output: Path,
    selected: SelectedStreams,
    *,
    profile: OptimizeProfile,
    settings: Settings,
    with_progress: bool = False,
) -> list[str]:
    """Build FFmpeg argv for an optimize pass (never burns subtitles)."""
    cmd: list[str] = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
    ]
    if with_progress:
        # Machine-readable progress on stdout; errors stay on stderr.
        cmd.extend(["-progress", "pipe:1", "-nostats"])
    cmd.extend(
        [
            "-i",
            str(source),
        ]
    )
    for index in selected.video:
        cmd.extend(["-map", f"0:{index}"])
    for index in selected.audio:
        cmd.extend(["-map", f"0:{index}"])
    for index in selected.subtitle:
        cmd.extend(["-map", f"0:{index}"])

    cmd.extend(_video_encode_args(profile, settings))
    cmd.extend(_audio_encode_args(profile, settings))
    cmd.extend(["-c:s", "copy"])
    cmd.append(str(output))

    if "-vf" in cmd or "-filter_complex" in cmd:
        raise RuntimeError("Refusing optimize command that would filter/burn video")
    joined = " ".join(cmd)
    if "subtitles=" in joined or "ass=" in joined:
        raise RuntimeError("Refusing optimize command that would burn subtitles into video")

    return cmd


def _run_optimize_ffmpeg(
    cmd: list[str],
    *,
    total_seconds: float | None,
    on_progress: OptimizeProgressCallback | None,
) -> None:
    """Run FFmpeg, optionally streaming ``-progress`` updates to ``on_progress``."""
    if on_progress is None:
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
            raise RuntimeError(f"FFmpeg optimize failed: {stderr}")
        return

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    stderr_chunks: list[str] = []

    def _drain_stderr() -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            stderr_chunks.append(line)

    reader = threading.Thread(target=_drain_stderr, name="optimize-ffmpeg-stderr", daemon=True)
    reader.start()

    fields: dict[str, str] = {}
    last_emit = 0.0
    last_percent = -1.0
    assert proc.stdout is not None
    for raw_line in proc.stdout:
        line = raw_line.strip()
        if not line or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip()
        if key == "progress":
            snapshot = progress_from_ffmpeg_fields(fields, total_seconds=total_seconds)
            fields = {}
            if snapshot is None:
                continue
            now = time.monotonic()
            # Throttle UI/job updates: ≥0.5s or ≥1% change, always on end.
            if (
                value == "end"
                or snapshot.percent - last_percent >= 1.0
                or now - last_emit >= 0.5
            ):
                on_progress(snapshot)
                last_emit = now
                last_percent = snapshot.percent
            continue
        fields[key] = value

    reader.join(timeout=30)
    returncode = proc.wait()
    if returncode != 0:
        stderr = "".join(stderr_chunks).strip()
        raise RuntimeError(f"FFmpeg optimize failed: {stderr}")


def optimize_mkv(
    source_path: Path | str,
    output_path: Path | str,
    *,
    profile: OptimizeProfile | str = OptimizeProfile.ARCHIVE,
    keep_audio: frozenset[str] | str | None = None,
    keep_subs: frozenset[str] | str | None = None,
    settings: Settings | None = None,
    dry_run: bool = False,
    on_progress: OptimizeProgressCallback | None = None,
) -> Path | list[str]:
    """Remux / re-encode a multi-track MKV with the given profile.

    Args:
        source_path: Input media (never modified).
        output_path: Destination MKV (must not equal the input).
        profile: Quality/size profile name or enum.
        keep_audio: Optional language filter (``None`` = all). String form is
            comma-separated tags.
        keep_subs: Optional subtitle language filter (``None`` = all).
        settings: Optional settings override.
        dry_run: When True, return the FFmpeg argv without running it.
        on_progress: Optional callback for percent / ETA while encoding.

    Returns:
        Resolved output path, or the FFmpeg argv when ``dry_run`` is True.
    """
    cfg = settings or get_settings()
    source = Path(source_path)
    if not source.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {source}")

    profile_enum = (
        profile
        if isinstance(profile, OptimizeProfile)
        else OptimizeProfile(str(profile).strip().lower())
    )

    audio_filter: frozenset[str] | None
    if isinstance(keep_audio, str):
        audio_filter = parse_language_list(keep_audio)
    else:
        audio_filter = keep_audio

    subs_filter: frozenset[str] | None
    if isinstance(keep_subs, str):
        subs_filter = parse_language_list(keep_subs)
    else:
        subs_filter = keep_subs

    out = validate_output_path(Path(output_path), source)
    ffmpeg = resolve_ffmpeg(cfg.ffmpeg_path)
    info = inspect_media(source, settings=cfg)
    selected = select_streams(info, keep_audio=audio_filter, keep_subs=subs_filter)
    cmd = build_optimize_command(
        ffmpeg,
        source,
        out,
        selected,
        profile=profile_enum,
        settings=cfg,
        with_progress=on_progress is not None,
    )
    logger.debug("Optimize MKV (%s): %s", profile_enum, " ".join(cmd))

    if dry_run:
        return cmd

    _run_optimize_ffmpeg(
        cmd,
        total_seconds=info.duration_seconds,
        on_progress=on_progress,
    )
    return out
