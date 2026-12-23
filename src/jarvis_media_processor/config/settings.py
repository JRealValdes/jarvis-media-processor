"""Typed settings loaded from environment variables and optional ``.env``."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for Jarvis Media Processor.

    Environment variables use the ``JMP_`` prefix (see ``.env.example``).
    """

    model_config = SettingsConfigDict(
        env_prefix="JMP_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: str = Field(default="INFO", description="Logging level name.")
    work_dir: Path = Field(
        default=Path(".jmp"),
        description="Root directory for temporary workspaces and job artifacts.",
    )
    jobs_cleanup_workspace_on_success: bool = Field(
        default=False,
        description=(
            "After a successful job, delete bulky intermediate WAV/PNG under the "
            "job workspace (JSON reports/plans are kept). Failure keeps everything."
        ),
    )
    batch_input_dir: Path | None = Field(
        default=None,
        description=(
            "Default input root for folder-based batch discovery "
            "(``jmp batch``). Override with a CLI path."
        ),
    )
    batch_output_dir: Path | None = Field(
        default=None,
        description=(
            "Default output root for deterministic batch outputs "
            "(``jmp batch -o``). Sources are never written here as inputs."
        ),
    )
    batch_temp_dir: Path | None = Field(
        default=None,
        description=(
            "Optional temp root for batch runs. When set, job and batch JSON live "
            "under this directory (``jobs/``, ``batches/``) instead of "
            "``JMP_WORK_DIR``."
        ),
    )
    schedule_interval_seconds: int = Field(
        default=3600,
        ge=1,
        description=(
            "Default sleep between ticks for optional ``jmp schedule loop`` "
            "(prefer OS cron/Task Scheduler invoking ``jmp schedule tick``)."
        ),
    )
    schedule_retry_failed: bool = Field(
        default=False,
        description=(
            "When True, scheduled ticks re-queue failed/cancelled pairs. "
            "Completed work is never reprocessed."
        ),
    )
    ffmpeg_path: str = Field(
        default="ffmpeg",
        description="FFmpeg executable name or path (must be on PATH unless absolute).",
    )
    ffprobe_path: str = Field(
        default="ffprobe",
        description="FFprobe executable name or path (must be on PATH unless absolute).",
    )
    mkvmerge_path: str = Field(
        default="mkvmerge",
        description=(
            "mkvmerge executable (MKVToolNix). Used for softsub remux when "
            "JMP_SUBTITLE_REMUX_TOOL is auto/mkvmerge; more reliable in VLC than "
            "FFmpeg-embedded text subtitles."
        ),
    )

    # Audio analysis / landmarks
    audio_analysis_sample_rate: int = Field(
        default=16_000,
        description="Sample rate for analysis WAV extraction.",
    )
    audio_analysis_channels: int = Field(
        default=1,
        description="Channel count for analysis WAV extraction.",
    )
    audio_landmark_hop_seconds: float = Field(
        default=0.01,
        description="Hop size for RMS energy envelope.",
    )
    audio_landmark_frame_seconds: float = Field(
        default=0.04,
        description="Frame size for RMS energy envelope.",
    )
    audio_landmark_min_distance_seconds: float = Field(
        default=0.25,
        description="Minimum spacing between energy-peak landmarks.",
    )
    audio_landmark_prominence: float = Field(
        default=0.15,
        description="Minimum normalized prominence for energy peaks.",
    )
    audio_landmark_max_count: int = Field(
        default=200,
        description="Maximum landmarks retained per file.",
    )

    # Video sampling / visual matching
    video_sample_fps: float = Field(
        default=1.0,
        description="Frames per second to sample for visual matching.",
    )
    video_extract_max_edge: int = Field(
        default=640,
        ge=64,
        description=(
            "Max frame width/height written by FFmpeg before pHash "
            "(downscale at extract; leave headroom above video_normalize_size "
            "for letterbox crop)."
        ),
    )
    video_extract_image_format: str = Field(
        default="jpg",
        description="On-disk sample format: jpg (default, smaller) or png.",
    )
    video_extract_jpeg_quality: int = Field(
        default=3,
        ge=1,
        le=31,
        description="FFmpeg -q:v for JPEG sample frames (lower is higher quality).",
    )
    video_phash_size: int = Field(default=8, description="Perceptual hash size.")
    video_normalize_size: int = Field(
        default=256,
        description="Edge size used before computing pHash.",
    )
    video_crop_letterbox: bool = Field(
        default=True,
        description="Crop near-black letterbox/pillarbox before hashing.",
    )
    video_match_max_distance: int = Field(
        default=12,
        description="Maximum pHash Hamming distance accepted as a candidate match.",
    )
    video_match_max_per_base: int = Field(
        default=3,
        description="Maximum donor candidates retained per base frame.",
    )
    video_shot_min_distance: int = Field(
        default=20,
        description="Min consecutive-frame pHash distance to mark a shot cut.",
    )

    # Alignment / escalating sync
    alignment_inlier_tolerance_seconds: float = Field(
        default=0.12,
        description="Max timing residual to count an evidence pair as an inlier.",
    )
    alignment_visual_inlier_tolerance_seconds: float = Field(
        default=1.5,
        description=(
            "Inlier tolerance for visual-only timing models "
            "(looser than audio; accounts for frame sampling)."
        ),
    )
    alignment_visual_min_pairs: int = Field(
        default=8,
        description="Minimum visual pairs before preferring a visual-first model.",
    )
    alignment_visual_min_inlier_ratio: float = Field(
        default=0.55,
        description=(
            "Minimum inlier coverage for visual-only global models. Lower than the "
            "audio ratio because frame sampling quantizes times (~1/fps)."
        ),
    )
    alignment_speed_min: float = Field(
        default=0.85,
        description="Minimum speed factor when fitting donor ≈ speed * base + offset.",
    )
    alignment_speed_max: float = Field(
        default=1.2,
        description="Maximum speed factor when fitting donor ≈ speed * base + offset.",
    )
    alignment_audio_downweight: float = Field(
        default=0.2,
        description=(
            "Weight multiplier for acoustic pairs when fused after a weak visual-only "
            "fit (avoids cross-language landmark noise dominating)."
        ),
    )
    alignment_audio_refine_window_seconds: float = Field(
        default=2.0,
        description=(
            "After a visual global model, search ±this many seconds for a fine "
            "audio-envelope offset nudge."
        ),
    )
    alignment_audio_refine_min_score: float = Field(
        default=0.05,
        description="Minimum cross-corr score required to apply the audio fine-offset.",
    )
    alignment_unrelated_window_seconds: float = Field(
        default=12.0,
        description="Half-window (seconds) when comparing local activity curves.",
    )
    alignment_unrelated_hop_seconds: float = Field(
        default=2.0,
        description="Step (seconds) while walking activity curves forward.",
    )
    alignment_unrelated_search_seconds: float = Field(
        default=1200.0,
        description=(
            "Deprecated alias retained for env compatibility; prefer "
            "alignment_unrelated_max_surplus_seconds."
        ),
    )
    alignment_unrelated_min_score: float = Field(
        default=0.3,
        description="Minimum local curve-match score to accept a lock or resume.",
    )
    alignment_activity_pair_min_score: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum activity-sync / curve-walk lock score required to emit "
            "activity TimePairs into visual-first estimate. Weaker locks still "
            "drive surplus/missing detection but must not pollute piecewise "
            "evidence (avoids offset≈0 false peaks → jumps / chipmunk speeds)."
        ),
    )
    alignment_unrelated_lag_jump_seconds: float = Field(
        default=2.0,
        description="Legacy setting; curve walk expands offsets itself.",
    )
    alignment_unrelated_min_span_seconds: float = Field(
        default=8.0,
        description="Ignore surplus-donor spans shorter than this.",
    )
    alignment_unrelated_max_surplus_seconds: float = Field(
        default=1200.0,
        description=(
            "Maximum donor surplus / ad length to search when resuming after a "
            "curve break (default 20 minutes)."
        ),
    )
    alignment_curve_confirm_seconds: float = Field(
        default=6.0,
        description="How long curves must disagree before declaring a break.",
    )
    alignment_missing_base_fill_seconds: float = Field(
        default=3.0,
        description=(
            "Missing-base gaps at least this long are filled from the base "
            "file's first audio track at reconstruct time."
        ),
    )

    # Post-reconstruct dense lag field (base track 0 vs reconstructed WAV)
    fine_warp_max_lag_seconds: float = Field(
        default=1.0,
        description="Maximum |lag| searched per window (residual after reconstruct).",
    )
    fine_warp_window_seconds: float = Field(
        default=4.0,
        description="Onset-envelope window length when estimating local lag.",
    )
    fine_warp_step_seconds: float = Field(
        default=2.0,
        description="Step between dense analysis window centers.",
    )
    fine_warp_context_window_seconds: float = Field(
        default=10.0,
        description="Wider window used to score big-picture improvement vs lag=0.",
    )
    fine_warp_prior_weight: float = Field(
        default=0.02,
        description="Light blend of pillar lags toward the pillar-median lag.",
    )
    fine_warp_smooth_seconds: float = Field(
        default=20.0,
        description="Temporal smoothing radius among high-confidence lag pillars.",
    )
    fine_warp_confidence_tau: float = Field(
        default=0.08,
        description="Minimum confidence for a step to count as a lag pillar.",
    )
    fine_warp_min_pillar_score: float = Field(
        default=0.4,
        description=(
            "Minimum absolute onset correlation to be a pillar "
            "(rejects weak cross-language false peaks)."
        ),
    )
    fine_warp_band_low_hz: float = Field(
        default=300.0,
        description="High-pass corner before onset envelope (reduce dialogue body).",
    )
    fine_warp_band_high_hz: float = Field(
        default=6000.0,
        description="Low-pass corner before onset envelope.",
    )
    fine_warp_match_rms_to_base: bool = Field(
        default=True,
        description=(
            "After fine-warp, apply one scalar gain so grafted RMS matches "
            "the base reference track (average level only)."
        ),
    )
    fine_warp_polish_max_lag_seconds: float = Field(
        default=0.25,
        ge=0.0,
        description=(
            "Second fine-warp pass search radius on the already-warped audio "
            "(0 disables). Trims tenths-of-a-second residual after the dense "
            "±max_lag pass; keep this a narrow polish band."
        ),
    )
    fine_warp_coarse_max_lag_seconds: float = Field(
        default=3.0,
        ge=0.0,
        description=(
            "Sparse wide-lag probe cap before dense residual search. When the "
            "gated probe finds a near-constant residual outside ±max_lag, apply "
            "that constant bias once then dense±max_lag (avoids widening every "
            "dense window). Set ≤ fine_warp_max_lag_seconds (or 0) to disable."
        ),
    )
    fine_warp_coarse_step_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description="Step between sparse coarse-lag probe window centers.",
    )
    fine_warp_edge_saturation_trigger: float = Field(
        default=0.35,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum fraction of trusted coarse probes with |lag| near/beyond "
            "dense max_lag required (with a large robust median) to escalate "
            "the constant bias. Quiet small-residual titles stay dense-only."
        ),
    )

    # Optimize / compress oversized multi-track MKVs
    optimize_archive_crf: int = Field(
        default=18,
        ge=0,
        le=51,
        description="libx265 CRF for the archive optimize profile (near-transparent).",
    )
    optimize_balanced_crf: int = Field(
        default=21,
        ge=0,
        le=51,
        description="libx265 CRF for the balanced optimize profile.",
    )
    optimize_compact_crf: int = Field(
        default=26,
        ge=0,
        le=51,
        description=(
            "libx265 CRF for the compact optimize profile "
            "(WEB-DL-like size; lower quality headroom than archive/balanced)."
        ),
    )
    optimize_compact_maxrate_uhd: str = Field(
        default="10M",
        description="Max video bitrate for compact encodes of UHD/4K sources.",
    )
    optimize_compact_maxrate_hd: str = Field(
        default="5M",
        description="Max video bitrate for compact encodes of 720p/1080p sources.",
    )
    optimize_compact_maxrate_sd: str = Field(
        default="2500k",
        description="Max video bitrate for compact encodes of sub-HD sources.",
    )
    optimize_x265_preset: str = Field(
        default="medium",
        description="libx265 preset for archive/balanced/compact optimize profiles.",
    )
    optimize_audio_codec: str = Field(
        default="libopus",
        description="Audio encoder for archive/balanced/compact/audio-slim optimize profiles.",
    )
    optimize_audio_bitrate: str = Field(
        default="384k",
        description=(
            "Audio bitrate for optimize re-encode profiles "
            "(384k suits 5.1 Opus/AAC better than stereo-oriented 192k)."
        ),
    )
    jobs_optimize_after_mux: bool = Field(
        default=True,
        description=(
            "After a successful mux in graft jobs, optionally run optimize when "
            "the output exceeds JMP_OPTIMIZE_SIZE_THRESHOLD_BYTES and codec gates."
        ),
    )
    optimize_size_threshold_bytes: int = Field(
        default=6 * 1024 * 1024 * 1024,
        ge=1,
        description=(
            "Minimum output size (bytes) before post-mux optimize is considered (default 6 GiB)."
        ),
    )
    optimize_skip_efficient_max_bitrate_bps: int = Field(
        default=15_000_000,
        ge=1,
        description=(
            "Skip post-mux optimize when video is already HEVC/AV1/VP9 at or below "
            "this bitrate (bits/s), even if the file exceeds the size threshold."
        ),
    )
    jobs_optimize_profile: str = Field(
        default="archive",
        description="Optimize profile used by post-mux job step (archive|balanced|compact|...).",
    )

    # Nightly library optimize (movies-first; see docs/nightly-library-optimize.md)
    nightly_movies_dir: Path | None = Field(
        default=None,
        description=(
            "Root directory of the movie library for ``jmp nightly`` "
            "(scan only; originals are never modified in Phase 1)."
        ),
    )
    nightly_state_dir: Path | None = Field(
        default=None,
        description=(
            "Optional override for nightly state root. Default: ``JMP_WORK_DIR/nightly``."
        ),
    )
    nightly_window_start: str = Field(
        default="02:30",
        description="Soft overnight window start (HH:MM, local time).",
    )
    nightly_window_finish: str = Field(
        default="07:00",
        description=(
            "Soft overnight window finish (HH:MM, local time). After this time, "
            "finish the current atomic unit then stop."
        ),
    )
    nightly_max_pending: int = Field(
        default=3,
        ge=0,
        description="Maximum outstanding compression proposals awaiting decision.",
    )
    nightly_pipeline_enabled: bool = Field(
        default=True,
        description=(
            "Soft switch for the heavy overnight tick. When False, ``jmp nightly tick`` no-ops."
        ),
    )
    nightly_optimize_profile: str = Field(
        default="archive",
        description="Optimize profile used when creating a nightly compression proposal.",
    )
    nightly_demo_seconds: int = Field(
        default=300,
        ge=30,
        description="Target length of the comparative before/after demo (seconds).",
    )
    nightly_segment_seconds: int = Field(
        default=30,
        ge=5,
        description="Length of each demo segment sampled across the film (seconds).",
    )
    nightly_duration_tolerance_seconds: float = Field(
        default=1.0,
        ge=0.0,
        description="Allowed |compressed − original| duration delta for health check.",
    )
    nightly_create_proposal: bool = Field(
        default=True,
        description=(
            "When True, after ranking a winner the tick may compress + health-check + "
            "build a demo. Set False for assess/rank-only behavior."
        ),
    )
    nightly_ui_enabled: bool = Field(
        default=True,
        description="Soft switch for ``jmp nightly serve`` (Review API + UI).",
    )
    nightly_ui_host: str = Field(
        default="127.0.0.1",
        description="Bind host for the nightly review UI (prefer LAN bind on NAS).",
    )
    nightly_ui_port: int = Field(
        default=8787,
        ge=1,
        le=65535,
        description="TCP port for the nightly review UI.",
    )
    nightly_ui_token: str | None = Field(
        default=None,
        description=(
            "Optional shared secret for Review UI/API. When set, requests must send "
            "header ``X-JMP-Token`` or query ``?token=``."
        ),
    )
    nightly_notify_webhook_url: str | None = Field(
        default=None,
        description="Optional webhook URL POSTed when a proposal becomes ready.",
    )

    # Subtitle translation (OpenAI)
    openai_api_key: str | None = Field(
        default=None,
        description=(
            "OpenAI API key for subtitle translation. Prefer env "
            "JMP_OPENAI_API_KEY or OPENAI_API_KEY; never commit secrets."
        ),
    )
    subtitle_translate_model: str = Field(
        default="gpt-4o-mini",
        description=(
            "OpenAI chat model for subtitle glossary + translation. "
            "Default gpt-4o-mini balances quality and API cost."
        ),
    )
    subtitle_translate_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for subtitle translation calls.",
    )
    subtitle_chunk_min_cues: int = Field(
        default=30,
        ge=1,
        description="Minimum cues per translation chunk (except short files).",
    )
    subtitle_chunk_max_cues: int = Field(
        default=60,
        ge=1,
        description=(
            "Target maximum cues per translation chunk. Keep moderate so JSON "
            "replies are less likely to truncate on smaller models."
        ),
    )
    subtitle_chunk_context_cues: int = Field(
        default=2,
        ge=0,
        description="Prior english/spanish pairs passed into the next chunk.",
    )
    subtitle_softsub_codec: str = Field(
        default="srt",
        description=(
            "FFmpeg codec for newly muxed text softsubs when remux tool is ffmpeg "
            "(srt|ass|copy). Prefer mkvmerge remux for VLC."
        ),
    )
    subtitle_remux_tool: str = Field(
        default="auto",
        description=(
            "Softsub remux backend: auto (mkvmerge if available, else ffmpeg), "
            "mkvmerge, or ffmpeg."
        ),
    )
    subtitle_glossary_enabled: bool = Field(
        default=True,
        description="Run a glossary/proper-noun pass before translating chunks.",
    )
    subtitle_whisper_model: str = Field(
        default="whisper-1",
        description=(
            "OpenAI transcription model used when English softsubs are bitmap-only "
            "(PGS) and source mode falls back to Whisper on the English audio track."
        ),
    )
    subtitle_in_place_default: bool = Field(
        default=True,
        description=(
            "When muxing without an explicit --output path, replace the source "
            "media in place (temp remux + atomic replace)."
        ),
    )
    subtitle_pgs_title_prefer: str = Field(
        default="dialogue",
        description=(
            "When multiple Eng PGS tracks exist, prefer the track whose title "
            "contains this substring (case-insensitive), e.g. Dialogue vs Signs."
        ),
    )
    subtitle_write_sidecar: bool = Field(
        default=True,
        description=(
            "After translate/remux, write a UTF-8 BOM ``.srt`` beside the media "
            "(same basename). VLC displays external SRT far more reliably than "
            "FFmpeg-embedded SubRip/ASS in Matroska."
        ),
    )

    # Processing report / manual-review thresholds
    report_low_confidence: float = Field(
        default=0.45,
        description="Segment confidence below this is listed and can force review.",
    )
    report_min_global_confidence: float = Field(
        default=0.35,
        description="Alignment confidence below this sets needs_manual_review.",
    )
    report_duration_tolerance_seconds: float = Field(
        default=0.25,
        description="Allowed |output_duration - base_duration| before a finding.",
    )
    report_min_gap_seconds: float = Field(
        default=0.5,
        description="Base coverage holes shorter than this are ignored.",
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton.

    Returns:
        Cached ``Settings`` instance loaded from the environment.
    """
    return Settings()
