"""Build a nightly compression proposal: encode → health → demo."""

from __future__ import annotations

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.nightly.demo import FFmpegRunner, build_comparative_demo
from jarvis_media_processor.nightly.health import health_check_files
from jarvis_media_processor.nightly.models import (
    AssessRecord,
    HealthCheckResult,
    ProposalRecord,
    ProposalStatus,
    utc_now,
)
from jarvis_media_processor.nightly.notify import notify_proposal_ready
from jarvis_media_processor.nightly.store import NightlyStore
from jarvis_media_processor.output.optimize import OptimizeProfile, optimize_mkv

logger = logging.getLogger(__name__)

Compressor = Callable[[Path, Path], Path]
HealthChecker = Callable[[Path, Path], HealthCheckResult]
DemoBuilder = Callable[[Path, Path, Path, float], Path]


@dataclass(frozen=True)
class ProposalBuildResult:
    """Outcome of attempting to materialize a proposal."""

    proposal: ProposalRecord
    health_passed: bool


def _default_compressor(settings: Settings) -> Compressor:
    profile = OptimizeProfile(str(settings.nightly_optimize_profile).strip().lower())

    def _compress(source: Path, output: Path) -> Path:
        result = optimize_mkv(
            source,
            output,
            profile=profile,
            settings=settings,
        )
        assert isinstance(result, Path)
        return result

    return _compress


def _default_demo_builder(
    settings: Settings,
    *,
    runner: FFmpegRunner | None = None,
) -> DemoBuilder:
    def _build(original: Path, compressed: Path, output: Path, duration: float) -> Path:
        return build_comparative_demo(
            original,
            compressed,
            output,
            duration_seconds=duration,
            settings=settings,
            runner=runner,
            work_dir=output.parent / "_demo_work",
        )

    return _build


def build_proposal_for_winner(
    winner: AssessRecord,
    store: NightlyStore,
    *,
    settings: Settings | None = None,
    compressor: Compressor | None = None,
    health_checker: HealthChecker | None = None,
    demo_builder: DemoBuilder | None = None,
    proposal_id: str | None = None,
) -> ProposalBuildResult:
    """Compress, health-check, and demo the ranked winner into a pending proposal.

    On health failure the proposal is stored as ``failed_health`` (no demo) and
    the compressed artifact may remain for diagnostics.
    """
    cfg = settings or get_settings()
    pid = proposal_id or str(uuid.uuid4())
    prop_dir = store.proposal_dir(pid)
    prop_dir.mkdir(parents=True, exist_ok=True)
    compressed_path = prop_dir / "compressed.mkv"
    demo_path = prop_dir / "demo.mp4"

    compress = compressor or _default_compressor(cfg)
    check = health_checker or (lambda src, dst: health_check_files(src, dst, settings=cfg))
    build_demo = demo_builder or _default_demo_builder(cfg)

    source = Path(winner.path)
    source_size = source.stat().st_size if source.is_file() else winner.fingerprint.size_bytes

    logger.info(
        "nightly.propose.compress proposal_id=%s asset_id=%s",
        pid,
        winner.asset_id,
    )
    compress(source, compressed_path)
    compressed_size = compressed_path.stat().st_size if compressed_path.is_file() else 0
    actual_saving = max(0, int(source_size) - int(compressed_size))

    health = check(source, compressed_path)
    record = ProposalRecord(
        id=pid,
        asset_id=winner.asset_id,
        source_path=source,
        fingerprint=winner.fingerprint,
        status=ProposalStatus.PENDING if health.passed else ProposalStatus.FAILED_HEALTH,
        estimated_saving_bytes=winner.estimated_saving_bytes,
        actual_saving_bytes=actual_saving,
        source_size_bytes=int(source_size),
        compressed_size_bytes=int(compressed_size),
        compressed_path=compressed_path,
        demo_path=None,
        health=health,
        notes="; ".join(health.reasons) if not health.passed else "",
    )

    if not health.passed:
        logger.warning(
            "nightly.propose.health_failed proposal_id=%s reasons=%s",
            pid,
            health.reasons,
        )
        store.save_proposal(record)
        return ProposalBuildResult(proposal=record, health_passed=False)

    duration = health.original_duration_seconds
    if duration is None:
        # Fall back to probing source if health omitted duration somehow.
        duration = inspect_media(source, settings=cfg).duration_seconds
    if duration is None or duration <= 0:
        record.status = ProposalStatus.FAILED_HEALTH
        record.notes = "Cannot build demo: unknown source duration."
        record.health = HealthCheckResult(
            passed=False,
            reasons=[record.notes],
            original_duration_seconds=health.original_duration_seconds,
            compressed_duration_seconds=health.compressed_duration_seconds,
            original_audio_count=health.original_audio_count,
            compressed_audio_count=health.compressed_audio_count,
            original_subtitle_count=health.original_subtitle_count,
            compressed_subtitle_count=health.compressed_subtitle_count,
            missing_audio=health.missing_audio,
            missing_subtitles=health.missing_subtitles,
        )
        store.save_proposal(record)
        return ProposalBuildResult(proposal=record, health_passed=False)

    logger.info("nightly.propose.demo proposal_id=%s", pid)
    build_demo(source, compressed_path, demo_path, float(duration))
    record.demo_path = demo_path
    record.status = ProposalStatus.PENDING
    record.updated_at = utc_now()
    store.save_proposal(record)
    logger.info(
        "nightly.propose.ready proposal_id=%s saving_bytes=%s demo=%s",
        pid,
        actual_saving,
        demo_path,
    )
    notify_proposal_ready(record, settings=cfg)
    return ProposalBuildResult(proposal=record, health_passed=True)


__all__ = [
    "Compressor",
    "DemoBuilder",
    "HealthChecker",
    "ProposalBuildResult",
    "build_proposal_for_winner",
]
