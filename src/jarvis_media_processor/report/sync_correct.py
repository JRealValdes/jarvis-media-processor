"""Post-mux residual correction from sync-audit lag probes.

When the audit fails on a smooth residual, warp the grafted track with
``out[t] = graft[t + L(t)]`` and remux. Chaotic or saturated lag fields are
refused so a broken map is not smeared.
"""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from jarvis_media_processor.audio.wavutil import read_pcm16_wav, write_pcm16_wav
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.output.mux import replace_audio_stream_mkv
from jarvis_media_processor.reconstruct.extract import extract_donor_wav
from jarvis_media_processor.reconstruct.fine_warp import (
    _release_warp_buffer,
    apply_lag_knots,
)
from jarvis_media_processor.report.sync_audit import (
    MIN_TRUSTED,
    SEARCH_S,
    SyncAuditResult,
    SyncProbe,
    audit_grafted_media,
    consistent_trusted_probes,
    write_sync_audit,
)

JUMP_REFUSE_S = 1.0
JUMP_WINDOW_S = 12.0
JUMP_REFUSE_COUNT = 3
EDGE_LAG_S = SEARCH_S - 0.10
EDGE_FRAC_REFUSE = 0.25
MIN_TRUST_FRAC = 0.20


@dataclass(frozen=True)
class Correctability:
    """Whether a failed audit residual may be warped."""

    ok: bool
    reason: str


@dataclass
class SyncCorrectResult:
    """Outcome of one post-mux residual correction attempt."""

    applied: bool
    reason: str
    audit: SyncAuditResult
    output_path: Path
    before: SyncAuditResult | None = None


def residual_correctable(result: SyncAuditResult) -> Correctability:
    """Return whether audit lags look like a residual, not a broken map."""
    if result.status != "fail":
        return Correctability(False, f"audit status is {result.status}")
    trusted = consistent_trusted_probes(result.probes)
    if len(trusted) < MIN_TRUSTED:
        return Correctability(
            False,
            f"only {len(trusted)} trusted probes (need {MIN_TRUSTED})",
        )
    if result.probe_n > 0 and (len(trusted) / result.probe_n) < MIN_TRUST_FRAC:
        return Correctability(
            False,
            f"trusted coverage {len(trusted)}/{result.probe_n} "
            f"below {MIN_TRUST_FRAC:.0%}",
        )
    edge_n = sum(1 for p in trusted if abs(p.lag) >= EDGE_LAG_S)
    if edge_n / len(trusted) >= EDGE_FRAC_REFUSE:
        return Correctability(
            False,
            f"{edge_n}/{len(trusted)} trusted probes sit on the ±{SEARCH_S:.1f}s search edge",
        )
    ordered = sorted(trusted, key=lambda p: p.t)
    jumps = 0
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        if (cur.t - prev.t) <= JUMP_WINDOW_S and abs(cur.lag - prev.lag) >= JUMP_REFUSE_S:
            jumps += 1
    if jumps >= JUMP_REFUSE_COUNT:
        return Correctability(
            False,
            f"{jumps} lag jumps ≥{JUMP_REFUSE_S:.1f}s within {JUMP_WINDOW_S:.0f}s",
        )
    return Correctability(True, "smooth residual lag field")


def lag_knots_from_probes(
    probes: list[SyncProbe],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Build interpolation knots from continuity-filtered trusted probes."""
    trusted = consistent_trusted_probes(probes)
    if not trusted:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
    ordered = sorted(trusted, key=lambda p: p.t)
    times = np.asarray([p.t for p in ordered], dtype=np.float64)
    lags = np.asarray([p.lag for p in ordered], dtype=np.float64)
    return times, lags


def warp_graft_samples(
    samples: NDArray[np.floating],
    sample_rate: int,
    probes: list[SyncProbe],
) -> NDArray[np.floating]:
    """Apply the audit lag field to grafted PCM samples."""
    times, lags = lag_knots_from_probes(probes)
    warped = apply_lag_knots(samples, sample_rate, times, lags)
    out = np.array(warped, copy=True)
    _release_warp_buffer(warped if isinstance(warped, np.ndarray) else None)
    return out


def correct_grafted_media(
    media_path: Path | str,
    *,
    settings: Settings | None = None,
    base_language: str | None = "eng",
    graft_language: str | None = "spa",
    base_stream: int | None = None,
    graft_stream: int | None = None,
    work_dir: Path | None = None,
    output_path: Path | str | None = None,
    audit: SyncAuditResult | None = None,
) -> SyncCorrectResult:
    """Audit, and if the residual is correctable, warp + remux + re-audit."""
    cfg = settings or get_settings()
    path = Path(media_path)
    dest = Path(output_path) if output_path is not None else path
    root = Path(work_dir) if work_dir is not None else dest.parent / f".{dest.stem}-sync-correct"
    root.mkdir(parents=True, exist_ok=True)

    before = audit or audit_grafted_media(
        path,
        settings=cfg,
        base_language=base_language,
        graft_language=graft_language,
        base_stream=base_stream,
        graft_stream=graft_stream,
        work_dir=root / "before",
    )
    write_sync_audit(before, root / "sync_audit_before.json")
    decision = residual_correctable(before)
    if not decision.ok:
        return SyncCorrectResult(
            applied=False,
            reason=decision.reason,
            audit=before,
            output_path=path,
            before=before,
        )

    graft_wav = root / "graft.wav"
    extract_donor_wav(
        path,
        graft_wav,
        settings=cfg,
        audio_stream_index=before.graft_stream,
    )
    samples, sr = read_pcm16_wav(graft_wav, mix_to_mono=False)
    warped = warp_graft_samples(samples, sr, before.probes)
    warped_wav = root / "graft_corrected.wav"
    write_pcm16_wav(warped_wav, warped, sample_rate=sr)

    tmp_out = root / "corrected.mkv"
    replace_audio_stream_mkv(
        path,
        warped_wav,
        tmp_out,
        audio_stream_index=before.graft_stream,
        settings=cfg,
        language=graft_language,
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    _replace_file(tmp_out, dest)

    after = audit_grafted_media(
        dest,
        settings=cfg,
        base_language=base_language,
        graft_language=graft_language,
        base_stream=base_stream,
        graft_stream=graft_stream,
        work_dir=root / "after",
    )
    write_sync_audit(after, root / "sync_audit.json")
    return SyncCorrectResult(
        applied=True,
        reason=decision.reason,
        audit=after,
        output_path=dest,
        before=before,
    )


def _replace_file(src: Path, dest: Path) -> None:
    """Move ``src`` onto ``dest``, including Windows overwrite of an existing file."""
    src = Path(src)
    dest = Path(dest)
    if src.resolve() == dest.resolve():
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    swap = dest.with_name(dest.name + ".sync-correct.tmp")
    if swap.exists():
        swap.unlink()
    src.replace(swap)
    if dest.exists():
        dest.unlink()
    shutil.move(str(swap), str(dest))
