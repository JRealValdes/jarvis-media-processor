"""Post-mux sync audit: measure grafted audio against the base reference.

This is a gate on the deliverable, not a correction pass. Fine-warp may
already have warped the reconstruct WAV; the muxed tracks can still be
locally early or late. Negative lag means the grafted track is early.
"""

from __future__ import annotations

import json
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from jarvis_media_processor.audio.extract import extract_analysis_wav
from jarvis_media_processor.audio.wavutil import read_pcm16_wav
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.audio_select import resolve_audio_stream_index
from jarvis_media_processor.media.errors import AudioStreamSelectError
from jarvis_media_processor.media.inspect import inspect_media

AuditStatus = Literal["pass", "fail", "review"]

HOP_S = 0.02
WIN_S = 8.0
SEARCH_S = 2.5
STEP_S = 4.0
MIN_SCORE = 0.35
MIN_PROMINENCE = 0.06
PEAK_DEADZONE_S = 0.18
MIN_WINDOW_STD = 0.04
MIN_WINDOW_RMS = 1e-4
START_WINDOW_S = 90.0
EARLY_WINDOW_S = 45.0
TAIL_FRACTION = 0.90
HARD_LAG_S = 0.70
START_HARD_RUN = 2
BODY_HARD_RUN = 3
START_MEDIAN_LAG_S = 0.35
EARLY_MEDIAN_LAG_S = 0.50
START_P90_LAG_S = 0.50
P90_ABS_LAG_S = 0.30
TAIL_MEDIAN_LAG_S = 0.28
TAIL_MIN_TRUSTED = 4
EARLY_MIN_TRUSTED = 2
CLUSTER_LAG_S = 0.32
CLUSTER_MIN = 5
CLUSTER_GAP_S = 90.0
START_MIN_TRUSTED = 2
MIN_TRUSTED = 6
SPIKE_NEIGHBOR_S = 12.0
SPIKE_DELTA_S = 0.40
CONFIRM_GAP_S = 8.0
CONFIRM_LAG_DELTA_S = 0.25


@dataclass(frozen=True)
class SyncProbe:
    """One lag measurement on the output timeline."""

    t: float
    lag: float
    score: float
    trusted: bool
    region: str


@dataclass
class SyncAuditFinding:
    """One pass/fail/review reason."""

    code: str
    severity: Literal["error", "warning"]
    message: str
    t: float | None = None
    lag: float | None = None


@dataclass
class SyncAuditResult:
    """Structured post-mux sync audit."""

    status: AuditStatus
    path: str
    duration_seconds: float
    base_stream: int
    graft_stream: int
    trusted_n: int
    probe_n: int
    start_trusted_n: int
    median_lag: float | None
    start_median_lag: float | None
    max_abs_lag: float | None
    p90_abs_lag: float | None = None
    tail_median_lag: float | None = None
    findings: list[SyncAuditFinding] = field(default_factory=list)
    probes: list[SyncProbe] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return self.status == "pass"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["ok"] = self.ok
        return payload

    def summary_line(self) -> str:
        lag = "n/a" if self.median_lag is None else f"{self.median_lag:+.3f}s"
        start = (
            "n/a"
            if self.start_median_lag is None
            else f"{self.start_median_lag:+.3f}s"
        )
        p90 = "n/a" if self.p90_abs_lag is None else f"{self.p90_abs_lag:.3f}s"
        tail = (
            "n/a"
            if self.tail_median_lag is None
            else f"{self.tail_median_lag:+.3f}s"
        )
        return (
            f"sync audit {self.status}: trusted={self.trusted_n}/{self.probe_n} "
            f"median={lag} start={start} p90={p90} tail={tail} maxabs="
            f"{'n/a' if self.max_abs_lag is None else f'{self.max_abs_lag:.3f}s'}"
        )


def energy_envelope(
    samples: NDArray[np.floating], sample_rate: int, *, hop_s: float = HOP_S
) -> tuple[NDArray[np.float64], float]:
    """RMS energy envelope for lag search."""
    hop = max(1, int(round(hop_s * sample_rate)))
    n = int(samples.size // hop)
    env = np.empty(n, dtype=np.float64)
    for i in range(n):
        sl = np.asarray(samples[i * hop : (i + 1) * hop], dtype=np.float64)
        env[i] = float(np.sqrt(np.mean(sl * sl) + 1e-12))
    return env, hop / float(sample_rate)


def _window_corr(left: NDArray[np.floating], right: NDArray[np.floating]) -> float:
    """Pearson correlation of two equal-length envelope windows."""
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.size < 4 or b.size != a.size:
        return 0.0
    if float(np.mean(a)) < MIN_WINDOW_RMS or float(np.mean(b)) < MIN_WINDOW_RMS:
        return 0.0
    a = a - a.mean()
    b = b - b.mean()
    da = float(np.sqrt(np.dot(a, a)))
    db = float(np.sqrt(np.dot(b, b)))
    if da < MIN_WINDOW_STD or db < MIN_WINDOW_STD:
        return 0.0
    return float(np.dot(a, b) / (da * db))


def best_lag(
    base_env: NDArray[np.floating],
    graft_env: NDArray[np.floating],
    hop: float,
    t: float,
    *,
    win_s: float = WIN_S,
    search_s: float = SEARCH_S,
) -> tuple[float, float]:
    """Return ``(score, lag_seconds)`` at time ``t``. Positive lag = graft late.

    A lag is scored 0 when the window is flat or the peak is not unique.
    """
    i0 = int(round(t / hop))
    win = max(4, int(round(win_s / hop)))
    search = max(1, int(round(search_s / hop)))
    deadzone = max(1, int(round(PEAK_DEADZONE_S / hop)))
    scores: list[tuple[float, int]] = []
    for lag in range(-search, search + 1):
        j0 = i0 + lag
        if i0 < 0 or j0 < 0 or i0 + win > len(base_env) or j0 + win > len(graft_env):
            continue
        score = _window_corr(base_env[i0 : i0 + win], graft_env[j0 : j0 + win])
        scores.append((score, lag))
    if not scores:
        return 0.0, 0.0
    best_score, best_hops = max(scores, key=lambda item: item[0])
    competing = [
        score
        for score, lag in scores
        if abs(lag - best_hops) > deadzone
    ]
    runner_up = max(competing) if competing else 0.0
    if best_score < MIN_SCORE or (best_score - runner_up) < MIN_PROMINENCE:
        return 0.0, 0.0
    return best_score, best_hops * hop


def _region(t: float, duration: float) -> str:
    if t <= START_WINDOW_S:
        return "start"
    if t >= duration * TAIL_FRACTION:
        return "tail"
    return "body"


def measure_sync_probes(
    base: NDArray[np.floating],
    graft: NDArray[np.floating],
    sample_rate: int,
) -> tuple[list[SyncProbe], float]:
    """Probe lag across the overlapping timeline."""
    n = min(int(base.size), int(graft.size))
    duration = float(n / sample_rate) if sample_rate else 0.0
    base_env, hop = energy_envelope(base[:n], sample_rate)
    graft_env, _ = energy_envelope(graft[:n], sample_rate)
    probes: list[SyncProbe] = []
    t = max(WIN_S, 8.0)
    t_max = duration - WIN_S - 1.0
    while t <= t_max:
        score, lag = best_lag(base_env, graft_env, hop, t)
        probes.append(
            SyncProbe(
                t=round(float(t), 2),
                lag=round(float(lag), 3),
                score=round(float(score), 3),
                trusted=score >= MIN_SCORE,
                region=_region(float(t), duration),
            )
        )
        t += STEP_S
    return probes, duration


def consistent_trusted_probes(probes: list[SyncProbe]) -> list[SyncProbe]:
    """Drop isolated lag spikes that disagree with nearby probes."""
    trusted = [p for p in probes if p.trusted]
    kept: list[SyncProbe] = []
    for probe in trusted:
        neighbors = [
            other
            for other in trusted
            if other is not probe and abs(other.t - probe.t) <= SPIKE_NEIGHBOR_S
        ]
        similar = [
            other
            for other in trusted
            if other is not probe
            and abs(other.t - probe.t) <= CONFIRM_GAP_S
            and other.lag * probe.lag > 0
            and abs(other.lag - probe.lag) <= CONFIRM_LAG_DELTA_S
        ]
        if neighbors:
            neighbor_median = float(np.median([other.lag for other in neighbors]))
            if abs(probe.lag - neighbor_median) > SPIKE_DELTA_S and not similar:
                continue
        kept.append(probe)
    return kept


def _cluster_count(probes: list[SyncProbe]) -> tuple[int, SyncProbe | None]:
    outliers = [p for p in probes if abs(p.lag) >= CLUSTER_LAG_S]
    if not outliers:
        return 0, None
    ordered = sorted(outliers, key=lambda p: p.t)
    best = 1
    run = 1
    worst = ordered[0]
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        same_sign = prev.lag * cur.lag > 0
        close = (cur.t - prev.t) <= CLUSTER_GAP_S
        if same_sign and close:
            run += 1
            if run > best:
                best = run
                worst = cur if abs(cur.lag) >= abs(worst.lag) else worst
        else:
            run = 1
            if abs(cur.lag) > abs(worst.lag):
                worst = cur
        if abs(cur.lag) > abs(worst.lag):
            worst = cur
    return best, worst


def _hard_run(
    probes: list[SyncProbe], *, min_run: int
) -> tuple[int, SyncProbe | None]:
    hard = [p for p in probes if abs(p.lag) >= HARD_LAG_S]
    if not hard:
        return 0, None
    ordered = sorted(hard, key=lambda p: p.t)
    best = 1
    run = 1
    worst = ordered[0]
    for prev, cur in zip(ordered, ordered[1:], strict=False):
        same_sign = prev.lag * cur.lag > 0
        close = (cur.t - prev.t) <= CONFIRM_GAP_S
        if same_sign and close:
            run += 1
            if run > best:
                best = run
                worst = cur if abs(cur.lag) >= abs(worst.lag) else worst
        else:
            run = 1
            if abs(cur.lag) > abs(worst.lag):
                worst = cur
        if abs(cur.lag) > abs(worst.lag):
            worst = cur
    if best < min_run:
        return best, worst
    return best, worst


def judge_sync_probes(
    probes: list[SyncProbe],
    *,
    duration: float,
    path: str,
    base_stream: int,
    graft_stream: int,
) -> SyncAuditResult:
    """Turn probes into a pass / fail / review verdict."""
    trusted = consistent_trusted_probes(probes)
    start = [p for p in trusted if p.region == "start"]
    early = [p for p in trusted if p.t <= EARLY_WINDOW_S]
    tail = [p for p in trusted if p.region == "tail"]
    lags = [p.lag for p in trusted]
    start_lags = [p.lag for p in start]
    early_lags = [p.lag for p in early]
    tail_lags = [p.lag for p in tail]
    median = float(np.median(lags)) if lags else None
    start_median = float(np.median(start_lags)) if start_lags else None
    early_median = float(np.median(early_lags)) if early_lags else None
    tail_median = float(np.median(tail_lags)) if tail_lags else None
    max_abs = float(max(abs(x) for x in lags)) if lags else None
    p90 = float(np.percentile([abs(x) for x in lags], 90)) if lags else None
    start_p90 = (
        float(np.percentile([abs(x) for x in start_lags], 90)) if start_lags else None
    )
    findings: list[SyncAuditFinding] = []

    if len(trusted) < MIN_TRUSTED:
        findings.append(
            SyncAuditFinding(
                code="few_trusted_probes",
                severity="warning",
                message=(
                    f"Only {len(trusted)} trusted sync probes "
                    f"(need {MIN_TRUSTED})."
                ),
            )
        )
    if len(start) < START_MIN_TRUSTED:
        findings.append(
            SyncAuditFinding(
                code="start_unmeasured",
                severity="warning",
                message=(
                    f"Start window 0–{START_WINDOW_S:.0f}s has "
                    f"{len(start)} trusted probes (need {START_MIN_TRUSTED})."
                ),
            )
        )
    start_hard_n, start_hard_worst = _hard_run(start, min_run=START_HARD_RUN)
    body_hard_n, body_hard_worst = _hard_run(
        [p for p in trusted if p.region != "start"],
        min_run=BODY_HARD_RUN,
    )
    if start_hard_n >= START_HARD_RUN and start_hard_worst is not None:
        findings.append(
            SyncAuditFinding(
                code="hard_lag",
                severity="error",
                message=(
                    f"Confirmed start residual {start_hard_worst.lag:+.2f}s "
                    f"at t={start_hard_worst.t:.0f}s (limit {HARD_LAG_S:.2f}s)."
                ),
                t=start_hard_worst.t,
                lag=start_hard_worst.lag,
            )
        )
    elif body_hard_n >= BODY_HARD_RUN and body_hard_worst is not None:
        findings.append(
            SyncAuditFinding(
                code="hard_lag",
                severity="error",
                message=(
                    f"Confirmed residual {body_hard_worst.lag:+.2f}s "
                    f"at t={body_hard_worst.t:.0f}s (limit {HARD_LAG_S:.2f}s)."
                ),
                t=body_hard_worst.t,
                lag=body_hard_worst.lag,
            )
        )
    if start_median is not None and abs(start_median) > START_MEDIAN_LAG_S:
        findings.append(
            SyncAuditFinding(
                code="start_lag",
                severity="error",
                message=(
                    f"Start median residual {start_median:+.2f}s "
                    f"(limit {START_MEDIAN_LAG_S:.2f}s)."
                ),
                lag=start_median,
            )
        )
    if (
        len(early) >= EARLY_MIN_TRUSTED
        and early_median is not None
        and abs(early_median) > EARLY_MEDIAN_LAG_S
    ):
        findings.append(
            SyncAuditFinding(
                code="start_lag",
                severity="error",
                message=(
                    f"Early-start median residual {early_median:+.2f}s "
                    f"(limit {EARLY_MEDIAN_LAG_S:.2f}s)."
                ),
                lag=early_median,
            )
        )
    if start_p90 is not None and start_p90 > START_P90_LAG_S:
        findings.append(
            SyncAuditFinding(
                code="start_lag",
                severity="error",
                message=(
                    f"Start p90 residual {start_p90:.2f}s "
                    f"(limit {START_P90_LAG_S:.2f}s)."
                ),
                lag=start_p90,
            )
        )
    if p90 is not None and p90 > P90_ABS_LAG_S:
        findings.append(
            SyncAuditFinding(
                code="p90_lag",
                severity="error",
                message=(
                    f"Trusted p90 residual {p90:.2f}s "
                    f"(limit {P90_ABS_LAG_S:.2f}s)."
                ),
                lag=p90,
            )
        )
    if (
        len(tail) >= TAIL_MIN_TRUSTED
        and tail_median is not None
        and abs(tail_median) > TAIL_MEDIAN_LAG_S
    ):
        findings.append(
            SyncAuditFinding(
                code="tail_lag",
                severity="error",
                message=(
                    f"Tail median residual {tail_median:+.2f}s "
                    f"(limit {TAIL_MEDIAN_LAG_S:.2f}s)."
                ),
                lag=tail_median,
            )
        )
    cluster_n, cluster_worst = _cluster_count(trusted)
    if cluster_n >= CLUSTER_MIN and cluster_worst is not None:
        findings.append(
            SyncAuditFinding(
                code="lag_cluster",
                severity="error",
                message=(
                    f"{cluster_n} trusted probes share a residual "
                    f">={CLUSTER_LAG_S:.2f}s (worst {cluster_worst.lag:+.2f}s "
                    f"at t={cluster_worst.t:.0f}s)."
                ),
                t=cluster_worst.t,
                lag=cluster_worst.lag,
            )
        )

    if any(f.severity == "error" for f in findings):
        status: AuditStatus = "fail"
    elif findings:
        status = "review"
    else:
        status = "pass"

    return SyncAuditResult(
        status=status,
        path=path,
        duration_seconds=round(duration, 3),
        base_stream=base_stream,
        graft_stream=graft_stream,
        trusted_n=len(trusted),
        probe_n=len(probes),
        start_trusted_n=len(start),
        median_lag=None if median is None else round(median, 3),
        start_median_lag=None if start_median is None else round(start_median, 3),
        max_abs_lag=None if max_abs is None else round(max_abs, 3),
        p90_abs_lag=None if p90 is None else round(p90, 3),
        tail_median_lag=None if tail_median is None else round(tail_median, 3),
        findings=findings,
        probes=probes,
    )


def resolve_audit_streams(
    media_path: Path,
    *,
    settings: Settings | None = None,
    base_language: str | None = "eng",
    graft_language: str | None = "spa",
    base_stream: int | None = None,
    graft_stream: int | None = None,
) -> tuple[int, int]:
    """Pick base reference and grafted audio stream indices."""
    info = inspect_media(media_path, settings=settings)
    if len(info.audio_streams) < 2:
        raise ValueError(
            f"Sync audit needs at least two audio streams in {media_path}"
        )
    if base_stream is None:
        try:
            resolved = resolve_audio_stream_index(
                info, language=base_language, stream_index=None
            )
        except AudioStreamSelectError:
            resolved = None
        base_stream = 0 if resolved is None else resolved
    if graft_stream is None:
        try:
            resolved = resolve_audio_stream_index(
                info, language=graft_language, stream_index=None
            )
        except AudioStreamSelectError:
            resolved = None
        if resolved is None or resolved == base_stream:
            graft_stream = len(info.audio_streams) - 1
            if graft_stream == base_stream:
                graft_stream = 0 if base_stream != 0 else 1
        else:
            graft_stream = resolved
    if base_stream == graft_stream:
        raise ValueError("Base and graft audio streams must be different")
    return int(base_stream), int(graft_stream)


def audit_grafted_media(
    media_path: Path | str,
    *,
    settings: Settings | None = None,
    base_language: str | None = "eng",
    graft_language: str | None = "spa",
    base_stream: int | None = None,
    graft_stream: int | None = None,
    work_dir: Path | None = None,
) -> SyncAuditResult:
    """Extract output tracks and audit grafted-vs-base residual lag."""
    cfg = settings or get_settings()
    path = Path(media_path)
    base_idx, graft_idx = resolve_audit_streams(
        path,
        settings=cfg,
        base_language=base_language,
        graft_language=graft_language,
        base_stream=base_stream,
        graft_stream=graft_stream,
    )
    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="jmp-sync-audit-")
        if work_dir is None
        else None
    )
    root = Path(work_dir) if work_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]
    root.mkdir(parents=True, exist_ok=True)
    try:
        base_wav = root / "base_ref.wav"
        graft_wav = root / "graft.wav"
        extract_analysis_wav(
            path, base_wav, settings=cfg, audio_stream_index=base_idx
        )
        extract_analysis_wav(
            path, graft_wav, settings=cfg, audio_stream_index=graft_idx
        )
        base, sr = read_pcm16_wav(base_wav)
        graft, _ = read_pcm16_wav(graft_wav)
        probes, duration = measure_sync_probes(base, graft, sr)
        return judge_sync_probes(
            probes,
            duration=duration,
            path=str(path),
            base_stream=base_idx,
            graft_stream=graft_idx,
        )
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()


def write_sync_audit(result: SyncAuditResult, dest: Path) -> Path:
    """Write ``sync_audit.json``."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(result.to_dict(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return dest
