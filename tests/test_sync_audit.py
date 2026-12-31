"""Unit tests for post-mux grafted-vs-base sync audit."""

from __future__ import annotations

import numpy as np

from jarvis_media_processor.report.sync_audit import (
    SyncProbe,
    judge_sync_probes,
    measure_sync_probes,
)


def _burst_signal(duration_s: float, sr: int = 8000, seed: int = 0) -> np.ndarray:
    """Aperiodic energy bursts so lag 0 is the unique correlation peak."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * sr)
    samples = rng.normal(0.0, 0.02, size=n).astype(np.float32)
    t = 0.35
    while t < duration_s - 0.25:
        i = int(t * sr)
        width = int(rng.uniform(0.025, 0.09) * sr)
        amp = float(rng.uniform(0.35, 0.95))
        end = min(n, i + width)
        samples[i:end] += (amp * rng.normal(0.0, 1.0, size=end - i)).astype(np.float32)
        t += float(rng.uniform(0.28, 0.92))
    return samples


def _shift(samples: np.ndarray, sr: int, delay_s: float) -> np.ndarray:
    n = int(round(delay_s * sr))
    out = np.zeros_like(samples)
    if n == 0:
        return samples.copy()
    if n > 0:
        out[n:] = samples[:-n]
    else:
        out[:n] = samples[-n:]
    return out


def test_aligned_bursts_pass() -> None:
    sr = 8000
    base = _burst_signal(120.0, sr)
    probes, duration = measure_sync_probes(base, base.copy(), sr)
    result = judge_sync_probes(
        probes,
        duration=duration,
        path="aligned.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert result.status == "pass"
    assert result.trusted_n >= 6
    assert result.max_abs_lag is not None
    assert result.max_abs_lag <= 0.08


def test_global_late_graft_fails() -> None:
    sr = 8000
    base = _burst_signal(120.0, sr)
    graft = _shift(base, sr, 0.80)
    probes, duration = measure_sync_probes(base, graft, sr)
    result = judge_sync_probes(
        probes,
        duration=duration,
        path="late.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert result.status == "fail"
    assert any(f.code in {"hard_lag", "lag_cluster", "start_lag"} for f in result.findings)
    assert result.median_lag is not None
    assert result.median_lag > 0.5


def test_start_early_graft_fails() -> None:
    sr = 8000
    base = _burst_signal(120.0, sr)
    graft = base.copy()
    start_n = int(90.0 * sr)
    graft[:start_n] = _shift(base[:start_n], sr, -1.20)
    probes, duration = measure_sync_probes(base, graft, sr)
    result = judge_sync_probes(
        probes,
        duration=duration,
        path="start-early.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert result.status == "fail"
    assert any(f.code in {"hard_lag", "start_lag", "lag_cluster"} for f in result.findings)


def test_silent_start_needs_review() -> None:
    sr = 8000
    base = _burst_signal(120.0, sr)
    graft = base.copy()
    # Cover the last start-window probes (t=84/88 look 8s ahead).
    base[: int(100.0 * sr)] = 0.0
    graft[: int(100.0 * sr)] = 0.0
    probes, duration = measure_sync_probes(base, graft, sr)
    result = judge_sync_probes(
        probes,
        duration=duration,
        path="silent-start.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert result.status in {"review", "fail"}
    assert any(f.code == "start_unmeasured" for f in result.findings)


def _probe(t: float, lag: float, region: str = "body") -> SyncProbe:
    return SyncProbe(t=t, lag=lag, score=0.8, trusted=True, region=region)


def test_isolated_spike_does_not_fail() -> None:
    probes = [_probe(8.0 + 4.0 * i, 0.02, "start" if i < 20 else "body") for i in range(30)]
    probes[12] = _probe(probes[12].t, -2.10, probes[12].region)
    result = judge_sync_probes(
        probes,
        duration=140.0,
        path="spike.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert result.status == "pass"
    assert result.max_abs_lag is not None
    assert result.max_abs_lag <= 0.08


def test_confirmed_early_start_pair_fails() -> None:
    probes = [
        _probe(8.0 + 4.0 * i, 0.0, "start" if (8.0 + 4.0 * i) <= 90 else "body")
        for i in range(30)
    ]
    probes[3] = _probe(20.0, -1.94, "start")
    probes[4] = _probe(24.0, -1.94, "start")
    result = judge_sync_probes(
        probes,
        duration=140.0,
        path="early.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert result.status == "fail"
    assert any(f.code in {"hard_lag", "start_lag"} for f in result.findings)


def test_sustained_tail_delay_fails() -> None:
    probes = [
        _probe(8.0 + 4.0 * i, 0.04, "start" if (8.0 + 4.0 * i) <= 90 else "body")
        for i in range(28)
    ]
    for t in (116.0, 120.0, 124.0, 128.0, 132.0):
        probes.append(_probe(t, 0.40, "tail"))
    result = judge_sync_probes(
        probes,
        duration=140.0,
        path="tail.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert result.status == "fail"
    assert any(f.code in {"tail_lag", "lag_cluster", "p90_lag"} for f in result.findings)
