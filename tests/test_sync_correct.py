"""Unit tests for post-mux residual correction."""

from __future__ import annotations

import numpy as np

from jarvis_media_processor.report.sync_audit import (
    SyncProbe,
    judge_sync_probes,
    measure_sync_probes,
)
from jarvis_media_processor.report.sync_correct import (
    residual_correctable,
    warp_graft_samples,
)
from tests.test_sync_audit import _burst_signal, _shift


def _probe(t: float, lag: float, region: str = "body") -> SyncProbe:
    return SyncProbe(t=t, lag=lag, score=0.8, trusted=True, region=region)


def test_late_residual_is_correctable_and_warp_realigns() -> None:
    sr = 8000
    base = _burst_signal(120.0, sr)
    graft = _shift(base, sr, 0.80)
    probes, duration = measure_sync_probes(base, graft, sr)
    before = judge_sync_probes(
        probes,
        duration=duration,
        path="late.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert before.status == "fail"
    assert residual_correctable(before).ok
    warped = warp_graft_samples(graft, sr, before.probes)
    after_probes, after_duration = measure_sync_probes(base, warped, sr)
    after = judge_sync_probes(
        after_probes,
        duration=after_duration,
        path="late-corrected.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert after.status == "pass"
    assert after.median_lag is not None
    assert abs(after.median_lag) <= 0.08


def test_early_start_residual_is_correctable() -> None:
    sr = 8000
    base = _burst_signal(120.0, sr)
    graft = base.copy()
    start_n = int(90.0 * sr)
    graft[:start_n] = _shift(base[:start_n], sr, -1.20)
    probes, duration = measure_sync_probes(base, graft, sr)
    before = judge_sync_probes(
        probes,
        duration=duration,
        path="start-early.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert before.status == "fail"
    assert residual_correctable(before).ok
    warped = warp_graft_samples(graft, sr, before.probes)
    after_probes, after_duration = measure_sync_probes(base, np.asarray(warped), sr)
    after = judge_sync_probes(
        after_probes,
        duration=after_duration,
        path="start-corrected.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert after.status == "pass"


def test_chaotic_lag_jumps_are_refused() -> None:
    probes = [
        _probe(8.0 + 4.0 * i, 0.0, "start" if (8.0 + 4.0 * i) <= 90 else "body")
        for i in range(30)
    ]
    probes[8] = _probe(40.0, -2.20)
    probes[9] = _probe(44.0, 2.20)
    probes[10] = _probe(48.0, -2.10)
    probes[11] = _probe(52.0, 2.10)
    result = judge_sync_probes(
        probes,
        duration=140.0,
        path="chaos.mkv",
        base_stream=0,
        graft_stream=1,
    )
    decision = residual_correctable(result)
    assert result.status == "fail"
    assert decision.ok is False
    assert "jump" in decision.reason or "edge" in decision.reason


def test_sparse_trusted_coverage_is_refused() -> None:
    probes = [
        SyncProbe(
            t=8.0 + 4.0 * i,
                lag=-2.2 if i < 6 else 0.0,
            score=0.8 if i < 6 else 0.1,
            trusted=i < 6,
            region="start" if i < 20 else "body",
        )
        for i in range(40)
    ]
    result = judge_sync_probes(
        probes,
        duration=180.0,
        path="sparse.mkv",
        base_stream=0,
        graft_stream=1,
    )
    decision = residual_correctable(result)
    assert result.status in {"fail", "review"}
    assert decision.ok is False


def test_pass_audit_is_not_corrected() -> None:
    probes = [_probe(8.0 + 4.0 * i, 0.02, "start" if i < 20 else "body") for i in range(30)]
    result = judge_sync_probes(
        probes,
        duration=140.0,
        path="ok.mkv",
        base_stream=0,
        graft_stream=1,
    )
    assert result.status == "pass"
    assert residual_correctable(result).ok is False
