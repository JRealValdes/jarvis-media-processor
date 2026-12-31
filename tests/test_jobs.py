"""Tests for standalone job store, cancel, and pipeline orchestration."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock

import pytest

from jarvis_media_processor.jobs.models import JobParams, JobState
from jarvis_media_processor.jobs.pipeline import (
    JobCancelled,
    cli_fine_warp_request,
    default_idempotency_key,
    resolve_job_fine_warp,
    run_graft_pipeline,
)
from jarvis_media_processor.jobs.store import JobStore, JobStoreError
from jarvis_media_processor.report.sync_audit import SyncAuditResult
from jarvis_media_processor.report.sync_correct import SyncCorrectResult


def _pass_audit(*_a: object, **_k: object) -> SyncAuditResult:
    return SyncAuditResult(
        status="pass",
        path="out.mkv",
        duration_seconds=12.5,
        base_stream=0,
        graft_stream=1,
        trusted_n=8,
        probe_n=10,
        start_trusted_n=3,
        median_lag=0.0,
        start_median_lag=0.0,
        max_abs_lag=0.04,
    )


def _skip_correct(*_a: object, **kwargs: object) -> SyncCorrectResult:
    audit = kwargs.get("audit")
    if not isinstance(audit, SyncAuditResult):
        audit = _pass_audit()
    return SyncCorrectResult(
        applied=False,
        reason="test skip correction",
        audit=audit,
        output_path=Path("out.mkv"),
        before=audit,
    )


def _params(tmp: Path, *, key: str | None = "k1") -> JobParams:
    return JobParams(
        base_path=tmp / "base.mkv",
        donor_path=tmp / "donor.mkv",
        output_path=tmp / "out.mkv",
        idempotency_key=key,
    )


def test_store_create_save_load_roundtrip(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    (tmp_path / "base.mkv").write_bytes(b"x")
    (tmp_path / "donor.mkv").write_bytes(b"y")
    record = store.create(_params(tmp_path))
    assert record.state == JobState.PENDING
    assert record.workspace is not None
    assert record.workspace.is_dir()

    loaded = store.load(record.id)
    assert loaded.id == record.id
    assert loaded.params.output_path == tmp_path / "out.mkv"


def test_idempotency_returns_same_nonterminal_job(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    (tmp_path / "base.mkv").write_bytes(b"x")
    (tmp_path / "donor.mkv").write_bytes(b"y")
    first = store.create(_params(tmp_path, key="same"))
    second = store.create(_params(tmp_path, key="same"))
    assert first.id == second.id


def test_idempotency_allows_retry_after_failure(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    (tmp_path / "base.mkv").write_bytes(b"x")
    (tmp_path / "donor.mkv").write_bytes(b"y")
    first = store.create(_params(tmp_path, key="retry"))
    first.state = JobState.FAILED
    store.save(first)
    second = store.create(_params(tmp_path, key="retry"))
    assert second.id != first.id
    assert second.state == JobState.PENDING


def test_cancel_pending_is_immediate(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    (tmp_path / "base.mkv").write_bytes(b"x")
    (tmp_path / "donor.mkv").write_bytes(b"y")
    record = store.create(_params(tmp_path))
    cancelled = store.request_cancel(record.id)
    assert cancelled.state == JobState.CANCELLED
    assert cancelled.is_terminal()


def test_cancel_running_sets_flag(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    (tmp_path / "base.mkv").write_bytes(b"x")
    (tmp_path / "donor.mkv").write_bytes(b"y")
    record = store.create(_params(tmp_path))
    record.state = JobState.RUNNING
    store.save(record)
    store.request_cancel(record.id)
    assert store.is_cancel_requested(record.id)
    loaded = store.load(record.id)
    assert loaded.state == JobState.RUNNING


def test_load_missing_raises(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "jobs")
    with pytest.raises(JobStoreError, match="not found"):
        store.load("00000000-0000-0000-0000-000000000001")


def test_default_idempotency_key_stable(tmp_path: Path) -> None:
    a = tmp_path / "a.mkv"
    b = tmp_path / "b.mkv"
    o = tmp_path / "o.mkv"
    k1 = default_idempotency_key(a, b, o, use_video=True, fine_warp=True)
    k2 = default_idempotency_key(a, b, o, use_video=True, fine_warp=True)
    k3 = default_idempotency_key(a, b, o, use_video=False, fine_warp=True)
    k4 = default_idempotency_key(
        a, b, o, use_video=True, fine_warp=True, optimize_after_mux=False
    )
    k5 = default_idempotency_key(
        a,
        b,
        o,
        use_video=True,
        fine_warp=True,
        base_audio_language="eng",
        donor_match_language="eng",
        donor_audio_language="spa",
    )
    k6 = default_idempotency_key(
        a, b, o, use_video=True, fine_warp=True, force_head_tail_lock=True
    )
    k7 = default_idempotency_key(
        a,
        b,
        o,
        use_video=True,
        fine_warp=True,
        head_lock_base=300.0,
        head_lock_donor=384.0,
        tail_lock_base=5300.0,
        tail_lock_donor=5381.0,
        lock_by_shot_cut=True,
    )
    k8 = default_idempotency_key(
        a, b, o, use_video=True, fine_warp=True, auto_linear_lock=True
    )
    assert k1 == k2
    assert k1 != k3
    assert k1 != k4
    assert k1 != k5
    assert k1 != k6
    assert k1 != k7
    assert k1 != k8
    k_auto = default_idempotency_key(a, b, o, use_video=True, fine_warp=None)
    k_skip = default_idempotency_key(a, b, o, use_video=True, fine_warp=False)
    assert k_auto != k1
    assert k_auto != k_skip


def test_cli_fine_warp_request_maps_flags() -> None:
    assert cli_fine_warp_request(skip_fine_warp=False, force_fine_warp=False) is None
    assert cli_fine_warp_request(skip_fine_warp=True, force_fine_warp=False) is False
    assert cli_fine_warp_request(skip_fine_warp=False, force_fine_warp=True) is True
    with pytest.raises(ValueError, match="only one"):
        cli_fine_warp_request(skip_fine_warp=True, force_fine_warp=True)


def test_resolve_job_fine_warp_auto_runs_head_tail(tmp_path: Path) -> None:
    dense = tmp_path / "dense.json"
    dense.write_text("{}", encoding="utf-8")
    lock = tmp_path / "lock.json"
    lock.write_text('{"evidence": {"head_tail_lock": 1}}', encoding="utf-8")

    assert resolve_job_fine_warp(None, dense)[0] is True
    assert resolve_job_fine_warp(None, lock) == (
        True,
        "fine_warp enabled by default",
    )
    assert resolve_job_fine_warp(True, lock)[0] is True
    assert resolve_job_fine_warp(False, dense)[0] is False


def test_pipeline_cancel_between_stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs")
    base = tmp_path / "base.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    base.write_bytes(b"base")
    donor.write_bytes(b"donor")

    record = store.create(
        JobParams(
            base_path=base,
            donor_path=donor,
            output_path=out,
            fine_warp=False,
            idempotency_key=None,
        )
    )

    inspect = MagicMock()
    inspect.duration_seconds = 10.0
    inspect.audio_streams = []
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.inspect_media",
        lambda *a, **k: inspect,
    )

    def _align_then_cancel(*_a: object, **_k: object) -> object:
        store.cancel_flag_path(record.id).write_text("x", encoding="utf-8")
        raise AssertionError("align should not finish after cancel flag in this test")

    # Cancel after inspect, before align check
    calls = {"n": 0}

    def fake_check(store_: JobStore, job_id: str) -> None:
        calls["n"] += 1
        if calls["n"] >= 2:
            raise JobCancelled("Cancel requested")
        if store_.is_cancel_requested(job_id):
            raise JobCancelled("Cancel requested")

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline._check_cancel",
        fake_check,
    )
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.detect_alignment",
        _align_then_cancel,
    )

    result = run_graft_pipeline(record, store, cleanup_workspace_on_success=False)
    assert result.state == JobState.CANCELLED
    assert result.finished_at is not None


def test_pipeline_success_with_mocks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = JobStore(tmp_path / "jobs")
    base = tmp_path / "base.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    base.write_bytes(b"base")
    donor.write_bytes(b"donor")

    record = store.create(
        JobParams(
            base_path=base,
            donor_path=donor,
            output_path=out,
            fine_warp=True,
            idempotency_key=None,
        )
    )

    inspect = MagicMock()
    inspect.duration_seconds = 12.5
    inspect.audio_streams = []
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.inspect_media",
        lambda *a, **k: inspect,
    )

    alignment = MagicMock()
    alignment.model_dump_json.return_value = "{}"
    align_kwargs: dict[str, object] = {}

    def fake_align(*_a: object, **kwargs: object) -> object:
        align_kwargs.update(kwargs)
        return alignment

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.detect_alignment",
        fake_align,
    )

    recon_wav = tmp_path / "jobs" / record.id / "workspace" / "reconstruct" / "donor_on_base.wav"
    recon_wav.parent.mkdir(parents=True, exist_ok=True)
    recon_wav.write_bytes(b"wav")
    recon = MagicMock()
    recon.output_wav = recon_wav
    recon_kwargs: dict[str, object] = {}

    def fake_recon(*_a: object, **kwargs: object) -> object:
        recon_kwargs.update(kwargs)
        return recon

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.reconstruct_donor_audio",
        fake_recon,
    )

    fine_wav = tmp_path / "jobs" / record.id / "workspace" / "fine-warp" / "donor_on_base_fine.wav"
    fine_wav.parent.mkdir(parents=True, exist_ok=True)
    fine_wav.write_bytes(b"fine")
    fine = MagicMock()
    fine.output_wav = fine_wav
    fine.plan_json = fine_wav.with_name("fine_warp_plan.json")
    fine.plan_json.write_text("{}", encoding="utf-8")
    fine_kwargs: dict[str, object] = {}

    def fake_fine(*_a: object, **kwargs: object) -> object:
        fine_kwargs.update(kwargs)
        return fine

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.fine_warp_reconstructed_audio",
        fake_fine,
    )

    def fake_mux(*_a: object, **_k: object) -> Path:
        out.write_bytes(b"mkv")
        return out

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.mux_mkv",
        fake_mux,
    )
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.audit_grafted_media",
        _pass_audit,
    )
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.correct_grafted_media",
        _skip_correct,
    )

    result = run_graft_pipeline(record, store)
    assert result.state == JobState.SUCCEEDED
    assert result.artifacts["output_mkv"] == out
    assert result.artifacts["fine_warped_wav"] == fine_wav
    assert "sync_audit" in result.artifacts
    assert out.is_file()
    assert any("optimize_decision:" in n for n in result.notes)
    assert align_kwargs.get("base_audio_stream_index") is None
    assert align_kwargs.get("donor_match_stream_index") is None
    assert align_kwargs.get("same_language_audio") is False
    assert recon_kwargs.get("audio_stream_index") is None
    assert fine_kwargs.get("base_audio_stream_index") is None
    reloaded = store.load(record.id)
    assert reloaded.state == JobState.SUCCEEDED
    assert reloaded.progress.stage == "done"
    assert reloaded.progress.steps
    sidecar = store.job_dir(record.id) / "progress.json"
    assert sidecar.is_file()
    assert "align" in sidecar.read_text(encoding="utf-8")


def test_pipeline_wires_match_vs_graft_audio_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jarvis_media_processor.media.models import FormatInfo, MediaInfo, StreamInfo, StreamKind

    store = JobStore(tmp_path / "jobs")
    base = tmp_path / "base.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    base.write_bytes(b"base")
    donor.write_bytes(b"donor")

    record = store.create(
        JobParams(
            base_path=base,
            donor_path=donor,
            output_path=out,
            fine_warp=True,
            base_audio_language="eng",
            donor_match_language="eng",
            donor_audio_language="spa",
            idempotency_key=None,
        )
    )

    def _media(path: Path, langs: tuple[str, ...]) -> MediaInfo:
        audios = [
            StreamInfo(index=i + 1, kind=StreamKind.AUDIO, language=lang)
            for i, lang in enumerate(langs)
        ]
        return MediaInfo(
            path=path,
            format=FormatInfo(duration_seconds=12.5),
            streams=audios,
            audio_streams=audios,
        )

    def fake_inspect(path: Path | str, **_k: object) -> MediaInfo:
        p = Path(path)
        if p == base:
            return _media(p, ("ita", "eng"))
        return _media(p, ("spa", "eng"))

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.inspect_media",
        fake_inspect,
    )

    align_kwargs: dict[str, object] = {}
    alignment = MagicMock()
    alignment.model_dump_json.return_value = "{}"

    def fake_align(*_a: object, **kwargs: object) -> object:
        align_kwargs.update(kwargs)
        return alignment

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.detect_alignment",
        fake_align,
    )

    recon_kwargs: dict[str, object] = {}
    recon_wav = tmp_path / "jobs" / record.id / "workspace" / "reconstruct" / "donor_on_base.wav"
    recon_wav.parent.mkdir(parents=True, exist_ok=True)
    recon_wav.write_bytes(b"wav")
    recon = MagicMock()
    recon.output_wav = recon_wav

    def fake_recon(*_a: object, **kwargs: object) -> object:
        recon_kwargs.update(kwargs)
        return recon

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.reconstruct_donor_audio",
        fake_recon,
    )

    fine_kwargs: dict[str, object] = {}
    fine_wav = tmp_path / "jobs" / record.id / "workspace" / "fine-warp" / "fine.wav"
    fine_wav.parent.mkdir(parents=True, exist_ok=True)
    fine_wav.write_bytes(b"fine")
    fine = MagicMock()
    fine.output_wav = fine_wav
    fine.plan_json = None

    def fake_fine(*_a: object, **kwargs: object) -> object:
        fine_kwargs.update(kwargs)
        return fine

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.fine_warp_reconstructed_audio",
        fake_fine,
    )

    def fake_mux(*_a: object, **_k: object) -> Path:
        out.write_bytes(b"mkv")
        return out

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.mux_mkv",
        fake_mux,
    )
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.audit_grafted_media",
        _pass_audit,
    )
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.correct_grafted_media",
        _skip_correct,
    )

    result = run_graft_pipeline(record, store)
    assert result.state == JobState.SUCCEEDED
    assert align_kwargs["base_audio_stream_index"] == 1
    assert align_kwargs["donor_match_stream_index"] == 1
    assert align_kwargs["same_language_audio"] is True
    assert recon_kwargs["audio_stream_index"] == 0  # spa graft
    assert recon_kwargs["base_audio_stream_index"] == 1
    assert fine_kwargs["base_audio_stream_index"] == 1
    assert any("same_language_audio=True" in n for n in result.notes)


def test_pipeline_optimize_after_mux_when_policy_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from jarvis_media_processor.config import Settings
    from jarvis_media_processor.output.optimize import OptimizeDecision

    store = JobStore(tmp_path / "jobs")
    base = tmp_path / "base.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    base.write_bytes(b"base")
    donor.write_bytes(b"donor")

    record = store.create(
        JobParams(
            base_path=base,
            donor_path=donor,
            output_path=out,
            fine_warp=False,
            optimize_after_mux=True,
            idempotency_key=None,
        )
    )

    inspect = MagicMock()
    inspect.duration_seconds = 12.5
    inspect.audio_streams = []
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.inspect_media",
        lambda *a, **k: inspect,
    )
    alignment = MagicMock()
    alignment.model_dump_json.return_value = "{}"
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.detect_alignment",
        lambda *a, **k: alignment,
    )
    recon_wav = tmp_path / "jobs" / record.id / "workspace" / "reconstruct" / "d.wav"
    recon_wav.parent.mkdir(parents=True, exist_ok=True)
    recon_wav.write_bytes(b"wav")
    recon = MagicMock()
    recon.output_wav = recon_wav
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.reconstruct_donor_audio",
        lambda *a, **k: recon,
    )

    def fake_mux(*_a: object, **_k: object) -> Path:
        out.write_bytes(b"muxed-large")
        return out

    monkeypatch.setattr("jarvis_media_processor.jobs.pipeline.mux_mkv", fake_mux)
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.audit_grafted_media",
        _pass_audit,
    )
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.correct_grafted_media",
        _skip_correct,
    )
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.should_optimize_output",
        lambda *_a, **_k: OptimizeDecision(True, "test force optimize"),
    )

    def fake_optimize(source: Path, dest: Path, **_k: object) -> Path:
        Path(dest).write_bytes(b"optimized")
        return Path(dest)

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.optimize_mkv",
        fake_optimize,
    )

    settings = Settings(
        _env_file=None,
        jobs_optimize_after_mux=True,
        jobs_optimize_profile="archive",
        optimize_size_threshold_bytes=1,
    )
    result = run_graft_pipeline(record, store, settings=settings)
    assert result.state == JobState.SUCCEEDED
    assert out.read_bytes() == b"optimized"
    assert any("optimize applied" in n for n in result.notes)


def _mock_pipeline_io(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    record_id: str,
    *,
    alignment_json: str,
) -> tuple[Path, MagicMock, dict[str, Path]]:
    inspect = MagicMock()
    inspect.duration_seconds = 12.5
    inspect.audio_streams = []
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.inspect_media",
        lambda *a, **k: inspect,
    )
    alignment = MagicMock()
    alignment.model_dump_json.return_value = alignment_json
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.detect_alignment",
        lambda *a, **k: alignment,
    )
    recon_wav = (
        tmp_path / "jobs" / record_id / "workspace" / "reconstruct" / "donor_on_base.wav"
    )
    recon_wav.parent.mkdir(parents=True, exist_ok=True)
    recon_wav.write_bytes(b"wav")
    recon = MagicMock()
    recon.output_wav = recon_wav
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.reconstruct_donor_audio",
        lambda *a, **k: recon,
    )
    fine_wav = recon_wav.with_name("donor_on_base_fine.wav")
    fine = MagicMock()
    fine.output_wav = fine_wav
    fine.plan_json = None
    warp = MagicMock(return_value=fine)
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.fine_warp_reconstructed_audio",
        warp,
    )
    muxed: dict[str, Path] = {}

    def fake_mux(
        _base: Path,
        donor_audio: Path,
        output_path: Path,
        **_k: object,
    ) -> Path:
        muxed["audio"] = Path(donor_audio)
        Path(output_path).write_bytes(b"mkv")
        return Path(output_path)

    monkeypatch.setattr("jarvis_media_processor.jobs.pipeline.mux_mkv", fake_mux)
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.audit_grafted_media",
        _pass_audit,
    )
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.correct_grafted_media",
        _skip_correct,
    )
    return recon_wav, warp, muxed


def test_pipeline_auto_runs_fine_warp_after_head_tail_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs")
    base = tmp_path / "base.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    base.write_bytes(b"base")
    donor.write_bytes(b"donor")
    record = store.create(
        JobParams(
            base_path=base,
            donor_path=donor,
            output_path=out,
            idempotency_key=None,
        )
    )
    recon_wav, warp, muxed = _mock_pipeline_io(
        tmp_path,
        monkeypatch,
        record.id,
        alignment_json='{"evidence": {"head_tail_lock": 1}}',
    )

    result = run_graft_pipeline(record, store)
    assert result.state == JobState.SUCCEEDED
    warp.assert_called_once()
    assert "fine_warped_wav" in result.artifacts
    assert muxed["audio"] == result.artifacts["fine_warped_wav"]


def test_pipeline_auto_runs_fine_warp_on_dense_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs")
    base = tmp_path / "base.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    base.write_bytes(b"base")
    donor.write_bytes(b"donor")
    record = store.create(
        JobParams(
            base_path=base,
            donor_path=donor,
            output_path=out,
            idempotency_key=None,
        )
    )
    _recon_wav, warp, muxed = _mock_pipeline_io(
        tmp_path,
        monkeypatch,
        record.id,
        alignment_json="{}",
    )

    result = run_graft_pipeline(record, store)
    assert result.state == JobState.SUCCEEDED
    warp.assert_called_once()
    assert "fine_warped_wav" in result.artifacts
    assert muxed["audio"] == result.artifacts["fine_warped_wav"]


def test_pipeline_force_fine_warp_after_head_tail_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs")
    base = tmp_path / "base.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    base.write_bytes(b"base")
    donor.write_bytes(b"donor")
    record = store.create(
        JobParams(
            base_path=base,
            donor_path=donor,
            output_path=out,
            fine_warp=True,
            idempotency_key=None,
        )
    )
    _recon_wav, warp, _muxed = _mock_pipeline_io(
        tmp_path,
        monkeypatch,
        record.id,
        alignment_json='{"evidence": {"head_tail_lock": 1}}',
    )

    result = run_graft_pipeline(record, store)
    assert result.state == JobState.SUCCEEDED
    warp.assert_called_once()
    assert "fine_warped_wav" in result.artifacts


def test_pipeline_fails_when_sync_audit_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs")
    base = tmp_path / "base.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    base.write_bytes(b"base")
    donor.write_bytes(b"donor")
    record = store.create(
        JobParams(
            base_path=base,
            donor_path=donor,
            output_path=out,
            fine_warp=False,
            idempotency_key=None,
        )
    )
    _mock_pipeline_io(
        tmp_path,
        monkeypatch,
        record.id,
        alignment_json="{}",
    )

    def _fail_audit(*_a: object, **_k: object) -> SyncAuditResult:
        result = _pass_audit()
        result.status = "fail"
        return result

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.audit_grafted_media",
        _fail_audit,
    )
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.correct_grafted_media",
        _skip_correct,
    )
    result = run_graft_pipeline(record, store)
    assert result.state == JobState.FAILED
    assert result.error is not None
    assert result.error.code == "sync_audit_failed"


def test_pipeline_retries_after_correctable_sync_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs")
    base = tmp_path / "base.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    base.write_bytes(b"base")
    donor.write_bytes(b"donor")
    record = store.create(
        JobParams(
            base_path=base,
            donor_path=donor,
            output_path=out,
            fine_warp=False,
            idempotency_key=None,
        )
    )
    _mock_pipeline_io(
        tmp_path,
        monkeypatch,
        record.id,
        alignment_json="{}",
    )

    def _fail_audit(*_a: object, **_k: object) -> SyncAuditResult:
        result = _pass_audit()
        result.status = "fail"
        return result

    def _apply_correct(*_a: object, **_k: object) -> SyncCorrectResult:
        return SyncCorrectResult(
            applied=True,
            reason="smooth residual lag field",
            audit=_pass_audit(),
            output_path=out,
            before=_fail_audit(),
        )

    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.audit_grafted_media",
        _fail_audit,
    )
    monkeypatch.setattr(
        "jarvis_media_processor.jobs.pipeline.correct_grafted_media",
        _apply_correct,
    )
    result = run_graft_pipeline(record, store)
    assert result.state == JobState.SUCCEEDED
    assert any("Sync correction applied" in n for n in result.notes)


def test_pipeline_skip_fine_warp_still_skips_dense_recipe(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = JobStore(tmp_path / "jobs")
    base = tmp_path / "base.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    base.write_bytes(b"base")
    donor.write_bytes(b"donor")
    record = store.create(
        JobParams(
            base_path=base,
            donor_path=donor,
            output_path=out,
            fine_warp=False,
            idempotency_key=None,
        )
    )
    recon_wav, warp, muxed = _mock_pipeline_io(
        tmp_path,
        monkeypatch,
        record.id,
        alignment_json="{}",
    )

    result = run_graft_pipeline(record, store)
    assert result.state == JobState.SUCCEEDED
    warp.assert_not_called()
    assert any("skipped by job params" in n for n in result.notes)
    assert muxed["audio"] == recon_wav
