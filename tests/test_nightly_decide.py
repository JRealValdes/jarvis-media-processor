"""Tests for nightly accept/reject decisions."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis_media_processor.config import Settings
from jarvis_media_processor.nightly.decide import (
    ProposalDecisionError,
    accept_proposal,
    reject_proposal,
)
from jarvis_media_processor.nightly.models import FileFingerprint, ProposalStatus
from jarvis_media_processor.nightly.notify import build_proposal_ready_payload
from jarvis_media_processor.nightly.scan import fingerprint_file
from jarvis_media_processor.nightly.store import NightlyStore


def _touch(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _pending_proposal(tmp_path: Path) -> tuple[NightlyStore, str, Path, Path, Path]:
    work = tmp_path / "work"
    movies = tmp_path / "movies"
    source = _touch(movies / "Film" / "movie.mkv", b"ORIGINAL-DATA-XXXX")
    settings = Settings(work_dir=work)
    store = NightlyStore(settings=settings)
    prop = store.create_proposal(
        asset_id="Film/movie.mkv",
        source_path=source,
        fingerprint=fingerprint_file(source),
        estimated_saving_bytes=100,
        status=ProposalStatus.PENDING,
    )
    compressed = store.proposal_dir(prop.id) / "compressed.mkv"
    compressed.write_bytes(b"COMPRESSED-OK")
    demo = store.proposal_dir(prop.id) / "demo.mp4"
    demo.write_bytes(b"DEMO")
    prop.compressed_path = compressed
    prop.demo_path = demo
    prop.actual_saving_bytes = 5
    store.save_proposal(prop)
    return store, prop.id, source, compressed, demo


def test_accept_replaces_original_and_deletes_demo(tmp_path: Path) -> None:
    store, pid, source, compressed, demo = _pending_proposal(tmp_path)
    record = accept_proposal(store, pid)
    assert record.status == ProposalStatus.ACCEPTED
    assert source.read_bytes() == b"COMPRESSED-OK"
    assert not compressed.exists()
    assert not demo.exists()
    assert not source.with_name(source.name + ".jmp-bak").exists()
    assert store.pending_count() == 0


def test_reject_deletes_artifacts_keeps_original(tmp_path: Path) -> None:
    store, pid, source, compressed, demo = _pending_proposal(tmp_path)
    original = source.read_bytes()
    record = reject_proposal(store, pid, reason="quality")
    assert record.status == ProposalStatus.REJECTED
    assert source.read_bytes() == original
    assert not compressed.exists()
    assert not demo.exists()
    assert "quality" in record.notes


def test_accept_refuses_changed_fingerprint(tmp_path: Path) -> None:
    store, pid, source, _compressed, _demo = _pending_proposal(tmp_path)
    source.write_bytes(b"CHANGED-ORIGINAL!!!!")
    with pytest.raises(ProposalDecisionError, match="changed"):
        accept_proposal(store, pid)


def test_accept_refuses_non_pending(tmp_path: Path) -> None:
    store, pid, _source, _c, _d = _pending_proposal(tmp_path)
    reject_proposal(store, pid)
    with pytest.raises(ProposalDecisionError, match="not pending"):
        accept_proposal(store, pid)


def test_notify_payload_includes_review_url(tmp_path: Path) -> None:
    store, pid, _source, _c, _d = _pending_proposal(tmp_path)
    proposal = store.load_proposal(pid)
    payload = build_proposal_ready_payload(proposal, review_base_url="http://nas:8787")
    assert payload["event"] == "nightly.proposal_ready"
    assert payload["review_url"] == f"http://nas:8787/proposals/{pid}"


def test_create_proposal_fingerprint_roundtrip(tmp_path: Path) -> None:
    path = _touch(tmp_path / "a.mkv", b"abc")
    fp = FileFingerprint(path=path, size_bytes=3, mtime_ns=1)
    assert fp.matches(FileFingerprint(path=path, size_bytes=3, mtime_ns=1))
