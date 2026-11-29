"""Tests for nightly Review API / UI."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from jarvis_media_processor.config import Settings
from jarvis_media_processor.nightly.models import ProposalStatus
from jarvis_media_processor.nightly.review_app import create_review_app
from jarvis_media_processor.nightly.scan import fingerprint_file
from jarvis_media_processor.nightly.store import NightlyStore


def _touch(path: Path, data: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _client(tmp_path: Path, *, token: str | None = None) -> tuple[TestClient, NightlyStore, str]:
    work = tmp_path / "work"
    movies = tmp_path / "movies"
    source = _touch(movies / "A" / "film.mkv", b"ORIGINAL-BYTES")
    settings = Settings(
        work_dir=work,
        nightly_ui_token=token,
        nightly_ui_host="127.0.0.1",
        nightly_ui_port=8787,
    )
    store = NightlyStore(settings=settings)
    prop = store.create_proposal(
        asset_id="A/film.mkv",
        source_path=source,
        fingerprint=fingerprint_file(source),
        status=ProposalStatus.PENDING,
        estimated_saving_bytes=123,
    )
    compressed = store.proposal_dir(prop.id) / "compressed.mkv"
    compressed.write_bytes(b"NEW-BYTES-HERE")
    demo = store.proposal_dir(prop.id) / "demo.mp4"
    demo.write_bytes(b"FAKEDEMO")
    prop.compressed_path = compressed
    prop.demo_path = demo
    prop.actual_saving_bytes = 4
    store.save_proposal(prop)
    app = create_review_app(settings=settings, store=store)
    return TestClient(app), store, prop.id


def test_inbox_lists_pending(tmp_path: Path) -> None:
    client, _store, pid = _client(tmp_path)
    response = client.get("/")
    assert response.status_code == 200
    assert "A/film.mkv" in response.text
    assert pid in response.text


def test_api_list_and_demo(tmp_path: Path) -> None:
    client, _store, pid = _client(tmp_path)
    listed = client.get("/api/proposals")
    assert listed.status_code == 200
    body = listed.json()
    assert len(body) == 1
    assert body[0]["id"] == pid
    demo = client.get(f"/proposals/{pid}/demo")
    assert demo.status_code == 200
    assert demo.content == b"FAKEDEMO"


def test_form_reject(tmp_path: Path) -> None:
    client, store, pid = _client(tmp_path)
    response = client.post(
        f"/proposals/{pid}/reject",
        data={"reason": "too soft"},
        follow_redirects=False,
    )
    assert response.status_code == 303
    record = store.load_proposal(pid)
    assert record.status == ProposalStatus.REJECTED
    assert store.pending_count() == 0


def test_form_accept_replaces_file(tmp_path: Path) -> None:
    client, store, pid = _client(tmp_path)
    source = store.load_proposal(pid).source_path
    response = client.post(f"/proposals/{pid}/accept", follow_redirects=False)
    assert response.status_code == 303
    assert Path(source).read_bytes() == b"NEW-BYTES-HERE"
    assert store.load_proposal(pid).status == ProposalStatus.ACCEPTED


def test_token_required_when_configured(tmp_path: Path) -> None:
    client, _store, _pid = _client(tmp_path, token="secret")
    assert client.get("/").status_code == 401
    assert client.get("/?token=wrong").status_code == 401
    ok = client.get("/?token=secret")
    assert ok.status_code == 200
    assert "Inbox" in ok.text
