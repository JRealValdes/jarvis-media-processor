"""Tests for live progress printing, ETA extrapolation, and sidecars."""

from __future__ import annotations

import io
import json
from pathlib import Path

from jarvis_media_processor.jobs.models import JobProgress
from jarvis_media_processor.jobs.progress import (
    GraftProgressTracker,
    format_job_progress_lines,
    overall_percent,
)
from jarvis_media_processor.output.live_progress import (
    LiveProgressPrinter,
    atomic_write_json,
    eta_seconds_from_percent,
    format_hms,
)


class _FakeStream(io.StringIO):
    def __init__(self, *, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


def test_eta_seconds_from_percent() -> None:
    assert eta_seconds_from_percent(10.0, 0.0) is None
    assert eta_seconds_from_percent(10.0, 50.0) == 10.0
    assert eta_seconds_from_percent(10.0, 100.0) == 0.0


def test_format_hms() -> None:
    assert format_hms(None) == "—"
    assert format_hms(75) == "1:15"
    assert format_hms(3661) == "1:01:01"


def test_captured_progress_uses_newlines(tmp_path: Path) -> None:
    stream = _FakeStream(tty=False)
    sidecar = tmp_path / "progress.json"
    log = tmp_path / "progress.log"
    printer = LiveProgressPrinter(
        stream,
        sidecar_json=sidecar,
        sidecar_log=log,
        captured_interval_seconds=0.0,
    )
    printer.emit("10%", {"percent": 10, "line": "10%"})
    printer.emit("20%", {"percent": 20, "line": "20%"}, force=True)
    printer.close()
    text = stream.getvalue()
    assert "\r" not in text
    assert "10%\n" in text
    assert "20%\n" in text
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["percent"] == 20
    assert "20%" in log.read_text(encoding="utf-8")


def test_tty_progress_rewrites_one_line() -> None:
    stream = _FakeStream(tty=True)
    printer = LiveProgressPrinter(stream, tty_interval_seconds=0.0)
    printer.emit("10%", {"percent": 10})
    printer.emit("20%", {"percent": 20}, force=True)
    printer.close()
    text = stream.getvalue()
    assert "\r10%" in text
    assert "\r20%" in text
    assert text.endswith("\n")


def test_sidecar_survives_without_terminal(tmp_path: Path) -> None:
    stream = _FakeStream(tty=False)
    sidecar = tmp_path / "progress.json"
    printer = LiveProgressPrinter(
        stream,
        sidecar_json=sidecar,
        enabled=False,
        captured_interval_seconds=0.0,
    )
    printer.emit("hidden", {"percent": 42, "line": "hidden"}, force=True)
    printer.close()
    assert stream.getvalue() == ""
    payload = json.loads(sidecar.read_text(encoding="utf-8"))
    assert payload["percent"] == 42


def test_old_job_progress_json_still_loads() -> None:
    progress = JobProgress.model_validate({"percent": 15.0, "stage": "align", "message": "x"})
    assert progress.percent == 15.0
    assert progress.steps == []
    assert progress.elapsed_seconds is None


def test_graft_tracker_overall_percent_and_summary() -> None:
    clock = {"t": 100.0}

    def _clock() -> float:
        return clock["t"]

    tracker = GraftProgressTracker(fine_warp=True, clock=_clock)
    tracker.start("inspect", "Reading media")
    clock["t"] = 102.0
    snap = tracker.finish("inspect", "Inspected")
    assert snap.stage == "inspect"
    tracker.start("align", "Detecting alignment")
    clock["t"] = 112.0
    snap = tracker.update("align", percent=50.0, message="Sampling frames")
    assert snap.step_percent == 50.0
    assert snap.steps[1].eta_seconds == 10.0
    lines = format_job_progress_lines(snap)
    assert lines[0].startswith("graft  [align 50%]")
    assert any("align" in line and "→" in line for line in lines)
    tracker.skip("optimize", "below threshold")
    assert overall_percent(tracker.steps) > 0.0


def test_atomic_write_json(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "progress.json"
    atomic_write_json(path, {"percent": 1})
    assert json.loads(path.read_text(encoding="utf-8"))["percent"] == 1
