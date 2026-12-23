from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / ".cursor"
    / "skills"
    / "timeboxed-work"
    / "scripts"
    / "deadline.py"
)
TZ = timezone(timedelta(hours=1))
NOW = datetime(2026, 12, 23, 18, 0, 0, tzinfo=TZ)


def load_deadline():
    spec = importlib.util.spec_from_file_location("timeboxed_deadline", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


deadline = load_deadline()


def test_parse_duration_hours_and_minutes() -> None:
    assert deadline.parse_duration("90m") == timedelta(minutes=90)
    assert deadline.parse_duration("2h") == timedelta(hours=2)
    assert deadline.parse_duration("1h30m") == timedelta(hours=1, minutes=30)
    assert deadline.parse_duration("1:30") == timedelta(hours=1, minutes=30)


def test_until_today_and_earlier_limit_wins() -> None:
    until_box = deadline.resolve_deadline(duration=None, until="21:30", now=NOW)
    assert until_box.deadline == datetime(2026, 12, 23, 21, 30, tzinfo=TZ)

    both = deadline.resolve_deadline(duration="2h", until="21:30", now=NOW)
    assert both.deadline == datetime(2026, 12, 23, 20, 0, tzinfo=TZ)


def test_pm_clock_and_buffer() -> None:
    box = deadline.resolve_deadline(duration=None, until="9:30pm", now=NOW, buffer_seconds=300)
    assert box.deadline.hour == 21 and box.deadline.minute == 30
    assert box.remaining_seconds == 3 * 3600 + 30 * 60
    assert box.usable_seconds == box.remaining_seconds - 300


def test_passed_clock_asks_for_tomorrow() -> None:
    with pytest.raises(deadline.DeadlineError, match="already passed"):
        deadline.parse_clock("17:00", NOW)


def test_can_start_and_prefer_serial() -> None:
    box = deadline.resolve_deadline(duration="40m", until=None, now=NOW, buffer_seconds=300)
    assert deadline.can_start(box, 20 * 60) is True
    assert deadline.can_start(box, 40 * 60) is False
    assert deadline.prefer_serial(box, 20 * 60) is True
    assert deadline.prefer_serial(box, 10 * 60) is False


def test_cli_json_and_reuse_deadline() -> None:
    first = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--until",
            "21:30",
            "--now",
            NOW.isoformat(),
            "--estimate",
            "600",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(first.stdout)
    assert payload["can_start"] is True
    assert payload["expired"] is False

    second = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--deadline",
            payload["deadline"],
            "--now",
            (NOW + timedelta(hours=3, minutes=28)).isoformat(),
            "--estimate",
            "600",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    later = json.loads(second.stdout)
    assert later["can_start"] is False
    assert later["stop_starting_new_work"] is True
