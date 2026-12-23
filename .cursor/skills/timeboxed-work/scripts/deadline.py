"""Compute a local time-box deadline and remaining budget.

Used by the timeboxed-work skill. Prints one JSON object on stdout.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

DEFAULT_BUFFER_SECONDS = 300
_DURATION_RE = re.compile(
    r"""
    ^\s*
    (?:
        (?P<hours>\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours)
        (?:\s*(?P<h_minutes>\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes)?)?
      | (?P<minutes>\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes)
      | (?P<seconds>\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds)
      | (?P<colon_h>\d+):(?P<colon_m>\d{2})(?::(?P<colon_s>\d{2}))?
    )
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)
_CLOCK_RE = re.compile(
    r"""
    ^\s*
    (?:
        (?P<iso>\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?(?:[+-]\d{2}:\d{2}|Z)?)
      | (?P<h24>\d{1,2})(?:[:hH](?P<m24>\d{2}))?(?::(?P<s24>\d{2}))?
        \s*(?P<ampm>am|pm|a\.m\.|p\.m\.)?
    )
    \s*$
    """,
    re.IGNORECASE | re.VERBOSE,
)


@dataclass(frozen=True)
class TimeBox:
    now: datetime
    deadline: datetime
    buffer_seconds: int

    @property
    def remaining_seconds(self) -> int:
        return max(0, int((self.deadline - self.now).total_seconds()))

    @property
    def usable_seconds(self) -> int:
        return max(0, self.remaining_seconds - self.buffer_seconds)

    @property
    def expired(self) -> bool:
        return self.remaining_seconds <= 0


class DeadlineError(ValueError):
    """Invalid duration, clock, or already-passed deadline."""


def local_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now().astimezone()
    if now.tzinfo is None:
        return now.astimezone()
    return now


def parse_duration(text: str) -> timedelta:
    raw = text.strip().lower().replace("horas", "h").replace("hora", "h")
    raw = raw.replace("minutos", "min").replace("minuto", "min")
    match = _DURATION_RE.match(raw)
    if not match:
        raise DeadlineError(f"Unrecognized duration: {text!r}")
    if match.group("hours") is not None:
        hours = float(match.group("hours"))
        minutes = float(match.group("h_minutes") or 0)
        return timedelta(hours=hours, minutes=minutes)
    if match.group("minutes") is not None:
        return timedelta(minutes=float(match.group("minutes")))
    if match.group("seconds") is not None:
        return timedelta(seconds=float(match.group("seconds")))
    hours = int(match.group("colon_h"))
    minutes = int(match.group("colon_m"))
    seconds = int(match.group("colon_s") or 0)
    return timedelta(hours=hours, minutes=minutes, seconds=seconds)


def parse_clock(text: str, now: datetime) -> datetime:
    raw = text.strip()
    match = _CLOCK_RE.match(raw)
    if not match:
        raise DeadlineError(f"Unrecognized clock time: {text!r}")
    if match.group("iso"):
        iso = match.group("iso").replace(" ", "T")
        if iso.endswith("Z"):
            parsed = datetime.fromisoformat(iso[:-1]).replace(tzinfo=UTC)
        else:
            parsed = datetime.fromisoformat(iso)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=now.tzinfo)
        return parsed.astimezone(now.tzinfo)

    hour = int(match.group("h24"))
    minute = int(match.group("m24") or 0)
    second = int(match.group("s24") or 0)
    ampm = (match.group("ampm") or "").replace(".", "").lower()
    if ampm:
        if hour < 1 or hour > 12:
            raise DeadlineError(f"Invalid 12-hour clock: {text!r}")
        if ampm == "pm" and hour != 12:
            hour += 12
        if ampm == "am" and hour == 12:
            hour = 0
    elif hour > 23 or minute > 59 or second > 59:
        raise DeadlineError(f"Invalid clock time: {text!r}")

    candidate = now.replace(hour=hour, minute=minute, second=second, microsecond=0)
    if candidate <= now:
        raise DeadlineError(
            "Clock time already passed today; ask whether the deadline is tomorrow "
            f"({candidate.isoformat()})"
        )
    return candidate


def resolve_deadline(
    *,
    duration: str | None,
    until: str | None,
    now: datetime | None = None,
    buffer_seconds: int = DEFAULT_BUFFER_SECONDS,
) -> TimeBox:
    current = local_now(now)
    if buffer_seconds < 0:
        raise DeadlineError("buffer_seconds must be >= 0")
    if not duration and not until:
        raise DeadlineError("Provide --for and/or --until")

    candidates: list[datetime] = []
    if duration:
        candidates.append(current + parse_duration(duration))
    if until:
        candidates.append(parse_clock(until, current))
    deadline = min(candidates)
    return TimeBox(now=current, deadline=deadline, buffer_seconds=buffer_seconds)


def can_start(box: TimeBox, estimate_seconds: int) -> bool:
    if estimate_seconds < 0:
        raise DeadlineError("estimate_seconds must be >= 0")
    if box.expired:
        return False
    return box.usable_seconds >= estimate_seconds


def prefer_serial(box: TimeBox, typical_unit_seconds: int) -> bool:
    if typical_unit_seconds <= 0:
        raise DeadlineError("typical_unit_seconds must be > 0")
    return box.usable_seconds < (2 * typical_unit_seconds)


def format_remaining(seconds: int) -> str:
    hours, rem = divmod(max(0, seconds), 3600)
    minutes, secs = divmod(rem, 60)
    parts: list[str] = []
    if hours:
        parts.append(f"{hours}h")
    if minutes or hours:
        parts.append(f"{minutes}m")
    parts.append(f"{secs}s")
    return " ".join(parts)


def snapshot(
    box: TimeBox,
    *,
    estimate_seconds: int | None = None,
    typical_unit_seconds: int | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "now": box.now.isoformat(timespec="seconds"),
        "deadline": box.deadline.isoformat(timespec="seconds"),
        "remaining_seconds": box.remaining_seconds,
        "remaining_human": format_remaining(box.remaining_seconds),
        "buffer_seconds": box.buffer_seconds,
        "usable_seconds": box.usable_seconds,
        "expired": box.expired,
        "stop_starting_new_work": box.usable_seconds <= 0,
    }
    if estimate_seconds is not None:
        payload["estimate_seconds"] = estimate_seconds
        payload["can_start"] = can_start(box, estimate_seconds)
    if typical_unit_seconds is not None:
        payload["typical_unit_seconds"] = typical_unit_seconds
        payload["prefer_serial"] = prefer_serial(box, typical_unit_seconds)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--for", dest="duration", help="Duration such as 90m, 2h, 1h30m")
    parser.add_argument("--until", help="Local clock such as 21:30, 9:30pm, or ISO datetime")
    parser.add_argument(
        "--deadline",
        help="Reuse a previously computed ISO deadline instead of --for/--until",
    )
    parser.add_argument(
        "--buffer",
        type=int,
        default=DEFAULT_BUFFER_SECONDS,
        help=f"Seconds reserved to wrap up (default {DEFAULT_BUFFER_SECONDS})",
    )
    parser.add_argument("--estimate", type=int, help="Seconds needed for the next unit")
    parser.add_argument(
        "--typical-unit",
        type=int,
        dest="typical_unit",
        help="Typical unit duration; sets prefer_serial when less than two units remain",
    )
    parser.add_argument("--now", help="Override current local time (ISO) for tests")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    now = datetime.fromisoformat(args.now) if args.now else None
    try:
        if args.deadline:
            current = local_now(now)
            deadline = datetime.fromisoformat(args.deadline)
            if deadline.tzinfo is None:
                deadline = deadline.replace(tzinfo=current.tzinfo)
            box = TimeBox(
                now=current,
                deadline=deadline.astimezone(current.tzinfo),
                buffer_seconds=args.buffer,
            )
        else:
            box = resolve_deadline(
                duration=args.duration,
                until=args.until,
                now=now,
                buffer_seconds=args.buffer,
            )
        payload = snapshot(
            box,
            estimate_seconds=args.estimate,
            typical_unit_seconds=args.typical_unit,
        )
    except DeadlineError as exc:
        json.dump({"error": str(exc)}, sys.stdout, ensure_ascii=True)
        sys.stdout.write("\n")
        return 2
    json.dump(payload, sys.stdout, ensure_ascii=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
