"""Soft overnight time window helpers."""

from __future__ import annotations

import re
from datetime import datetime, time

_HHMM = re.compile(r"^(\d{1,2}):(\d{2})$")


class WindowParseError(ValueError):
    """Invalid HH:MM window setting."""


def parse_hhmm(value: str) -> time:
    """Parse ``HH:MM`` (24h) into a ``time``."""
    raw = value.strip()
    match = _HHMM.match(raw)
    if not match:
        raise WindowParseError(f"Expected HH:MM, got {value!r}")
    hour = int(match.group(1))
    minute = int(match.group(2))
    if hour > 23 or minute > 59:
        raise WindowParseError(f"Invalid time {value!r}")
    return time(hour=hour, minute=minute)


def is_within_window(now: datetime, *, start: time, finish: time) -> bool:
    """Return True when ``now``'s clock time is inside the soft window.

    Same-day windows (``start < finish``): ``[start, finish)``.
    Overnight windows (``start > finish``): ``[start, 24h) ∪ [00:00, finish)``.
    When ``start == finish``, the window is treated as always active (degenerate).
    """
    current = now.timetz().replace(tzinfo=None) if now.tzinfo else now.time()
    current = current.replace(microsecond=0)
    if start == finish:
        return True
    if start < finish:
        return start <= current < finish
    # Crosses midnight: e.g. 22:00 → 06:00
    return current >= start or current < finish


def should_start_new_unit(now: datetime, *, start: time, finish: time) -> bool:
    """Soft gate before beginning a new atomic unit (assess one file, etc.)."""
    return is_within_window(now, start=start, finish=finish)
