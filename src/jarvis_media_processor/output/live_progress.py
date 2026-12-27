"""TTY-aware live progress printing and atomic sidecar snapshots."""

from __future__ import annotations

import json
import sys
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, TextIO


def stream_is_tty(stream: TextIO) -> bool:
    """Return True when ``stream`` is an interactive terminal."""
    isatty = getattr(stream, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except OSError:
        return False


def eta_seconds_from_percent(elapsed_seconds: float, percent: float) -> float | None:
    """Extrapolate remaining time from elapsed wall time and percent complete.

    Returns ``None`` when percent is not yet usable, and ``0`` at 100%.
    """
    if percent >= 100.0:
        return 0.0
    if elapsed_seconds < 0 or percent <= 0.0:
        return None
    return float(elapsed_seconds) * (100.0 / float(percent) - 1.0)


def format_hms(seconds: float | None) -> str:
    """Format seconds as ``H:MM:SS`` or ``M:SS``. Unknown stays ``—``."""
    if seconds is None:
        return "—"
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:d}:{secs:02d}"


def atomic_write_text(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` via a sibling temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Atomically persist a JSON object."""
    atomic_write_text(path, json.dumps(dict(payload), indent=2, default=str) + "\n")


def append_progress_log(path: Path, line: str) -> None:
    """Append one heartbeat line to a progress log."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line.rstrip() + "\n")


class LiveProgressPrinter:
    """Print progress without saturating captured stderr.

    Interactive TTYs rewrite one line with ``\\r``. Captured / non-TTY streams
    emit newline heartbeats on a slower cadence. A sidecar JSON/log is updated
    so the latest snapshot survives terminal truncation.
    """

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        sidecar_json: Path | None = None,
        sidecar_log: Path | None = None,
        tty_interval_seconds: float = 0.5,
        captured_interval_seconds: float = 10.0,
        heartbeat_interval_seconds: float = 10.0,
        enabled: bool = True,
    ) -> None:
        self.stream = stream if stream is not None else sys.stderr
        self.sidecar_json = sidecar_json
        self.sidecar_log = sidecar_log
        self.tty = stream_is_tty(self.stream)
        self.tty_interval_seconds = tty_interval_seconds
        self.captured_interval_seconds = captured_interval_seconds
        self.heartbeat_interval_seconds = heartbeat_interval_seconds
        self.enabled = enabled
        self._lock = threading.Lock()
        self._last_print = 0.0
        self._last_line = ""
        self._last_payload: dict[str, Any] | None = None
        self._wrote_tty = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def print_interval_seconds(self) -> float:
        return self.tty_interval_seconds if self.tty else self.captured_interval_seconds

    def emit(
        self,
        line: str,
        payload: Mapping[str, Any] | None = None,
        *,
        force: bool = False,
    ) -> None:
        """Record a progress snapshot and maybe print it."""
        snapshot = dict(payload or {})
        snapshot.setdefault("line", line)
        now = time.monotonic()
        with self._lock:
            self._last_line = line
            self._last_payload = snapshot
            due = force or (now - self._last_print) >= self.print_interval_seconds
            self._write_sidecar(snapshot, log=due or force)
            if not self.enabled:
                return
            if not due:
                return
            self._print_line(line)
            self._last_print = now

    def start_heartbeat(self) -> None:
        """Reprint the last snapshot periodically so long silent stages stay visible."""
        if self._thread is not None:
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._heartbeat_loop,
            name="jmp-progress-heartbeat",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        """Stop heartbeats and finish a TTY rewrite with a newline."""
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=1.0)
            self._thread = None
        with self._lock:
            if self.enabled and self._wrote_tty:
                self.stream.write("\n")
                self.stream.flush()
                self._wrote_tty = False

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.heartbeat_interval_seconds):
            with self._lock:
                if not self._last_line:
                    continue
                payload = dict(self._last_payload or {})
                self._write_sidecar(payload, log=True)
                if self.enabled:
                    self._print_line(self._last_line)
                    self._last_print = time.monotonic()

    def _print_line(self, line: str) -> None:
        if self.tty:
            self.stream.write(f"\r{line}   ")
            self._wrote_tty = True
        else:
            self.stream.write(line.rstrip() + "\n")
        self.stream.flush()

    def _write_sidecar(self, payload: Mapping[str, Any], *, log: bool) -> None:
        if self.sidecar_json is not None:
            atomic_write_json(self.sidecar_json, payload)
        if log and self.sidecar_log is not None:
            line = str(payload.get("line") or "")
            if line:
                append_progress_log(self.sidecar_log, line.splitlines()[0])
