"""Graft job step tracking, ETA, and human-readable progress summaries."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable

from jarvis_media_processor.jobs.models import (
    JobProgress,
    JobStepProgress,
    JobStepStatus,
)
from jarvis_media_processor.output.live_progress import (
    eta_seconds_from_percent,
    format_hms,
)

GRAFT_STEPS: tuple[str, ...] = (
    "inspect",
    "align",
    "reconstruct",
    "fine_warp",
    "mux",
    "optimize",
    "sync_audit",
)

# Relative weights for overall job percent. Optimize is skipped often; leftover
# weight is applied when that step actually runs.
_STEP_WEIGHTS: dict[str, float] = {
    "inspect": 5.0,
    "align": 40.0,
    "reconstruct": 20.0,
    "fine_warp": 15.0,
    "mux": 5.0,
    "optimize": 12.0,
    "sync_audit": 3.0,
}


def default_job_steps(*, fine_warp: bool = True) -> list[JobStepProgress]:
    """Return the planned graft steps, with fine-warp skipped when disabled."""
    steps: list[JobStepProgress] = []
    for name in GRAFT_STEPS:
        status = JobStepStatus.PENDING
        if name == "fine_warp" and not fine_warp:
            status = JobStepStatus.SKIPPED
        steps.append(JobStepProgress(name=name, status=status, percent=0.0))
    return steps


def overall_percent(steps: Iterable[JobStepProgress]) -> float:
    """Weighted overall percent from per-step status."""
    items = list(steps)
    active_weight = 0.0
    done_weight = 0.0
    for step in items:
        weight = _STEP_WEIGHTS.get(step.name, 0.0)
        if step.status == JobStepStatus.SKIPPED:
            continue
        active_weight += weight
        if step.status == JobStepStatus.DONE:
            done_weight += weight
        elif step.status in {JobStepStatus.RUNNING, JobStepStatus.FAILED}:
            frac = 0.0 if step.percent is None else max(0.0, min(100.0, step.percent)) / 100.0
            done_weight += weight * frac
    if active_weight <= 0:
        return 0.0
    return max(0.0, min(100.0, 100.0 * done_weight / active_weight))


def format_job_progress_lines(progress: JobProgress) -> list[str]:
    """Human summary: current step plus the full plan."""
    current = progress.stage or "pending"
    step_pct = progress.step_percent
    pct_txt = "—" if step_pct is None else f"{step_pct:.0f}%"
    header = (
        f"graft  [{current} {pct_txt}]  "
        f"overall {progress.percent:.0f}%  "
        f"elapsed {format_hms(progress.elapsed_seconds)}  "
        f"ETA {format_hms(progress.eta_seconds)}"
    )
    lines = [header]
    marks = {
        JobStepStatus.DONE: "✓",
        JobStepStatus.RUNNING: "→",
        JobStepStatus.SKIPPED: "·",
        JobStepStatus.FAILED: "x",
        JobStepStatus.PENDING: "·",
    }
    for step in progress.steps:
        mark = marks.get(step.status, "·")
        if step.status == JobStepStatus.SKIPPED:
            detail = "skip"
        elif step.percent is None:
            detail = "—"
        else:
            detail = f"{step.percent:.0f}%"
        extra = ""
        if step.status == JobStepStatus.RUNNING:
            extra = f"  {format_hms(step.elapsed_seconds)}"
            if step.eta_seconds is not None:
                extra += f"  ETA {format_hms(step.eta_seconds)}"
        elif step.status == JobStepStatus.DONE and step.elapsed_seconds is not None:
            extra = f"  {format_hms(step.elapsed_seconds)}"
        lines.append(f"  {mark} {step.name:<12} {detail}{extra}")
    if progress.message:
        lines.append(f"  {progress.message}")
    return lines


class GraftProgressTracker:
    """Mutable step tracker used by the graft pipeline."""

    def __init__(
        self,
        *,
        fine_warp: bool = True,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._clock = clock or time.monotonic
        self.job_started = self._clock()
        self.steps = default_job_steps(fine_warp=fine_warp)
        self._step_started: dict[str, float] = {}
        self.stage = ""
        self.message = ""

    def start(self, name: str, message: str, *, percent: float | None = 0.0) -> JobProgress:
        self._set_status(name, JobStepStatus.RUNNING, percent=percent, message=message)
        self._step_started[name] = self._clock()
        self.stage = name
        self.message = message
        return self.snapshot()

    def update(
        self,
        name: str,
        *,
        percent: float | None,
        message: str,
    ) -> JobProgress:
        step = self._step(name)
        if step.status != JobStepStatus.RUNNING:
            self.start(name, message, percent=percent)
            step = self._step(name)
        step.percent = percent
        step.message = message
        self.stage = name
        self.message = message
        return self.snapshot()

    def finish(self, name: str, message: str = "") -> JobProgress:
        self._set_status(name, JobStepStatus.DONE, percent=100.0, message=message)
        self.stage = name
        self.message = message or self._step(name).message
        return self.snapshot()

    def skip(self, name: str, message: str = "") -> JobProgress:
        self._set_status(name, JobStepStatus.SKIPPED, percent=None, message=message)
        return self.snapshot()

    def fail(self, name: str, message: str) -> JobProgress:
        self._set_status(name, JobStepStatus.FAILED, percent=None, message=message)
        self.stage = name
        self.message = message
        return self.snapshot()

    def snapshot(self) -> JobProgress:
        now = self._clock()
        elapsed = max(0.0, now - self.job_started)
        current_percent: float | None = None
        for step in self.steps:
            started = self._step_started.get(step.name)
            if started is not None:
                step.elapsed_seconds = max(0.0, now - started)
            if step.status == JobStepStatus.RUNNING:
                step.eta_seconds = (
                    None
                    if step.percent is None
                    else eta_seconds_from_percent(step.elapsed_seconds or 0.0, step.percent)
                )
                current_percent = step.percent
            elif step.status == JobStepStatus.DONE:
                step.eta_seconds = 0.0
        percent = overall_percent(self.steps)
        if self.stage == "done":
            percent = 100.0
        return JobProgress(
            percent=percent,
            stage=self.stage,
            message=self.message,
            elapsed_seconds=elapsed,
            eta_seconds=eta_seconds_from_percent(elapsed, percent),
            step_percent=current_percent,
            steps=[step.model_copy() for step in self.steps],
        )

    def _step(self, name: str) -> JobStepProgress:
        for step in self.steps:
            if step.name == name:
                return step
        created = JobStepProgress(name=name)
        self.steps.append(created)
        return created

    def _set_status(
        self,
        name: str,
        status: JobStepStatus,
        *,
        percent: float | None,
        message: str,
    ) -> None:
        step = self._step(name)
        step.status = status
        step.percent = percent
        if message:
            step.message = message
