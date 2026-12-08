"""Assemble a ``ProcessingReport`` from alignment + reconstruction artifacts."""

from __future__ import annotations

import json
from pathlib import Path

from jarvis_media_processor.alignment.models import AlignmentDocument
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.reconstruct.models import ReconstructionResult
from jarvis_media_processor.report.models import FindingSeverity, ProcessingReport
from jarvis_media_processor.report.validate import (
    alignment_status_findings,
    base_coverage,
    donor_rewind_seam_findings,
    duration_mismatch_finding,
    format_abrupt_coverage_summary,
    graft_qa_summary_lines,
    low_confidence_findings,
    nested_base_segment_findings,
    placement_overlaps,
    skipped_segment_findings,
)


def _resolve_donor_duration(
    alignment: AlignmentDocument,
    reconstruction: ReconstructionResult,
) -> float | None:
    """Best-effort donor timeline length for utilization ratio."""
    donor_path = alignment.donor_path or reconstruction.donor_path
    if donor_path is not None:
        path = Path(donor_path)
        if path.is_file():
            try:
                from jarvis_media_processor.media.inspect import inspect_media

                return float(inspect_media(path).duration_seconds)
            except Exception:  # noqa: BLE001 - fall back to timeline hull
                pass
    ends: list[float] = [
        float(seg.donor_end) for seg in alignment.segments if seg.donor_end > 0
    ]
    ends.extend(
        float(item.end)
        for item in alignment.unrelated_donor_intervals
        if item.timeline == "donor" and item.end > 0
    )
    ends.extend(
        float(p.donor_end)
        for p in reconstruction.placements
        if p.donor_end > 0
    )
    return max(ends) if ends else None


def build_processing_report(
    alignment: AlignmentDocument,
    reconstruction: ReconstructionResult,
    *,
    base_duration: float,
    settings: Settings | None = None,
    donor_duration: float | None = None,
) -> ProcessingReport:
    """Validate sync/reconstruction and return a serializable processing report."""
    cfg = settings or get_settings()
    findings = []
    findings.extend(alignment_status_findings(alignment))
    findings.extend(placement_overlaps(reconstruction.placements))
    findings.extend(nested_base_segment_findings(alignment))
    findings.extend(donor_rewind_seam_findings(alignment))
    findings.extend(skipped_segment_findings(reconstruction))

    low_rows, low_findings = low_confidence_findings(
        alignment, threshold=cfg.report_low_confidence
    )
    findings.extend(low_findings)

    explained = [
        (item.start, item.end)
        for item in alignment.missing_base_intervals
        if item.timeline == "base"
    ]
    donor_dur = (
        float(donor_duration)
        if donor_duration is not None
        else _resolve_donor_duration(alignment, reconstruction)
    )
    coverage, gap_findings = base_coverage(
        reconstruction.placements,
        base_duration=base_duration,
        explained_gaps=explained,
        min_gap_seconds=cfg.report_min_gap_seconds,
        donor_duration=donor_dur,
    )
    findings.extend(gap_findings)

    mismatch = duration_mismatch_finding(
        base_duration=base_duration,
        output_duration=reconstruction.duration_seconds,
        tolerance_seconds=cfg.report_duration_tolerance_seconds,
    )
    if mismatch is not None:
        findings.append(mismatch)

    review_reasons: list[str] = []
    if any(f.severity == FindingSeverity.ERROR for f in findings):
        review_reasons.append("error_findings")
    if alignment.strategy.value == "failed":
        review_reasons.append("alignment_failed")
    if alignment.confidence < cfg.report_min_global_confidence:
        review_reasons.append("low_global_confidence")
    if alignment.uncertain_intervals:
        review_reasons.append("uncertain_intervals")
    if any(f.code == "low_confidence_segment" for f in findings):
        review_reasons.append("low_confidence_segments")
    if any(f.code == "unexplained_base_gap" for f in findings):
        review_reasons.append("unexplained_base_gaps")
    if any(f.code == "nested_base_segment" for f in findings):
        review_reasons.append("nested_base_segments")
    if any(f.code == "donor_rewind_seam" for f in findings):
        review_reasons.append("donor_rewind_seams")
    # Surplus-only runs should not force review by themselves (info findings).

    notes = list(reconstruction.notes)
    notes.append(
        f"Coverage: base {coverage.coverage_ratio:.1%} covered "
        f"({coverage.covered_seconds:.1f}/{coverage.base_duration_seconds:.1f}s)"
        + (
            f"; donor {coverage.donor_utilization_ratio:.1%} used "
            f"({coverage.donor_used_seconds:.1f}/{coverage.donor_duration_seconds:.1f}s)"
            if coverage.donor_utilization_ratio is not None
            and coverage.donor_used_seconds is not None
            and coverage.donor_duration_seconds is not None
            else ""
        )
        + "."
    )
    silence_summary = format_abrupt_coverage_summary(
        findings,
        min_seconds=cfg.report_min_gap_seconds,
    )
    notes.extend(silence_summary.splitlines())
    notes.extend(graft_qa_summary_lines(findings))
    notes.append(
        "Manual review rules: any ERROR finding; FAILED strategy; "
        f"global confidence < {cfg.report_min_global_confidence:.2f}; "
        "uncertain intervals; low-confidence segments; unexplained base gaps; "
        "nested base keeps; donor rewind seams."
    )

    return ProcessingReport(
        base_path=alignment.base_path,
        donor_path=alignment.donor_path or reconstruction.donor_path,
        strategy=alignment.strategy,
        alignment_confidence=float(alignment.confidence),
        needs_manual_review=bool(review_reasons),
        review_reasons=review_reasons,
        findings=findings,
        segment_count=len(alignment.segments),
        placement_count=len(reconstruction.placements),
        skipped_segment_count=len(reconstruction.skipped_segments),
        low_confidence_segments=low_rows,
        uncertain_intervals=list(alignment.uncertain_intervals),
        missing_base_intervals=list(alignment.missing_base_intervals),
        unrelated_donor_intervals=list(alignment.unrelated_donor_intervals),
        coverage=coverage,
        output_wav=reconstruction.output_wav,
        output_duration_seconds=float(reconstruction.duration_seconds),
        base_duration_seconds=float(base_duration),
        notes=notes,
    )


def write_processing_report(report: ProcessingReport, workspace: Path | str) -> Path:
    """Write ``processing_report.json`` and ``processing_report.txt`` under workspace.

    Also writes a slim ``graft_qa.json`` (checklist + QA findings only) so agents
    can skim end-of-pipeline anomalies without loading the full report.
    """
    work = Path(workspace)
    work.mkdir(parents=True, exist_ok=True)
    json_path = work / "processing_report.json"
    txt_path = work / "processing_report.txt"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    txt_path.write_text(report.summary_text(), encoding="utf-8")

    qa_codes = {"placement_overlap", "nested_base_segment", "donor_rewind_seam"}
    qa_findings = [f for f in report.findings if f.code in qa_codes]
    qa_payload = {
        "needs_manual_review": report.needs_manual_review,
        "review_reasons": list(report.review_reasons),
        "checklist": graft_qa_summary_lines(report.findings),
        "findings": [f.model_dump() for f in qa_findings],
        "segment_count": report.segment_count,
        "placement_count": report.placement_count,
        "coverage_ratio": (
            report.coverage.coverage_ratio if report.coverage is not None else None
        ),
    }
    (work / "graft_qa.json").write_text(
        json.dumps(qa_payload, indent=2) + "\n", encoding="utf-8"
    )
    return json_path
