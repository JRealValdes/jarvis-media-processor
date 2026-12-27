"""Tests for curve-walk surplus-donor / missing-base detection and carving."""

from __future__ import annotations

import numpy as np
import pytest

from jarvis_media_processor.alignment.curve_walk import (
    _continuous_map_recovers_in_span,
    _continuous_map_supported_by_frames,
    _maps_picture_support_base_span,
    _maps_picture_support_donor_gap,
    _best_activity_map_near,
    _best_tracking_continuity_map,
    _map_tracks_at_break,
    _title_lock_recovers_after_resume,
    _updated_title_lock_after_refine,
    _picture_grid_supports_base_span,
    _find_forward_missing,
    _find_forward_surplus,
    _missing_gap_credible,
    _retract_false_missing_catchup,
    find_initial_lock,
    surplus_resume_credible,
    walk_activity_curves,
)
from jarvis_media_processor.alignment.evidence import (
    TimePair,
    filter_pairs_excluding_donor,
)
from jarvis_media_processor.alignment.models import (
    AlignmentDocument,
    AlignmentSegment,
    SyncStrategyLevel,
    TimelineInterval,
)
from jarvis_media_processor.alignment.unrelated import (
    apply_unrelated_to_document,
    split_segment_excluding_donor,
)
from jarvis_media_processor.reconstruct.plan import plan_placements
from jarvis_media_processor.video.activity import ActivityEnvelope


def _pulse_envelope(
    length: int,
    pulse_at: list[int],
    *,
    period: float = 1.0,
) -> ActivityEnvelope:
    values = np.zeros(length, dtype=np.float64)
    for i in pulse_at:
        if 0 <= i < length:
            values[i] = 1.0
            if i + 1 < length:
                values[i + 1] = 0.4
    times = np.arange(length, dtype=np.float64) * period
    return ActivityEnvelope(times=times, values=values, sample_period=period)


def _donor_with_ad_block() -> tuple[ActivityEnvelope, ActivityEnvelope, tuple[float, float]]:
    """Matching pulse trains with a flat mid insert on the donor (+offset after)."""
    base_pulses = list(range(2, 80, 4))
    base = _pulse_envelope(80, base_pulses)
    pre = list(range(2, 40, 4))
    post = [60 + (i - 40) for i in range(42, 80, 4)]
    donor = _pulse_envelope(100, pre + post)  # 40..60 left flat
    return base, donor, (40.0, 60.0)


def _donor_with_mid_speed_change() -> tuple[ActivityEnvelope, ActivityEnvelope, float]:
    """Pre matches at speed 1.0; after ~40s the same content continues at 0.92.

    Donor samples are interpolated from the base envelope (not snapped pulses),
    so a wrong linear speed diverges clearly over a multi-hop horizon.
    """
    true_speed = 0.92
    break_t = 40.0
    base = _pulse_envelope(140, list(range(2, 140, 3)))
    rem = float(base.times[-1] - break_t)
    donor_end = break_t + true_speed * rem + 2.0
    times = np.arange(0.0, donor_end + 0.5, base.sample_period)
    values = np.zeros_like(times)
    for i, t in enumerate(times):
        if t <= break_t:
            bq = float(t)
        else:
            bq = break_t + (float(t) - break_t) / true_speed
        values[i] = float(np.interp(bq, base.times, base.values, left=0.0, right=0.0))
    donor = ActivityEnvelope(
        times=times, values=values, sample_period=base.sample_period
    )
    return base, donor, true_speed


def test_surplus_resume_credible_allows_weak_short_ads() -> None:
    """Short real ads may resume below the activity-pair 0.50 floor."""
    assert surplus_resume_credible(resume_score=0.33, slip_seconds=12.0) is True
    assert surplus_resume_credible(resume_score=0.46, slip_seconds=35.0) is True
    assert surplus_resume_credible(resume_score=0.50, slip_seconds=45.0) is True
    assert surplus_resume_credible(resume_score=0.54, slip_seconds=46.0) is False
    assert surplus_resume_credible(resume_score=0.55, slip_seconds=46.0) is True


def test_curve_walk_rejects_weak_surplus_resume() -> None:
    """A lone low-score surplus_fwd must not carve continuing dialogue.

    Continuous content with mild retime must not grow multi-second 'ads' from
    a weak surplus_fwd when no speed refine competes.
    """
    # Slightly drifted donor scale so locks wobble without a true ad insert.
    base = _pulse_envelope(200, list(range(2, 200, 4)))
    # Continuous content with mild stretch — no flat insert.
    donor_times = []
    for i in range(2, 200, 4):
        donor_times.append(int(round(i * 0.96)))
    donor = _pulse_envelope(200, donor_times)
    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=4.0,
        min_surplus_seconds=6.0,
        max_surplus_seconds=80.0,
        missing_base_fill_seconds=3.0,
    )
    # Continuous film must not grow multi-second "ads".
    assert not any(
        (s.end - s.start) >= 8.0 for s in result.unrelated_donor_intervals
    ), (
        f"unexpected surplus spans="
        f"{[(s.start, s.end) for s in result.unrelated_donor_intervals]}; "
        f"notes={result.notes[-20:]}"
    )


def test_curve_walk_refines_speed_instead_of_inventing_ad() -> None:
    """A mild mid-timeline break from wrong speed must not become surplus."""
    base, donor, true_speed = _donor_with_mid_speed_change()
    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=6.0,
        min_surplus_seconds=8.0,
        max_surplus_seconds=80.0,
        missing_base_fill_seconds=3.0,
        # Force a wrong initial speed so the walk must refine mid-way.
        speed_candidates=(1.0,),
    )
    assert not result.unrelated_donor_intervals, (
        f"speed drift must not invent ads; got {result.unrelated_donor_intervals}"
    )
    assert any("Speed refine" in n for n in result.notes), result.notes
    assert any("Break decision" in n for n in result.notes), result.notes
    refined = [lock for lock in result.locks if abs(lock.speed - true_speed) < 0.04]
    assert refined, f"expected a lock near {true_speed}; locks={result.locks}"


def test_curve_walk_framed_retime_does_not_invent_surplus() -> None:
    """Optimistic frame confirms must not turn a speed retime into a false ad."""
    base, donor, true_speed = _donor_with_mid_speed_change()

    def frame_confirm(base_t: float, donor_t: float) -> bool:
        # Agree near the continuing map under the true speed (not a jump).
        expected = true_speed * base_t if base_t > 40.0 else base_t
        return abs(donor_t - expected) <= 3.0

    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=6.0,
        min_surplus_seconds=8.0,
        max_surplus_seconds=80.0,
        missing_base_fill_seconds=3.0,
        speed_candidates=(1.0,),
        frame_confirm=frame_confirm,
    )
    assert not result.unrelated_donor_intervals, (
        f"framed retime must not invent ads; got {result.unrelated_donor_intervals}; "
        f"notes={result.notes}"
    )


def test_multi_signal_rejects_surplus_when_frames_support_continuous_map() -> None:
    """pHash agreement along the pre-jump map vetoes an activity-only surplus."""
    base, donor, (ad0, ad1) = _donor_with_ad_block()

    def frames_say_continuous(base_t: float, donor_t: float) -> bool:
        # Pretend picture still matches donor≈base (no insert) through 40..60.
        return abs(donor_t - base_t) <= 1.5

    hit = _find_forward_surplus(
        base,
        donor,
        base_time=40.0,
        offset=0.0,
        speed=1.0,
        half_window=6.0,
        period=1.0,
        min_score=0.25,
        min_surplus_seconds=6.0,
        max_surplus_seconds=80.0,
        break_score=0.18,
        donor_start=0.0,
        donor_end=99.0,
        frame_confirm=frames_say_continuous,
        confirm_seconds=6.0,
        hop_seconds=2.0,
    )
    assert hit is None
    assert _continuous_map_supported_by_frames(
        frames_say_continuous,
        donor_gap_start=ad0,
        donor_gap_end=ad1,
        speed=1.0,
        offset=0.0,
        period=1.0,
    )


def test_multi_signal_allows_surplus_when_frames_only_support_post_ad() -> None:
    """True insert: frames agree on the jumped offset, not the continuous map."""
    base, donor, (ad0, ad1) = _donor_with_ad_block()

    def frames_post_ad(base_t: float, donor_t: float) -> bool:
        return abs((donor_t - base_t) - 20.0) <= 1.0 and 38.0 <= base_t <= 46.0

    hit = _find_forward_surplus(
        base,
        donor,
        base_time=40.0,
        offset=0.0,
        speed=1.0,
        half_window=6.0,
        period=1.0,
        min_score=0.25,
        min_surplus_seconds=6.0,
        max_surplus_seconds=80.0,
        break_score=0.18,
        donor_start=0.0,
        donor_end=99.0,
        frame_confirm=frames_post_ad,
        confirm_seconds=6.0,
        hop_seconds=2.0,
    )
    assert hit is not None
    gap_start, gap_end, new_off, _score = hit
    assert gap_start == pytest.approx(ad0, abs=2.0)
    assert gap_end == pytest.approx(ad1, abs=2.0)
    assert new_off == pytest.approx(20.0, abs=1.0)


def test_curve_walk_still_finds_ad_when_speed_refine_cannot_help() -> None:
    """Real flat insert must still win over a bogus speed re-fit."""
    base, donor, (ad0, ad1) = _donor_with_ad_block()
    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=4.0,
        min_surplus_seconds=6.0,
        max_surplus_seconds=80.0,
        missing_base_fill_seconds=3.0,
    )
    assert result.unrelated_donor_intervals, "expected surplus donor span"
    assert any(
        s.start <= ad0 + 10 and s.end >= ad1 - 10
        for s in result.unrelated_donor_intervals
    )


def test_curve_walk_finds_inserted_ad_block() -> None:
    base, donor, (ad0, ad1) = _donor_with_ad_block()
    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=4.0,
        min_surplus_seconds=6.0,
        max_surplus_seconds=80.0,
        missing_base_fill_seconds=3.0,
    )
    assert result.unrelated_donor_intervals, "expected surplus donor span"
    # Flat insert is ~40..60; allow some walk/confirm slack on the edges.
    assert any(
        s.start <= ad0 + 10 and s.end >= ad1 - 10
        for s in result.unrelated_donor_intervals
    )


def test_forward_surplus_prefers_earliest_frame_supported_resume() -> None:
    """A weak true post-ad lock with frames must beat a louder later alias."""
    # Pre 0..40 match; flat insert 40..60; post resumes at donor 60 (= +20).
    # A second pulse train at donor 88 creates a high-score +48 alias.
    base = _pulse_envelope(100, list(range(2, 100, 4)))
    pre = list(range(2, 40, 4))
    post = [60 + (i - 40) for i in range(42, 100, 4)]
    alias = [88 + (i - 40) for i in range(42, 60, 4)]
    donor = _pulse_envelope(140, pre + post + alias)

    def frame_confirm(base_t: float, donor_t: float) -> bool:
        # True cut is base≈40 ↔ donor≈60; allow a couple hops of early break.
        return abs((donor_t - base_t) - 20.0) <= 1.0 and 38.0 <= base_t <= 46.0

    hit = _find_forward_surplus(
        base,
        donor,
        base_time=40.0,
        offset=0.0,
        speed=1.0,
        half_window=6.0,
        period=1.0,
        min_score=0.25,
        min_surplus_seconds=6.0,
        max_surplus_seconds=80.0,
        break_score=0.18,
        donor_start=0.0,
        donor_end=139.0,
        frame_confirm=frame_confirm,
        confirm_seconds=6.0,
        hop_seconds=2.0,
    )
    assert hit is not None
    gap_start, gap_end, new_off, _score = hit
    assert gap_start == pytest.approx(40.0, abs=1.0)
    assert gap_end == pytest.approx(60.0, abs=2.0)
    assert new_off == pytest.approx(20.0, abs=1.0)
    assert (gap_end - gap_start) < 35.0  # must not latch the +48 alias


def test_curve_walk_prefers_long_surplus_over_short_false_peak() -> None:
    """A brief mid-insert activity coincidence must not truncate a long ad."""
    # Same shape as the flat-ad fixture, but the insert is longer and contains a
    # single decoy peak that would look like a +12s resume if score-only.
    base_pulses = list(range(2, 80, 4))
    base = _pulse_envelope(80, base_pulses)
    pre = list(range(2, 40, 4))
    decoy = [52]
    post = [80 + (i - 40) for i in range(42, 80, 4)]
    donor = _pulse_envelope(120, pre + decoy + post)
    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=4.0,
        min_surplus_seconds=6.0,
        max_surplus_seconds=100.0,
        missing_base_fill_seconds=3.0,
    )
    assert result.unrelated_donor_intervals, "expected surplus donor span"
    # True insert is ~40s; a short false resume ending near the decoy (~52) must
    # not win over the full jump (surplus end near the real post train).
    assert any(
        (s.end - s.start) >= 30 and s.end >= 75
        for s in result.unrelated_donor_intervals
    )
    assert not any(
        s.end <= 60 and (s.end - s.start) < 25
        for s in result.unrelated_donor_intervals
    )


def test_backwards_refine_preserves_lock_quality() -> None:
    """Backwards refine must not walk into a weak head and collapse the score."""
    from jarvis_media_processor.alignment.curve_walk import (
        CurveLock,
        _backwards_refine_lock,
    )

    # Matching pulse train only after t=40; earlier samples are near-zero noise
    # that can still clear a very low absolute floor.
    base = _pulse_envelope(100, list(range(42, 90, 3)))
    donor = _pulse_envelope(100, list(range(42, 90, 3)))
    lock = CurveLock(
        speed=1.0,
        offset_seconds=0.0,
        base_time=48.0,
        donor_time=48.0,
        score=1.0,
    )
    refined = _backwards_refine_lock(
        base,
        donor,
        lock,
        half_window=5.0,
        period=1.0,
        hop=2.0,
        min_score=0.2,
    )
    # May step one hop before the first pulse (half-window overlap) but must
    # not collapse into the empty head.
    assert refined.base_time >= 36.0
    assert refined.score >= 0.7


def test_initial_lock_takes_earliest_confirm_not_max_score() -> None:
    """A later louder peak against the donor head must not hide an early lock."""
    # Shared early pulse train (true lock ~ offset 0). Later, a single huge
    # base spike that correlates with donor head by chance at a wrong offset.
    base_vals = np.zeros(100, dtype=np.float64)
    donor_vals = np.zeros(100, dtype=np.float64)
    for i in list(range(2, 30, 3)):
        base_vals[i] = 1.0
        base_vals[i + 1] = 0.45
        donor_vals[i] = 1.0
        donor_vals[i + 1] = 0.45
    base_vals[70] = 1.0
    base_vals[71] = 1.0
    base_vals[72] = 1.0
    donor_vals[6] = 1.0  # donor-head-ish energy for the false late correlation
    base = ActivityEnvelope(
        times=np.arange(100, dtype=np.float64),
        values=base_vals,
        sample_period=1.0,
    )
    donor = ActivityEnvelope(
        times=np.arange(100, dtype=np.float64),
        values=donor_vals,
        sample_period=1.0,
    )
    lock = find_initial_lock(
        base,
        donor,
        half_window=5.0,
        min_score=0.25,
        max_offset_seconds=80.0,
        speed_candidates=(1.0, 0.96),
    )
    assert lock is not None
    assert lock.base_time < 40.0
    assert abs(lock.offset_seconds) < 15.0


def test_curve_lock_ignores_failed_frame_confirm() -> None:
    """Initial lock is curve-based; failed pHash must not block cross-encode."""
    base, donor, _ = _donor_with_ad_block()
    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=4.0,
        min_surplus_seconds=6.0,
        max_surplus_seconds=80.0,
        frame_confirm=lambda _b, _d: False,
    )
    assert result.locks, "expected curve lock"
    assert result.unrelated_donor_intervals, "expected surplus ad span"


def test_clean_envelopes_have_no_surplus() -> None:
    base = _pulse_envelope(120, list(range(2, 120, 3)))
    donor = _pulse_envelope(120, list(range(7, 125, 3)))  # +5 offset
    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        confirm_seconds=6.0,
        min_surplus_seconds=12.0,
        max_surplus_seconds=40.0,
    )
    assert result.unrelated_donor_intervals == []


def test_missing_base_extra_scene_detected() -> None:
    """Base has an extra mid scene absent from donor."""
    # Head shared; base-only coded burst 40..52; tail shared (donor has no burst).
    base_vals = np.zeros(90, dtype=np.float64)
    donor_vals = np.zeros(78, dtype=np.float64)
    for i in list(range(2, 40, 4)):
        base_vals[i] = 1.0
        base_vals[i + 1] = 0.4
        donor_vals[i] = 1.0
        donor_vals[i + 1] = 0.4
    # Unique base-only Morse-like burst (not present on donor).
    for i, amp in zip(range(40, 52), [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 0], strict=True):
        base_vals[i] = float(amp)
    for i in range(52, 90, 4):
        base_vals[i] = 1.0
        base_vals[i + 1] = 0.4
        di = i - 12
        if 0 <= di < 78:
            donor_vals[di] = 1.0
            if di + 1 < 78:
                donor_vals[di + 1] = 0.4
    base = ActivityEnvelope(
        times=np.arange(90, dtype=np.float64),
        values=base_vals,
        sample_period=1.0,
    )
    donor = ActivityEnvelope(
        times=np.arange(78, dtype=np.float64),
        values=donor_vals,
        sample_period=1.0,
    )
    result = walk_activity_curves(
        base,
        donor,
        half_window=5.0,
        hop_seconds=1.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=3.0,
        min_surplus_seconds=8.0,
        max_surplus_seconds=40.0,
        missing_base_fill_seconds=3.0,
    )
    assert result.missing_base_intervals, "expected a missing-base gap"
    assert any(s.end - s.start >= 3.0 for s in result.missing_base_intervals)
    assert any(s.start <= 50 and s.end >= 42 for s in result.missing_base_intervals)


def test_missing_gap_credible_picture_vs_activity() -> None:
    """Picture-backed resumes reject short islands; activity-only is looser."""
    assert _missing_gap_credible(10.0, 0.95, picture_backed=True) is False
    assert _missing_gap_credible(18.0, 0.95, picture_backed=True) is False
    assert _missing_gap_credible(22.0, 0.70, picture_backed=True) is True
    assert _missing_gap_credible(22.0, 0.60, picture_backed=True) is False
    assert _missing_gap_credible(32.0, 0.50, picture_backed=True) is True
    assert _missing_gap_credible(10.0, 0.70, picture_backed=False) is True
    assert _missing_gap_credible(10.0, 0.50, picture_backed=False) is False


def _shared_then_base_gap(
    *,
    head: int = 40,
    gap: int = 32,
    tail: int = 40,
) -> tuple[ActivityEnvelope, ActivityEnvelope]:
    """Matching pulse trains with a base-only mid stretch of ``gap`` seconds."""
    donor_len = head + tail
    base_len = head + gap + tail
    base_vals = np.zeros(base_len, dtype=np.float64)
    donor_vals = np.zeros(donor_len, dtype=np.float64)
    for i in range(2, head, 4):
        base_vals[i] = 1.0
        base_vals[i + 1] = 0.4
        donor_vals[i] = 1.0
        donor_vals[i + 1] = 0.4
    # Distinct base-only content so the walk cannot soft-match inside the gap.
    for i in range(head, head + gap):
        base_vals[i] = 0.15 if (i % 7) == 0 else 0.0
    for i in range(0, tail, 4):
        bi = head + gap + i
        di = head + i
        base_vals[bi] = 1.0
        if bi + 1 < base_len:
            base_vals[bi + 1] = 0.4
        donor_vals[di] = 1.0
        if di + 1 < donor_len:
            donor_vals[di + 1] = 0.4
    return (
        ActivityEnvelope(
            times=np.arange(base_len, dtype=np.float64),
            values=base_vals,
            sample_period=1.0,
        ),
        ActivityEnvelope(
            times=np.arange(donor_len, dtype=np.float64),
            values=donor_vals,
            sample_period=1.0,
        ),
    )


def test_find_forward_missing_requires_frames_when_available() -> None:
    """With a frame bank, activity-only aliases must not invent a resume."""
    base, donor = _shared_then_base_gap(gap=32)
    # Frames never agree → must refuse even if activity would match later.
    hit = _find_forward_missing(
        base,
        donor,
        break_base=38.0,
        break_donor=38.0,
        speed=1.0,
        offset=0.0,
        half_window=5.0,
        period=1.0,
        min_score=0.25,
        min_missing_seconds=6.0,
        max_ahead=80.0,
        confirm_seconds=3.0,
        hop_seconds=1.0,
        frame_confirm=lambda _b, _d: False,
    )
    assert hit is None


def test_find_forward_missing_accepts_framed_long_gap() -> None:
    """Picture-backed resume after a ~30s base cut is accepted."""
    base, donor = _shared_then_base_gap(gap=32)
    resume_base = 40.0 + 32.0

    def frames_ok(base_t: float, donor_t: float) -> bool:
        return abs(base_t - resume_base) <= 2.0 and abs(donor_t - 40.0) <= 3.0

    hit = _find_forward_missing(
        base,
        donor,
        break_base=38.0,
        break_donor=38.0,
        speed=1.0,
        offset=0.0,
        half_window=5.0,
        period=1.0,
        min_score=0.25,
        min_missing_seconds=6.0,
        max_ahead=80.0,
        confirm_seconds=3.0,
        hop_seconds=1.0,
        frame_confirm=frames_ok,
    )
    assert hit is not None
    resume_t, score, resume_donor = hit
    assert resume_t - 38.0 >= 30.0
    assert score >= 0.5
    assert abs(resume_donor - 40.0) <= 4.0


def test_find_forward_missing_rejects_short_framed_island() -> None:
    """Brief framed agreements (<20s) are treated as jitter, not missing-base."""
    base, donor = _shared_then_base_gap(gap=32)

    def frames_ok_short(base_t: float, donor_t: float) -> bool:
        # Agree only on a short 8s jump — classic cross-encode alias.
        return abs(base_t - 46.0) <= 1.0 and abs(donor_t - 38.0) <= 4.0

    assert (
        _find_forward_missing(
            base,
            donor,
            break_base=38.0,
            break_donor=38.0,
            speed=1.0,
            offset=0.0,
            half_window=5.0,
            period=1.0,
            min_score=0.25,
            min_missing_seconds=6.0,
            max_ahead=80.0,
            confirm_seconds=3.0,
            hop_seconds=1.0,
            frame_confirm=frames_ok_short,
        )
        is None
    )

    def frames_ok_fifteen(base_t: float, donor_t: float) -> bool:
        # 15s framed resume — previously accepted; now below the 20s floor.
        return abs(base_t - 53.0) <= 1.0 and abs(donor_t - 38.0) <= 4.0

    assert (
        _find_forward_missing(
            base,
            donor,
            break_base=38.0,
            break_donor=38.0,
            speed=1.0,
            offset=0.0,
            half_window=5.0,
            period=1.0,
            min_score=0.25,
            min_missing_seconds=6.0,
            max_ahead=80.0,
            confirm_seconds=3.0,
            hop_seconds=1.0,
            frame_confirm=frames_ok_fifteen,
        )
        is None
    )


def test_filter_pairs_excluding_donor() -> None:
    pairs = [
        TimePair(1.0, 1.0, 1.0, "video_match"),
        TimePair(2.0, 5.0, 1.0, "video_match"),
        TimePair(3.0, 9.0, 1.0, "video_match"),
    ]
    kept = filter_pairs_excluding_donor(pairs, [(4.0, 6.0)])
    assert [p.donor_time for p in kept] == [1.0, 9.0]


def test_split_segment_excludes_ad_and_plan_leaves_silence() -> None:
    segment = AlignmentSegment(
        base_start=0.0,
        base_end=10.0,
        donor_start=0.0,
        donor_end=10.0,
        speed=1.0,
        offset_seconds=0.0,
        confidence=0.9,
    )
    exclude = [
        TimelineInterval(
            start=3.0, end=5.0, timeline="donor", reason="curve_break_surplus_donor"
        )
    ]
    parts = split_segment_excluding_donor(segment, exclude)
    assert len(parts) == 2
    assert parts[0].donor_end == pytest.approx(3.0)
    assert parts[1].donor_start == pytest.approx(5.0)

    doc = AlignmentDocument(
        strategy=SyncStrategyLevel.CONSTANT_OFFSET,
        confidence=0.9,
        global_offset_seconds=0.0,
        global_speed=1.0,
        segments=[segment],
        unrelated_donor_intervals=exclude,
    )
    placements, _skipped = plan_placements(
        doc, min_segment_seconds=0.05, crossfade_seconds=0.0
    )
    assert len(placements) == 2
    covered = sorted((p.base_start, p.base_end) for p in placements)
    assert covered[0][1] <= 3.0 + 1e-6
    assert covered[1][0] >= 5.0 - 1e-6


def test_apply_unrelated_records_missing_base() -> None:
    doc = AlignmentDocument(
        strategy=SyncStrategyLevel.CONSTANT_OFFSET,
        confidence=0.8,
        segments=[
            AlignmentSegment(
                base_start=0.0,
                base_end=6.0,
                donor_start=0.0,
                donor_end=6.0,
                confidence=0.8,
            )
        ],
    )
    apply_unrelated_to_document(
        doc,
        [
            TimelineInterval(
                start=2.0,
                end=4.0,
                timeline="donor",
                reason="curve_break_surplus_donor",
            )
        ],
        missing_base=[
            TimelineInterval(
                start=10.0,
                end=14.0,
                timeline="base",
                reason="curve_break_missing_base",
            )
        ],
    )
    assert len(doc.unrelated_donor_intervals) == 1
    assert len(doc.missing_base_intervals) == 1
    assert len(doc.segments) == 2


def test_apply_unrelated_does_not_carve_piecewise_diagnostic_gaps() -> None:
    """Missing-base alone must not carve using piecewise-inferred unrelated.

    Iron Giant-class failure: visual-first piecewise stamps many diagnostic
    ``unrelated_donor_intervals``, then detect calls ``apply_unrelated`` because
    curve-walk ``missing_base`` is non-empty. Merging those diagnostics into the
    carve set destroyed ~90% coverage. Only trusted surplus (explicit intervals)
    may carve.
    """
    doc = AlignmentDocument(
        strategy=SyncStrategyLevel.PIECEWISE,
        confidence=0.8,
        segments=[
            AlignmentSegment(
                base_start=0.0,
                base_end=100.0,
                donor_start=0.0,
                donor_end=100.0,
                speed=1.0,
                offset_seconds=0.0,
                confidence=0.8,
            )
        ],
        # Piecewise diagnostic "gaps" that are NOT curve-walk ads.
        unrelated_donor_intervals=[
            TimelineInterval(
                start=5.0,
                end=95.0,
                timeline="donor",
                reason="offset_discontinuity_diagnostic",
            )
        ],
    )
    apply_unrelated_to_document(
        doc,
        [],  # no trusted curve-walk surplus
        missing_base=[
            TimelineInterval(
                start=200.0,
                end=210.0,
                timeline="base",
                reason="curve_break_missing_base",
            )
        ],
    )
    covered = sum(s.base_end - s.base_start for s in doc.segments)
    assert covered == pytest.approx(100.0)
    assert len(doc.segments) == 1
    assert len(doc.missing_base_intervals) == 1
    # Trusted carve list stays empty; diagnostics are not promoted to exclusions.
    assert doc.unrelated_donor_intervals == []
    assert any("diagnostic" in n.lower() or "not carved" in n.lower() for n in doc.notes)


def test_find_forward_missing_still_accepts_sustained_frame_resume() -> None:
    """A real picture-backed cut remains detectable after continuity checks."""
    base, donor = _shared_then_base_gap(gap=32)
    resume_base = 72.0

    def frames_ok(base_t: float, donor_t: float) -> bool:
        return abs(base_t - resume_base) <= 2.0 and abs(donor_t - 40.0) <= 3.0

    hit = _find_forward_missing(
        base,
        donor,
        break_base=38.0,
        break_donor=38.0,
        speed=1.0,
        offset=0.0,
        half_window=5.0,
        period=1.0,
        min_score=0.25,
        min_missing_seconds=6.0,
        max_ahead=80.0,
        confirm_seconds=6.0,
        hop_seconds=1.0,
        frame_confirm=frames_ok,
    )
    assert hit is not None
    assert hit[0] - 38.0 >= 30.0


def _shared_low_activity_dip(
    *,
    length: int = 220,
    dip_start: int = 80,
    dip_end: int = 150,
) -> tuple[ActivityEnvelope, ActivityEnvelope]:
    """Shared pulse train with a quiet correlated dialogue stretch."""
    values = np.zeros(length, dtype=np.float64)
    for i in range(2, length - 2, 4):
        values[i] = 1.0
        values[i + 1] = 0.4
    for i in range(dip_start, dip_end):
        values[i] = 0.04 if (i % 5) else 0.08
    times = np.arange(length, dtype=np.float64)
    base = ActivityEnvelope(times=times, values=values.copy(), sample_period=1.0)
    donor = ActivityEnvelope(times=times.copy(), values=values.copy(), sample_period=1.0)
    return base, donor


def test_retract_false_missing_catchup_restores_pre_break_map() -> None:
    """Surplus that restores the pre-missing map is a catch-up, not an ad."""
    unrelated = [
        TimelineInterval(
            start=10.0,
            end=20.0,
            timeline="donor",
            reason="curve_break_surplus_donor",
        )
    ]
    missing = [
        TimelineInterval(
            start=100.0,
            end=160.0,
            timeline="base",
            reason="curve_break_missing_base",
        )
    ]
    notes: list[str] = []
    pending = {
        "resume_base": 160.0,
        "missing_gap": 80.0,
        "pre_speed": 1.0,
        "pre_offset": 0.0,
        "unrelated_len": 0,
        "missing_len": 1,
    }
    restored = _retract_false_missing_catchup(
        pending,
        base_time=180.0,
        speed=1.0,
        offset=0.0,
        unrelated=unrelated,
        missing_base=missing,
        notes=notes,
    )
    assert restored == (1.0, 0.0)
    assert missing == []
    assert unrelated == []
    assert any("Retracted missing" in n for n in notes)


def test_retract_false_missing_catchup_keeps_late_real_surplus() -> None:
    """A surplus long after a missing resume is not treated as catch-up."""
    unrelated = [
        TimelineInterval(
            start=10.0,
            end=20.0,
            timeline="donor",
            reason="curve_break_surplus_donor",
        )
    ]
    missing = [
        TimelineInterval(
            start=100.0,
            end=160.0,
            timeline="base",
            reason="curve_break_missing_base",
        )
    ]
    pending = {
        "resume_base": 160.0,
        "missing_gap": 80.0,
        "pre_speed": 1.0,
        "pre_offset": 0.0,
        "unrelated_len": 0,
        "missing_len": 1,
    }
    restored = _retract_false_missing_catchup(
        pending,
        base_time=320.0,
        speed=1.0,
        offset=0.0,
        unrelated=unrelated,
        missing_base=missing,
        notes=[],
    )
    assert restored is None
    assert len(missing) == 1
    assert len(unrelated) == 1


def test_continuous_map_recovers_after_low_activity_dip() -> None:
    base, donor = _shared_low_activity_dip()
    assert _continuous_map_recovers_in_span(
        base,
        donor,
        base_start=80.0,
        base_end=170.0,
        maps=[(1.0, 0.0)],
        half_window=6.0,
        period=1.0,
        hop=2.0,
        min_score=0.25,
        confirm_seconds=6.0,
    )


def test_continuous_map_does_not_recover_inside_real_missing() -> None:
    base, donor = _shared_then_base_gap(gap=32)
    assert not _continuous_map_recovers_in_span(
        base,
        donor,
        base_start=40.0,
        base_end=72.0,
        maps=[(1.0, 0.0)],
        half_window=5.0,
        period=1.0,
        hop=1.0,
        min_score=0.25,
        confirm_seconds=3.0,
    )


def test_curve_walk_low_activity_dip_is_not_missing_or_surplus() -> None:
    """Quiet shared dialogue must not be carved as missing-base or surplus."""
    base, donor = _shared_low_activity_dip()

    def frames_true_map(base_t: float, donor_t: float) -> bool:
        return abs(donor_t - base_t) <= 1.5

    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=6.0,
        min_surplus_seconds=8.0,
        max_surplus_seconds=80.0,
        missing_base_fill_seconds=3.0,
        frame_confirm=frames_true_map,
    )
    assert not any(
        (s.end - s.start) >= 8.0 for s in result.missing_base_intervals
    ), (
        f"unexpected missing={[(s.start, s.end) for s in result.missing_base_intervals]}; "
        f"notes={result.notes[-20:]}"
    )
    assert not any(
        (s.end - s.start) >= 8.0 for s in result.unrelated_donor_intervals
    ), (
        f"unexpected surplus={[(s.start, s.end) for s in result.unrelated_donor_intervals]}; "
        f"notes={result.notes[-20:]}"
    )


def test_maps_picture_support_detects_continuous_shared_span() -> None:
    def frames_true_map(base_t: float, donor_t: float) -> bool:
        return abs(donor_t - base_t) <= 1.5

    assert _maps_picture_support_base_span(
        frames_true_map,
        maps=[(1.0, 0.0), (0.92, 20.0)],
        base_start=80.0,
        base_end=150.0,
        hop=2.0,
    )
    assert _maps_picture_support_donor_gap(
        frames_true_map,
        maps=[(1.0, 0.0)],
        donor_gap_start=80.0,
        donor_gap_end=140.0,
        hop=2.0,
    )


def test_maps_picture_support_rejects_held_or_jumped_map() -> None:
    def frames_held(base_t: float, donor_t: float) -> bool:
        return abs(donor_t - 80.0) <= 1.5

    assert not _maps_picture_support_base_span(
        frames_held,
        maps=[(1.0, 0.0)],
        base_start=80.0,
        base_end=150.0,
        hop=2.0,
    )
    assert not _maps_picture_support_donor_gap(
        frames_held,
        maps=[(1.0, 0.0)],
        donor_gap_start=90.0,
        donor_gap_end=140.0,
        hop=2.0,
    )


def test_best_activity_map_near_recovers_slipped_donor() -> None:
    times = np.arange(220, dtype=np.float64)
    values = np.sin(times * 0.37) + 0.35 * np.sin(times * 0.11)
    base = ActivityEnvelope(times=times, values=values.copy(), sample_period=1.0)
    donor = ActivityEnvelope(times=times.copy(), values=values.copy(), sample_period=1.0)
    speed, offset = _best_activity_map_near(
        base,
        donor,
        base_time=40.0,
        donor_guess=52.0,
        speed=1.0,
        half_window=6.0,
        period=1.0,
        radius=20,
    )
    assert speed == pytest.approx(1.0)
    assert offset == pytest.approx(0.0, abs=1.5)


def test_picture_grid_supports_slipped_continuous_map() -> None:
    def frames_true_map(base_t: float, donor_t: float) -> bool:
        return abs(donor_t - base_t) <= 1.5

    assert _picture_grid_supports_base_span(
        frames_true_map,
        speed=0.92,
        title_speed=1.0,
        break_base=80.0,
        break_donor=98.0,
        base_end=140.0,
        hop=2.0,
    )
    assert not _picture_grid_supports_base_span(
        lambda _b, _d: False,
        speed=1.0,
        title_speed=1.0,
        break_base=80.0,
        break_donor=80.0,
        base_end=140.0,
        hop=2.0,
    )


def test_curve_walk_rejects_missing_when_frames_support_continuous_map() -> None:
    """A picture-continuous shared span is not missing-base, even after a dip."""
    base, donor = _shared_low_activity_dip()

    def frames_true_map(base_t: float, donor_t: float) -> bool:
        return abs(donor_t - base_t) <= 1.5

    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=6.0,
        min_surplus_seconds=8.0,
        max_surplus_seconds=80.0,
        missing_base_fill_seconds=3.0,
        frame_confirm=frames_true_map,
    )
    assert not any(
        (s.end - s.start) >= 8.0 for s in result.missing_base_intervals
    ), (
        f"unexpected missing={[(s.start, s.end) for s in result.missing_base_intervals]}; "
        f"notes={result.notes[-20:]}"
    )


def test_curve_walk_suppresses_leftover_missing_after_continuity_reject() -> None:
    """A shifted island of a rejected shared span must not be carved later."""
    base, donor = _shared_low_activity_dip()

    def frames_true_map(base_t: float, donor_t: float) -> bool:
        return abs(donor_t - base_t) <= 1.5

    result = walk_activity_curves(
        base,
        donor,
        half_window=6.0,
        hop_seconds=2.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=6.0,
        min_surplus_seconds=8.0,
        max_surplus_seconds=80.0,
        missing_base_fill_seconds=3.0,
        frame_confirm=frames_true_map,
    )
    assert not any(
        (s.end - s.start) >= 8.0 for s in result.missing_base_intervals
    ), (
        f"unexpected missing={[(s.start, s.end) for s in result.missing_base_intervals]}; "
        f"notes={result.notes[-20:]}"
    )
    assert any("Rejected missing" in note for note in result.notes) or not any(
        "Missing base" in note for note in result.notes
    )
    if any("Rejected missing" in note for note in result.notes):
        assert not any("Missing base" in note for note in result.notes)


def test_best_tracking_continuity_map_prefers_recovered_title_lock() -> None:
    """A drifted guess should snap back to the title map that still tracks."""
    base, donor = _shared_low_activity_dip()

    def frames_true_map(base_t: float, donor_t: float) -> bool:
        return abs(donor_t - base_t) <= 1.5

    recovered = _best_tracking_continuity_map(
        base,
        donor,
        maps=[(1.0, 0.0), (0.92, 18.0), (1.0, 12.0)],
        base_start=80.0,
        base_end=150.0,
        half_window=6.0,
        period=1.0,
        hop=2.0,
        min_score=0.25,
        confirm_seconds=6.0,
        frame_confirm=frames_true_map,
        break_donor=98.0,
        title_speed=1.0,
    )
    assert recovered is not None
    assert recovered[0] == pytest.approx(1.0)
    assert recovered[1] == pytest.approx(0.0, abs=1.5)
    assert (
        _best_tracking_continuity_map(
            base,
            donor,
            maps=[(0.92, 40.0)],
            base_start=80.0,
            base_end=150.0,
            half_window=6.0,
            period=1.0,
            hop=2.0,
            min_score=0.25,
            confirm_seconds=6.0,
            frame_confirm=lambda _b, _d: False,
            break_donor=120.0,
            title_speed=1.0,
        )
        is None
    )
    assert _map_tracks_at_break(
        base,
        donor,
        speed=1.0,
        offset=0.0,
        break_base=40.0,
        half_window=6.0,
        period=1.0,
        min_score=0.25,
    )
    assert not _map_tracks_at_break(
        base,
        donor,
        speed=0.92,
        offset=40.0,
        break_base=80.0,
        half_window=6.0,
        period=1.0,
        min_score=0.25,
    )


def test_curve_walk_keeps_real_missing_when_frames_do_not_support_map() -> None:
    """A real base-only scene stays missing when picture does not track through it."""
    base, donor = _shared_then_base_gap(gap=32)

    def frames_after_cut(base_t: float, donor_t: float) -> bool:
        if base_t < 40.0:
            return abs(donor_t - base_t) <= 1.5
        if base_t >= 72.0:
            return abs(donor_t - (base_t - 32.0)) <= 1.5
        return False

    result = walk_activity_curves(
        base,
        donor,
        half_window=5.0,
        hop_seconds=1.0,
        min_score=0.25,
        break_score=0.18,
        confirm_seconds=3.0,
        min_surplus_seconds=8.0,
        max_surplus_seconds=40.0,
        missing_base_fill_seconds=3.0,
        frame_confirm=frames_after_cut,
    )
    assert result.missing_base_intervals, (
        f"expected missing-base; notes={result.notes[-20:]}"
    )
    assert any(s.end - s.start >= 8.0 for s in result.missing_base_intervals)


def test_updated_title_lock_keeps_healthy_offset_across_slip_and_wander() -> None:
    """A wandered donor time must not replace the last healthy title lock."""
    assert _updated_title_lock_after_refine(
        title_speed=0.96,
        title_offset=-2.96,
        speed=0.96,
        offset=-2.40,
        base_time=2784.0,
    ) == (0.96, -2.40)
    assert _updated_title_lock_after_refine(
        title_speed=0.96,
        title_offset=-2.96,
        speed=0.96,
        offset=11.20,
        base_time=2784.0,
    ) == (0.96, -2.96)
    assert _updated_title_lock_after_refine(
        title_speed=0.96,
        title_offset=-2.96,
        speed=1.08,
        offset=-320.88,
        base_time=2666.0,
    ) == (0.96, -2.96)
    assert _updated_title_lock_after_refine(
        title_speed=0.96,
        title_offset=-4.16,
        speed=1.04,
        offset=-280.80,
        base_time=3466.0,
    ) == (0.96, -4.16)
    # PAL titles often open at 1.0 and later settle onto 0.96.
    settled = _updated_title_lock_after_refine(
        title_speed=1.0,
        title_offset=0.0,
        speed=0.96,
        offset=6.48,
        base_time=162.0,
    )
    assert settled[0] == pytest.approx(0.96)
    assert settled[1] == pytest.approx(6.48)


def _unique_shared_low_activity_dip(
    *,
    length: int = 220,
    dip_start: int = 80,
    dip_end: int = 150,
) -> tuple[ActivityEnvelope, ActivityEnvelope]:
    """Shared unique envelope with a quiet correlated stretch."""
    times = np.arange(length, dtype=np.float64)
    values = 0.55 + 0.35 * np.sin(times * 0.37) + 0.15 * np.sin(times * 1.13)
    values = np.clip(values, 0.05, 1.0)
    values[dip_start:dip_end] *= 0.08
    base = ActivityEnvelope(times=times, values=values.copy(), sample_period=1.0)
    donor = ActivityEnvelope(times=times.copy(), values=values.copy(), sample_period=1.0)
    return base, donor


def test_title_lock_recovers_after_slipped_low_activity_dip() -> None:
    """After a quiet shared stretch, the remembered title lock rematches."""
    base, donor = _unique_shared_low_activity_dip()

    def frames_true_map(base_t: float, donor_t: float) -> bool:
        return abs(donor_t - base_t) <= 1.5

    assert _title_lock_recovers_after_resume(
        base,
        donor,
        title_speed=1.0,
        title_offset=0.0,
        current_speed=1.0,
        current_offset=12.0,
        resume_base=156.0,
        half_window=6.0,
        period=1.0,
        min_score=0.25,
        frame_confirm=frames_true_map,
    )
    assert not _title_lock_recovers_after_resume(
        base,
        donor,
        title_speed=1.0,
        title_offset=0.0,
        current_speed=1.0,
        current_offset=0.0,
        resume_base=156.0,
        half_window=6.0,
        period=1.0,
        min_score=0.25,
        frame_confirm=frames_true_map,
    )


def test_title_lock_does_not_recover_after_real_missing() -> None:
    """A real cut leaves the pre-break title lock desynced at resume."""
    base, donor = _shared_then_base_gap(gap=32)

    def frames_after_cut(base_t: float, donor_t: float) -> bool:
        if base_t < 40.0:
            return abs(donor_t - base_t) <= 1.5
        if base_t >= 72.0:
            return abs(donor_t - (base_t - 32.0)) <= 1.5
        return False

    assert not _title_lock_recovers_after_resume(
        base,
        donor,
        title_speed=1.0,
        title_offset=0.0,
        current_speed=1.0,
        current_offset=0.0,
        resume_base=72.0,
        half_window=5.0,
        period=1.0,
        min_score=0.25,
        frame_confirm=frames_after_cut,
    )
