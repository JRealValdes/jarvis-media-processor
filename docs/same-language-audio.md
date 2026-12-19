# Same-language audio alignment

When base and donor match audio are the same language, landmark pairing can
use the waveforms directly. Unconstrained Cartesian pairs still fail: repeated
music locks onto the wrong monotonic chain, and RMS peaks sit after the true
onset. This path is inferred when match languages are equal, or forced with
`jmp align --same-language-audio`.

It does **not** replace visual matching, curve-walk, reconstruct, or fine-warp.
It only changes how audio evidence is built and how a same-language affine is
refined before those later stages.

## What the aligner does

1. **Prior.** Duration ratio gives a coarse speed (`donor / base`), snapped to
   a nearby film/PAL seed when close. Landmark votes then refine the offset
   near that diagonal.
2. **Constrained pairs.** Landmarks pair only inside a window around
   `donor ≈ speed × base + offset`. Onset-flux windows search a residual along
   the same diagonal, with a continuity penalty. Ambiguous or weak windows are
   dropped rather than forced into the fit.
3. **Coarse lag.** If the model is still a single constant speed/offset, a
   sparse onset probe can bake a film-wide residual into the offset
   (`offset' = offset + speed × L`). Piecewise visual-first maps skip this bake
   and rely on the continuity walk plus fine-warp.
4. **Continuity walk.** Each long keep is walked forward and backward from a
   lock. A steady lag slope becomes a small speed/offset correction. A
   sustained lag step, or a lock loss followed by a new plateau, splits the
   keep into two offsets at the same speed.
5. **Lag-step gap.** The donor stays continuous across the split. The base gap
   is marked **uncertain**, not `missing_base`. Reconstruct leaves silence
   there. Seam closing is skipped so the two offsets are not stretched back
   into one map.

## Rules that must stay general

- Do not hard-code cue times, delays, or per-title offsets.
- Do not fill a lag-step gap from the base track into a dub. That injects the
  wrong language at the seam. Filling is only for explicit `missing_base`
  intervals (donor unusable), and only from the chosen base stream.
- Reconstruct must stretch by `placement.speed`. If `donor_end` was clamped at
  EOF, stretching the short donor span to the declared base window silently
  slows the audio and creates late drift after the cut.
- Decode analysis and reconstruct WAVs on the **container timeline**
  (`aresample=async=1:first_pts=0`). A sequential decode that drops frames
  makes every later timestamp early, even when packet counts look plausible
  on a raw elementary stream.
- Same-language onset lock (donor vs the matching base language) is the
  reliable residual. Cross-language onset or waveform match of a dub against
  the picture track is often weak or multi-peaked; do not treat a single
  cross-language peak as a sync authority.
- A damaged donor span is a media problem, not a lag-step. Keep usable donor
  audio until the damage starts. Do not start a base fill early just because
  a nearby mark was approximate: the base track may itself be silent there.
- Fine-warp still only trims a dense residual lag field. It does not rediscover
  ads, recompute segment speeds, or snap dialogue landmarks one-to-one.

## Out of scope for this path

- Manual silence-break anchors or hand lag curves for one export
- Using one language's donor as fill for another language's damaged span
- Changing golden regression anchors unless listen-OK behavior intentionally
  changes

Pipeline context: [graft-pipeline.md](graft-pipeline.md). Fine-warp limits:
[fine-warp.md](fine-warp.md).
