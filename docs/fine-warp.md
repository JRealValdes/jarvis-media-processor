# Post-reconstruct fine-warp

After `jmp align` + `jmp reconstruct`, donor audio sits on the base timeline but can still show residual A/V lag (tenths of a second up to ~1 s in hard cross-encode / cross-language cases). `jmp fine-warp` estimates a slowly varying lag field `L(t)` against **base audio stream 0** and remaps the reconstructed WAV with `out[t] = recon[t + L(t)]` before mux.

This pass does **not** re-detect surplus ads or missing-base gaps. Structure comes from alignment; fine-warp only trims residual timing.

## Pipeline position

```text
align → reconstruct → fine-warp → mux → sync audit → [residual correct]
```

`jmp job` / `batch` / `schedule` run fine-warp by default, including after a head/tail lock recipe (`--skip-fine-warp` disables it). The standalone `jmp fine-warp` command is unchanged. If the post-mux audit still fails on a smooth residual, the job warps the grafted track from the audit lag field, remuxes, and audits again.

```bash
uv run jmp fine-warp path/to/base.mkv .jmp/reconstruct/donor_on_base.wav -w .jmp/fine-warp
uv run jmp mux path/to/base.mkv .jmp/fine-warp/donor_on_base_fine.wav -o out.mkv
```

Artifacts under the workspace:

| File | Role |
|------|------|
| `base_track0_fine_warp.wav` | Base track 0 extract (reference) |
| `donor_on_base_fine.wav` | Warped reconstructed audio (optional RMS match to base) |
| `fine_warp_plan.json` | Dense lag knots + notes (debug) |

## How it works (mental model)

1. **Comparable envelopes** — loudness-normalize both tracks, band-pass (~300–6000 Hz), then onset/flux energy. Shared FX and attacks correlate better than cross-language dialogue RMS.
2. **Coarse constant-bias probe (optional, default on)** — sparse wide search (±`JMP_FINE_WARP_COARSE_MAX_LAG_SECONDS`, default 3 s). When a gated majority of trusted probes show a near-constant residual **outside** the dense ±max_lag band, apply that constant `L0` once, then continue with dense residual. Quiet titles with small residuals never escalate (dense-only behavior unchanged). Set coarse max ≤ dense max (or 0) to disable.
3. **Dense local lag search** — every few seconds, find best lag within ±`JMP_FINE_WARP_MAX_LAG_SECONDS` (default 1 s) via envelope correlation; score margin vs lag=0 and a wider context window.
4. **Pillars** — keep only steps with enough confidence **and** absolute correlation (reject thin “best of a flat neighborhood” peaks). Pillars that disagree strongly with the robust median lag are dropped so mid/late film does not wash a coherent residual toward zero.
5. **Interpolate** — low-confidence steps inherit adjacent pillars. They must **not** snap to a film-wide prior of mixed signs (that can push the wrong direction).
6. **Apply** — continuous `L(t)` on the reconstructed WAV (after optional `L0`).
7. **Polish pass (optional, default ±0.25 s)** — re-estimate a **narrow** residual field on the warped audio and apply again. Trims tenths-of-a-second leftovers without reopening a wide search.
8. **RMS match (optional, default on)** — one scalar gain so grafted **active-region** RMS ≈ base (silence-gated); does not change timing.

Design lessons (general, not title-specific): do not snap dialogue landmarks 1:1; do not leave accept/reject islands that fall back to `L=0` next to corrected regions; do not fall back to a single global lag for the whole runtime.

## Knobs (`JMP_FINE_WARP_*`)

See `Settings` in `jarvis_media_processor.config.settings`. Important ones:

| Variable | Default | Role |
|----------|---------|------|
| `MAX_LAG_SECONDS` | `1.0` | Dense search radius per window |
| `COARSE_MAX_LAG_SECONDS` | `3.0` | Sparse probe cap; escalate constant bias when gated (`≤ max_lag` or `0` disables) |
| `COARSE_STEP_SECONDS` | `30.0` | Sparse probe center step |
| `EDGE_SATURATION_TRIGGER` | `0.35` | Min fraction of trusted probes outside dense band to escalate |
| `WINDOW_SECONDS` | `4.0` | Local correlation window |
| `STEP_SECONDS` | `2.0` | Dense grid step |
| `CONTEXT_WINDOW_SECONDS` | `10.0` | Big-picture improvement vs lag=0 |
| `CONFIDENCE_TAU` | `0.08` | Min confidence to be a pillar |
| `MIN_PILLAR_SCORE` | `0.4` | Min absolute correlation to be a pillar |
| `SMOOTH_SECONDS` | `20.0` | Smooth among pillars only |
| `BAND_LOW_HZ` / `BAND_HIGH_HZ` | `300` / `6000` | Band before onset envelope |
| `POLISH_MAX_LAG_SECONDS` | `0.25` | Second-pass residual band (`0` disables) |
| `MATCH_RMS_TO_BASE` | `true` | One scalar gain vs base active-region RMS |

## When another title goes wrong

Inspect `fine_warp_plan.json` and compare base track 0 vs `donor_on_base.wav` (pre-warp) and `donor_on_base_fine.wav` (post-warp) around the bad timestamp.

| Symptom | Likely cause | Where to look / what to try |
|---------|--------------|-----------------------------|
| Alternating “perfect / early / late” | Sparse islands or wrong fallback (prior / zero gaps) | Knot density; ensure weak regions **interpolate pillars**, not a film-wide prior |
| Whole stretch late or early by ~constant | Under/over pillar lag; prior pull too strong | Raw local lag at a clear FX hit vs applied `lag_seconds`; lower `PRIOR_WEIGHT` |
| Still off by ~1–2 s after fine-warp | Residual larger than dense ±max_lag; coarse probe did not escalate (or align placed the chunk wrong) | Check `fine_warp_plan.json` for `escalated` / `coarse_lag_seconds`; widen coarse cap only if probe notes show saturation; if coarse is flat, fix alignment first |
| Dialogue scenes worse, FX scenes fine | Envelope still speech-dominated | Raise band low / rely more on onsets; raise `MIN_PILLAR_SCORE` |
| Almost no change vs reconstruct | Too few pillars | Plan notes (`Lag pillars=N/...`); loosen tau/score slightly or check extract SR/channels |
| Correction in the **wrong direction** | Sign of `L` misapplied or fallback to a prior with opposite sign | Confirm `out[t]=recon[t+L]` with a known late/early click; never gate weak steps to a global median of mixed signs |
| Good lock just before a line, line itself late | Smooth/prior bled away from a strong pillar into a weak window | Pillar interp should hold ~pillar lag across the weak span; check knots at ±20 s |

### Debug recipe

1. Note the timecode (base timeline).
2. On **reconstruct** (not fine) audio, sweep local lag ±1 s with the same onset envelopes; record best lag and score vs lag=0.
3. Read applied `L` from `fine_warp_plan.json` at that time.
4. If (2) is strong and (3) disagrees → field / pillar / prior bug. If (2) is weak/flat → do not trust fine-warp there; improve align or accept content mismatch.
5. Re-mux only after `donor_on_base_fine.wav` changes.

## Related

- Product / sync strategy: GitHub [#16](https://github.com/JRealValdes/jarvis-media-processor/issues/16)
- Fine-warp feature tracking: GitHub [#49](https://github.com/JRealValdes/jarvis-media-processor/issues/49)
