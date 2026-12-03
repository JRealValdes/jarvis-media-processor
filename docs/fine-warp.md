# Post-reconstruct fine-warp

After `jmp align` + `jmp reconstruct`, donor audio sits on the base timeline but can still show residual A/V lag (tenths of a second up to ~1 s in hard cross-encode / cross-language cases). `jmp fine-warp` estimates a slowly varying lag field `L(t)` against **base audio stream 0** and remaps the reconstructed WAV with `out[t] = recon[t + L(t)]` before mux.

This pass does **not** re-detect surplus ads or missing-base gaps. Structure comes from alignment; fine-warp only trims residual timing.

## Pipeline position

```text
align → reconstruct → fine-warp → mux
```

```bash
uv run jmp fine-warp path/to/base.mkv .jmp/reconstruct/donor_on_base.wav -w .jmp/fine-warp
uv run jmp mux path/to/base.mkv .jmp/fine-warp/donor_on_base_fine.wav -o out.mkv
```

Artifacts under the workspace:

| File | Role |
|------|------|
| `base_track0_fine_warp.wav` | Base track 0 extract (reference) |
| `donor_on_base_fine.wav` | Warped reconstructed audio |
| `fine_warp_plan.json` | Dense lag knots + clear landmarks (debug) |

## How it works (mental model)

1. **Comparable envelopes** — loudness-normalize both tracks, band-pass (~300–6000 Hz), then onset/flux energy. Shared FX and attacks correlate better than cross-language dialogue RMS.
2. **Clear shared landmarks** — prominent, mutually matched onset peaks (explosions, isolated hits, sharp coincident attacks). These are the **only** lag pillars. Not a 1:1 dialogue-landmark snap; weak/ambiguous peaks are ignored. Search-edge saturations are rejected.
3. **Interpolate between landmarks** — when two consecutive landmarks are within `JMP_FINE_WARP_MAX_INTERP_GAP_SECONDS` **and** no structural break lies between them (missing-base, uncertain span, or gap between keep segments), linearly interpolate `L(t)`.
4. **Inertia / extrapolate** — beyond the first/last landmark (and at large or structural gaps), hold the nearest landmark lag for up to `JMP_FINE_WARP_EXTRAPOLATE_SECONDS`, then fall back toward identity. No film-wide prior.
5. **Apply** — continuous `L(t)` on the reconstructed WAV; mux as usual.

Design lessons (general, not title-specific): do not snap dialogue landmarks 1:1; do not let dense window correlation at the search edge become pillars; do not bridge across surplus/missing seams; do not fall back to a single global lag for the whole runtime.

## Knobs (`JMP_FINE_WARP_*`)

See `Settings` in `jarvis_media_processor.config.settings`. Important ones:

| Variable | Default | Role |
|----------|---------|------|
| `MAX_LAG_SECONDS` | `0.45` | Residual polish band when matching landmark partners (wider searches → cross-lang false locks) |
| `MAX_INTERP_GAP_SECONDS` | `120.0` | Max landmark gap that may bridge by interpolation |
| `EXTRAPOLATE_SECONDS` | `45.0` | Inertia hold beyond landmarks / at large gaps |
| `LANDMARK_MIN_PROMINENCE` | `0.35` | Min onset prominence ratio for a clear landmark |
| `BAND_LOW_HZ` / `BAND_HIGH_HZ` | `300` / `6000` | Band before onset envelope |
| `WINDOW_SECONDS` / `STEP_SECONDS` | `4.0` / `2.0` | Dense knot grid for the plan JSON (reporting) |

## When another title goes wrong

Inspect `fine_warp_plan.json` (`landmarks` + applied knots) and compare base track 0 vs `donor_on_base.wav` (pre-warp) and `donor_on_base_fine.wav` (post-warp) around the bad timestamp.

| Symptom | Likely cause | Where to look / what to try |
|---------|--------------|-----------------------------|
| Alternating “perfect / early / late” | Landmarks too sparse or bridging a seam | Landmark count; break intervals; tighten/gap settings |
| Whole stretch late or early by ~constant | Bad landmark lag or over-long inertia hold | Landmark `lag_seconds` at a clear FX hit vs applied field |
| Slight residual early/late in dialogue | Few shared attacks in that stretch | Lower `LANDMARK_MIN_PROMINENCE` slightly; check whether breaks are over-splitting |
| Still off by ~1 s after fine-warp | Residual larger than search, or **align/reconstruct** placed the chunk wrong | Fix alignment first |
| Almost no change vs reconstruct | Too few landmarks | Plan notes; prominence floor; envelope band |
| Correction in the **wrong direction** | Sign of `L` misapplied | Confirm `out[t]=recon[t+L]` with a known late/early click |

### Debug recipe

1. Note the timecode (base timeline).
2. On **reconstruct** (not fine) audio, check nearest landmarks in `fine_warp_plan.json`.
3. Read applied `L` from knots at that time.
4. If landmarks are strong and applied `L` disagrees → interp / break / inertia bug. If no landmark nearby → do not invent a title-specific delay; improve landmark quality or accept content mismatch.
5. Re-mux only after `donor_on_base_fine.wav` changes.

## Related

- Product / sync strategy: GitHub [#16](https://github.com/JRealValdes/jarvis-media-processor/issues/16)
- Fine-warp feature tracking: GitHub [#49](https://github.com/JRealValdes/jarvis-media-processor/issues/49)
- Landmark magnet follow-up: GitHub [#86](https://github.com/JRealValdes/jarvis-media-processor/issues/86)
