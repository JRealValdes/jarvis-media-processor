# Graft pipeline: stages, deliverables, terminology

Canonical map of how a base/donor pair becomes a grafted MKV, and the words
we use in code, issues, and regression fixtures.

End-to-end CLI shape:

```text
align → reconstruct → fine-warp → mux → [optimize if oversized] → sync audit → [residual correct]
```

`jmp job` / `batch` / `schedule` run that chain. Fine-warp runs by default on every recipe, including head/tail lock (`--skip-fine-warp` disables it). After the final MKV exists, a post-mux sync audit measures grafted audio against the base reference on the output tracks. If that audit fails on a smooth residual, the grafted track is warped once from the audit lag field, remuxed, and audited again.

---

## Terminology

| Term | Meaning |
|------|---------|
| **base** | Timeline authority: keeps video + already-synced audio (usually English track 0). |
| **donor** | Source of the audio language/track to graft (e.g. Spanish). |
| **envelope** | A **1-D time series** of “how much is happening” over time — not a media file. Visual **activity envelope** = per-second (or hop) change energy from frames; audio **energy/onset envelope** = RMS or onset flux from samples. Curve-walk and fine-warp consume envelopes, not raw MKVs. |
| **landmark** | Sparse event (e.g. acoustic energy peak). Distinct from a dense envelope. |
| **head lock / tail lock** | Shared-content correspondence at the start or end of a title, used to test a cheap linear map. Distinct from regression fixture slugs `anchor-NN`. |
| **pHash / frame sample** | Perceptual hash of a sampled video frame at time *t*; used for visual matches and walk frame-confirm. |
| **match / TimePair** | Hypothesis `base_time ↔ donor_time` (from pHash and/or activity), with a weight. |
| **surplus (donor)** | Donor span that does not belong on the base timeline (ads, extras) — usually silence after reconstruct. |
| **missing (base)** | Base span with no usable donor placement (fill/silence policies apply later). |
| **recipe / alignment segments** | Piecewise map: for each keep, `donor ≈ speed × base + offset` with explicit cut points. |
| **golden** (Spanish chat: *dorado*) | Frozen expected artifact checked in regression: a known-good **recipe**, walk exclusions, or fixture snapshot. Not the movie file. |
| **skeleton** | CI fixture without media: `skeleton.json` (matches + exclusions + expected recipe) and/or `walk.json` (envelopes + pHashes + expected walk exclusions). |
| **perception** | Everything that reads real media (ffmpeg extract, pHash, audio analysis). Local/capture only for title regression. |

---

## Stages and deliverables

Your sketch was close. The precise split inside **align**, plus reconstruct / fine-warp:

### 0. Inputs

| Deliverable | Notes |
|-------------|--------|
| Base media | Video + reference audio (default first stream; selectable by language/index) |
| Donor media | Match audio (landmarks) may differ from graft audio (reconstruct); usually also video for matching |

### 1. Perception (media → analysis artifacts)

| Side | What we extract | Typical artifacts |
|------|-----------------|-------------------|
| Video | Sampled frames, **pHashes**, shot times, **activity envelope** | `visual_match_report.json` (+ frame PNGs locally) |
| Audio | Wav extract, **landmarks**, **energy envelope** | `*_audio_analysis.json` |

This is the only stage that **requires** the MKV/AVI. Title regression freezes later-stage inputs so CI can skip this.

### 2. Visual evidence + activity sync

| Step | Role | Deliverable |
|------|------|-------------|
| Head/tail lock (strategy-0) | Cheap shared-content head and tail locks, linear map, interior probes, optional surplus/missing recovery | Accept a coarse recipe, or fall back |
| Match frames | pHash correspondences → visual `TimePair`s | Match list inside the visual report |
| Activity sync / chunking | Coarse speed/offset from activity envelopes | Pairs + optional `activity_sync.json` |

Perception for strategy-0 stops at frames + activity envelopes. If the cheap lock accepts, dense visual matching and curve-walk are skipped. Fine-warp still runs unless `--skip-fine-warp` is set. Post-export audit still runs.

If appearance-based strategy-0 misses or rejects, align tries an automatic linear lock: correlate activity envelopes for the line of maximum coincidence, place head and tail locks on that prediction, then probe the interior. If the two-point refit drifts from that activity line, the recipe keeps the activity line. High cross-version pHash distance does not veto a strong activity lock. Recuts that do not follow one line still fall back to the dense pipeline.

Experimental listen check: `jmp align` / `jmp job submit` / `jmp batch` accept `--force-head-tail-lock` to emit the head/tail (start/end) recipe even when strategy-0 would fall back. If no usable map can be built, the command fails instead of silently using the dense pipeline.

`--auto-linear-lock` (align / job / batch / schedule) skips appearance-based lock search and uses the activity-coincidence line directly. That is the unattended path when many files need the same kind of straight-line map without per-title timestamps. User-pinned locks stay the override when both are present.

Automatic head search starts in the first 120s and expands (up to 480s) when shared content starts later. Once head and tail locks exist, the fitted line is interpolated across the interior and extrapolated to `base=0` and the base duration. Reconstruct keeps that extrapolated donor audio; the span before the head lock is not treated as surplus.

User-pinned locks (`jmp align` / `jmp job submit`): `--head-lock-base`, `--head-lock-donor`, `--tail-lock-base`, `--tail-lock-donor` (second precision). With `--lock-by-shot-cut`, each named value selects a window starting at that whole second. Default window is 1s; `--lock-shot-window 2` covers two seconds when the cut is doubtful. Shot cuts are detected per timeline at frame precision inside that window, not from the 1 fps perception sample. If the window contains **exactly one** cut, that cut timestamp is the lock: appearance is not compared across versions. Zero or several cuts in the named window is an error. User-pinned locks skip automatic lock search and dense curve-walk. The fitted line is extrapolated to the start and end of both timelines; head/tail donor audio is kept and is not marked surplus. If the mapped donor end would pass the donor file, the keep span shrinks on both timelines so `donor ≈ speed × base + offset` still holds. Jobs that accept this recipe still run fine-warp unless `--skip-fine-warp` is set.

### 3. Curve-walk (structure on the donor/base)

Walks **visual activity envelopes** (optionally confirmed with pHash frames).

| Detects | Deliverable |
|---------|-------------|
| Surplus donor intervals | Unrelated donor spans |
| Missing base intervals | Missing-base spans |
| Locks (local speed/offset) | Walk locks / notes |

Walk rejects a missing-base hypothesis when a nearby continuous map still tracks through the proposed span on activity, or when pHash still agrees along that nearby map. A wider offset grid is not used for missing-base vetoes, because a single distant alias can hide a real cut and then derail later ad detection. The walk also keeps the last healthy title lock: a speed refine may return to the title slope while holding a wandered donor time, and a later quiet shared stretch can then look like missing-base. If that remembered title lock rematches at the proposed resume, the missing is rejected and the walk snaps back to the title lock. After a nearby veto the walk continues on the nearby map that still tracks through the rejected span, so a drifted slope does not invent leftover gaps. Surplus is still rejected when a nearby or, for long gaps, wider continuous map still picture-matches through the donor span, including the remembered title lock after a local speed wander. Shared scenes after a low-activity dip or a drifted speed refine are therefore kept, while real ads and real missing-base cuts remain.

**Does not** emit the final multi-segment recipe by itself; it tells estimate what to exclude and hints recovery.

Regression: synthetic walk tests always; title walk replay uses frozen `walk.json` (`pytest -m slow`). Default pytest skips slow. Run the slow suite before merge only when the change could alter existing graft logic or regression fixtures.

### 4. Estimate — coarse recipe (piecewise alignment)

Visual-first fit: matches + activity pairs, **minus** walk exclusions, plus bridges/seams/clamps.

| Deliverable | Notes |
|-------------|--------|
| `alignment.json` / `AlignmentDocument` | Strategy, **segments** (the **recipe**), residuals, evidence counts |

Optional **audio-offset refine** inside align: small global/segment nudge from audio envelopes (not the same as fine-warp).

When match audio is the **same language**, align uses a constrained speed/offset prior, onset residuals, and a continuity lag walk. Lag-step gaps stay uncertain (silence), not an automatic base fill. See [same-language-audio.md](same-language-audio.md).

Regression fast path: replay estimate from frozen matches + frozen exclusions → golden segments (`skeleton.json`).

### 5. Reconstruct — apply the recipe to audio

| Deliverable | Notes |
|-------------|--------|
| Placement plan | Cuts/speeds from segments (`plan_placements`) |
| `donor_on_base.wav` | Donor audio laid on the base timeline (silence in gaps) |

Regression: plan from golden segments without rendering WAV. Full render still needs donor audio (or a future WAV fixture).

### 6. Fine-warp — residual lip-sync

Job default: **run** on every recipe, including head/tail lock. Override with `--skip-fine-warp`.

Compares reconstructed WAV to **base track 0** via **onset envelopes** (not dialogue landmark snapping). Builds a **dense, slowly varying lag field** `L(t)` (local windows + pillars, interpolated) and remaps with `out[t] = recon[t + L(t)]`.

That is **not** one film-wide delay. As `L(t)` drifts, local regions effectively advance or retard (mild stretch/compress of the timeline), within a small lag radius (default ±1 s). It does **not** re-cut surplus/missing or recompute piecewise `speed` segments — those stay from estimate/reconstruct.

| Deliverable | Notes |
|-------------|--------|
| `donor_on_base_fine.wav` | Time-warped reconstruct |
| `fine_warp_plan.json` | Dense lag knots / pillars |

See also [docs/fine-warp.md](fine-warp.md).

### 7. Mux (+ optional optimize)

| Deliverable | Notes |
|-------------|--------|
| Output MKV | Base video/audio + donor track (FLAC default) + soft subs if any |
| Optimized MKV | Size/profile pass when enabled |

### 8. Sync audit — measure the deliverable

`graft_qa` checks the recipe. Fine-warp corrects residual lag on the reconstruct WAV **before** mux. Neither remeasures the muxed tracks.

The sync audit extracts the base reference and grafted audio from the **output MKV**, probes lag across start / body / tail with a wide search window, and writes `sync_audit.json`. Negative lag means the grafted track is early. The audit itself does not rewrite audio. When the residual is smooth, a follow-up correction warps the grafted track with `out[t] = graft[t + L(t)]`, remuxes, and audits again. Chaotic or search-edge lag fields are refused.

| Status | Meaning |
|--------|---------|
| `pass` | Enough trusted probes; start measured; no confirmed hard, start, tail, p90, or clustered residual |
| `review` | Start or coverage could not be measured confidently |
| `fail` | Confirmed residual exceeds the start / hard / p90 / tail / cluster limits. Isolated spikes are ignored. |

A job fails on `fail` after one correction attempt. `review` succeeds with a note. CLI: `jmp audit path/to/graft.mkv` (add `--correct` to warp a failed residual).

---

## How this maps to “your” five steps

| Your wording | Official stage |
|--------------|----------------|
| Video → visual & audio landmarks | **1 Perception** (plus activity envelopes and pHashes — denser than landmarks alone) |
| Head/tail lock shortcut | **Strategy-0** after perception; dense match + curve-walk only on fallback |
| Curve-walk surplus/missing | **3 Curve-walk** |
| Coarse cut/adjust from that | **4 Estimate** (recipe), then **5 Reconstruct** applies it |
| Fine study by audio landmarks | Light **audio refine** inside align; the big residual pass is **6 Fine-warp** (onset envelopes, not landmark snap) |
| Fine adjust | **6 Fine-warp** → **7 Mux** → **8 Sync audit** → residual correct if needed |

---

## Regression without media

| Fixture | Stages locked in CI |
|---------|---------------------|
| `tests/fixtures/regression/<slug>/skeleton.json` | 4 estimate replay + 5 placement plan. Head/tail lock anchors re-fit the frozen linear map instead of dense matches. |
| `tests/fixtures/regression/<slug>/walk.json` | 3 title curve-walk (`pytest -m slow`; required before merge when graft logic or fixtures may change). Head/tail lock anchors set `curve_walk_skipped` because that recipe did not run walk. |
| Synthetic fixtures / unit tests | Walk mechanics, clamps, bridges, etc. |

Pack both JSON files with `jmp regression pack <align-workspace> --slug anchor-NN --label "Regression anchor NN"` while media still exists. Use opaque slugs only (no real film titles in the repo). Private title↔slug map: `.jmp/regression-anchors.local.json`. After packing, MKVs can be deleted until you need to **re-capture** perception.

Listen-OK enrollment workflow: `.cursor/skills/graft-regression-catalog/SKILL.md`.

## Golden compatibility (default)

Packed anchors are high-trust listen-OK references. Future work should **keep
them usable** unless a break is strongly justified:

| Change | Preferred approach |
|--------|--------------------|
| New envelope / landmark / match fields | Additive schema; old JSON still loads and replays |
| New matching / walk / estimate logic | Accept existing golden inputs; assert still holds (or tighten with care) |
| New pipeline step | Separate stage; preserve a boundary where today’s golden-shaped data still exists |
| Bug vs golden | Fix code; do not delete the anchor |
| Intentional new “good” behavior | Re-pack after listen-OK; document why in the issue/PR |

Agent rule: `.cursor/rules/graft-golden-compatibility.mdc`.
