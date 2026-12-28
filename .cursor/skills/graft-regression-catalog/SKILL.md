---
name: graft-regression-catalog
description: >-
  After the user listen-OKs a graft export, pack anonymized regression fixtures
  (skeleton.json + walk.json) as anchor-NN without committing media or film
  titles. Use when a graft looks good, the user approves a cut, or they ask to
  add a title to unit/slow regression tests.
---

# Graft regression catalog enrollment

## Goal

Freeze a listen-OK graft into CI **without** shipping MKVs or real titles:

| File | CI lane |
|------|---------|
| `tests/fixtures/regression/anchor-NN/skeleton.json` | Fast (default pytest) |
| `tests/fixtures/regression/anchor-NN/walk.json` | Slow (`pytest -m slow`) |

Pipeline stages and terms: [docs/graft-pipeline.md](../../../docs/graft-pipeline.md).

## Anonymity

- Slugs: `anchor-01`, `anchor-02`, … (zero-padded). Labels: `Regression anchor NN`.
- Real title ↔ slug mapping **only** in `.jmp/regression-anchors.local.json` (gitignored).
- Do not put film names in tests, fixtures, commits, issues, or PR text.

Local map schema:

```json
{
  "anchors": {
    "anchor-01": { "title": "(private)", "align_workspace": ".jmp/..." }
  }
}
```

## When to prompt

1. **After producing an export** that could be the final cut (mux/job output the
   user will listen to): remind them to say OK if it sounds right, so it can
   enter the regression catalog.
2. **When they say OK / listen-OK / approved / “métele a tests”**: run the pack
   flow below (propose slug + commit; wait for confirmation where rules require).

## Pack flow

1. Locate align workspace for that job (`visual/visual_match_report.json`,
   `audio_base/`, `audio_donor/`). Dense jobs also need `activity_sync.json`.
   Head/tail lock jobs use `alignment.json` (resolved lock times) and may omit
   `activity_sync.json`.
2. Pick slug:
   - Refresh existing: read `.jmp/regression-anchors.local.json`
   - New: next free `anchor-NN` under `tests/fixtures/regression/`
3. Pack:

```bash
uv run jmp regression pack path/to/align-workspace \
  --slug anchor-NN \
  --label "Regression anchor NN"
```

4. Update `.jmp/regression-anchors.local.json` (local only).
5. Verify:

```bash
uv run pytest tests/test_regression_skeletons.py -q
uv run pytest tests/test_regression_curve_walk.py -m slow -q
```

Slow walk replay is required, not optional. Default pytest skips it.

6. Propose Conventional Commit (e.g. `test: add regression anchor-NN fixtures`)
   on the active feature branch; do not commit until the user confirms if
   incremental-commits rules require it.

7. If the user wants donor audio backup (or already said yes for the batch),
   also run `.cursor/skills/graft-donor-audio-backup` — per-title folder with
   `.spa` + `kit/` under `Audio Backup/Spanish Donor/` (and `.jmp` mirror).

## Detection heuristics (agent)

Treat as “attempted OK / ready for listen” when you have just:

- Finished `jmp job` / mux with a playable output path, or
- Delivered a reconstructed/fine-warped export for user review

Then one short reminder about catalog OK — do not nag every intermediate log line.
