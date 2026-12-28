# Graft regression skeletons (CI)

Frozen **evidence + golden recipes** for anonymized anchors. No MKV/AVI blobs
and **no real film titles** — only opaque `anchor-NN` folders.

Terminology (envelope, golden, recipe, stages): see
[docs/graft-pipeline.md](../../../docs/graft-pipeline.md).

| Slug | Files |
|------|--------|
| `anchor-01` … `anchor-NN` | `skeleton.json`, `walk.json` each |

CI discovers every `anchor-*/` folder under this directory.

Private title ↔ slug map (local only): `.jmp/regression-anchors.local.json`.

## What CI covers

**Fast** (default `pytest`, `-m 'not slow'`):

1. **Align replay** from `skeleton.json` (dense matches, or head/tail lock times)
2. **Reconstruct plan** from expected segments

**Slow / nightly** (`pytest -m slow`):

3. **Curve-walk replay** from `walk.json`

Default `pytest` skips slow. Run
`uv run pytest tests/test_regression_curve_walk.py -m slow -q` before merge
only when the change could alter existing graft logic or these fixtures.

## Pack (after user listen-OK)

```bash
uv run jmp regression pack path/to/align-workspace \
  --slug anchor-04 \
  --label "Regression anchor 04"
```

See skill `.cursor/skills/graft-regression-catalog/SKILL.md`.
