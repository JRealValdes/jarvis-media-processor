# Graft regression skeletons (CI)

Frozen **evidence + golden recipes** for anonymized anchors. No MKV/AVI blobs
and **no real film titles** — only opaque `anchor-NN` folders.

Terminology (envelope, golden, recipe, stages): see
[docs/graft-pipeline.md](../../../docs/graft-pipeline.md).

| Slug | Files |
|------|--------|
| `anchor-01` | `skeleton.json`, `walk.json` |
| `anchor-02` | `skeleton.json`, `walk.json` |
| `anchor-03` | `skeleton.json`, `walk.json` |

Private title ↔ slug map (local only): `.jmp/regression-anchors.local.json`.

## What CI covers

**Fast** (default `pytest`, `-m 'not slow'`):

1. **Align replay** from `skeleton.json`
2. **Reconstruct plan** from expected segments

**Slow / nightly** (`pytest -m slow`):

3. **Curve-walk replay** from `walk.json`

## Pack (after user listen-OK)

```bash
uv run jmp regression pack path/to/align-workspace \
  --slug anchor-04 \
  --label "Regression anchor 04"
```

See skill `.cursor/skills/graft-regression-catalog/SKILL.md`.
