# Nightly library optimize (movies-first)

Overnight assess → rank → (later phases) compress → health-check → comparative
demo → human accept/reject. Tracked by epic
[#65](https://github.com/JRealValdes/jarvis-media-processor/issues/65).

**Phase 1** ([#66](https://github.com/JRealValdes/jarvis-media-processor/issues/66)):
scan, binary worthiness with cache, soft time window, pending-proposal cap, and
winner ranking.

**Phase 2** ([#67](https://github.com/JRealValdes/jarvis-media-processor/issues/67)):
compress the ranked winner into a proposals folder, health-check tracks/duration,
build a ~5 minute split-screen demo, and write a run report. Library originals
are still never replaced (accept/reject is Phase 3).

## Approach

| Mode | When to use |
|------|-------------|
| **OS scheduler → `jmp nightly tick`** (preferred) | Production overnight runs on NAS/PC |
| **`jmp nightly plan`** | Preview cache hits / files to assess |
| **`jmp nightly show`** | Dump resolved settings + pending count |

State lives under `JMP_NIGHTLY_STATE_DIR` (default `JMP_WORK_DIR/nightly`):

```text
nightly/
  analysis/     # per-asset assess JSON (fingerprint + worthy + estimated saving)
  proposals/    # pending / accepted / rejected placeholders
  runs/         # per-tick summaries
```

Library folders are **read-only** in Phase 1.

## Soft window

- Default **START** `02:30`, **FINISH** `07:00` (local time, `HH:MM`).
- Before each **new** atomic unit (assess one file), if the clock is outside the
  window, the tick stops (`stop_reason=window_finish`) and resumes next night.
- An assess already in progress is allowed to finish.

Windows with `start > finish` (e.g. `22:00` → `06:00`) cross midnight.

## Pending cap

`JMP_NIGHTLY_MAX_PENDING` (default **3**). When that many proposals are
`pending`, ranking still runs for reporting but **no compression winner** is
selected for a new encode (`stop_reason=pending_full`).

## Proposal build (Phase 2)

When a winner is selected, the soft window still allows a new unit, and
`JMP_NIGHTLY_CREATE_PROPOSAL=true` (default):

1. Encode with `jmp optimize` profile (`JMP_NIGHTLY_OPTIMIZE_PROFILE`, default `archive`)
   into `nightly/proposals/<id>/compressed.mkv`.
2. Health-check: audio/subtitle identities preserved, duration within tolerance,
   video present. Failure → `failed_health` (no demo); that fingerprint is not
   re-proposed until the source file changes.
3. Comparative demo (~`JMP_NIGHTLY_DEMO_SECONDS`, default 300s) with segments of
   `JMP_NIGHTLY_SEGMENT_SECONDS` (default 30s) spread across the runtime:
   original left / compressed right → `demo.mp4`.
4. Run report: `nightly/runs/<id>/run.json` + `report.md`.

Atomic units for the soft window: **assess one file**, or **start one proposal
build** (compress+health+demo finish once started).

## Cache / fingerprint

Each assessment is keyed by asset id (posix path relative to the movies root).
Fingerprint = `size_bytes` + `mtime_ns`. Unchanged → reuse; no FFprobe/assess.

Rejected proposals (when present) block re-ranking of that asset until the
fingerprint changes.

## Configuration

| Variable | Default | Purpose |
|----------|---------|---------|
| `JMP_NIGHTLY_MOVIES_DIR` | unset | Movie library root |
| `JMP_NIGHTLY_STATE_DIR` | `JMP_WORK_DIR/nightly` | Analysis / proposals / runs |
| `JMP_NIGHTLY_WINDOW_START` | `02:30` | Soft window start |
| `JMP_NIGHTLY_WINDOW_FINISH` | `07:00` | Soft window finish |
| `JMP_NIGHTLY_MAX_PENDING` | `3` | Max outstanding proposals |
| `JMP_NIGHTLY_PIPELINE_ENABLED` | `true` | Soft disable for overnight ticks |
| `JMP_NIGHTLY_CREATE_PROPOSAL` | `true` | Compress+health+demo after ranking |
| `JMP_NIGHTLY_OPTIMIZE_PROFILE` | `archive` | Profile for proposal encodes |
| `JMP_NIGHTLY_DEMO_SECONDS` | `300` | Comparative demo target length |
| `JMP_NIGHTLY_SEGMENT_SECONDS` | `30` | Per-segment length inside the demo |
| `JMP_NIGHTLY_DURATION_TOLERANCE_SECONDS` | `1.0` | Health-check duration delta |

Worthiness reuses `assess_optimize_potential` (same heuristics as
`jmp optimize-assess`). Estimated saving bytes = file size × midpoint of the
heuristic reduction percent range.

## CLI

```bash
uv run jmp nightly show
uv run jmp nightly plan /data/movies
uv run jmp nightly tick /data/movies
uv run jmp nightly tick /data/movies --dry-run
```

### cron example

```cron
# Start of soft window; tick self-stops at FINISH between assess units
30 2 * * * cd /opt/jmp && /usr/bin/uv run jmp nightly tick >>/var/log/jmp-nightly.log 2>&1
```

## Review UI (Phase 3)

Keep the light process running for daytime decisions:

```bash
uv run jmp nightly serve
# → http://127.0.0.1:8787/
```

CLI fallback:

```bash
uv run jmp nightly proposals list
uv run jmp nightly proposals accept <id>
uv run jmp nightly proposals reject <id> --reason "quality"
```

- **Accept** replaces the library original with the compressed file (fingerprint must still match), then deletes the demo.
- **Reject** deletes compressed + demo and blocks re-proposal until the source fingerprint changes.
- Optional `JMP_NIGHTLY_UI_TOKEN` gates the UI/API (`X-JMP-Token` or `?token=`).
- Optional `JMP_NIGHTLY_NOTIFY_WEBHOOK_URL` receives a JSON POST when a proposal is ready.

Soft switches: `JMP_NIGHTLY_PIPELINE_ENABLED` (heavy tick) and `JMP_NIGHTLY_UI_ENABLED` (serve).

Ops / enable-disable details: [nightly-ops.md](nightly-ops.md).

## Later phases

- **#70** / **#71** — series seasons, multi-version folders
