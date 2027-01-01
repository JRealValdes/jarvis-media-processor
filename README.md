# Jarvis Media Processor

Independent multimedia processor that grafts **donor** audio onto a **base** media timeline as an extra track. Designed to run and be tested without Jarvis; Jarvis may later orchestrate jobs via a stable worker interface.

Product model and sync strategy: see GitHub issue [#16](https://github.com/JRealValdes/jarvis-media-processor/issues/16).

## Terminology

| Term | Meaning |
|------|---------|
| **base** | Media that keeps its video and already-synced audio. Timeline authority. |
| **donor** | Media that provides the audio track/language to add. |
| **envelope** | Dense 1-D “how much is happening” series over time (visual activity or audio energy/onset) — not a media file. |
| **recipe** | Piecewise alignment segments mapping donor onto the base timeline. |
| **golden** | Frozen expected fixture for regression (known-good recipe or walk exclusions). |

Full stage map and deliverables: [docs/graft-pipeline.md](docs/graft-pipeline.md). Same-language match audio: [docs/same-language-audio.md](docs/same-language-audio.md).

Original inputs are never modified or overwritten.

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- **FFmpeg** and **FFprobe** available on `PATH` (required for media work in later issues; not needed for the current CLI smoke path)

## Installation

```bash
uv sync
```

This creates `.venv` and installs runtime plus development dependencies (pytest, ruff, mypy).

Optional local config:

```bash
cp .env.example .env
```

## CLI

```bash
uv run jmp --help
uv run jmp version
uv run jmp --version
```

Inspect one or more media files (e.g. base and donor) and print structured JSON:

```bash
uv run jmp inspect path/to/base.mkv path/to/donor.mkv
```

You can also run:

```bash
uv run python -m jarvis_media_processor --help
```

Requires **FFprobe** on `PATH` (or `JMP_FFPROBE_PATH`) for `inspect`.

### Synthetic fixtures

Generate reproducible base/donor pairs with ground-truth JSON (requires **FFmpeg**):

```bash
uv run jmp fixtures list
uv run jmp fixtures generate -o fixtures/synthetic
```

Details: [docs/synthetic-fixtures.md](docs/synthetic-fixtures.md).

### Audio landmarks

Extract analysis WAV and detect sparse energy-peak landmarks:

```bash
uv run jmp analyze-audio path/to/base.mkv --role base
uv run jmp analyze-audio path/to/donor.mkv --role donor -w .jmp/audio-analysis
```

Requires **FFmpeg** on `PATH` (or `JMP_FFMPEG_PATH`).

### Visual matching

Sample frames and match base↔donor via perceptual hashes:

```bash
uv run jmp match-visual path/to/base.mkv path/to/donor.mkv -w .jmp/visual-match
```

Frames are sampled at `JMP_VIDEO_SAMPLE_FPS` and **downscaled at extract** (`JMP_VIDEO_EXTRACT_MAX_EDGE`, default 640; JPEG by default) so 4K sources do not write cinema-resolution PNGs. Complete extracts are cached under the workspace for align retries.

Notes: [docs/visual-matching.md](docs/visual-matching.md).

### Alignment

Escalate sync hypotheses (already synced → offset → speed → piecewise) for a base/donor pair:

```bash
uv run jmp align path/to/base.mkv path/to/donor.mkv -w .jmp/alignment
uv run jmp align path/to/base.mkv path/to/donor.mkv --no-video
```

### Reconstruct donor audio

Place donor audio onto the base timeline (silence in gaps; no shifting):

```bash
uv run jmp reconstruct path/to/donor.mkv .jmp/alignment/alignment.json --base-duration 7200 -w .jmp/reconstruct
```

### End-to-end graft pipeline

Typical path from a base/donor pair to a playable MKV (stages inside `align` and after: [docs/graft-pipeline.md](docs/graft-pipeline.md)):

```text
align → reconstruct → fine-warp → mux → [optimize if oversized] → sync audit [→ residual correct]
```

```bash
uv run jmp align path/to/base.mkv path/to/donor.mkv -w .jmp/job
# use base duration from inspect/ffprobe
uv run jmp reconstruct path/to/donor.mkv .jmp/job/alignment.json --base-duration 7200 -w .jmp/job/reconstruct
uv run jmp fine-warp path/to/base.mkv .jmp/job/reconstruct/donor_on_base.wav -w .jmp/job/fine-warp
uv run jmp mux path/to/base.mkv .jmp/job/fine-warp/donor_on_base_fine.wav -o out.mkv
uv run jmp audit out.mkv
uv run jmp audit out.mkv --correct
```

`fine-warp` runs **by default** on `jmp job` / `batch` / `schedule`, including after a head/tail lock (disable with `--skip-fine-warp`). After mux, a failed sync audit on a smooth residual warps the grafted track once, remuxes, and audits again (`jmp audit --correct` does the same on an existing file). It corrects residual lip-sync after reconstruct by comparing the reconstructed WAV to the chosen **base reference audio** (default: first audio stream / track 0; override with `--base-audio-language` / `--base-audio-stream`), building a dense residual lag field from band-limited **onset** envelopes (not dialogue landmark snapping), keeping high-confidence “pillars”, and interpolating elsewhere. Design notes and failure playbook: [docs/fine-warp.md](docs/fine-warp.md).

### Standalone jobs

Submit a full graft as a persisted job (status under `JMP_WORK_DIR/jobs/`):

```bash
uv run jmp job submit path/to/base.mkv path/to/donor.mkv -o out.mkv
uv run jmp job submit path/to/base.mkv path/to/donor.mkv -o out.mkv --no-optimize
# Match on a shared language (e.g. eng) while grafting another (e.g. spa):
uv run jmp job submit path/to/base.mkv path/to/donor.mkv -o out.mkv \
  --base-audio-language eng --donor-match-language eng --donor-audio-language spa
uv run jmp job status <job-id>
uv run jmp job list
uv run jmp job cancel <job-id>
```

`jmp job submit` prints live step progress (`%` / elapsed / ETA). The same snapshot is stored in `job.json` and in `progress.json` / `progress.log` under the job directory, so status remains readable if the terminal capture truncates. Disable the live summary with `--no-progress`.

After mux, jobs may run **`optimize`** when the output is over the size threshold (default 6 GiB) and the video is not already an efficient HEVC/AV1/VP9 encode. Disable per job with `--no-optimize`, or globally with `JMP_JOBS_OPTIMIZE_AFTER_MUX=false`.

### Batch / folder workflows

Discover and enqueue many base/donor pairs from a folder layout (completed work skipped by default; failed pairs need `--retry`):

```bash
uv run jmp batch discover path/to/incoming -o path/to/outgoing
uv run jmp batch run path/to/incoming -o path/to/outgoing
uv run jmp batch run path/to/incoming -o path/to/outgoing --dry-run
uv run jmp batch run path/to/incoming -o path/to/outgoing --retry
uv run jmp batch status <batch-id>
uv run jmp batch list
```

Pairing layouts, roots, and skip/retry rules: [docs/batch-workflows.md](docs/batch-workflows.md).

### Scheduled execution

Prefer an OS scheduler invoking one tick (dedupe against completed jobs). Optional in-process loop for local polling:

```bash
uv run jmp schedule plan path/to/incoming -o path/to/outgoing
uv run jmp schedule tick path/to/incoming -o path/to/outgoing
uv run jmp schedule loop path/to/incoming -o path/to/outgoing --interval 3600
uv run jmp schedule show
```

Rationale and cron / systemd / Task Scheduler examples: [docs/scheduled-execution.md](docs/scheduled-execution.md).

### Nightly library optimize (movies)

Overnight scan/assess/rank, then compress the winner into a proposal with health check + split-screen demo (accept/reject UI is next). Prefer OS scheduler → `jmp nightly tick`. Soft window default **02:30–07:00**; max **3** pending proposals. Library originals are never replaced until a later accept step.

```bash
uv run jmp nightly show
uv run jmp nightly plan path/to/movies
uv run jmp nightly tick path/to/movies
uv run jmp nightly tick path/to/movies --dry-run
uv run jmp nightly serve
uv run jmp nightly proposals list
uv run jmp nightly proposals accept <id>
uv run jmp nightly proposals reject <id>
```

Details: [docs/nightly-library-optimize.md](docs/nightly-library-optimize.md).

### Subtitle translate (EN→ES)

Translate English dialogue to Spanish with OpenAI (glossary pass + contextual chunks), then remux as a selectable soft track (never burned in). **Default remux is in-place** (same filename via temp replace). Set `OPENAI_API_KEY` or `JMP_OPENAI_API_KEY` (see `.env.example`).

Softsub remux prefers **mkvmerge** (MKVToolNix) when available (`JMP_SUBTITLE_REMUX_TOOL=auto`): FFmpeg-embedded text subs often drop cues in VLC, while mkvmerge SubRip UTF-8 displays correctly. Also writes an optional UTF-8 BOM ``.srt`` sidecar (`JMP_SUBTITLE_WRITE_SIDECAR`) as a safety net.

**Sources (auto):** text softsub → **PGS OCR** (local RapidOCR via `pgsrip`, prefers track title containing `Dialogue`) → Whisper on Eng audio (last resort). PGS OCR does **not** use the OpenAI key.

```bash
# Movie: in-place (adds spa softsub to the same file)
uv run jmp subtitle translate path/to/movie.mkv --mode movie

# Series/season folder: shared glossary, PGS Dialogue OCR, in-place remux
uv run jmp subtitle translate path/to/season/ --mode series --source auto \
  --pgs-title-prefer dialogue

# External English SRT only (no mux)
uv run jmp subtitle translate path/to/en.srt --srt-out path/to/es.srt --no-mux

# Keep a glossary for the next season
uv run jmp subtitle translate path/to/season/ --mode series \
  --glossary-out season-glossary.json
```

Chunk sizes: `JMP_SUBTITLE_CHUNK_*`. Translate model: `JMP_SUBTITLE_TRANSLATE_MODEL`. PGS title prefer: `JMP_SUBTITLE_PGS_TITLE_PREFER`.

### Mux

Stream-copy base A/V and attach the reconstructed (or fine-warped) donor audio as an extra track:

```bash
uv run jmp mux path/to/base.mkv path/to/donor_on_base.wav -o out.mkv
uv run jmp mux path/to/base.mkv path/to/donor_on_base_fine.wav -o out.mkv \
  --donor-language spa --donor-title "Spanish (reconstructed)"
```

Default donor codec is **FLAC** (lossless). Prefer keeping that for multi-track MKVs played in VLC: remuxing the donor track to AAC as a *secondary* audio stream has failed in practice (VLC/`faad` selects the track but emits silence / `decoded zero sample`), while the same PCM as FLAC on track 2 plays normally. English 5.1 vs stereo did not matter once the donor was FLAC. A spa-only or spa-default file can still work with AAC; the failure mode is specifically **non-default AAC beside another audio track**. Do not “help” VLC by swapping FLAC→AAC on dual-track delivers.

### Optimize / compress

Shrink an already-complete multi-track MKV (e.g. a remux that has the languages you want but is too large). Soft subtitles stay selectable — never burned in.

Profiles:

| Profile | Video | Audio |
|---------|-------|-------|
| `archive` | HEVC (`libx265`) CRF ~18 (default) | re-encode (`JMP_OPTIMIZE_AUDIO_*`) |
| `balanced` | HEVC CRF ~21 | re-encode |
| `compact` | HEVC CRF ~26 + resolution maxrate (WEB-DL-like size) | re-encode |
| `audio-slim` | stream copy | re-encode only |
| `remux` | stream copy | stream copy (drop unwanted tracks) |

```bash
uv run jmp optimize path/to/big.mkv -o path/to/smaller.mkv
uv run jmp optimize path/to/big.mkv -o out.mkv --profile archive
uv run jmp optimize path/to/big.mkv -o out.mkv --profile compact \
  --keep-audio spa,eng --keep-subs spa,eng
uv run jmp optimize path/to/big.mkv -o out.mkv --profile remux \
  --keep-audio spa,eng --keep-subs spa,eng
uv run jmp optimize path/to/big.mkv -o out.mkv --dry-run
uv run jmp optimize path/to/big.mkv -o out.mkv --no-progress
uv run jmp optimize-assess path/to/big.mkv
uv run jmp optimize-assess path/to/big.mkv --profile compact
```

Live percent / ETA prints on stderr while encoding (disable with `--no-progress`). Interactive terminals rewrite one line; captured / non-TTY streams emit newline heartbeats so a 1 MiB stderr cap cannot freeze the only progress view. The latest snapshot is also written under `JMP_WORK_DIR/progress/optimize/`. Omit `--keep-audio` / `--keep-subs` to keep every track of that kind. CRF and audio encoder defaults are under `JMP_OPTIMIZE_*` (see `.env.example`).
`jmp optimize-assess` provides a heuristic preflight score and estimated reduction range; it is guidance, not an exact final-size prediction. Pass `--profile compact` to score against the compact size target.

`compact` is optional and does **not** replace `archive`. Use it when the goal is a small library file that still looks good on a TV, not a near-transparent copy of the source. Prefer `--keep-audio` / `--keep-subs` so extra dubs and PGS tracks do not dominate the size. Softsubs stay unburned. Re-encodes keep 10-bit/HDR signalling when the source has it; Dolby Vision RPU may be dropped. If a compact source already looks good, keep it rather than re-encoding a fatter multiplex (second-generation loss). Details: [docs/optimize-compact.md](docs/optimize-compact.md).

## Development

```bash
uv sync
uv run pytest
uv run pytest tests/test_regression_curve_walk.py -m slow -q
uv run ruff check src tests
uv run ruff format --check src tests
uv run mypy
```

Default `pytest` skips title curve-walk (`-m 'not slow'`). Run the slow command above before merging a PR.

Auto-format:

```bash
uv run ruff format src tests
```

## Configuration

Settings live in `jarvis_media_processor.config.settings.Settings` and are loaded from environment variables with the `JMP_` prefix (see `.env.example`).

| Variable | Default | Purpose |
|----------|---------|---------|
| `JMP_LOG_LEVEL` | `INFO` | Logging level |
| `JMP_WORK_DIR` | `.jmp` | Temp / job workspace root |
| `JMP_BATCH_INPUT_DIR` | (unset) | Default batch input root |
| `JMP_BATCH_OUTPUT_DIR` | (unset) | Default batch output root |
| `JMP_SCHEDULE_INTERVAL_SECONDS` | `3600` | Default `jmp schedule loop` interval |
| `JMP_SCHEDULE_RETRY_FAILED` | `false` | Re-queue failed pairs on schedule ticks |
| `JMP_NIGHTLY_MOVIES_DIR` | (unset) | Movie library root for `jmp nightly` |
| `JMP_NIGHTLY_WINDOW_START` | `02:30` | Soft overnight window start |
| `JMP_NIGHTLY_WINDOW_FINISH` | `07:00` | Soft overnight window finish |
| `JMP_NIGHTLY_MAX_PENDING` | `3` | Max pending compression proposals |
| `JMP_NIGHTLY_PIPELINE_ENABLED` | `true` | Soft enable for overnight ticks |
| `JMP_FFMPEG_PATH` | `ffmpeg` | FFmpeg executable |
| `JMP_FFPROBE_PATH` | `ffprobe` | FFprobe executable |
| `JMP_OPTIMIZE_ARCHIVE_CRF` | `18` | libx265 CRF for `jmp optimize --profile archive` |
| `JMP_OPTIMIZE_BALANCED_CRF` | `21` | libx265 CRF for `balanced` |
| `JMP_OPTIMIZE_COMPACT_CRF` | `26` | libx265 CRF for `compact` |
| `JMP_OPTIMIZE_COMPACT_MAXRATE_UHD` | `10M` | Compact max video bitrate for UHD/4K |
| `JMP_OPTIMIZE_COMPACT_MAXRATE_HD` | `5M` | Compact max video bitrate for 720p/1080p |
| `JMP_OPTIMIZE_COMPACT_MAXRATE_SD` | `2500k` | Compact max video bitrate for sub-HD |
| `JMP_OPTIMIZE_X265_PRESET` | `medium` | libx265 preset |
| `JMP_OPTIMIZE_AUDIO_CODEC` | `libopus` | Audio encoder for non-`remux` profiles |
| `JMP_OPTIMIZE_AUDIO_BITRATE` | `384k` | Audio bitrate for those profiles (5.1-friendly) |
| `JMP_JOBS_OPTIMIZE_AFTER_MUX` | `true` | Consider post-mux optimize in graft jobs |
| `JMP_OPTIMIZE_SIZE_THRESHOLD_BYTES` | `6442450944` | Size gate (6 GiB) before post-mux optimize |
| `JMP_OPTIMIZE_SKIP_EFFICIENT_MAX_BITRATE_BPS` | `15000000` | Skip if already HEVC/AV1/VP9 at/below this bitrate |
| `JMP_JOBS_OPTIMIZE_PROFILE` | `archive` | Profile used by the post-mux job step |
| `JMP_FINE_WARP_*` | (see Settings) | Dense residual lag field after reconstruct — [docs/fine-warp.md](docs/fine-warp.md) |

## Package layout

```
src/jarvis_media_processor/
  cli/           # Typer CLI (jmp)
  config/        # Typed settings
  media/         # Inspection
  audio/         # Extraction, landmarks, WAV I/O
  video/         # Frame matching / activity
  alignment/     # Sync model + curve walk
  reconstruct/   # Donor on base timeline + fine-warp
  output/        # MKV mux + optimize/compress
  report/        # Processing reports / validation
  jobs/          # Standalone job runner + store
  batch/         # Folder pairing + batch enqueue
  schedule/      # Unattended ticks (OS scheduler preferred)
  nightly/       # Overnight library optimize (assess / propose / review)
  api/           # HTTP API (planned)
```

## License

MIT
