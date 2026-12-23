# Compact optimize profile

`jmp optimize --profile compact` is an optional size target. It does **not**
replace the default `archive` profile.

## What it is for

Use `compact` when the library goal is a small file that still looks good on a
TV: 4K/HDR kept when the source has it, HEVC, modest video bitrate, few audio
tracks. This is a different quality/size trade-off from `archive` (near
transparent) and `balanced` (mild size reduction).

A well-made compact 4K HDR encode around ~5–8 Mb/s video can look clean at
normal viewing distance. Dark scenes, film grain, pause-frame detail, and
future re-encodes keep more margin in `archive`.

## Guardrails

| Knob | Default | Role |
|------|---------|------|
| CRF | 26 | Quality floor; spends fewer bits than archive/balanced |
| Maxrate UHD / HD / SD | 10M / 5M / 2500k | Caps runaway bitrate on hard scenes |
| 10-bit / HDR | preserved when present | `yuv420p10le` + colour tags + `hdr10-opt` |
| Softsubs | copied | Never burned in |
| Tracks | keep all unless filtered | Use `--keep-audio` / `--keep-subs` |

Dolby Vision RPU is not reconstructed on re-encode. The HDR10 base layer and
10-bit signalling are kept when the source has them.

PGS bitmap subtitles stay PGS unless you drop them with `--keep-subs`. Convert
to text only when asked; this profile does not OCR or rewrite subtitles.

## Keep a compact source vs re-encode a fat multiplex

- If you already have a compact file that looks good, **keep it**. Graft audio
  onto that base when needed. Do not run `archive` hoping it will reach the
  same size: `archive` tries to resemble its source.
- Re-encode a fat multiplex with `compact` when you need the smaller size and
  accept less quality headroom.
- Prefer the cleanest source available. Re-encoding an already compressed HEVC
  file is a second generation.
- `jmp optimize-assess --profile compact` recommends keeping a source that is
  already near the compact bitrate, and re-encoding a fat HEVC multiplex.

## Defaults that stay the same

- `jmp optimize` still defaults to `archive`.
- Nightly proposals and post-mux jobs still default to `archive`.
- Originals are never replaced automatically.
