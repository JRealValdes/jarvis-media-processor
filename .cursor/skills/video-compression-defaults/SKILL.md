---
name: video-compression-defaults
description: >-
  Route video compression requests through this repository's jmp optimize flow.
  Use repository defaults when the user does not specify profile/settings.
  Use when the user asks to compress, shrink, optimize, or reduce a video file.
---

# Video compression defaults

Use this skill whenever the user asks to compress, reduce, or optimize video size.

## Default policy

1. Use `jmp optimize` (not ad-hoc raw ffmpeg commands) for compression requests.
2. If the user does not explicitly request a profile, use the command defaults.
3. Prioritize near-transparent perceptual quality over aggressive size reduction.
4. Keep soft subtitle tracks (never burn subtitles unless explicitly requested).

## Command pattern

Default:

```bash
uv run jmp optimize "<input>.mkv" -o "<output>.mkv"
```

When the user requests an explicit profile:

```bash
uv run jmp optimize "<input>.mkv" -o "<output>.mkv" --profile <archive|balanced|compact|audio-slim|remux>
```

Optional language filtering when requested:

```bash
--keep-audio spa,eng --keep-subs spa,eng
```

## Interaction rules

- If the user asks for "maximum quality" and does not specify otherwise, keep defaults.
- If the user asks for stronger reduction, suggest `balanced` and explain quality trade-off.
- If the user asks for WEB-DL-like / much smaller library size, suggest `compact` and explain that `archive` stays the near-transparent default. Prefer `--keep-audio` / `--keep-subs`. If a compact source already looks good, keep it instead of re-encoding a fatter multiplex.
- If the user asks for preview only, use `--dry-run`.
- If the user asks to disable progress output, use `--no-progress`.

## Guardrails

- Do not switch to manual ffmpeg unless the user explicitly asks for manual ffmpeg.
- Do not change repository defaults silently.
- If a container/codec is unsupported for `jmp optimize`, explain the limitation and propose the nearest safe `jmp` path first.
