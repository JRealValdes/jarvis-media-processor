---
name: graft-donor-audio-backup
description: >-
  After a graft, ask about and export original donor Spanish audio plus a
  rebuild kit (frozen visual/activity JSON) into per-title folders under
  Audio Backup/Spanish Donor. Use for movies and series episodes when backing
  up donor audio or preparing audio-only redo kits for NAS/local.
---

# Graft donor audio backup (+ rebuild kit)

## When

- After a successful graft (film or series episode), if the user has not said
  whether they want a donor backup → **ask**.
- When they say yes / “haz el backup” / pack listen-OK with audio backup.

## Layout (canonical)

One folder per title (or episode). Audio and kit stay **together**:

```text
<ROOT>/Spanish Donor/
  Balto (1995)/
    Balto (1995).spa.mp3
    kit/
      manifest.json
      alignment.json
      activity_sync.json
      visual_match_report.json
  Daredevil (2015)/
    Season 01/
      S01E01/
        Daredevil (2015) - S01E01.spa.mp3
        kit/
          …
```

### Defaults for `<ROOT>`

1. User-specified NAS path (e.g. `…/Multimedia/Otros/Audio Backup`)
2. Else local: `%USERPROFILE%\Downloads\Audio Backup`

Full default: `<ROOT>/Spanish Donor/`.

Never place these under Jellyfin `Películas/` or `Series/` libraries.

### Naming

| Kind | Folder | Audio file |
|------|--------|------------|
| Movie | `{Title (Year)}/` | `{Title (Year)}.spa.mp3` |
| Episode | `{Series (Year)}/Season XX/` | `{Series (Year)} - SXXEYY.spa.mp3` |

Keep `.spa.` stem if extension is not mp3 (`….spa.m4a`).

## Export steps

Prefer the helper script (copies kit JSON + extracts audio):

```bash
uv run --no-project python .cursor/skills/graft-donor-audio-backup/scripts/export_donor_backup.py \
  --donor "PATH/to/donor.avi" \
  --align "PATH/to/job/workspace/align" \
  --title "Balto (1995)" \
  --root "%USERPROFILE%/Downloads/Audio Backup"
```

Series:

```bash
… --title "Daredevil (2015)" --season 1 --episode 1 \
  --donor "…" --align "…"
```

Optional: `--key balto` (short id), `--anchor-slug anchor-08`, `--export "…/Balto (1995).mkv"`.

Manual equivalent if needed:

1. Create the title/episode folder under `Spanish Donor/`.
2. `ffmpeg -map 0:a:0 -c:a copy` from **donor** media → `.spa.mp3`.
3. Copy from align workspace (JSON only, **no** frames/WAVs):
   - `alignment.json`
   - `activity_sync.json`
   - `visual/visual_match_report.json` → `kit/visual_match_report.json`
4. Write `kit/manifest.json` with **relative** `donor_audio_backup` (`../….spa.mp3`).

Also keep/refresh a copy under `.jmp/donor-rebuild/<key>/` (gitignored) and link
paths in `.jmp/regression-anchors.local.json` when an anchor exists.

## Rebuild without donor video

Possible with: base video + `.spa` + `kit/` (frozen visual + activity).  
Not possible without donor video: fresh pHash / activity from donor frames.

## Out of scope

- Do not mux unsynced donor into the graft MKV unless asked.
- Do not commit `.spa` or kits into git.
