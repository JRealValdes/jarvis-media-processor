# Run JMP optimize on UGREEN DXP4800 Pro (UGOS Pro)

First-version goal: compress movies **on the NAS** with `jmp optimize --profile <archive|balanced|…>`, next to the library. Graft/nightly UI can come later (see issue #98).

Hardware assumptions: Intel i3-1315U, stock 8 GB RAM (enough for optimize), 2× M.2 NVMe for scratch, library on SATA.

---

## 1. Prepare storage

| Role | Suggestion |
|------|------------|
| Library | Existing movie share (HDD RAID/volume), e.g. `/volume1/media/movies` |
| Scratch / work | **NVMe** volume or folder, e.g. `/volume1/nvme/jmp-work` |
| Inbox (optional) | Folder for one-off encodes, e.g. `/volume1/nvme/jmp-inbox` |

Do **not** put `JMP_WORK_DIR` on the same spinning disks you stream from if you can avoid it.

Create dirs (paths will match your UGOS mount layout — adjust):

```bash
sudo mkdir -p /volume1/nvme/jmp-work /volume1/nvme/jmp-inbox
sudo chown -R "$USER:$USER" /volume1/nvme/jmp-work /volume1/nvme/jmp-inbox
```

Copy the source MKV into the inbox over SMB/10GbE (example: Mario donor-size master):

```text
\\NAS\nvme\jmp-inbox\[Needs Optimization] The Super Mario Bros. Movie (2023).mkv
```

Prefer the **original** large file for a fair `balanced` pass. Re-encoding the already-`archive` ~10 GB file is faster but stacks generation loss.

---

## 2. Enable SSH (and optionally Docker)

In **UGOS Pro**: enable SSH for your admin/user. Confirm you can:

```bash
ssh user@nas-hostname
uname -a
df -h
```

Docker is optional for v1. Host install is simpler for a single `jmp optimize`.

---

## 3. Install tools on the NAS

### FFmpeg

UGOS may ship `ffmpeg` or allow it via App Center / package. Check:

```bash
ffmpeg -version
ffprobe -version
```

If missing, install via the mechanism UGOS documents (or a static build in `~/bin` on `PATH`). JMP needs both binaries.

### uv + JMP

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# ensure ~/.local/bin is on PATH (restart shell or source the installer hint)

git clone https://github.com/JRealValdes/jarvis-media-processor.git ~/jarvis-media-processor
cd ~/jarvis-media-processor
git checkout main
git pull
uv sync
uv run jmp version
```

### Config

```bash
cp .env.example .env
```

Edit `.env` (or export in the shell):

```bash
JMP_WORK_DIR=/volume1/nvme/jmp-work
JMP_LOG_LEVEL=INFO
# defaults are fine for a one-shot optimize; tweak CRF/preset later if needed
# JMP_OPTIMIZE_X265_PRESET=medium
```

---

## 4. One-shot: Mario `balanced` on the NAS

From the repo on the NAS:

```bash
cd ~/jarvis-media-processor

IN="/volume1/nvme/jmp-inbox/[Needs Optimization] The Super Mario Bros. Movie (2023).mkv"
OUT="/volume1/nvme/jmp-inbox/The Super Mario Bros. Movie (2023).balanced.mkv"

# Optional preflight
uv run jmp optimize-assess "$IN"

# Long-running — use tmux/screen so SSH disconnect does not kill it
tmux new -s jmp-mario
uv run jmp optimize "$IN" -o "$OUT" --profile balanced
# Detach: Ctrl-b d
```

Reattach later: `tmux attach -t jmp-mario`.

Expect **many hours** for ~70 GB UHD on the i3-1315U (same ballpark as a PC at ~0.2×). Run overnight; keep **one** encode at a time so SMB/Plex stay usable.

When finished, copy `*.balanced.mkv` to the library (or replace after you listen-check), then delete the inbox master if you no longer need it on NVMe.

---

## 5. Progress without a frozen terminal

IDE/agent terminals truncate dense progress. On the NAS prefer:

```bash
# inside tmux — scrollback stays on the device
uv run jmp optimize ... --profile balanced

# optional: also log to a file (line-buffered)
uv run jmp optimize ... --profile balanced 2>&1 | tee /volume1/nvme/jmp-work/mario-balanced.log
```

`jmp optimize` writes the latest percent / speed / ETA under `JMP_WORK_DIR/progress/optimize/`. Captured terminals also get newline heartbeats. `tmux` + `tee` + watching output file size is still useful:

```bash
watch -n 30 'ls -lh /volume1/nvme/jmp-inbox/*.balanced.mkv 2>/dev/null; df -h /volume1/nvme'
```

---

## 6. Next (not required for Mario)

- Schedule `jmp nightly tick` in the soft night window ([docs/nightly-ops.md](nightly-ops.md)).
- Put `JMP_WORK_DIR` permanently on NVMe; point `JMP_NIGHTLY_MOVIES_DIR` at the library.
- Consider a RAM upgrade above 8 GB before running full grafts/fine-warp on this box.

---

## Checklist

- [ ] SSH works; `ffmpeg` / `ffprobe` / `uv run jmp version` OK  
- [ ] NVMe scratch + inbox exist and have free space (≫ source size)  
- [ ] Source MKV copied to inbox  
- [ ] `tmux` session running `jmp optimize … --profile balanced`  
- [ ] After success: verify duration/streams with `ffprobe`, then place in library  
