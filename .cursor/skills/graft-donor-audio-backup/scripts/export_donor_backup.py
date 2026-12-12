#!/usr/bin/env python3
"""Export donor Spanish audio + rebuild kit into per-title Audio Backup folders."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


KIT_FILES = (
    ("alignment.json", ("alignment.json",)),
    ("activity_sync.json", ("activity_sync.json",)),
    ("visual_match_report.json", ("visual/visual_match_report.json", "visual_match_report.json")),
)


def _die(msg: str, code: int = 1) -> None:
    print(msg, file=sys.stderr)
    raise SystemExit(code)


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "").strip()
        _die(f"command failed ({proc.returncode}): {' '.join(cmd)}\n{err}")


def _probe_ok(path: Path) -> None:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=nw=1:nk=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0 or not (proc.stdout or "").strip():
        _die(f"ffprobe failed for {path}: {(proc.stderr or '').strip()}")


def _title_dir(root: Path, title: str, season: int | None, episode: int | None) -> Path:
    spanish = root / "Spanish Donor"
    if season is not None and episode is not None:
        # One folder per episode so kit/ does not overwrite siblings.
        return (
            spanish
            / title
            / f"Season {season:02d}"
            / f"S{season:02d}E{episode:02d}"
        )
    return spanish / title


def _audio_name(title: str, season: int | None, episode: int | None, ext: str) -> str:
    if season is not None and episode is not None:
        return f"{title} - S{season:02d}E{episode:02d}.spa{ext}"
    return f"{title}.spa{ext}"


def _resolve_align_file(align: Path, candidates: tuple[str, ...]) -> Path:
    for rel in candidates:
        p = align / rel
        if p.is_file():
            return p
    _die(f"missing align artifact under {align}: tried {candidates}")


def _detect_audio_ext(donor: Path) -> str:
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "stream=codec_name",
            "-of",
            "default=nw=1:nk=1",
            str(donor),
        ],
        capture_output=True,
        text=True,
    )
    codec = (proc.stdout or "").strip().lower()
    if codec in {"mp3", "mp2"}:
        return ".mp3"
    if codec in {"aac", "mp4a"}:
        return ".m4a"
    if codec in {"ac3", "eac3"}:
        return f".{codec}"
    if codec in {"flac", "pcm_s16le", "pcm_s24le"}:
        return ".wav" if codec.startswith("pcm") else ".flac"
    return ".mka"


def export(
    *,
    donor: Path,
    align: Path,
    title: str,
    root: Path,
    season: int | None,
    episode: int | None,
    key: str | None,
    anchor_slug: str | None,
    graft_export: Path | None,
    jmp_kit: Path | None,
) -> Path:
    if not donor.is_file():
        _die(f"donor not found: {donor}")
    if not align.is_dir():
        _die(f"align workspace not found: {align}")
    if (season is None) ^ (episode is None):
        _die("pass both --season and --episode, or neither")

    out_dir = _title_dir(root, title, season, episode)
    kit_dir = out_dir / "kit"
    kit_dir.mkdir(parents=True, exist_ok=True)

    ext = _detect_audio_ext(donor)
    audio_path = out_dir / _audio_name(title, season, episode, ext)

    _run(
        [
            "ffmpeg",
            "-hide_banner",
            "-y",
            "-i",
            str(donor),
            "-map",
            "0:a:0",
            "-c:a",
            "copy",
            "-metadata",
            "language=spa",
            "-metadata:s:a:0",
            "title=Spanish (original donor)",
            str(audio_path),
        ]
    )
    if audio_path.stat().st_size <= 0:
        _die(f"empty audio output: {audio_path}")
    _probe_ok(audio_path)

    for dest_name, candidates in KIT_FILES:
        src = _resolve_align_file(align, candidates)
        shutil.copy2(src, kit_dir / dest_name)

    alignment = json.loads((kit_dir / "alignment.json").read_text(encoding="utf-8"))
    short_key = key or (
        f"{title.lower().replace(' ', '-')}"
        if season is None
        else f"{title.lower().replace(' ', '-')}-s{season:02d}e{episode:02d}"
    )
    manifest = {
        "schema_version": 1,
        "title": title,
        "key": short_key,
        "anchor_slug": anchor_slug,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "donor_audio_backup": f"../{audio_path.name}",
        "graft_export": str(graft_export) if graft_export else None,
        "base_path": alignment.get("base_path"),
        "donor_path_original": alignment.get("donor_path"),
        "align_workspace": str(align),
        "artifacts": [name for name, _ in KIT_FILES] + ["manifest.json"],
        "rebuild_with_donor_audio_only": {
            "possible": True,
            "requires": [
                "base video",
                "donor_audio_backup (.spa) beside kit/",
                "frozen visual_match_report.json + activity_sync.json",
            ],
            "not_required": ["donor video file"],
        },
    }
    (kit_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if jmp_kit is not None:
        jmp_kit.mkdir(parents=True, exist_ok=True)
        for name in [n for n, _ in KIT_FILES] + ["manifest.json"]:
            shutil.copy2(kit_dir / name, jmp_kit / name)
        # Local jmp copy: absolute spa path is more useful than ../ relative.
        jmp_manifest = dict(manifest)
        jmp_manifest["donor_audio_backup"] = str(audio_path)
        jmp_manifest["backup_folder"] = str(out_dir)
        (jmp_kit / "manifest.json").write_text(
            json.dumps(jmp_manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(f"audio -> {audio_path}")
    print(f"kit   -> {kit_dir}")
    return out_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--donor", type=Path, required=True, help="Donor media file")
    p.add_argument("--align", type=Path, required=True, help="Job align workspace")
    p.add_argument("--title", required=True, help='e.g. "Balto (1995)"')
    p.add_argument(
        "--root",
        type=Path,
        default=Path.home() / "Downloads" / "Audio Backup",
        help="Parent of Spanish Donor/ (Downloads or NAS Otros/Audio Backup)",
    )
    p.add_argument("--season", type=int, default=None)
    p.add_argument("--episode", type=int, default=None)
    p.add_argument("--key", default=None, help="Short id for .jmp/donor-rebuild/")
    p.add_argument("--anchor-slug", default=None)
    p.add_argument("--export", type=Path, default=None, help="Listen-OK graft MKV path")
    p.add_argument(
        "--jmp-kit",
        type=Path,
        default=None,
        help="Optional .jmp/donor-rebuild/<key> mirror",
    )
    p.add_argument(
        "--no-jmp-kit",
        action="store_true",
        help="Do not write .jmp/donor-rebuild mirror",
    )
    args = p.parse_args(argv)

    jmp_kit = args.jmp_kit
    if jmp_kit is None and not args.no_jmp_kit:
        key = args.key or args.title.lower().replace(" ", "-")
        if args.season is not None and args.episode is not None:
            key = args.key or f"{args.title.lower().replace(' ', '-')}-s{args.season:02d}e{args.episode:02d}"
        # Prefer repo .jmp if cwd is the repo; else skip unless --jmp-kit set.
        repo_jmp = Path.cwd() / ".jmp" / "donor-rebuild" / key
        if (Path.cwd() / ".jmp").is_dir():
            jmp_kit = repo_jmp

    export(
        donor=args.donor,
        align=args.align,
        title=args.title,
        root=args.root,
        season=args.season,
        episode=args.episode,
        key=args.key,
        anchor_slug=args.anchor_slug,
        graft_export=args.export,
        jmp_kit=jmp_kit,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
