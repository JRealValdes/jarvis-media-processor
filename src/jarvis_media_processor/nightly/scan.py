"""Movie library scanning for nightly optimize."""

from __future__ import annotations

from pathlib import Path

from jarvis_media_processor.batch.pairing import MEDIA_EXTENSIONS, is_media_file
from jarvis_media_processor.nightly.models import FileFingerprint


def asset_id_for(movies_dir: Path, path: Path) -> str:
    """Stable asset id: posix-relative path from the movies root."""
    root = movies_dir.resolve()
    resolved = path.resolve()
    try:
        rel = resolved.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"{path} is not under movies dir {movies_dir}") from exc
    return rel.as_posix()


def fingerprint_file(path: Path) -> FileFingerprint:
    """Build a fingerprint from size + mtime (ns)."""
    stat = path.stat()
    mtime_ns = getattr(stat, "st_mtime_ns", int(stat.st_mtime * 1_000_000_000))
    return FileFingerprint(
        path=path.resolve(),
        size_bytes=int(stat.st_size),
        mtime_ns=int(mtime_ns),
    )


def scan_movie_files(movies_dir: Path) -> list[Path]:
    """Recursively list supported media files under ``movies_dir`` (sorted)."""
    root = Path(movies_dir)
    if not root.is_dir():
        raise ValueError(f"Movies directory not found: {root}")
    found: list[Path] = []
    for path in root.rglob("*"):
        if is_media_file(path):
            found.append(path)
    found.sort(key=lambda p: p.as_posix().lower())
    return found


def is_supported_extension(path: Path) -> bool:
    """True when the path suffix is a known media extension."""
    return path.suffix.lower() in MEDIA_EXTENSIONS
