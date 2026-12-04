"""Extract PGS softsubs and OCR them to SRT (local RapidOCR / Tesseract via pgsrip)."""

from __future__ import annotations

import logging
import shutil
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from jarvis_media_processor.audio.extract import resolve_ffmpeg
from jarvis_media_processor.config import Settings, get_settings
from jarvis_media_processor.media.errors import MediaFileNotFoundError
from jarvis_media_processor.media.inspect import inspect_media
from jarvis_media_processor.subtitles.select import resolve_pgs_subtitle_stream_index
from jarvis_media_processor.subtitles.translate import SubtitleTranslateError

logger = logging.getLogger(__name__)

# PGS often puts the palette in an earlier display set; pgsrip drops those items
# as "no palette" unless we carry the last palette forward across the stream.
_PALETTE_STORE: dict[int, Any] = {}


def build_extract_pgs_command(
    ffmpeg: str,
    source: Path,
    destination: Path,
    *,
    subtitle_stream_index: int,
) -> list[str]:
    """Build FFmpeg argv that demuxes ``0:s:N`` to a raw ``.sup`` file."""
    return [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-map",
        f"0:s:{subtitle_stream_index}",
        "-c",
        "copy",
        str(destination),
    ]


def extract_pgs_sup(
    source_path: Path | str,
    destination_path: Path | str,
    *,
    settings: Settings | None = None,
    language: str | None = "eng",
    title_prefer: str | None = "dialogue",
    stream_index: int | None = None,
) -> Path:
    """Extract a PGS track from ``source`` into ``destination`` (.sup)."""
    cfg = settings or get_settings()
    source = Path(source_path)
    destination = Path(destination_path)
    if not source.is_file():
        raise MediaFileNotFoundError(f"Media file not found: {source}")
    if destination.suffix.lower() != ".sup":
        raise SubtitleTranslateError(
            f"PGS extract destination must be a .sup file (got {destination})"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)

    info = inspect_media(source, settings=cfg)
    sub_index = resolve_pgs_subtitle_stream_index(
        info,
        language=language,
        title_prefer=title_prefer,
        stream_index=stream_index,
    )
    ffmpeg = resolve_ffmpeg(cfg.ffmpeg_path)
    cmd = build_extract_pgs_command(
        ffmpeg,
        source,
        destination,
        subtitle_stream_index=sub_index,
    )
    logger.debug("Extracting PGS: %s", " ".join(cmd))
    completed = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        raise RuntimeError(f"FFmpeg PGS extract failed: {stderr}")
    if not destination.is_file() or destination.stat().st_size == 0:
        raise RuntimeError(f"PGS extract produced empty file: {destination}")
    return destination.resolve()


def ocr_sup_to_srt(
    sup_path: Path | str,
    srt_path: Path | str,
    *,
    settings: Settings | None = None,
    ocr_language: str = "eng",
) -> Path:
    """OCR a ``.sup`` bitstream to ``srt_path`` using pgsrip (RapidOCR preferred).

    The ``.sup`` basename should include a language tag (e.g. ``.en.sup``) so
    pgsrip does not treat the track as ``und``.
    """
    cfg = settings or get_settings()
    _ = cfg  # reserved for future engine/threshold settings
    sup = Path(sup_path)
    out = Path(srt_path)
    if not sup.is_file():
        raise MediaFileNotFoundError(f"PGS file not found: {sup}")
    out.parent.mkdir(parents=True, exist_ok=True)

    try:
        from babelfish import Language  # type: ignore[import-untyped]
        from pgsrip import Options, pending, prepare, rip, scan  # type: ignore[import-untyped]
        from pgsrip.engines.rapidocr import RapidOcrEngine  # type: ignore[import-untyped]
    except ImportError as exc:
        raise SubtitleTranslateError(
            "pgsrip is required for PGS OCR. Install project deps "
            "(including RapidOCR): uv sync"
        ) from exc

    lang = Language.fromietf(_to_ietf_language(ocr_language))
    options = Options(
        force=True,
        engines=[RapidOcrEngine()],
        languages=frozenset({lang}),
    )
    result = scan(str(sup), options)
    subs = [
        subtitle
        for media in result.media
        for subtitle in media.subtitles(options)
    ]
    if not subs:
        raise SubtitleTranslateError(f"pgsrip found no PGS track to OCR in {sup}")

    # Extracted .sup often has language und; force the OCR language we expect.
    for subtitle in subs:
        if str(subtitle.language) in {"und", "Unknown"}:
            subtitle.language = lang

    pending_subs = list(pending(subs, options))
    if not pending_subs:
        # Already ripped beside the SUP; reuse existing SRT if present.
        produced = _find_produced_srt(sup)
        if produced is not None:
            if produced.resolve() != out.resolve():
                shutil.copyfile(produced, out)
            return out.resolve()
        raise SubtitleTranslateError(f"pgsrip found no pending PGS work in {sup}")

    prepare(pending_subs, options, reporter=lambda *_args, **_kwargs: None)
    with _palette_carryforward_enabled():
        for subtitle in pending_subs:
            rip(subtitle, options)

    produced = _find_produced_srt(sup)
    if produced is None:
        raise SubtitleTranslateError(f"pgsrip did not write an SRT next to {sup}")

    if produced.resolve() != out.resolve():
        shutil.copyfile(produced, out)
    if not out.is_file() or out.stat().st_size == 0:
        raise SubtitleTranslateError(f"OCR produced empty SRT: {out}")
    logger.info("PGS OCR wrote %s (%d bytes)", out, out.stat().st_size)
    return out.resolve()


@contextmanager
def _palette_carryforward_enabled() -> Iterator[None]:
    """Patch pgsrip so composition palettes persist across display sets."""
    import pgsrip.api as pgs_api  # type: ignore[import-untyped]
    import pgsrip.formats.pgs as pgs  # type: ignore[import-untyped]

    original_first_image = pgs.first_image
    original_read_items = pgs_api.read_items
    original_pgs_read_items = pgs.read_items

    def first_image_with_carry(display_sets: Any) -> Any:
        for ds in display_sets:
            for pds in ds.pds_segments:
                _PALETTE_STORE[pds.palette_id] = pds.entries
            if not ds.is_start() and not ds.is_new_image():
                continue
            palettes = {pds.palette_id: pds.entries for pds in ds.pds_segments}
            pid = ds.pcs.palette_id
            palette = (
                (palettes.get(pid) if pid is not None else None)
                or (_PALETTE_STORE.get(pid) if pid is not None else None)
                or (next(reversed(palettes.values())) if palettes else None)
                or (next(reversed(_PALETTE_STORE.values())) if _PALETTE_STORE else None)
                or []
            )
            image_data = b"".join(ods.image_data for ods in ds.ods_segments)
            return pgs.PgsImage(image_data, palette)
        return None

    def read_items_with_carry(display_sets: Any, name: str) -> Any:
        global _PALETTE_STORE
        _PALETTE_STORE = {}
        groups: list[list[Any]] = []
        for ds in display_sets:
            for pds in ds.pds_segments:
                _PALETTE_STORE[pds.palette_id] = pds.entries
            error = ds.error()
            if error:
                logger.warning("%s Ignoring corrupted display set %d: %s", name, ds.index, error)
                continue
            if not groups or ds.is_start() or ds.is_new_image():
                groups.append([])
            groups[-1].append(ds)

        starts = [pgs.start_time(group) for group in groups]
        items = []
        _PALETTE_STORE = {}
        for index, group in enumerate(groups):
            for ds in group:
                for pds in ds.pds_segments:
                    _PALETTE_STORE[pds.palette_id] = pds.entries
            next_start = starts[index + 1] if index + 1 < len(starts) else None
            replaced = index + 1 < len(groups) and groups[index + 1][0].is_new_image()
            item = pgs.make_item(index, group, next_start, replaced, name)
            if item is not None:
                items.append(item)
        return items

    pgs.first_image = first_image_with_carry
    pgs.read_items = read_items_with_carry
    pgs_api.read_items = read_items_with_carry
    try:
        yield
    finally:
        pgs.first_image = original_first_image
        pgs.read_items = original_pgs_read_items
        pgs_api.read_items = original_read_items
        _PALETTE_STORE.clear()


def _to_ietf_language(tag: str) -> str:
    """Map JMP-ish tags (``eng``) to IETF tags babelfish understands (``en``)."""
    raw = (tag or "eng").strip().lower()
    aliases = {
        "eng": "en",
        "en": "en",
        "spa": "es",
        "es": "es",
        "jpn": "ja",
        "ja": "ja",
    }
    return aliases.get(raw, raw)


def _find_produced_srt(sup: Path) -> Path | None:
    """Locate the SRT pgsrip wrote beside ``sup`` (language-tagged names)."""
    direct = sup.with_suffix(".srt")
    if direct.is_file() and direct.stat().st_size > 0:
        return direct
    candidates = sorted(
        p
        for p in sup.parent.glob(f"{sup.stem}*.srt")
        if p.is_file() and p.stat().st_size > 0
    )
    return candidates[0] if candidates else None


def english_srt_from_pgs(
    source_path: Path | str,
    srt_path: Path | str,
    *,
    settings: Settings | None = None,
    work_dir: Path | str | None = None,
    language: str | None = "eng",
    title_prefer: str | None = "dialogue",
    stream_index: int | None = None,
) -> Path:
    """Extract the preferred PGS track and OCR it to ``srt_path``."""
    cfg = settings or get_settings()
    source = Path(source_path)
    out = Path(srt_path)
    root = Path(work_dir) if work_dir is not None else cfg.work_dir / "subtitles"
    root.mkdir(parents=True, exist_ok=True)
    prefer = (title_prefer or "dialogue").strip().lower() or "dialogue"
    # Include IETF language in the SUP stem so pgsrip does not tag it as und.
    ietf = _to_ietf_language(language or "eng")
    sup = root / f"{source.stem}.{prefer}.{ietf}.sup"
    extract_pgs_sup(
        source,
        sup,
        settings=cfg,
        language=language,
        title_prefer=title_prefer,
        stream_index=stream_index,
    )
    return ocr_sup_to_srt(sup, out, settings=cfg, ocr_language=language or "eng")
