"""SRT parse and write (timing preserved; text may be translated)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

_TIME_RE = re.compile(
    r"(?P<h>\d{2}):(?P<m>\d{2}):(?P<s>\d{2})[,.](?P<ms>\d{3})"
)
_ARROW_RE = re.compile(r"\s*-->\s*")


class SrtParseError(ValueError):
    """SRT content could not be parsed."""


@dataclass(frozen=True)
class SrtCue:
    """One subtitle cue with stable index and timing."""

    index: int
    start: str
    end: str
    text: str


def _normalize_timestamp(raw: str) -> str:
    match = _TIME_RE.fullmatch(raw.strip())
    if not match:
        raise SrtParseError(f"Invalid SRT timestamp: {raw!r}")
    return (
        f"{match.group('h')}:{match.group('m')}:{match.group('s')},"
        f"{match.group('ms')}"
    )


def parse_srt(content: str) -> list[SrtCue]:
    """Parse SRT text into cues.

    Accepts ``,`` or ``.`` as the millisecond separator. Blank lines separate
    cues. Cue index numbers in the file are kept when present and numeric;
    otherwise indices are assigned sequentially from 1.
    """
    text = content.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []

    blocks = re.split(r"\n\s*\n", text)
    cues: list[SrtCue] = []
    auto_index = 1
    for block in blocks:
        lines = [ln.rstrip() for ln in block.split("\n")]
        while lines and lines[0].strip() == "":
            lines.pop(0)
        while lines and lines[-1].strip() == "":
            lines.pop()
        if not lines:
            continue

        idx_line = 0
        cue_index = auto_index
        if lines[0].strip().isdigit():
            cue_index = int(lines[0].strip())
            idx_line = 1
        if idx_line >= len(lines):
            raise SrtParseError(f"Cue {cue_index}: missing timing line")

        timing = lines[idx_line].strip()
        parts = _ARROW_RE.split(timing)
        if len(parts) != 2:
            raise SrtParseError(f"Cue {cue_index}: invalid timing line {timing!r}")
        start = _normalize_timestamp(parts[0])
        end = _normalize_timestamp(parts[1])
        body_lines = lines[idx_line + 1 :]
        if not body_lines:
            raise SrtParseError(f"Cue {cue_index}: empty text")
        body = "\n".join(body_lines)
        cues.append(SrtCue(index=cue_index, start=start, end=end, text=body))
        auto_index = cue_index + 1
    return cues


def parse_srt_file(path: Path | str) -> list[SrtCue]:
    """Read and parse an ``.srt`` file (UTF-8, with BOM tolerated)."""
    raw = Path(path).read_text(encoding="utf-8-sig")
    return parse_srt(raw)


def format_srt(cues: list[SrtCue]) -> str:
    """Serialize cues to SRT text (LF newlines, trailing newline)."""
    if not cues:
        return ""
    blocks: list[str] = []
    for cue in cues:
        blocks.append(f"{cue.index}\n{cue.start} --> {cue.end}\n{cue.text}")
    return "\n\n".join(blocks) + "\n"


def write_srt_file(path: Path | str, cues: list[SrtCue]) -> Path:
    """Write cues to ``path`` as UTF-8 SRT."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(format_srt(cues), encoding="utf-8", newline="\n")
    return out


def is_ocr_noise_line(line: str) -> bool:
    """True when a subtitle line looks like RapidOCR bitmap noise, not dialogue."""
    s = line.strip()
    if not s:
        return False
    digits = sum(ch.isdigit() for ch in s)
    letters = sum(ch.isalpha() for ch in s)
    if digits >= 6:
        return True
    if digits >= 3 and letters == 0:
        return True
    if len(s) >= 8 and digits >= 2 and letters / max(len(s), 1) < 0.55:
        return True
    # Long unbroken alnum token with digits (e.g. R315A0X2876723R72120A6A).
    if " " not in s and len(s) >= 10 and digits >= 1 and letters >= 1:
        return True
    # Long consonant soup without spaces (e.g. Aommcmahmoaann).
    if " " not in s and letters >= 12 and digits == 0 and letters == len(
        "".join(ch for ch in s if ch.isalnum())
    ):
        vowels = sum(ch.lower() in "aeiouáéíóúü" for ch in s)
        if vowels / letters < 0.25:
            return True
    return False


def strip_ocr_noise_lines(text: str) -> str:
    """Drop OCR noise lines from a cue; keep original text if nothing remains."""
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    kept = [ln for ln in lines if not is_ocr_noise_line(ln)]
    if not kept:
        return text
    # Preserve intentional blank lines only between kept content — join kept.
    return "\n".join(kept)


def default_srt_sidecar_path(media: Path) -> Path:
    """``video.mkv`` → ``video.srt`` (VLC auto-load basename)."""
    return media.with_suffix(".srt")


def write_srt_sidecar(
    media: Path | str,
    cues: list[SrtCue],
    *,
    path: Path | str | None = None,
) -> Path:
    """Write a VLC-friendly external SRT beside ``media``.

    Uses UTF-8 BOM and CRLF, which VLC on Windows loads more reliably than
    embedded SubRip/ASS tracks remuxed with FFmpeg.
    """
    media_path = Path(media)
    out = Path(path) if path is not None else default_srt_sidecar_path(media_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cleaned = [
        SrtCue(
            index=c.index,
            start=c.start,
            end=c.end,
            text=strip_ocr_noise_lines(c.text),
        )
        for c in cues
    ]
    payload = format_srt(cleaned).replace("\n", "\r\n")
    out.write_bytes(b"\xef\xbb\xbf" + payload.encode("utf-8"))
    return out.resolve()


def restore_cue_linebreaks(source: str, translated: str) -> str:
    """Reintroduce source cue line breaks when the translation collapsed them.

    Softsub renderers (TVs especially) often clip or drop a single over-long
    line. When the English cue was already wrapped, mirror that structure onto
    the Spanish text by splitting on word boundaries in proportion to the
    source line lengths. Existing breaks in ``translated`` are left alone.
    """
    src_lines = source.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    n = len(src_lines)
    if n <= 1:
        return translated

    translated_norm = translated.replace("\r\n", "\n").replace("\r", "\n")
    if translated_norm.count("\n") >= n - 1:
        return translated

    flat = " ".join(part.strip() for part in translated_norm.split("\n") if part.strip())
    words = flat.split()
    if len(words) < n:
        return translated

    weights = [max(1, len(line.strip())) for line in src_lines]
    out: list[str] = []
    start = 0
    for i, weight in enumerate(weights):
        if i == n - 1:
            out.append(" ".join(words[start:]))
            break
        remaining_words = len(words) - start
        remaining_lines = n - i
        weight_left = sum(weights[i:])
        take = max(
            1,
            min(
                remaining_words - (remaining_lines - 1),
                round(remaining_words * weight / weight_left),
            ),
        )
        out.append(" ".join(words[start : start + take]))
        start += take
    return "\n".join(out)


def apply_translations(cues: list[SrtCue], translations: dict[int, str]) -> list[SrtCue]:
    """Return new cues with text replaced by ``translations[index]``.

    Also restores source line-break structure when the model collapsed a
    multi-line cue into one line.

    Raises:
        KeyError: When a cue index is missing from ``translations``.
    """
    result: list[SrtCue] = []
    for cue in cues:
        if cue.index not in translations:
            raise KeyError(f"Missing translation for cue index {cue.index}")
        result.append(
            SrtCue(
                index=cue.index,
                start=cue.start,
                end=cue.end,
                text=restore_cue_linebreaks(cue.text, translations[cue.index]),
            )
        )
    return result
