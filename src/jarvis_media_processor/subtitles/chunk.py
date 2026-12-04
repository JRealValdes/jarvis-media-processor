"""Split subtitle cues into translation chunks with min/max size bounds."""

from __future__ import annotations

from jarvis_media_processor.subtitles.srt import SrtCue


class ChunkConfigError(ValueError):
    """Chunk size configuration is invalid."""


def chunk_cues(
    cues: list[SrtCue],
    *,
    min_cues: int,
    max_cues: int,
) -> list[list[SrtCue]]:
    """Partition ``cues`` into contiguous chunks.

    Rules:
    - Prefer packing near ``max_cues`` without going under ``min_cues``.
    - If taking ``max_cues`` would leave a final remainder shorter than
      ``min_cues``, shrink this chunk so the remainder is exactly ``min_cues``
      (when that still leaves this chunk ``>= min_cues``); otherwise fold the
      remainder into this chunk (may exceed ``max_cues``).
    - If ``len(cues) <= max_cues``, return a single chunk (even if ``< min``).

    Raises:
        ChunkConfigError: When ``min_cues`` / ``max_cues`` are inconsistent.
    """
    if min_cues < 1:
        raise ChunkConfigError(f"min_cues must be >= 1 (got {min_cues})")
    if max_cues < min_cues:
        raise ChunkConfigError(
            f"max_cues ({max_cues}) must be >= min_cues ({min_cues})"
        )
    if not cues:
        return []
    if len(cues) <= max_cues:
        return [list(cues)]

    chunks: list[list[SrtCue]] = []
    i = 0
    n = len(cues)
    while i < n:
        remaining = n - i
        if remaining <= max_cues:
            tail = list(cues[i:])
            if chunks and len(tail) < min_cues:
                chunks[-1].extend(tail)
            else:
                chunks.append(tail)
            break

        take = max_cues
        leftover = remaining - take
        if 0 < leftover < min_cues:
            # Prefer shrinking so the next chunk can meet min_cues.
            shrunk = remaining - min_cues
            if shrunk >= min_cues:
                take = shrunk
            else:
                take = remaining

        chunks.append(list(cues[i : i + take]))
        i += take

    return chunks
