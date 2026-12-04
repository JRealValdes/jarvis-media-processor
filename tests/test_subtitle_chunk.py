"""Chunking bounds for subtitle translation."""

from __future__ import annotations

import pytest

from jarvis_media_processor.subtitles.chunk import ChunkConfigError, chunk_cues
from jarvis_media_processor.subtitles.srt import SrtCue


def _cues(n: int) -> list[SrtCue]:
    return [
        SrtCue(i, "00:00:00,000", "00:00:01,000", f"line {i}") for i in range(1, n + 1)
    ]


def test_single_chunk_when_under_max() -> None:
    chunks = chunk_cues(_cues(10), min_cues=20, max_cues=80)
    assert len(chunks) == 1
    assert len(chunks[0]) == 10


def test_empty() -> None:
    assert chunk_cues([], min_cues=5, max_cues=10) == []


def test_packs_near_max() -> None:
    chunks = chunk_cues(_cues(160), min_cues=20, max_cues=80)
    assert [len(c) for c in chunks] == [80, 80]


def test_avoids_tiny_remainder_by_shrinking() -> None:
    # 95 cues, max 80 → leftover 15 < min 20 → shrink first to 75, then 20.
    chunks = chunk_cues(_cues(95), min_cues=20, max_cues=80)
    assert [len(c) for c in chunks] == [75, 20]
    assert sum(len(c) for c in chunks) == 95


def test_folds_when_cannot_shrink_to_min() -> None:
    # min=max=5, 7 cues: first take would leave 2; cannot shrink to leave 5
    # with first also >=5 while staying useful → fold into one oversized chunk.
    chunks = chunk_cues(_cues(7), min_cues=5, max_cues=5)
    assert len(chunks) == 1
    assert len(chunks[0]) == 7


def test_invalid_config() -> None:
    with pytest.raises(ChunkConfigError):
        chunk_cues(_cues(10), min_cues=0, max_cues=5)
    with pytest.raises(ChunkConfigError):
        chunk_cues(_cues(10), min_cues=10, max_cues=5)
