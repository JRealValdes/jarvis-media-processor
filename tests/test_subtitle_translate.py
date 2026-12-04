"""Translation orchestration with a fake LLM client (no live API)."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis_media_processor.config import Settings
from jarvis_media_processor.subtitles.srt import SrtCue, parse_srt
from jarvis_media_processor.subtitles.translate import (
    SubtitleTranslateError,
    translate_srt_cues,
    translate_srt_file,
)


class FakeTranslator:
    def __init__(self) -> None:
        self.glossary_calls = 0
        self.chunk_calls = 0

    def extract_glossary(self, cues: list[SrtCue]) -> dict[str, str]:
        self.glossary_calls += 1
        return {"Tony": "Tony"}

    def translate_chunk(
        self,
        cues: list[SrtCue],
        *,
        glossary: dict[str, str],
        prior_translations: list[tuple[str, str]],
    ) -> dict[int, str]:
        self.chunk_calls += 1
        assert "Tony" in glossary
        return {c.index: f"ES:{c.text}" for c in cues}


def test_translate_srt_cues_chunks_and_glossary() -> None:
    cues = [
        SrtCue(i, "00:00:00,000", "00:00:01,000", f"Hello {i}") for i in range(1, 46)
    ]
    client = FakeTranslator()
    out, gloss = translate_srt_cues(
        cues,
        client,
        min_cues=10,
        max_cues=20,
        build_glossary=True,
        context_cues=2,
    )
    assert client.glossary_calls == 1
    assert client.chunk_calls == 3  # 20 + 20 + 5 folded? 45 → 20+20+5; 5<10 → fold → 20+25
    # With min=10 max=20 and 45 cues: leftover after 20+20 is 5 < 10 → fold into previous
    # First while: remaining 45 > 20, leftover 25 >= 10 → take 20
    # remaining 25 > 20, leftover 5 < 10 → shrunk = 25-10=15 >= 10 → take 15, then 10
    assert client.chunk_calls == 3
    assert gloss["Tony"] == "Tony"
    assert out[0].text == "ES:Hello 1"
    assert out[0].start == cues[0].start
    assert len(out) == 45


def test_translate_srt_file_writes_output(tmp_path: Path) -> None:
    src = tmp_path / "en.srt"
    src.write_text(
        "1\n00:00:01,000 --> 00:00:02,000\nHi Tony\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nBye\n",
        encoding="utf-8",
    )
    out = tmp_path / "es.srt"
    gloss_out = tmp_path / "glossary.json"
    settings = Settings(
        subtitle_chunk_min_cues=1,
        subtitle_chunk_max_cues=50,
        subtitle_glossary_enabled=True,
    )
    result = translate_srt_file(
        src,
        out,
        settings=settings,
        client=FakeTranslator(),
        glossary_out=gloss_out,
    )
    assert result.cue_count == 2
    assert result.chunk_count == 1
    translated = parse_srt(out.read_text(encoding="utf-8"))
    assert translated[0].text == "ES:Hi Tony"
    assert gloss_out.is_file()


def test_glossary_relevant_to_cues_filters_unused_terms() -> None:
    from jarvis_media_processor.subtitles.translate import _glossary_relevant_to_cues

    cues = [SrtCue(1, "00:00:00,000", "00:00:01,000", "Hello Tony Stark")]
    gloss = {"Tony": "Tony", "Quirk": "Don", "All Might": "All Might"}
    assert _glossary_relevant_to_cues(gloss, cues) == {"Tony": "Tony"}


def test_fake_client_missing_index_raises() -> None:
    class BadClient:
        def extract_glossary(self, cues: list[SrtCue]) -> dict[str, str]:
            return {}

        def translate_chunk(
            self,
            cues: list[SrtCue],
            *,
            glossary: dict[str, str],
            prior_translations: list[tuple[str, str]],
        ) -> dict[int, str]:
            return {}

    with pytest.raises(SubtitleTranslateError):
        translate_srt_cues(
            [SrtCue(1, "00:00:00,000", "00:00:01,000", "x")],
            BadClient(),
            min_cues=1,
            max_cues=10,
            build_glossary=False,
        )


def test_retries_split_on_invalid_json() -> None:
    class TruncatingClient:
        def __init__(self) -> None:
            self.calls = 0

        def extract_glossary(self, cues: list[SrtCue]) -> dict[str, str]:
            return {}

        def translate_chunk(
            self,
            cues: list[SrtCue],
            *,
            glossary: dict[str, str],
            prior_translations: list[tuple[str, str]],
        ) -> dict[int, str]:
            self.calls += 1
            if len(cues) > 2:
                raise SubtitleTranslateError("Model returned invalid JSON: '{…'")
            return {c.index: f"ES:{c.text}" for c in cues}

    cues = [
        SrtCue(i, "00:00:00,000", "00:00:01,000", f"Line {i}") for i in range(1, 5)
    ]
    client = TruncatingClient()
    out, _ = translate_srt_cues(
        cues,
        client,
        min_cues=1,
        max_cues=10,
        build_glossary=False,
    )
    assert len(out) == 4
    assert out[0].text == "ES:Line 1"
    assert client.calls >= 3


def test_retries_missing_cue_indexes() -> None:
    class FlakyClient:
        def __init__(self) -> None:
            self.calls = 0

        def extract_glossary(self, cues: list[SrtCue]) -> dict[str, str]:
            return {}

        def translate_chunk(
            self,
            cues: list[SrtCue],
            *,
            glossary: dict[str, str],
            prior_translations: list[tuple[str, str]],
        ) -> dict[int, str]:
            self.calls += 1
            if self.calls == 1:
                # Omit the last cue on the first attempt.
                return {c.index: f"ES:{c.text}" for c in cues[:-1]}
            return {c.index: f"ES:{c.text}" for c in cues}

    cues = [
        SrtCue(1, "00:00:00,000", "00:00:01,000", "One"),
        SrtCue(2, "00:00:01,000", "00:00:02,000", "Two"),
    ]
    client = FlakyClient()
    out, _ = translate_srt_cues(
        cues,
        client,
        min_cues=1,
        max_cues=10,
        build_glossary=False,
    )
    assert client.calls == 2
    assert out[1].text == "ES:Two"
