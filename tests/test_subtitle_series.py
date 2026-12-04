"""Series mode shared glossary and mode detection (no live API)."""

from __future__ import annotations

from pathlib import Path

from jarvis_media_processor.config import Settings
from jarvis_media_processor.subtitles.pipeline import (
    SubtitleMode,
    resolve_mode,
    translate_series_folder,
)
from jarvis_media_processor.subtitles.srt import SrtCue, write_srt_file


class FakeTranslator:
    def __init__(self) -> None:
        self.glossary_calls = 0
        self.seen_glossary_sizes: list[int] = []

    def extract_glossary(self, cues: list[SrtCue]) -> dict[str, str]:
        self.glossary_calls += 1
        # Series should pass cues from every episode into one glossary call.
        assert len(cues) >= 4
        return {"Alice": "Alicia", "Bob": "Bob"}

    def translate_chunk(
        self,
        cues: list[SrtCue],
        *,
        glossary: dict[str, str],
        prior_translations: list[tuple[str, str]],
    ) -> dict[int, str]:
        self.seen_glossary_sizes.append(len(glossary))
        assert glossary.get("Alice") == "Alicia"
        return {c.index: f"ES:{c.text}" for c in cues}


def test_resolve_mode_auto() -> None:
    assert resolve_mode(Path("movie.mkv"), SubtitleMode.AUTO) is SubtitleMode.MOVIE
    assert resolve_mode(Path("season"), SubtitleMode.AUTO) is SubtitleMode.SERIES
    assert resolve_mode(Path("season"), SubtitleMode.MOVIE) is SubtitleMode.MOVIE


def test_series_shared_glossary_once(tmp_path: Path) -> None:
    folder = tmp_path / "season"
    folder.mkdir()
    # Pretend episode SRTs already exist; drive series via source=srt by
    # writing tiny videos is heavy — call translate_series with mocked
    # resolve by using .srt-only is not supported. Instead write two
    # sidecar-less flows using translate_series_folder after patching
    # resolve_english_srt via pre-built eng files and monkeypatch.

    eng1 = tmp_path / "e1.eng.srt"
    eng2 = tmp_path / "e2.eng.srt"
    write_srt_file(
        eng1,
        [
            SrtCue(1, "00:00:01,000", "00:00:02,000", "Alice arrives"),
            SrtCue(2, "00:00:02,000", "00:00:03,000", "Bob smiles"),
        ],
    )
    write_srt_file(
        eng2,
        [
            SrtCue(1, "00:00:01,000", "00:00:02,000", "Alice trains"),
            SrtCue(2, "00:00:02,000", "00:00:03,000", "Bob teaches"),
        ],
    )

    # Create placeholder "videos" that are just empty files with video suffix;
    # resolve_english_srt will be monkeypatched.
    v1 = folder / "ep01.mkv"
    v2 = folder / "ep02.mkv"
    v1.write_bytes(b"x")
    v2.write_bytes(b"x")

    mapping = {v1.resolve(): eng1, v2.resolve(): eng2}

    def fake_resolve(media: Path, **kwargs: object) -> tuple[Path, str]:
        return mapping[media.resolve()], "srt"

    import jarvis_media_processor.subtitles.pipeline as pipeline

    original = pipeline.resolve_english_srt
    pipeline.resolve_english_srt = fake_resolve  # type: ignore[assignment]
    try:
        client = FakeTranslator()
        settings = Settings(
            subtitle_chunk_min_cues=1,
            subtitle_chunk_max_cues=50,
            subtitle_glossary_enabled=True,
            subtitle_in_place_default=False,
        )
        result = translate_series_folder(
            folder,
            settings=settings,
            client=client,
            mux=False,
            in_place=False,
            glossary_out=tmp_path / "glossary.json",
        )
    finally:
        pipeline.resolve_english_srt = original  # type: ignore[assignment]

    assert client.glossary_calls == 1
    assert len(result.episodes) == 2
    assert result.glossary["Alice"] == "Alicia"
    assert (tmp_path / "glossary.json").is_file()
    for ep in result.episodes:
        assert ep.output_srt.is_file()
        assert "ES:" in ep.output_srt.read_text(encoding="utf-8")
