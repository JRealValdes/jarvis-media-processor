"""SRT parse/write and translation application."""

from __future__ import annotations

from pathlib import Path

import pytest

from jarvis_media_processor.subtitles.srt import (
    SrtCue,
    SrtParseError,
    apply_translations,
    default_srt_sidecar_path,
    format_srt,
    parse_srt,
    parse_srt_file,
    restore_cue_linebreaks,
    strip_ocr_noise_lines,
    write_srt_file,
    write_srt_sidecar,
)

SAMPLE = """1
00:00:01,000 --> 00:00:03,500
Hello, <i>Tony</i>.

2
00:00:04,000 --> 00:00:06,000
We need a plan.
"""


def test_parse_and_format_roundtrip() -> None:
    cues = parse_srt(SAMPLE)
    assert len(cues) == 2
    assert cues[0].index == 1
    assert cues[0].start == "00:00:01,000"
    assert cues[0].end == "00:00:03,500"
    assert cues[0].text == "Hello, <i>Tony</i>."
    assert cues[1].text == "We need a plan."
    assert parse_srt(format_srt(cues)) == cues


def test_parse_accepts_dot_millis() -> None:
    cues = parse_srt("1\n00:00:01.000 --> 00:00:02.000\nHi\n")
    assert cues[0].start == "00:00:01,000"
    assert cues[0].end == "00:00:02,000"


def test_parse_rejects_bad_timing() -> None:
    with pytest.raises(SrtParseError):
        parse_srt("1\nnot-a-time\nHi\n")


def test_apply_translations_preserves_timing() -> None:
    cues = parse_srt(SAMPLE)
    out = apply_translations(cues, {1: "Hola, <i>Tony</i>.", 2: "Necesitamos un plan."})
    assert out[0].start == cues[0].start
    assert out[0].text == "Hola, <i>Tony</i>."
    assert out[1].text == "Necesitamos un plan."


def test_restore_cue_linebreaks_splits_collapsed_translation() -> None:
    source = "and there does not appear to be\nanyone registered with the name Shigaraki"
    collapsed = "y no parece haber nadie registrado con el nombre Shigaraki"
    restored = restore_cue_linebreaks(source, collapsed)
    assert "\n" in restored
    assert restored.split("\n")[0]
    assert "Shigaraki" in restored.split("\n")[1]
    # Already wrapped → unchanged
    assert restore_cue_linebreaks(source, "linea uno\nlinea dos") == "linea uno\nlinea dos"
    # Single-line source → unchanged
    assert restore_cue_linebreaks("solo", collapsed) == collapsed


def test_apply_translations_restores_linebreaks() -> None:
    cues = [
        SrtCue(
            1,
            "00:06:43,194",
            "00:06:48,158",
            "and there does not appear to be\nanyone registered with the name Shigaraki",
        )
    ]
    out = apply_translations(
        cues,
        {1: "y no parece haber nadie registrado con el nombre Shigaraki"},
    )
    assert "\n" in out[0].text
    assert out[0].start == "00:06:43,194"


def test_apply_translations_missing_index() -> None:
    cues = parse_srt(SAMPLE)
    with pytest.raises(KeyError):
        apply_translations(cues, {1: "Hola"})


def test_write_and_read_file(tmp_path: Path) -> None:
    path = tmp_path / "a.srt"
    cues = [
        SrtCue(1, "00:00:00,000", "00:00:01,000", "One"),
        SrtCue(2, "00:00:01,000", "00:00:02,000", "Two"),
    ]
    write_srt_file(path, cues)
    assert parse_srt_file(path) == cues


def test_strip_ocr_noise_lines() -> None:
    dirty = (
        '"¿Cómo están conectados\n'
        "con la Liga de Villanos?\"\n"
        "A1004000000004\n"
        "20222228m22"
    )
    cleaned = strip_ocr_noise_lines(dirty)
    assert "Liga de Villanos" in cleaned
    assert "A1004000000004" not in cleaned
    assert "20222228m22" not in cleaned
    assert strip_ocr_noise_lines("Hola mundo") == "Hola mundo"


def test_write_srt_sidecar_utf8_bom_crlf(tmp_path: Path) -> None:
    media = tmp_path / "episode.mkv"
    media.write_bytes(b"x")
    cues = [
        SrtCue(
            1,
            "00:00:15,883",
            "00:00:19,803",
            "¿Son estos causados por\naccidentes?\n798709",
        )
    ]
    out = write_srt_sidecar(media, cues)
    assert out == default_srt_sidecar_path(media)
    raw = out.read_bytes()
    assert raw.startswith(b"\xef\xbb\xbf")
    assert b"\r\n" in raw
    text = raw.decode("utf-8-sig")
    assert "¿Son estos" in text
    assert "798709" not in text
    assert parse_srt_file(out)[0].start == "00:00:15,883"
