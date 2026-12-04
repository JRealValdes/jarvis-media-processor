"""Whisper audio extract command construction (no live API)."""

from __future__ import annotations

from pathlib import Path

from jarvis_media_processor.subtitles.whisper_source import build_whisper_audio_command


def test_build_whisper_audio_command() -> None:
    cmd = build_whisper_audio_command(
        "ffmpeg",
        Path("ep.mkv"),
        Path("ep.mp3"),
        audio_stream_index=0,
    )
    assert cmd[0] == "ffmpeg"
    assert "0:a:0" in cmd
    assert "libmp3lame" in cmd
    assert "16000" in cmd
    assert str(Path("ep.mp3")) == cmd[-1]
