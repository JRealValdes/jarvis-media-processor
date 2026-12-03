"""Tests for scaled frame extract commands and resume cache."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from jarvis_media_processor.config import Settings
from jarvis_media_processor.video.extract import (
    build_frame_extract_command,
    cached_frames_usable,
    extract_cache_fingerprint,
    extract_sampled_frames,
    normalize_extract_image_format,
)


def test_normalize_extract_image_format() -> None:
    assert normalize_extract_image_format("JPG") == "jpg"
    assert normalize_extract_image_format("jpeg") == "jpg"
    assert normalize_extract_image_format("png") == "png"
    with pytest.raises(ValueError, match="Unsupported"):
        normalize_extract_image_format("webp")


def test_build_frame_extract_command_png_omits_q() -> None:
    cmd = build_frame_extract_command(
        "ffmpeg",
        Path("in.mkv"),
        Path("out/frame_%04d.png"),
        fps=1.0,
        max_edge=512,
        image_format="png",
    )
    assert "-q:v" not in cmd
    assert any("scale=512:512:force_original_aspect_ratio=decrease" in p for p in cmd)


def test_cached_frames_usable_and_extract_skips_ffmpeg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = tmp_path / "movie.mkv"
    src.write_bytes(b"fake-media")
    out = tmp_path / "frames"
    out.mkdir()
    settings = Settings(
        _env_file=None,
        video_sample_fps=1.0,
        video_extract_max_edge=640,
        video_extract_image_format="jpg",
        video_extract_jpeg_quality=3,
    )
    fingerprint = extract_cache_fingerprint(
        src,
        fps=1.0,
        max_edge=640,
        image_format="jpg",
        jpeg_quality=3,
    )
    # Seed two complete frames + matching manifest.
    for index in (1, 2):
        Image.new("RGB", (80, 45), (index * 40, 10, 10)).save(
            out / f"frame_{index:04d}.jpg",
            quality=85,
        )
    (out / "extract_manifest.json").write_text(
        __import__("json").dumps({**fingerprint, "frame_count": 2, "complete": True})
        + "\n",
        encoding="utf-8",
    )
    assert cached_frames_usable(out, fingerprint)

    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: Any) -> Any:
        calls.append(cmd)

        class Result:
            returncode = 0
            stderr = ""

        return Result()

    monkeypatch.setattr(
        "jarvis_media_processor.video.extract.resolve_ffmpeg",
        lambda _p: "ffmpeg",
    )
    monkeypatch.setattr(
        "jarvis_media_processor.video.extract.subprocess.run",
        fake_run,
    )

    frames = extract_sampled_frames(src, out, settings=settings, role="base")
    assert len(frames) == 2
    assert calls == []  # cache hit: no FFmpeg


def test_extract_writes_manifest_after_ffmpeg(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    src = tmp_path / "movie.mkv"
    src.write_bytes(b"fake-media")
    out = tmp_path / "frames"
    settings = Settings(
        _env_file=None,
        video_sample_fps=1.0,
        video_extract_max_edge=320,
        video_extract_image_format="jpg",
        video_extract_jpeg_quality=3,
    )

    class Result:
        returncode = 0
        stderr = ""

    def fake_run(cmd: list[str], **_kwargs: Any) -> Result:
        assert any("scale=320:320" in part for part in cmd)
        # FFmpeg would write frame_0001.jpg …; emulate two frames.
        out.mkdir(parents=True, exist_ok=True)
        for index in (1, 2):
            Image.new("RGB", (64, 36), (index * 20, 0, 80)).save(
                out / f"frame_{index:04d}.jpg",
                quality=85,
            )
        return Result()

    monkeypatch.setattr(
        "jarvis_media_processor.video.extract.resolve_ffmpeg",
        lambda _p: "ffmpeg",
    )
    monkeypatch.setattr(
        "jarvis_media_processor.video.extract.subprocess.run",
        fake_run,
    )

    frames = extract_sampled_frames(src, out, settings=settings)
    assert len(frames) == 2
    manifest = out / "extract_manifest.json"
    assert manifest.is_file()
    fingerprint = extract_cache_fingerprint(
        src,
        fps=1.0,
        max_edge=320,
        image_format="jpg",
        jpeg_quality=3,
    )
    assert cached_frames_usable(out, fingerprint)
