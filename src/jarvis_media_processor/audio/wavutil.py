"""Minimal WAV helpers (PCM 16-bit) without extra audio I/O dependencies."""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray


_WAV_WRITE_BLOCK = 1_000_000


def write_pcm16_wav(
    path: Path,
    samples: NDArray[np.floating],
    *,
    sample_rate: int,
) -> None:
    """Write float samples in [-1, 1] as 16-bit PCM WAV.

    Args:
        path: Destination path.
        samples: 1-D mono array, or 2-D shaped ``(channels, n_samples)``.
        sample_rate: Sample rate in Hz.

    Writes in blocks so title-length stereo never materializes a full
    interleaved float/int16 copy in RAM.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep float32 when possible — a title-length float64 copy can OOM.
    arr = np.asarray(samples)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float32)
    if arr.ndim == 1:
        channels = 1
        n = int(arr.shape[0])

        def _block(start: int, end: int) -> bytes:
            frames = np.clip(arr[start:end], -1.0, 1.0)
            return (frames * np.float32(32767.0)).astype(np.int16).tobytes()

    elif arr.ndim == 2:
        channels = int(arr.shape[0])
        n = int(arr.shape[-1])

        def _block(start: int, end: int) -> bytes:
            frames = np.clip(arr[:, start:end], -1.0, 1.0)
            interleaved = (
                frames.T.reshape(-1) * np.float32(32767.0)
            ).astype(np.int16)
            return interleaved.tobytes()

    else:
        raise ValueError("samples must be 1-D or 2-D (channels, n)")

    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for start in range(0, n, _WAV_WRITE_BLOCK):
            end = min(n, start + _WAV_WRITE_BLOCK)
            wf.writeframes(_block(start, end))


def read_pcm16_wav(
    path: Path,
    *,
    mix_to_mono: bool = True,
    dtype: np.dtype[Any] | type[np.floating] = np.float32,
) -> tuple[NDArray[np.floating], int]:
    """Read a PCM WAV into float samples (default ``float32`` to limit RAM).

    Args:
        path: WAV file path.
        mix_to_mono: If True (default), return 1-D mono. If False, return
            ``(channels, n_samples)`` for multi-channel files.
        dtype: Floating dtype for the returned samples (``float32`` default).

    Returns:
        ``(samples, sample_rate)``.

    Raises:
        ValueError: If the WAV is not 16-bit PCM.
    """
    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw = wf.readframes(n_frames)

    if sample_width != 2:
        raise ValueError(f"Only 16-bit PCM WAV supported, got sample_width={sample_width}")

    scale = np.dtype(dtype).type(32768.0)
    data = np.frombuffer(raw, dtype=np.int16).astype(dtype, copy=False) / scale
    if channels == 1:
        return data, sample_rate
    shaped = data.reshape(-1, channels).T
    if mix_to_mono:
        return shaped.mean(axis=0), sample_rate
    return shaped, sample_rate
