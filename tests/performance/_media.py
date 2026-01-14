from __future__ import annotations

import math
import struct
import subprocess
from pathlib import Path
import wave
import shutil

import pytest


def make_valid_wav(path: str, duration_s: float = 1.0, sr: int = 16000) -> str:
    """Write a mono 16-bit PCM WAV containing a short sine wave."""
    n_samples = int(duration_s * sr)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        for i in range(n_samples):
            sample = int(32767 * 0.5 * math.sin(2 * math.pi * 440 * i / sr))
            wf.writeframes(struct.pack("<h", sample))
    return path


def ensure_test_video() -> Path:
    """Return path to a small valid MP4, generating it with ffmpeg if absent."""
    target = Path(__file__).parent / "ADD_TEST_VIDEO_HERE" / "test.mp4"
    if target.exists():
        return target
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required to generate test video")
    target.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=320x240:d=2",
        "-r",
        "24",
        str(target),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as exc:
        pytest.skip(f"failed to generate test video: {exc}")
    return target
