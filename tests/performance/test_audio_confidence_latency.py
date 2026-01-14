"""Performance test for the audio confidence endpoint."""

import os
import tempfile
import time
from pathlib import Path

import pytest
import requests

from ._endpoints_map import ENDPOINTS
from ._media import make_valid_wav

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:5000")


def _valid_audio_path() -> str:
    """Create a temporary valid WAV file."""
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    return make_valid_wav(path)


def test_audio_confidence_latency() -> None:
    """POST a valid audio file and measure latency."""
    endpoint = ENDPOINTS.get("audio_engaging_tone")
    if not endpoint:
        pytest.skip(f"audio_engaging_tone endpoint not found. Available: {ENDPOINTS}")
    url = f"{BASE_URL}{endpoint}"
    audio_path = _valid_audio_path()
    try:
        with open(audio_path, "rb") as fh:
            files = {"file": (Path(audio_path).name, fh, "audio/wav")}
            start = time.perf_counter()
            try:
                resp = requests.post(url, files=files)
            except requests.exceptions.RequestException as exc:  # pragma: no cover - network
                pytest.fail(f"request failed: {exc}")
            end = time.perf_counter()
    finally:
        os.remove(audio_path)

    print(f"start: {start:.6f}")
    print(f"end: {end:.6f}")
    print(f"elapsed: {end - start:.3f}")

    assert 200 <= resp.status_code < 300
