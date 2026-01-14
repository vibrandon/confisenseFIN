"""Performance test for the visual confidence endpoint."""

import os
import time
from pathlib import Path

import pytest
import requests

from ._endpoints_map import ENDPOINTS
from ._media import ensure_test_video

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:5000")


def test_visual_confidence_latency() -> None:
    """POST a short video to the visual confidence endpoint and measure latency."""
    endpoint = ENDPOINTS.get("visual_confidence")
    if not endpoint:
        pytest.skip(f"visual_confidence endpoint not found. Available: {ENDPOINTS}")
    url = f"{BASE_URL}{endpoint}"
    video_path = ensure_test_video()
    with open(video_path, "rb") as fh:
        files = {"file": (Path(video_path).name, fh, "video/mp4")}
        start = time.perf_counter()
        try:
            resp = requests.post(url, files=files)
        except requests.exceptions.RequestException as exc:  # pragma: no cover - network
            pytest.fail(f"request failed: {exc}")
        end = time.perf_counter()

    print(f"start: {start:.6f}")
    print(f"end: {end:.6f}")
    print(f"elapsed: {end - start:.3f}")

    assert 200 <= resp.status_code < 300
