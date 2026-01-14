"""Performance test for uploading a large video to the visual inference endpoint."""

import os
import subprocess
import tempfile
import time
from pathlib import Path
import shutil

import pytest
import requests

from ._endpoints_map import ENDPOINTS
from ._media import ensure_test_video

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:5000")


def _large_video_path() -> Path:
    """Return a path to a larger video built from the base fixture."""
    base = ensure_test_video()
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg required to enlarge video")
    fd, tmp_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    tmp = Path(tmp_path)
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-stream_loop",
                "30",
                "-i",
                str(base),
                "-c",
                "copy",
                str(tmp),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except Exception as exc:
        os.remove(tmp)
        pytest.skip(f"failed to build large video: {exc}")
    return tmp


def test_max_length_video_inference() -> None:
    """Upload a large video and measure inference latency."""
    endpoint = ENDPOINTS.get("visual_confidence")
    if not endpoint:
        pytest.skip(f"visual_confidence endpoint not found. Available: {ENDPOINTS}")
    url = f"{BASE_URL}{endpoint}"
    video_path = _large_video_path()
    try:
        with open(video_path, "rb") as fh:
            files = {"file": (video_path.name, fh, "video/mp4")}
            start = time.perf_counter()
            try:
                resp = requests.post(url, files=files)
            except requests.exceptions.RequestException as exc:  # pragma: no cover - network
                pytest.fail(f"request failed: {exc}")
            end = time.perf_counter()
    finally:
        if video_path.exists():
            os.remove(video_path)

    print(f"start: {start:.6f}")
    print(f"end: {end:.6f}")
    print(f"elapsed: {end - start:.3f}")

    assert 200 <= resp.status_code < 300
