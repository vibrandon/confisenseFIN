"""Performance test for the text confidence endpoint."""

import os
import time

import pytest
import requests

from ._endpoints_map import ENDPOINTS

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:5000")


def test_text_confidence_latency() -> None:
    """POST sample text and measure latency."""
    endpoint = ENDPOINTS.get("text_confidence")
    if not endpoint:
        pytest.skip(f"text_confidence endpoint not found. Available: {ENDPOINTS}")
    url = f"{BASE_URL}{endpoint}"
    payload = {"text": "This is a sample text for confidence scoring."}
    start = time.perf_counter()
    try:
        resp = requests.post(url, json=payload)
    except requests.exceptions.RequestException as exc:  # pragma: no cover - network
        pytest.fail(f"request failed: {exc}")
    end = time.perf_counter()

    print(f"start: {start:.6f}")
    print(f"end: {end:.6f}")
    print(f"elapsed: {end - start:.3f}")

    assert 200 <= resp.status_code < 300
