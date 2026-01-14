# Performance Tests

These tests measure API latency for various endpoints in the ConfiSense Flask service.

## Test Video

Some performance tests optionally upload a real video file. To enable these
tests, place a file named `test.mp4` inside the
`tests/performance/ADD_TEST_VIDEO_HERE/` directory.

## Installation

Install `pytest` (and `requests`) if not already installed:

```bash
pip install pytest requests
```

## Running Tests

Run a single test:

```bash
pytest test_audio_confidence_latency.py
```

Run all tests in this directory:

```bash
pytest .
```
