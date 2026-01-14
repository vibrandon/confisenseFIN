"""
Thin wrappers around visual inference modules.

Exposes stable functions for the API layer without importing heavy dependencies
at app startup.
"""

from __future__ import annotations

from typing import Dict


def run_visual_inference(video_path: str) -> Dict:
    """Proxy to the visual confidence pipeline."""
    from api.models.visual.visual import run_visual_inference as _run  # lazy import

    return _run(video_path)


def run_visual_gaze(video_path: str) -> Dict:
    """Proxy to the gaze estimation pipeline."""
    from api.models.visual.visual_gaze import run_gaze_inference as _run  # lazy import

    return _run(video_path)
