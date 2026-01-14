"""
Audio analysis module exports.

Provides thin wrappers around audio inference functions:
- Engaging Tone (`api/models/audio/audio_engagingTone.py`)
- Speech dynamics (pauses, continuity, voiced ratio) (`api/models/audio/audio_2.py`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

from api.models.audio.audio_engagingTone import (
    run_inference,
    DEFAULT_MODEL_PATH,
    DEFAULT_SCALER_PATH,
    DEFAULT_FEATURES_JSON,
)
from api.models.audio.audio_2 import analyze_speech_dynamics, analyze_speech_dynamics_full


def engaging_tone_from_path(
    input_path: str,
    model_path: Optional[str] = None,
    scaler_path: Optional[str] = None,
    features_json: Optional[str] = None,
    write_json_to: Optional[str] = None,
) -> Dict[str, float]:
    """Run engaging tone inference from an audio/video file path.

    - `input_path`: path to .wav, .mp3, .mp4, etc.
    - `model_path`: optional override for the model file (.pt or .pkl)
    - `scaler_path`: optional override for a joblib scaler (.pkl)
    - `features_json`: optional override for a JSON listing feature order
    - `write_json_to`: optional output path to write the result JSON
    """

    return run_inference(
        input_path=input_path,
        model_path=Path(model_path) if model_path else DEFAULT_MODEL_PATH,
        scaler_path=Path(scaler_path) if scaler_path else DEFAULT_SCALER_PATH,
        features_json=Path(features_json) if features_json else DEFAULT_FEATURES_JSON,
        write_json_to=Path(write_json_to) if write_json_to else None,
    )


def speech_dynamics_from_path(
    input_path: str,
    *,
    vad_mode: int = 2,
) -> Dict[str, float]:
    """Compute pauses, continuity, and voiced_ratio from an audio/video file.

    - `input_path`: path to .wav, .mp3, .mp4, etc.
    - `vad_mode`: WebRTC‑VAD aggressiveness 0..3 (higher is stricter)
    """

    return analyze_speech_dynamics(
        input_path=input_path,
        vad_mode=vad_mode,
    )


def speech_dynamics_full_from_path(
    input_path: str,
    *,
    vad_mode: int = 2,
) -> Dict[str, object]:
    """Return full metrics and score like the notebook.

    Response shape: { "metrics": {...}, "pauses_continuity_score_0_1": float }
    """
    return analyze_speech_dynamics_full(
        input_path=input_path,
        vad_mode=vad_mode,
    )


__all__ = [
    "engaging_tone_from_path",
    "speech_dynamics_from_path",
    "speech_dynamics_full_from_path",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_SCALER_PATH",
    "DEFAULT_FEATURES_JSON",
]
