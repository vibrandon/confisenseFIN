# backend/models/Audio/audio_engagingTone.py
# Inference for Engaging Tone from an audio track or a video file.
# Uses Praat via parselmouth for features, a saved scaler for alignment,
# and a saved regression model (TorchScript .pt or scikit-learn .pkl).
# Normalises the prediction to a 0..1 confidence score.

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional
import math

import numpy as np
import pandas as pd
from joblib import load as joblib_load

# audio features via Praat
import parselmouth

# optional torch support (TorchScript or state_dict)
try:
    import torch  # noqa
    import torch.nn as nn
    import torch.nn.functional as F
    _TORCH_OK = True
except Exception:
    _TORCH_OK = False


# ---------------------------
# configuration
# ---------------------------

TARGET_MIN = 1.0    # EngagingTone lower bound
TARGET_MAX = 7.0    # EngagingTone upper bound

DEFAULT_MODEL_PATH = Path("api/models/audio/model/audio1regressor.pt")  # change if needed
DEFAULT_SCALER_PATH = Path("api/models/audio/model/scalar/audio1scaler.pkl")  # your saved scaler
DEFAULT_FEATURES_JSON = Path("api/models/audio/model/features.json")  # JSON with feature order


# ---------------------------
# helpers
# ---------------------------

def is_video(path: Path) -> bool:
    return path.suffix.lower() in {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}

def ffmpeg_extract_wav(src: Path, dst: Path, sr: int = 16000) -> None:
    """Extract a mono wav from a video or audio container using ffmpeg."""
    cmd = [
        "ffmpeg", "-y",
        "-i", str(src),
        "-ac", "1",
        "-ar", str(sr),
        str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:
        raise RuntimeError("ffmpeg is not installed or not on PATH")
    except subprocess.CalledProcessError as e:
        err = e.stderr.decode(errors="ignore")
        raise RuntimeError(f"ffmpeg failed: {err[:2000]}")

def to_confidence_0_1(engaging_tone: float) -> float:
    """Map 1..7 EngagingTone to 0..1 and clip."""
    score = (engaging_tone - TARGET_MIN) * (1 / (TARGET_MAX - TARGET_MIN))
    return float(min(1.0, max(0.0, score)))

def round_sig(x: float, sig: int = 2) -> float:
    """Round to a number of significant figures as a float."""
    if x == 0 or not math.isfinite(x):
        return float(x)
    return float(round(x, sig - 1 - int(math.floor(math.log10(abs(x))))))

def load_feature_order(features_json: Optional[Path]) -> Optional[List[str]]:
    if not features_json:
        return None
    if not features_json.exists():
        return None
    try:
        data = json.loads(features_json.read_text())
        if isinstance(data, dict) and "feature_names" in data:
            return list(data["feature_names"])
        if isinstance(data, list):
            return list(data)
    except Exception:
        return None
    return None


# ---------------------------
# feature extraction with parselmouth
# mirrors your notebook cell
# ---------------------------

def extract_features_from_audio(audio_path: Path) -> pd.DataFrame:
    snd = parselmouth.Sound(str(audio_path))
    pitch = snd.to_pitch()
    intensity = snd.to_intensity()
    point_process = parselmouth.praat.call(snd, "To PointProcess (periodic, cc)", 75, 500)
    formant = snd.to_formant_burg()

    # build feature vector
    features: Dict[str, float] = {
        # duration
        "duration": float(snd.get_total_duration()),

        # pitch stats
        "min_pitch": float(np.min(pitch.selected_array["frequency"][pitch.selected_array["frequency"] > 0])) if np.any(pitch.selected_array["frequency"] > 0) else 0.0,
        "max_pitch": float(np.max(pitch.selected_array["frequency"])) if pitch.selected_array["frequency"].size else 0.0,
        "mean_pitch": float(parselmouth.praat.call(pitch, "Get mean", 0, 0, "Hertz")),
        "pitch_sd": float(parselmouth.praat.call(pitch, "Get standard deviation", 0, 0, "Hertz")),

        # intensity
        "intensityMin": float(np.min(intensity.values[0])) if intensity.values.size else 0.0,
        "intensityMax": float(np.max(intensity.values[0])) if intensity.values.size else 0.0,
        "intensityMean": float(np.mean(intensity.values[0])) if intensity.values.size else 0.0,
        "intensitySD": float(np.std(intensity.values[0])) if intensity.values.size else 0.0,

        # jitter and shimmer
        "jitter": float(parselmouth.praat.call(point_process, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)),
        "shimmer": float(parselmouth.praat.call([snd, point_process], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)),

        # formants (use entire time range: 0..0)
        "fmean1": float(parselmouth.praat.call(formant, "Get mean", 1, 0, 0, "Hertz")),
        "fmean2": float(parselmouth.praat.call(formant, "Get mean", 2, 0, 0, "Hertz")),
        "fmean3": float(parselmouth.praat.call(formant, "Get mean", 3, 0, 0, "Hertz")),
    }

    # derived
    features["f2meanf1"] = (features["fmean2"] / features["fmean1"]) if features["fmean1"] else 0.0
    features["f3meanf1"] = (features["fmean3"] / features["fmean1"]) if features["fmean1"] else 0.0
    features["diffPitchMaxMin"] = features["max_pitch"] - features["min_pitch"]
    features["diffPitchMaxMean"] = features["max_pitch"] - features["mean_pitch"]

    return pd.DataFrame([features])


# ---------------------------
# alignment and scaling
# ---------------------------

def align_and_scale(
    new_features: pd.DataFrame,
    feature_order: List[str],
    scaler_path: Optional[Path],
) -> np.ndarray:
    """Align columns to the training order and optionally apply scaling.

    Preference for column order is:
      1) scaler.feature_names_in_ if present
      2) provided feature_order (e.g., from features.json)
    Missing columns are added with 0.0; extras are dropped.
    """
    scaler = None
    scaler_order: Optional[List[str]] = None
    if scaler_path and scaler_path.exists():
        try:
            scaler = joblib_load(scaler_path)
            if hasattr(scaler, "feature_names_in_"):
                scaler_order = list(getattr(scaler, "feature_names_in_"))  # type: ignore[arg-type]
        except Exception:
            scaler = None
            scaler_order = None

    order = scaler_order if scaler_order else list(feature_order)

    # ensure required columns exist
    for col in order:
        if col not in new_features.columns:
            new_features[col] = 0.0

    # reorder and restrict to expected columns
    new_features = new_features[order]
    assert list(new_features.columns) == list(order), "Column order mismatch"

    # apply scaler if provided
    if scaler is not None:
        X_scaled = scaler.transform(new_features)
    else:
        X_scaled = new_features.values

    return X_scaled


# ---------------------------
# prediction
# ---------------------------

# Minimal PyTorch model used during training (from notebook)
if _TORCH_OK:
    class ConfidenceRegressor(nn.Module):
        def __init__(self, input_dim: int):
            super().__init__()
            self.fc1 = nn.Linear(input_dim, 128)
            self.fc2 = nn.Linear(128, 64)
            self.fc3 = nn.Linear(64, 1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = F.relu(self.fc1(x))
            x = F.relu(self.fc2(x))
            x = self.fc3(x)
            x = torch.sigmoid(x) * 6 + 1  # scale to 1..7
            return x.squeeze(-1)

def predict_with_model(X_scaled: np.ndarray, model_path: Path) -> float:
    """
    Returns an EngagingTone value on the original 1..7 scale.
    Supports:
      - TorchScript .pt model that returns a single float per row
      - scikit-learn .pkl estimator with .predict
    """
    suffix = model_path.suffix.lower()
    if suffix == ".pkl":
        model = joblib_load(model_path)
        y = model.predict(X_scaled)
        return float(y[0])

    if suffix == ".pt":
        if not _TORCH_OK:
            raise RuntimeError("PyTorch is not available but a .pt model was provided")

        # Try TorchScript model first
        model = None
        try:
            model = torch.jit.load(str(model_path), map_location="cpu")
            model.eval()
        except Exception:
            model = None

        with torch.no_grad():
            inp = torch.tensor(X_scaled, dtype=torch.float32)
            if model is not None:
                y = model(inp)
            else:
                # Fallback: state_dict saved via torch.save(model.state_dict(), ...)
                input_dim = X_scaled.shape[1]
                nn_model = ConfidenceRegressor(input_dim)
                state = torch.load(str(model_path), map_location="cpu")
                nn_model.load_state_dict(state)
                nn_model.eval()
                y = nn_model(inp)
            y = y.squeeze().cpu().numpy()
        return float(np.ravel(y)[0])

    raise ValueError(f"Unsupported model file: {model_path}")


# ---------------------------
# main API function
# ---------------------------

def run_inference(
    input_path: str,
    model_path: Path = DEFAULT_MODEL_PATH,
    scaler_path: Optional[Path] = DEFAULT_SCALER_PATH,
    features_json: Optional[Path] = DEFAULT_FEATURES_JSON,
    write_json_to: Optional[Path] = None,
) -> Dict[str, float]:
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"File not found: {src}")

    # 1. ensure we have a wav to feed to parselmouth
    # Treat non-wav (e.g. mp3, mp4) as needing extraction via ffmpeg.
    if is_video(src) or src.suffix.lower() not in {".wav", ".wave"}:
        tmp_wav = src.with_suffix(".tmp_infer.wav")
        ffmpeg_extract_wav(src, tmp_wav, sr=16000)
        wav_path = tmp_wav
    else:
        wav_path = src

    # 2. extract features
    feats = extract_features_from_audio(wav_path)

    # cleanup temp
    if wav_path.name.endswith(".tmp_infer.wav"):
        try:
            wav_path.unlink()
        except Exception:
            pass

    # 3. get training feature order
    feature_order = load_feature_order(features_json)
    if not feature_order:
        # fall back to using current columns
        feature_order = list(feats.columns)


    # 4. align and scale
    X_scaled = align_and_scale(feats, feature_order, scaler_path)

    # 5. predict and normalise


    engagingTone = predict_with_model(X_scaled, model_path)
    engagingTone_z = to_confidence_0_1(engagingTone)

    result = {
        "engaging_tone_0_1": round_sig(engagingTone_z, 2),
    }

    # 6. save json if requested
    if write_json_to:
        write_json_to = Path(write_json_to)
        write_json_to.parent.mkdir(parents=True, exist_ok=True)
        write_json_to.write_text(json.dumps(result, indent=2))

    return result


# ---------------------------
# CLI
# ---------------------------

def main():
    parser = argparse.ArgumentParser(description="Engaging Tone inference from audio or video")
    parser.add_argument("input_path", help="Path to .wav or .mp4 etc.")
    parser.add_argument("--model", type=str, default=str(DEFAULT_MODEL_PATH), help="Path to model .pt or .pkl")
    parser.add_argument("--scaler", type=str, default=str(DEFAULT_SCALER_PATH), help="Path to scaler .pkl. If your model already scales, point to a non existing path")
    parser.add_argument("--features", type=str, default=str(DEFAULT_FEATURES_JSON), help="Path to feature order json. Either a list or {'feature_names': [...]} ")
    parser.add_argument("--out", type=str, default="", help="If set, write the result json to this path")
    args = parser.parse_args()

    out_path = Path(args.out) if args.out else None

    res = run_inference(
        input_path=args.input_path,
        model_path=Path(args.model),
        scaler_path=Path(args.scaler) if args.scaler else None,
        features_json=Path(args.features) if args.features else None,
        write_json_to=out_path,
    )

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
