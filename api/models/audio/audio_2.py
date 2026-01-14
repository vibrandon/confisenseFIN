"""
Speech dynamics inference (WebRTC‑VAD): pauses, continuity, voiced ratio.

This mirrors the logic from `audio2.ipynb`:
  - 20 ms frames at 16 kHz
  - WebRTC‑VAD decisions -> contiguous segments -> merge micro‑gaps (<~80 ms)
  - Metrics summarised from voiced and pause segment durations

Returned API fields:
  - pauses: number of pause segments (after micro‑gap merge)
  - continuity: mean voiced segment duration in seconds
  - voiced_ratio: voiced time / total time
"""

from __future__ import annotations

import io
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

try:
    import webrtcvad
except Exception as e:  # pragma: no cover
    webrtcvad = None  # type: ignore


# ---------------------------
# Parameters
# ---------------------------

FRAME_MS = 20
TARGET_SR = 16000


# ---------------------------
# I/O and utilities
# ---------------------------

def _is_video_or_container(path: Path) -> bool:
    return path.suffix.lower() in {
        ".mp4",
        ".mov",
        ".mkv",
        ".avi",
        ".webm",
        ".m4v",
        ".mp3",
        ".m4a",
        ".aac",
    }


def _ffmpeg_extract_wav(src: Path, dst: Path, sr: int = TARGET_SR) -> None:
    """Extract mono, 16-bit PCM WAV at 16 kHz using ffmpeg."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sr),
        "-ac",
        "1",
        str(dst),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except FileNotFoundError:  # pragma: no cover
        raise RuntimeError("ffmpeg is not installed or not on PATH")
    except subprocess.CalledProcessError as e:  # pragma: no cover
        err = e.stderr.decode(errors="ignore")
        raise RuntimeError(f"ffmpeg failed: {err[:2000]}")


def _load_audio_mono_16k(path: Path) -> Tuple[np.ndarray, int]:
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != TARGET_SR and len(y) > 0:
        # High-quality efficient resampling
        y = resample_poly(y, TARGET_SR, sr).astype(np.float32, copy=False)
        sr = TARGET_SR
    return y, sr


def _float_to_int16(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -1.0, 1.0)
    return (x * 32767.0).astype(np.int16)


def _frames_for_vad(wav_int16: np.ndarray, sample_rate: int = TARGET_SR, frame_ms: int = FRAME_MS) -> Iterable[bytes]:
    frame_len = int(sample_rate * frame_ms / 1000)
    n = int(wav_int16.shape[0])
    for start in range(0, n - frame_len + 1, frame_len):
        frame = wav_int16[start : start + frame_len]
        yield struct.pack("<%dh" % frame_len, *frame)


def vad_decisions(y: np.ndarray, sr: int, mode: int = 2, frame_ms: int = FRAME_MS) -> List[int]:
    if webrtcvad is None:  # pragma: no cover
        raise RuntimeError("webrtcvad is not installed. Add it to your environment.")
    vad = webrtcvad.Vad(mode)  # 0..3, higher is stricter
    y_i16 = _float_to_int16(y)
    return [1 if vad.is_speech(f, sample_rate=sr) else 0 for f in _frames_for_vad(y_i16, sample_rate=sr, frame_ms=frame_ms)]


# ---------------------------
# Segmentation and metrics
# ---------------------------

@dataclass
class Segment:
    label: int  # 1 voiced, 0 pause
    dur_s: float


def decisions_to_segments(decisions: List[int], frame_ms: int = FRAME_MS) -> List[Segment]:
    if not decisions:
        return []
    frame_dur = frame_ms / 1000.0
    segs: List[Segment] = []
    cur, count = decisions[0], 1
    for d in decisions[1:]:
        if d == cur:
            count += 1
        else:
            segs.append(Segment(cur, count * frame_dur))
            cur, count = d, 1
    segs.append(Segment(cur, count * frame_dur))
    return segs


def merge_micro_gaps(segments: List[Segment], min_gap_s: float = 0.08) -> List[Segment]:
    """Merge very short pauses into the previous voiced run to reduce VAD flicker."""
    if not segments:
        return []
    merged: List[Segment] = []
    for seg in segments:
        if merged and seg.label == merged[-1].label:
            merged[-1].dur_s += seg.dur_s
        elif seg.label == 0 and seg.dur_s < min_gap_s and merged:
            merged[-1].dur_s += seg.dur_s
        else:
            merged.append(Segment(seg.label, seg.dur_s))
    return merged


def _safe(arr_ms: np.ndarray, fn, default=np.nan) -> float:
    return float(fn(arr_ms)) if arr_ms.size else float(default)


def compute_metrics(segments: List[Segment], total_sec: float) -> Dict[str, float]:
    voiced = np.array([s.dur_s for s in segments if s.label == 1], dtype=np.float32)
    pauses = np.array([s.dur_s for s in segments if s.label == 0], dtype=np.float32)

    voiced_ms = voiced * 1000.0 if voiced.size else np.array([], dtype=np.float32)
    pause_ms = pauses * 1000.0 if pauses.size else np.array([], dtype=np.float32)

    voiced_time = float(voiced.sum()) if voiced.size else 0.0

    return {
        "total_seconds": round(float(total_sec), 3),
        "voiced_ratio": round(voiced_time / max(float(total_sec), 1e-9), 4),
        "pause_count": int(len(pause_ms)),
        "pause_rate_per_min": round(len(pause_ms) / max(float(total_sec) / 60.0, 1e-9), 3),
        "pause_mean_ms": round(_safe(pause_ms, np.mean), 1),
        "pause_median_ms": round(_safe(pause_ms, np.median), 1),
        "pause_p95_ms": round(_safe(pause_ms, lambda a: np.percentile(a, 95)), 1),
        "long_pause_prop": round(float((pause_ms[pause_ms >= 400].sum() if pause_ms.size else 0.0) / (float(total_sec) * 1000.0 + 1e-9)), 4),
        "voiced_mean_ms": round(_safe(voiced_ms, np.mean), 1),
        "voiced_median_ms": round(_safe(voiced_ms, np.median), 1),
        "voiced_cv": round(_safe(voiced_ms, lambda a: np.std(a) / (np.mean(a) + 1e-9)), 4),
        "short_voiced_prop": round(float((voiced_ms[voiced_ms < 120].sum() if voiced_ms.size else 0.0) / (float(total_sec) * 1000.0 + 1e-9)), 4),
    }


def _lin_clamped(x: float, x0: float, x1: float) -> float:
    if x0 == x1:
        return 0.5
    v = (x - x0) / (x1 - x0)
    return float(np.clip(v, 0.0, 1.0))


def pauses_continuity_score_0_1(m: Dict[str, float]) -> float:
    """Simple interpretable mapping (tune as needed), scaled 0..1."""
    u_voiced = _lin_clamped(m["voiced_ratio"], 0.45, 0.78)
    u_pause_mean = 1.0 - _lin_clamped(m["pause_mean_ms"], 1200, 250)
    u_pause_rate = 1.0 - _lin_clamped(m["pause_rate_per_min"], 30, 6)
    u_cv = 1.0 - _lin_clamped(m["voiced_cv"], 1.2, 0.35)
    score_0_1 = 0.30 * u_voiced + 0.30 * u_pause_mean + 0.25 * u_pause_rate + 0.15 * u_cv
    return round(score_0_1, 4)


# ---------------------------
# Public API
# ---------------------------

def _prepare_audio_for_analysis(src: Path) -> Tuple[np.ndarray, int, Path | None]:
    """Returns (waveform, sr, tmp_path_if_any). Uses ffmpeg for non-wav/unsupported."""
    tmp_wav: Path | None = None
    if _is_video_or_container(src) or src.suffix.lower() not in {".wav", ".wave"}:
        tmp_wav = src.with_suffix(".tmp_speechdyn.wav")
        _ffmpeg_extract_wav(src, tmp_wav, sr=TARGET_SR)
        y, sr = _load_audio_mono_16k(tmp_wav)
    else:
        # Try reading directly via soundfile; fallback to ffmpeg if it fails
        try:
            y, sr = _load_audio_mono_16k(src)
        except Exception:
            tmp_wav = src.with_suffix(".tmp_speechdyn.wav")
            _ffmpeg_extract_wav(src, tmp_wav, sr=TARGET_SR)
            y, sr = _load_audio_mono_16k(tmp_wav)
    return y, sr, tmp_wav


def analyse_pauses_continuity_from_array(y: np.ndarray, sr: int, vad_mode: int = 2) -> Dict[str, float]:
    dec = vad_decisions(y, sr, mode=vad_mode, frame_ms=FRAME_MS)
    segs = merge_micro_gaps(decisions_to_segments(dec, frame_ms=FRAME_MS), min_gap_s=0.08)
    total_sec = float(len(y)) / float(sr) if sr > 0 else 0.0
    return compute_metrics(segs, total_sec)


def analyse_pauses_continuity_from_bytes(audio_bytes: bytes, vad_mode: int = 2) -> Dict[str, float]:
    y, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != TARGET_SR and len(y) > 0:
        y = resample_poly(y, TARGET_SR, sr).astype(np.float32, copy=False)
        sr = TARGET_SR
    return analyse_pauses_continuity_from_array(y, sr, vad_mode)


def analyze_speech_dynamics(
    input_path: str,
    *,
    vad_mode: int = 2,
) -> Dict[str, float]:
    """Compute pauses, continuity, and voiced_ratio for an audio/video file.

    - vad_mode: WebRTC‑VAD aggressiveness 0..3 (higher is stricter)
    """
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"File not found: {src}")

    y, sr, tmp_wav = _prepare_audio_for_analysis(src)
    try:
        if len(y) == 0 or sr <= 0:
            return {"pauses": 0, "continuity": 0.0, "voiced_ratio": 0.0}

        m = analyse_pauses_continuity_from_array(y, sr, vad_mode=vad_mode)

        # Map to API fields
        pauses = int(m.get("pause_count", 0))
        continuity = float(m.get("voiced_mean_ms", 0.0)) / 1000.0
        voiced_ratio = float(m.get("voiced_ratio", 0.0))

        return {
            "pauses": pauses,
            "continuity": round(continuity, 3),
            "voiced_ratio": round(voiced_ratio, 4),
        }
    finally:
        if tmp_wav and tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except Exception:
                pass


def analyze_speech_dynamics_full(
    input_path: str,
    *,
    vad_mode: int = 2,
) -> Dict[str, object]:
    """Return full metrics and score like the notebook.

    Shape:
      {
        "metrics": { ... all metrics ... },
        "pauses_continuity_score_0_1": float
      }
    """
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"File not found: {src}")

    y, sr, tmp_wav = _prepare_audio_for_analysis(src)
    try:
        if len(y) == 0 or sr <= 0:
            empty = {
                "total_seconds": 0.0,
                "voiced_ratio": 0.0,
                "pause_count": 0,
                "pause_rate_per_min": 0.0,
                "pause_mean_ms": np.nan,
                "pause_median_ms": np.nan,
                "pause_p95_ms": np.nan,
                "long_pause_prop": 0.0,
                "voiced_mean_ms": np.nan,
                "voiced_median_ms": np.nan,
                "voiced_cv": np.nan,
                "short_voiced_prop": 0.0,
            }
            return {"metrics": empty, "pauses_continuity_score_0_1": 0.0}

        m = analyse_pauses_continuity_from_array(y, sr, vad_mode=vad_mode)
        score = pauses_continuity_score_0_1(m)
        return {"metrics": m, "pauses_continuity_score_0_1": score}
    finally:
        if tmp_wav and tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except Exception:
                pass
