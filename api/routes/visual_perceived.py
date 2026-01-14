"""
Visual perceived confidence and gaze routes (logic helpers).

These helpers keep the Flask view code in api/api.py tidy. They accept a saved
video path and request args, run frame sampling, face detection, preprocessing,
inference, and build stable JSON responses.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Tuple
import math
from pathlib import Path

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

try:
    import torch  # type: ignore
    import torch.nn.functional as F  # type: ignore
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    F = None  # type: ignore

from api.utils.structured_logger import log_frame_event
from api.visual.face_detector import FaceDetConfig, config_from_query, detect_face_bbox
from api.visual.preprocess import PreprocConfig, crop_and_resize, load_preproc_config, normalise_tensor
from api.visual.gaze import run as run_gaze_core
from api.models.visual.visual1 import get_device, load_temperature, load_visual_model


def _extract_frames_1fps(video_path: str) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    if cv2 is None:
        return frames
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return frames
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        total = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if fps <= 0.0 or total <= 0.0:
            return frames
        duration = int(math.floor(total / fps))
        for t in range(max(0, duration)):
            idx = int(t * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            frames.append(frame)
    finally:
        cap.release()
    return frames


@dataclass
class PerFrame:
    i: int
    ts_s: float
    face: bool
    det_conf: float
    bbox: Optional[Tuple[int, int, int, int]]
    score_raw: Optional[float]
    score_0_10: Optional[float]
    reason: Optional[str] = None


def run_perceived_confidence_for_video(video_path: str, args: Dict[str, Any]) -> Dict[str, Any]:
    # Load model lazily and ensure eval/no_grad
    device = get_device()
    model = load_visual_model()
    model.eval()
    T = float(load_temperature())
    pre_cfg = load_preproc_config()
    det_cfg = config_from_query(args)

    frames = _extract_frames_1fps(video_path)
    total = int(len(frames))
    per_frames: List[PerFrame] = []
    raw_scores: List[float] = []
    used = 0

    for i, f in enumerate(frames):
        # Timestamp approximated by i seconds (1 fps sampling)
        ts_s = float(i)
        bbox, conf, info = detect_face_bbox(f, det_cfg)
        if bbox is None:
            reason = info.get("why") if isinstance(info, dict) else ("det_conf_low" if conf < det_cfg.min_face_conf else "no_face")
            per_frames.append(PerFrame(i=i, ts_s=ts_s, face=False, det_conf=float(conf), bbox=None, score_raw=None, score_0_10=None, reason=str(reason)))
            log_frame_event({"route": "perceived", "i": i, "ts_s": ts_s, "face": False, "det_conf": float(conf), "reason": str(reason)})
            continue

        # Crop + resize + normalise
        roi = crop_and_resize(f, bbox, out_size=(pre_cfg.image_size, pre_cfg.image_size), to_gray=pre_cfg.to_gray, cfg=pre_cfg)
        x = normalise_tensor(roi, cfg=pre_cfg).unsqueeze(0)
        x = x.to(torch.device(device))
        with torch.no_grad():
            logits = model(x)
            logits = logits / max(T, 1e-6)
            probs = F.softmax(logits, dim=1)
            p_conf = float(probs[0, 1].item())

        raw_scores.append(p_conf)
        used += 1
        s010 = round(p_conf * 10.0, 2)
        per_frames.append(PerFrame(i=i, ts_s=ts_s, face=True, det_conf=float(conf), bbox=tuple(map(int, bbox)), score_raw=p_conf, score_0_10=s010))
        log_frame_event({"route": "perceived", "i": i, "ts_s": ts_s, "face": True, "bbox": list(map(int, bbox)), "p_conf": p_conf, "score_0_10": s010})

    mean_raw = float(np.mean(raw_scores)) if raw_scores else 0.0
    score_0_10 = round(mean_raw * 10.0, 2)
    notes: List[str] = []
    if not Path("api/models/visual/v1/artifacts_visual/temperature.json").exists():
        notes.append("Temperature scaling defaulted; calibration unknown. Mapping raw p to 0–10 by p*10.")

    payload = {
        "score_0_10": score_0_10,
        "samples_total": total,
        "samples_used": used,
        "frames": [],  # filled below only in debug
        "notes": notes,
        "device": str(device),
        "image_size": int(pre_cfg.image_size),
    }
    debug = str(args.get("debug") or "0").lower() in ("1", "true", "yes")
    if debug:
        payload["frames"] = [
            {
                "i": fr.i,
                "ts": fr.ts_s,
                "face": fr.face,
                "det_conf": fr.det_conf,
                "bbox": list(fr.bbox) if fr.bbox else None,
                "score_raw": fr.score_raw,
                "score_0_10": fr.score_0_10,
                "reason": fr.reason,
            }
            for fr in per_frames
        ]
    return payload


def run_gaze_for_video(video_path: str, args: Dict[str, Any]) -> Dict[str, Any]:
    det_cfg = config_from_query(args)
    debug = str(args.get("debug") or "0").lower() in ("1", "true", "yes")
    res = run_gaze_core(video_path, det_cfg=det_cfg, heat_w=64, heat_h=64, debug=debug)
    # Make sure fields match the contract exactly
    if res.get("face_samples_used", 0) == 0 and "why_no_face" not in res:
        res["why_no_face"] = ["no_face"]
    return res
