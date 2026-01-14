"""
Unified face detection for visual pipelines.

Exposes a single function:
  detect_face_bbox(frame_bgr, cfg=None) -> (bbox_xyxy | None, conf: float, landmarks: dict | None)

Notes
- Prefers MediaPipe Face Detection (light, robust). Falls back to OpenCV Haar.
- Returns a confidence score when available (MediaPipe); Haar fallback uses 0.5.
- Applies basic guards via config: min detection confidence and minimum box size.
- Landmarks returns a small set when available from MediaPipe detection; head‑pose
  landmarks are provided by the gaze pipeline (Face Mesh) when needed.

All thresholds are tweakable via cfg or HTTP query params (see routes).
British English is used in comments and strings.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore

try:
    import mediapipe as mp  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    mp = None  # type: ignore


@dataclass
class FaceDetConfig:
    # Defaults tuned for low‑res clips; override via query params
    # Sensible relaxed defaults:
    #   - min_face_conf: 0.3
    #   - min_box_size: 48 px
    #   - face_margin_ratio: 0.15 (expand bbox by this fraction of max(w,h))
    min_face_conf: float = 0.3
    min_box_size: int = 48  # pixels on shortest side
    face_margin_ratio: float = 0.15  # expand bbox by this fraction of max(w,h)


def _expand_xyxy(xyxy: Tuple[int, int, int, int], img_w: int, img_h: int, margin_ratio: float) -> Tuple[int, int, int, int]:
    x0, y0, x1, y1 = xyxy
    bw, bh = (x1 - x0), (y1 - y0)
    m = int(max(bw, bh) * float(max(0.0, margin_ratio)))
    x0 = max(0, x0 - m)
    y0 = max(0, y0 - m)
    x1 = min(img_w, x1 + m)
    y1 = min(img_h, y1 + m)
    return x0, y0, x1, y1


def _detect_mediapipe(frame_bgr: np.ndarray, cfg: FaceDetConfig) -> Tuple[Optional[Tuple[int, int, int, int]], float, Optional[Dict[str, Any]]]:
    if mp is None:
        return None, 0.0, None
    try:
        img_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) if cv2 is not None else frame_bgr[:, :, ::-1]
        h, w = img_rgb.shape[:2]
        with mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=max(0.0, min(1.0, cfg.min_face_conf))) as fd:  # type: ignore[attr-defined]
            res = fd.process(img_rgb)
            if not res.detections:
                return None, 0.0, None
            det = res.detections[0]
            score = float(det.score[0]) if getattr(det, "score", None) else 1.0
            rbb = det.location_data.relative_bounding_box  # type: ignore[attr-defined]
            x = max(0, int(rbb.xmin * w))
            y = max(0, int(rbb.ymin * h))
            bw = max(1, int(rbb.width * w))
            bh = max(1, int(rbb.height * h))
            if min(bw, bh) < int(cfg.min_box_size):
                return None, score, {"why": "box_too_small", "w": int(bw), "h": int(bh), "min": int(cfg.min_box_size)}
            x0, y0, x1, y1 = x, y, min(w, x + bw), min(h, y + bh)
            x0, y0, x1, y1 = _expand_xyxy((x0, y0, x1, y1), w, h, cfg.face_margin_ratio)
            # Extract basic keypoints when present
            kps = []
            try:
                for kp in getattr(det.location_data, "relative_keypoints", []) or []:  # type: ignore[attr-defined]
                    kps.append({"x": float(kp.x), "y": float(kp.y)})
            except Exception:
                pass
            landmarks = {"image_w": w, "image_h": h, "kps": kps} if kps else None
            return (x0, y0, x1, y1), score, landmarks
    except Exception:
        return None, 0.0, None


def _detect_haar(frame_bgr: np.ndarray, cfg: FaceDetConfig) -> Tuple[Optional[Tuple[int, int, int, int]], float, Optional[Dict[str, Any]]]:
    if cv2 is None:
        return None, 0.0, None
    try:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
        if face_cascade.empty():
            return None, 0.0, None
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(cfg.min_box_size, cfg.min_box_size))
        if faces is None or len(faces) == 0:
            return None, 0.0, None
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        if min(w, h) < int(cfg.min_box_size):
            return None, 0.0, {"why": "box_too_small", "w": int(w), "h": int(h), "min": int(cfg.min_box_size)}
        x0, y0, x1, y1 = int(x), int(y), int(x + w), int(y + h)
        x0, y0, x1, y1 = _expand_xyxy((x0, y0, x1, y1), frame_bgr.shape[1], frame_bgr.shape[0], cfg.face_margin_ratio)
        return (x0, y0, x1, y1), 0.5, None
    except Exception:
        return None, 0.0, None


def detect_face_bbox(
    frame_bgr: np.ndarray,
    cfg: Optional[FaceDetConfig] = None,
) -> Tuple[Optional[Tuple[int, int, int, int]], float, Optional[Dict[str, Any]]]:
    """Detect a face and return (bbox_xyxy, confidence, landmarks_or_reason).

    If detection fails, bbox is None and conf is 0.0. If the bbox is rejected by
    size/threshold guards, returns None with a reason in the dict (e.g., box_too_small).
    """
    if cfg is None:
        cfg = FaceDetConfig()
    # Prefer MediaPipe
    bbox, conf, lms = _detect_mediapipe(frame_bgr, cfg)
    if bbox is not None:
        return bbox, conf, lms
    # Fallback
    bbox, conf, lms = _detect_haar(frame_bgr, cfg)
    return bbox, conf, lms


def config_from_query(args: Dict[str, Any]) -> FaceDetConfig:
    """Construct a FaceDetConfig from Flask request.args-like mapping.

    Supports: min_face_conf, min_box_size, face_margin_ratio
    Defaults (relaxed for low‑res): min_face_conf=0.3, min_box_size=48, face_margin_ratio=0.15
    """
    cfg = FaceDetConfig()
    try:
        if "min_face_conf" in args:
            cfg.min_face_conf = float(args.get("min_face_conf"))
        if "min_box_size" in args:
            cfg.min_box_size = int(float(args.get("min_box_size")))
        if "face_margin_ratio" in args:
            cfg.face_margin_ratio = float(args.get("face_margin_ratio"))
    except Exception:
        # Keep defaults on any parse errors
        pass
    return cfg
