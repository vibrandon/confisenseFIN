"""
Visual modality inference pipeline.

Responsibilities:
 - Extract one frame per second from a video
 - Detect and crop a single face per frame (MediaPipe preferred, OpenCV Haar fallback)
 - Preprocess to 160x160 greyscale repeated to 3 channels, ImageNet normalized
 - Predict per-sample confidence probability with MobileNetV3-Small + temperature scaling
 - Aggregate to a perceived confidence percentage, with sample counts and status
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
from pathlib import Path
import math

import numpy as np
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from PIL import Image  # type: ignore

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore

try:
    import mediapipe as mp  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    mp = None  # type: ignore

import torch

from .visual1 import get_device, load_visual_model, load_temperature, predict_confidence_prob


# Lazy-loaded singletons to avoid reloading model on each request
_VISUAL_MODEL: Optional[torch.nn.Module] = None
_VISUAL_TEMPERATURE: Optional[float] = None
_VISUAL_DEVICE: Optional[str] = None


def _ensure_model_loaded() -> Tuple[torch.nn.Module, float, str]:
    global _VISUAL_MODEL, _VISUAL_TEMPERATURE, _VISUAL_DEVICE
    if _VISUAL_MODEL is None or _VISUAL_TEMPERATURE is None or _VISUAL_DEVICE is None:
        device = get_device()
        model = load_visual_model()
        # In case constructor didn't move it (it does), ensure device
        model.to(torch.device(device))
        T = float(load_temperature())
        _VISUAL_MODEL, _VISUAL_TEMPERATURE, _VISUAL_DEVICE = model, T, device
    return _VISUAL_MODEL, _VISUAL_TEMPERATURE, _VISUAL_DEVICE


def extract_one_fps_frames(video_path: str) -> List["Image.Image"]:
    """Extract approximately one frame per second from the input video.

    If fps or cv2 is unavailable, returns an empty list.
    """
    from PIL import Image  # type: ignore
    frames: List[Image.Image] = []  # type: ignore[name-defined]
    if cv2 is None:
        return frames

    cap = cv2.VideoCapture(video_path)
    try:
        if not cap.isOpened():
            return frames
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        if fps <= 0.0 or frame_count <= 0.0:
            return frames
        duration_sec = int(math.floor(frame_count / fps))
        if duration_sec <= 0:
            return frames

        for t in range(duration_sec):  # 0..duration_sec-1
            # Position by frame index for better consistency
            frame_idx = int(t * fps)
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            # Convert BGR -> RGB then to PIL
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            frames.append(pil_img)
        return frames
    finally:
        cap.release()


def _mediapipe_detect(pil_img: "Image.Image") -> Optional[Tuple[int, int, int, int]]:
    if mp is None:
        return None
    try:
        # Convert PIL -> RGB np array
        img = np.array(pil_img.convert("RGB"))
        h, w, _ = img.shape
        # Use short-range model (0) for typical webcam distances
        with mp.solutions.face_detection.FaceDetection(model_selection=0, min_detection_confidence=0.4) as fd:  # type: ignore
            result = fd.process(img)
            if not result.detections:
                return None
            det = result.detections[0]
            rbb = det.location_data.relative_bounding_box  # type: ignore[attr-defined]
            # Convert relative bbox to absolute pixel coords
            x = max(0, int(rbb.xmin * w))
            y = max(0, int(rbb.ymin * h))
            bw = max(1, int(rbb.width * w))
            bh = max(1, int(rbb.height * h))
            # Add small margin to include jaw/forehead
            m = int(0.12 * max(bw, bh))
            x0 = max(0, x - m)
            y0 = max(0, y - m)
            x1 = min(w, x + bw + m)
            y1 = min(h, y + bh + m)
            return (x0, y0, x1, y1)
    except Exception:
        return None


def _opencv_haar_detect(pil_img: "Image.Image") -> Optional[Tuple[int, int, int, int]]:
    if cv2 is None:
        return None
    try:
        cascade_path = getattr(cv2.data, "haarcascades", "") + "haarcascade_frontalface_default.xml"
        face_cascade = cv2.CascadeClassifier(cascade_path)
        if face_cascade.empty():
            return None
        # PIL -> grayscale np array
        gray = np.array(pil_img.convert("L"))
        # Detect faces
        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(40, 40))
        if faces is None or len(faces) == 0:
            return None
        # Pick the largest face (by area)
        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        # Add small margin
        m = int(0.12 * max(w, h))
        x0 = max(0, x - m)
        y0 = max(0, y - m)
        x1 = min(gray.shape[1], x + w + m)
        y1 = min(gray.shape[0], y + h + m)
        return (x0, y0, x1, y1)
    except Exception:
        return None


def detect_and_crop_face(pil_img: "Image.Image") -> Optional["Image.Image"]:
    """Detect a single face and return a tight crop with margin; None if not found."""
    # Prefer MediaPipe if available
    bbox = _mediapipe_detect(pil_img)
    if bbox is None:
        bbox = _opencv_haar_detect(pil_img)
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    return pil_img.crop((x0, y0, x1, y1))


def run_visual_inference(video_path: str) -> Dict:
    """Run the full visual pipeline on a video and return result dict.

    Contract:
      {
        "status": "ok" | "no_face" | "error",
        "perceived_confidence_percent": number,   // present when status=ok
        "samples_attempted": number,
        "samples_used": number,
        "video_seconds_attempted": number,
        "temperature": number,
        "model": "mobilenetv3_small_100",
        "message": string | null
      }
    """
    try:
        model, T, device = _ensure_model_loaded()

        frames = extract_one_fps_frames(video_path)
        samples_attempted = int(len(frames))
        video_seconds_attempted = samples_attempted

        probs: List[float] = []
        for img in frames:
            face = detect_and_crop_face(img)
            if face is None:
                continue
            p = predict_confidence_prob(model, T, face, device)
            probs.append(float(p))

        samples_used = int(len(probs))
        if samples_attempted == 0 or samples_used == 0:
            return {
                "status": "no_face",
                "samples_attempted": samples_attempted,
                "samples_used": 0,
                "video_seconds_attempted": video_seconds_attempted,
                "temperature": float(T),
                "model": "mobilenetv3_small_100",
                "message": "Couldn't detect a face in the sampled frames.",
            }

        mean_prob = float(np.mean(probs)) if probs else 0.0
        perceived_confidence_percent = round(mean_prob * 100.0, 1)
        return {
            "status": "ok",
            "perceived_confidence_percent": perceived_confidence_percent,
            "samples_attempted": samples_attempted,
            "samples_used": samples_used,
            "video_seconds_attempted": video_seconds_attempted,
            "temperature": float(T),
            "model": "mobilenetv3_small_100",
            "message": None,
        }
    except FileNotFoundError as e:
        return {
            "status": "error",
            "samples_attempted": 0,
            "samples_used": 0,
            "video_seconds_attempted": 0,
            "temperature": None,  # type: ignore[return-value]
            "model": "mobilenetv3_small_100",
            "message": str(e),
        }
    except Exception as e:
        return {
            "status": "error",
            "samples_attempted": 0,
            "samples_used": 0,
            "video_seconds_attempted": 0,
            "temperature": None,  # type: ignore[return-value]
            "model": "mobilenetv3_small_100",
            "message": f"Visual inference failed: {e}",
        }
