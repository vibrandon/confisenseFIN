"""
Preprocessing utilities for visual perceived-confidence model.

Goals
- Match training-time preprocessing exactly via a small JSON alongside the model
  (VISUAL_PREPROC.json). If the JSON is missing, use sensible defaults and log
  a warning when invoked.
- Provide crop_and_resize() and normalise_tensor() primitives used by inference.

Config JSON fields
  image_size: int            # output square size (e.g., 48 or 160)
  to_gray: bool              # convert to greyscale
  mean: [float, float, float]  # per-channel mean (after conversion/repeat)
  std:  [float, float, float]  # per-channel std
  interpolation: str         # 'nearest'|'bilinear'|'bicubic'
  channel_order: str         # 'RGB'|'BGR' (input expectation before conversion)
  value_range: [lo, hi]      # input pixel range before normalisation (e.g., [0,1])
  equalise_hist: bool        # apply histogram equalisation (greyscale only)
  clahe: bool                # use CLAHE instead of global equalisation
  padding_mode: str          # 'edge'|'reflect'
  face_margin_ratio: float   # expand face bbox before cropping

British English is used in comments and UI strings.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import json

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore

try:
    import torch  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    torch = None  # type: ignore


PRIMARY_ARTIFACT_DIR = Path("api/models/visual/artifacts_visual")
FALLBACK_ARTIFACT_DIR = Path("api/models/visual/v1/artifacts_visual")
PREPROC_NAME = "VISUAL_PREPROC.json"


@dataclass
class PreprocConfig:
    image_size: int = 160
    to_gray: bool = True
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    interpolation: str = "bilinear"
    channel_order: str = "RGB"
    value_range: Tuple[float, float] = (0.0, 1.0)
    equalise_hist: bool = False
    clahe: bool = False
    padding_mode: str = "edge"
    face_margin_ratio: float = 0.12


def _resolve_preproc_path() -> Path:
    p = PRIMARY_ARTIFACT_DIR / PREPROC_NAME
    if p.exists():
        return p
    return FALLBACK_ARTIFACT_DIR / PREPROC_NAME


def load_preproc_config() -> PreprocConfig:
    path = _resolve_preproc_path()
    if not path.exists():
        # Missing JSON: return defaults and note it through print (routes log too)
        print("[visual.preprocess] VISUAL_PREPROC.json missing; using defaults: 160x160, greyscale->3ch, ImageNet normalisation")
        return PreprocConfig()
    try:
        data = json.loads(path.read_text())
        cfg = PreprocConfig()
        for k, v in (data.items() if isinstance(data, dict) else []):
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        # Ensure tuple types
        cfg.mean = tuple(float(x) for x in (cfg.mean or (0.485, 0.456, 0.406)))  # type: ignore[assignment]
        cfg.std = tuple(float(x) for x in (cfg.std or (0.229, 0.224, 0.225)))    # type: ignore[assignment]
        cfg.value_range = tuple(float(x) for x in (cfg.value_range or (0.0, 1.0)))  # type: ignore[assignment]
        return cfg
    except Exception:
        print("[visual.preprocess] Failed to parse VISUAL_PREPROC.json; using defaults.")
        return PreprocConfig()


def _cv2_interp(name: str) -> int:
    if cv2 is None:
        return 0
    name = (name or "").lower()
    if name in ("nearest", "nearest-neighbour", "nearest_neighbor"):
        return cv2.INTER_NEAREST
    if name in ("bicubic",):
        return cv2.INTER_CUBIC
    return cv2.INTER_LINEAR


def _pad_to_bounds(x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> Tuple[int, int, int, int]:
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def crop_and_resize(
    frame_bgr: np.ndarray,
    bbox_xyxy: Tuple[int, int, int, int],
    out_size: Tuple[int, int] | None = None,
    to_gray: Optional[bool] = None,
    cfg: Optional[PreprocConfig] = None,
) -> np.ndarray:
    """Crop face ROI, optionally greyscale, and resize to out_size.

    Returns a float32 image array in HxWxC with channels per config.channel_order
    before normalisation; values are in [0,1] per cfg.value_range.
    """
    if cfg is None:
        cfg = load_preproc_config()
    if out_size is None:
        out_size = (int(cfg.image_size), int(cfg.image_size))
    if to_gray is None:
        to_gray = bool(cfg.to_gray)

    if cv2 is None:
        # Fallback pure numpy slice and nearest resize if OpenCV is missing
        x0, y0, x1, y1 = bbox_xyxy
        h, w = frame_bgr.shape[:2]
        x0, y0, x1, y1 = _pad_to_bounds(x0, y0, x1, y1, w, h)
        roi = frame_bgr[y0:y1, x0:x1, :]
        # Naive nearest-neighbour resize
        yy = np.linspace(0, roi.shape[0] - 1, out_size[1]).astype(np.int32)
        xx = np.linspace(0, roi.shape[1] - 1, out_size[0]).astype(np.int32)
        small = roi[np.ix_(yy, xx)]
        if to_gray:
            small = small.mean(axis=2, keepdims=True)
            small = np.repeat(small, 3, axis=2)
        # Normalise to [0,1]
        lo, hi = cfg.value_range
        arr = (small.astype(np.float32) / 255.0) if hi > 1.0 else small.astype(np.float32)
        return arr

    x0, y0, x1, y1 = bbox_xyxy
    H, W = frame_bgr.shape[:2]
    x0, y0, x1, y1 = _pad_to_bounds(x0, y0, x1, y1, W, H)
    roi = frame_bgr[y0:y1, x0:x1]
    # Optional greyscale with equalisation
    if to_gray:
        g = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        if cfg.clahe:
            clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            g = clahe.apply(g)
        elif cfg.equalise_hist:
            g = cv2.equalizeHist(g)
        roi = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    # Resize
    inter = _cv2_interp(cfg.interpolation)
    small = cv2.resize(roi, out_size, interpolation=inter)
    # Convert to desired channel order for tensor construction
    if cfg.channel_order.upper() == "RGB":
        small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    # Scale to [0,1] if requested
    lo, hi = cfg.value_range
    if hi > 1.0:
        arr = small.astype(np.float32) / 255.0
    else:
        arr = small.astype(np.float32)
    return arr


def normalise_tensor(img_arr: np.ndarray, cfg: Optional[PreprocConfig] = None) -> "torch.Tensor":
    """Apply channel-wise normalisation and return a CHW float tensor.

    Accepts an HxWxC float32 array in [0,1] (or given range) with channels in RGB order.
    Repeats to 3 channels if greyscale was requested by config.
    """
    if cfg is None:
        cfg = load_preproc_config()
    if torch is None:
        raise RuntimeError("PyTorch is required for normalise_tensor")
    arr = img_arr
    if arr.ndim == 2:
        arr = arr[:, :, None]
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    # HWC -> CHW
    x = torch.from_numpy(arr.transpose(2, 0, 1)).to(torch.float32)
    mean = torch.tensor(cfg.mean, dtype=torch.float32)[:, None, None]
    std = torch.tensor(cfg.std, dtype=torch.float32)[:, None, None]
    x = (x - mean) / std
    return x

