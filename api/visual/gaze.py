"""
Unified gaze estimation pipeline with two modes:

  - "facemesh": preferred. Uses MediaPipe Face Mesh to derive head pose (yaw/pitch)
    via PnP, then maps to a normalised gaze point.
  - "bbox_proxy": fallback. When Face Mesh is unavailable or fails, estimates a
    coarse gaze from the face bounding box only by analysing brightness centroids
    in the upper third eye-band. This produces usable heatmaps in poor conditions.

Reuses the shared face detector to keep decisions consistent with the perceived
confidence route. Outputs a row‑major heatmap bins[height][width] compatible with
the frontend mapper counts[j*grid_w + i].

Response shape:
{
  "status": "ok",
  "face_samples_total": int,
  "face_samples_used": int,
  "centre_ratio": float,
  "heatmap": { "bins": [[int,...], ...], "width": int, "height": int },
  "why_no_face": [ ... ],   # when no usable samples or debug=1
  "notes": ["facemesh_loaded:true/false", "gaze_mode_counts:{facemesh:x,proxy:y}"]
}

British English is used for comments/strings.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
import math

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore

try:
    import mediapipe as mp  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    mp = None  # type: ignore

from .face_detector import FaceDetConfig, detect_face_bbox
from api.utils.structured_logger import log_frame_event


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


def _detect_landmarks_rgb(rgb: np.ndarray, fm: Any) -> Optional[Dict[str, Any]]:
    """Run Face Mesh on an RGB image using a pre‑created FaceMesh instance.
    Returns dict with image_w/h and landmarks or None.
    """
    if fm is None:
        return None
    try:
        h, w = rgb.shape[:2]
        res = fm.process(rgb)
        if not getattr(res, "multi_face_landmarks", None):
            return None
        lm = res.multi_face_landmarks[0]
        pts = [(p.x, p.y, getattr(p, "z", 0.0)) for p in lm.landmark]
        return {"image_w": int(w), "image_h": int(h), "landmarks": pts}
    except Exception:
        return None


def _select_keypoints(lm: Dict[str, Any]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if not lm or "landmarks" not in lm:
        return None
    w: int = int(lm.get("image_w", 0))
    h: int = int(lm.get("image_h", 0))
    pts: List[Tuple[float, float, float]] = lm["landmarks"]
    if not pts or w <= 0 or h <= 0:
        return None
    IDX = {"nose": 1, "chin": 152, "eye_r": 33, "eye_l": 263, "mouth_r": 61, "mouth_l": 291}
    try:
        p_n = pts[IDX["nose"]]
        p_c = pts[IDX["chin"]]
        p_er = pts[IDX["eye_r"]]
        p_el = pts[IDX["eye_l"]]
        p_mr = pts[IDX["mouth_r"]]
        p_ml = pts[IDX["mouth_l"]]
    except Exception:
        return None

    def denorm(p):
        return [float(p[0]) * w, float(p[1]) * h]

    image_points = np.array([denorm(p_n), denorm(p_c), denorm(p_el), denorm(p_er), denorm(p_ml), denorm(p_mr)], dtype=np.float64)
    model_points = np.array(
        [
            (0.0, 0.0, 0.0),  # Nose tip
            (0.0, -330.0, -65.0),  # Chin
            (-225.0, 170.0, -135.0),  # Left eye left corner
            (225.0, 170.0, -135.0),  # Right eye right corner
            (-150.0, -150.0, -125.0),  # Left mouth corner
            (150.0, -150.0, -125.0),  # Right mouth corner
        ],
        dtype=np.float64,
    )
    return model_points, image_points


def _rot_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
    sy = math.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
    singular = sy < 1e-6
    if not singular:
        x = math.degrees(math.atan2(R[2, 1], R[2, 2]))
        y = math.degrees(math.atan2(-R[2, 0], sy))
        z = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    else:
        x = math.degrees(math.atan2(-R[1, 2], R[1, 1]))
        y = math.degrees(math.atan2(-R[2, 0], sy))
        z = 0.0
    return float(x), float(y), float(z)


def _estimate_head_pose(lm: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    if cv2 is None:
        return None
    sel = _select_keypoints(lm)
    if sel is None:
        return None
    model_points, image_points = sel
    w = int(lm.get("image_w", 0))
    h = int(lm.get("image_h", 0))
    if w <= 0 or h <= 0:
        return None
    focal_length = float(w)
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array([[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]], dtype=np.float64)
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    # Sanity checks on correspondences
    if not (isinstance(model_points, np.ndarray) and isinstance(image_points, np.ndarray)):
        return None
    if model_points.shape[0] < 4 or image_points.shape[0] < 4:
        return None
    try:
        ok, rvec, _tvec = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            # Retry with a weaker/alternative solver
            ok, rvec, _tvec = cv2.solvePnP(
                model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_EPNP
            )
            if not ok:
                return None
        R, _ = cv2.Rodrigues(rvec)
        pitch_x, yaw_y, _roll_z = _rot_to_euler(R)
        yaw = -float(yaw_y)
        pitch = float(pitch_x)
        return yaw, pitch
    except Exception:
        return None


def _pose_to_gaze(xyaw: float, ypitch: float, yaw_range: float = 35.0, pitch_range: float = 25.0) -> Tuple[float, float]:
    """Map yaw/pitch in degrees to normalised gaze in closed range [-1, 1]."""
    def clamp(v: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, v)))
    x = float(xyaw) / float(max(1e-6, yaw_range))
    y = float(ypitch) / float(max(1e-6, pitch_range))
    return clamp(x, -1.0, 1.0), clamp(y, -1.0, 1.0)


def _gaze_from_bbox_proxy(frame_bgr: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[Tuple[float, float]]:
    """Estimate a coarse gaze from the face bbox only.

    Uses the upper third of the bbox as the eye band. Computes a brightness‑weighted
    centroid. gaze_x is the horizontal centroid in the band; gaze_y uses the
    vertical centroid within the band (proxy for up/down eyelid/iris position).
    Returns values in [-1, 1].
    """
    if frame_bgr is None or bbox is None:
        return None
    x0, y0, x1, y1 = map(int, bbox)
    w = max(1, x1 - x0)
    h = max(1, y1 - y0)
    if w <= 4 or h <= 4:
        return None
    ey_h = max(1, h // 3)
    yb0, yb1 = y0, min(y1, y0 + ey_h)
    xb0, xb1 = x0, x1
    try:
        if cv2 is not None:
            gray = cv2.cvtColor(frame_bgr[yb0:yb1, xb0:xb1], cv2.COLOR_BGR2GRAY)
        else:
            # Approximate luminosity if cv2 not present
            roi = frame_bgr[yb0:yb1, xb0:xb1]
            gray = (0.299 * roi[:, :, 2] + 0.587 * roi[:, :, 1] + 0.114 * roi[:, :, 0]).astype(np.float32)
        H, W = gray.shape[:2]
        if H == 0 or W == 0:
            return None
        yy, xx = np.mgrid[0:H, 0:W]
        wts = gray.astype(np.float32) + 1e-3  # avoid zero weights
        sx = float((xx * wts).sum() / wts.sum()) / float(max(1, W - 1))  # 0..1
        sy = float((yy * wts).sum() / wts.sum()) / float(max(1, H - 1))  # 0..1
        # Map 0..1 to [-1, 1]
        gx = float(sx * 2.0 - 1.0)
        gy = float(sy * 2.0 - 1.0)
        # Clamp to closed range
        gx = max(-1.0, min(1.0, gx))
        gy = max(-1.0, min(1.0, gy))
        return gx, gy
    except Exception:
        return None


def _bin_points(points: List[Tuple[float, float]], width: int, height: int) -> np.ndarray:
    """Bin gaze points (each in [-1, 1]) into a height x width grid (row‑major)."""
    counts = np.zeros((height, width), dtype=np.int32)
    if not points:
        return counts
    for (x, y) in points:
        # Ensure closed range [-1, 1]
        x = max(-1.0, min(1.0, float(x)))
        y = max(-1.0, min(1.0, float(y)))
        # Map [-1,1] -> [0,width-1],[0,height-1]
        fx = (x + 1.0) * 0.5  # 0..1
        fy = (y + 1.0) * 0.5  # 0..1
        i = min(width - 1, max(0, int(fx * width)))
        j = min(height - 1, max(0, int(fy * height)))
        counts[j, i] += 1
    return counts


def run(
    video_path: str,
    det_cfg: Optional[FaceDetConfig] = None,
    heat_w: int = 64,
    heat_h: int = 64,
    debug: bool = False,
) -> Dict[str, Any]:
    frames = _extract_frames_1fps(video_path)
    total = int(len(frames))
    used_points: List[Tuple[float, float]] = []
    reasons: List[Any] = []  # store dicts when available
    per_frames: List[Dict[str, Any]] = []
    gaze_mode_counts = {"facemesh": 0, "bbox_proxy": 0}

    # Initialise Face Mesh once per request
    facemesh_loaded = False
    fm = None
    if mp is not None and cv2 is not None:
        try:
            fm = mp.solutions.face_mesh.FaceMesh(  # type: ignore[attr-defined]
                static_image_mode=True,
                refine_landmarks=False,
                max_num_faces=1,
                min_detection_confidence=0.4,
                min_tracking_confidence=0.5,
            )
            facemesh_loaded = True
        except Exception:
            fm = None
            facemesh_loaded = False
    else:
        facemesh_loaded = False

    # If global Face Mesh cannot load, note it once
    if not facemesh_loaded:
        reasons.append("no_landmarks_global")

    if det_cfg is None:
        det_cfg = FaceDetConfig()

    for idx, f in enumerate(frames):
        # Detect face bbox
        bbox, conf, info = detect_face_bbox(f, det_cfg)
        det_conf = float(conf or 0.0)
        if bbox is None:
            # Prefer explicit reason when available, with measured values
            if isinstance(info, dict) and "why" in info:
                r = {"r": str(info.get("why")), **{k: info[k] for k in info.keys() if k != "why"}}
            else:
                if det_conf < float(det_cfg.min_face_conf):
                    r = {"r": "det_conf_low", "det": round(det_conf, 3), "min": float(det_cfg.min_face_conf)}
                else:
                    r = {"r": "no_face"}
            reasons.append(r)
            log_frame_event({"route": "gaze", "i": idx, "face": False, "det_conf": det_conf, "reason": r})
            if debug:
                per_frames.append({"i": idx, "face": False, "det_conf": det_conf, "bbox": None, "gaze_mode": None, "reason": r})
            continue

        # Try Face Mesh path first
        yaw = pitch = None
        gx = gy = None
        gaze_mode = None
        try:
            rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB) if cv2 is not None else f[:, :, ::-1]
        except Exception:
            rgb = f
        lm = _detect_landmarks_rgb(rgb, fm) if facemesh_loaded else None
        if lm is not None:
            hp = _estimate_head_pose(lm)
            if hp is not None:
                yaw, pitch = hp
                gx, gy = _pose_to_gaze(yaw, pitch)
                gaze_mode = "facemesh"
                gaze_mode_counts["facemesh"] += 1
        # If head pose failed or facemesh missing, fall back to bbox proxy
        if gx is None or gy is None:
            alt = _gaze_from_bbox_proxy(f, bbox)
            if alt is not None:
                gx, gy = alt
                gaze_mode = "bbox_proxy"
                gaze_mode_counts["bbox_proxy"] += 1
            else:
                # Could not estimate even via proxy; mark reason and skip
                r = {"r": "pose_failed"}
                reasons.append(r)
                log_frame_event({"route": "gaze", "i": idx, "face": True, "bbox": list(map(int, bbox)), "reason": r})
                if debug:
                    per_frames.append({"i": idx, "face": True, "det_conf": det_conf, "bbox": list(map(int, bbox)), "gaze_mode": None, "reason": r})
                continue

        # Clamp and record point in closed range [-1,1]
        gx = max(-1.0, min(1.0, float(gx)))
        gy = max(-1.0, min(1.0, float(gy)))
        used_points.append((gx, gy))
        # Bin indices for logging
        fx = (gx + 1.0) * 0.5
        fy = (gy + 1.0) * 0.5
        bi = min(heat_w - 1, max(0, int(fx * heat_w)))
        bj = min(heat_h - 1, max(0, int(fy * heat_h)))
        log_frame_event({
            "route": "gaze",
            "i": idx,
            "face": True,
            "det_conf": det_conf,
            "bbox": list(map(int, bbox)),
            "gaze_mode": gaze_mode,
            "gaze": [gx, gy],
            "grid_x": int(bi),
            "grid_y": int(bj),
            "bin_hit": [int(bi), int(bj)],
        })
        if debug:
            per_frames.append({
                "i": idx,
                "face": True,
                "det_conf": det_conf,
                "bbox": list(map(int, bbox)),
                "gaze_mode": gaze_mode,
                "gaze": [gx, gy],
                "grid_x": int(bi),
                "grid_y": int(bj),
            })

    used = int(len(used_points))
    counts = _bin_points(used_points, heat_w, heat_h) if used > 0 else np.zeros((heat_h, heat_w), dtype=np.int32)

    # Centre ratio within central dead‑zone (|x|,|y| <= 0.2)
    centre_hits = sum(1 for (x, y) in used_points if (abs(x) <= 0.2 and abs(y) <= 0.2))
    centre_ratio = (float(centre_hits) / float(max(1, used))) if used > 0 else 0.0

    bins = counts.tolist()
    payload: Dict[str, Any] = {
        "status": "ok",
        "face_samples_total": total,
        "face_samples_used": used,
        "centre_ratio": centre_ratio,
        "heatmap": {"bins": (bins if used > 0 else []), "width": heat_w, "height": heat_h},
        "notes": [
            f"facemesh_loaded:{str(bool(facemesh_loaded)).lower()}",
            f"gaze_mode_counts:{{facemesh:{gaze_mode_counts['facemesh']},proxy:{gaze_mode_counts['bbox_proxy']}}}",
        ],
    }

    # Include reasons only when none used or debugging
    if used == 0 or debug:
        payload["why_no_face"] = reasons
    if debug:
        payload["frames"] = per_frames

    # Tidy FaceMesh instance
    try:
        if fm is not None:
            fm.close()  # type: ignore[attr-defined]
    except Exception:
        pass

    return payload


# Expose helpers for testing
def _test_bin_total(points: List[Tuple[float, float]], width: int, height: int) -> int:
    return int(_bin_points(points, width, height).sum())
