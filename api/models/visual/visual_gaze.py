"""
Gaze estimation utilities using coarse head-pose as a proxy.

Design goals:
 - Lightweight and robust: use MediaPipe Face Mesh when available; otherwise
   degrade gracefully to "no_face" instead of crashing.
 - Reuse the existing 1-second frame sampling from the visual pipeline.
 - Compute a simple yaw/pitch via solvePnP on a sparse set of landmarks and
   map to normalised screen coordinates [0,1]^2.
 - Aggregate over time into a compact heatmap payload suitable for frontend
   rendering (32x18 grid by default), plus a short textual summary.

All imports of optional dependencies are guarded. If unavailable, the
functions will avoid raising and instead return a neutral/no_face outcome.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import math

import numpy as np

try:  # Optional heavy deps
    import cv2  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    cv2 = None  # type: ignore

try:
    import mediapipe as mp  # type: ignore
except Exception:  # pragma: no cover - optional dependency
    mp = None  # type: ignore


def get_device() -> str:
    """Return best available device string: 'mps' > 'cuda' > 'cpu'.

    Included here for parity with visual model utilities; not currently used.
    """
    try:
        import torch  # type: ignore

        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def extract_one_fps_frames(video_path: str):
    """Reuse the visual pipeline's 1 FPS frame extraction, if available.

    Falls back to a local implementation if necessary.
    """
    try:
        from api.models.visual.visual import extract_one_fps_frames as _extract  # type: ignore

        return _extract(video_path)
    except Exception:
        # Lightweight local fallback
        if cv2 is None:
            return []
        try:
            from PIL import Image  # type: ignore
        except Exception:
            return []

        frames: List["Image.Image"] = []  # type: ignore[name-defined]
        cap = cv2.VideoCapture(video_path)
        try:
            if not cap.isOpened():
                return frames
            fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
            frame_count = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
            if fps <= 0.0 or frame_count <= 0.0:
                return frames
            duration_sec = int(math.floor(frame_count / fps))
            for t in range(max(0, duration_sec)):
                idx = int(t * fps)
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None:
                    continue
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frames.append(Image.fromarray(rgb))
            return frames
        finally:
            cap.release()


def detect_landmarks(pil_img) -> Optional[Dict]:
    """Return a dict containing facial landmarks for a single face or None.

    The returned dict has keys:
      - image_w, image_h: ints
      - landmarks: List[Tuple[float, float, float]] in normalised coords [0,1]

    Prefers MediaPipe Face Mesh. If unavailable or detection fails, returns None.
    """
    if mp is None:
        return None
    try:
        # Convert PIL -> RGB numpy array
        img = np.asarray(pil_img.convert("RGB"))
        h, w, _ = img.shape
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            refine_landmarks=False,
            max_num_faces=1,
            min_detection_confidence=0.4,
            min_tracking_confidence=0.5,
        ) as fm:  # type: ignore[attr-defined]
            res = fm.process(img)
            if not res.multi_face_landmarks:
                return None
            lm = res.multi_face_landmarks[0]
            pts = [(p.x, p.y, getattr(p, "z", 0.0)) for p in lm.landmark]
            return {"image_w": w, "image_h": h, "landmarks": pts}
    except Exception:
        return None


def _select_keypoints(lm: Dict) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Select 2D-3D correspondences for head-pose estimation.

    Uses a simple generic 3D face model and a subset of FaceMesh indices.
    Returns (model_points_3d[6x3], image_points_2d[6x2]).
    """
    if not lm or "landmarks" not in lm:
        return None
    w: int = int(lm.get("image_w", 0))
    h: int = int(lm.get("image_h", 0))
    pts: List[Tuple[float, float, float]] = lm["landmarks"]
    if not pts or w <= 0 or h <= 0:
        return None

    # MediaPipe Face Mesh landmark indices commonly used for head pose
    # (subject's perspective):
    #   1: Nose tip, 152: Chin, 33: Right eye outer, 263: Left eye outer,
    #   61: Right mouth corner, 291: Left mouth corner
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

    image_points = np.array(
        [
            denorm(p_n),
            denorm(p_c),
            denorm(p_el),
            denorm(p_er),
            denorm(p_ml),
            denorm(p_mr),
        ],
        dtype=np.float64,
    )

    # Simple generic 3D model (mm). Values adapted from common OpenCV examples.
    model_points = np.array(
        [
            (0.0, 0.0, 0.0),  # Nose tip
            (0.0, -330.0, -65.0),  # Chin
            (-225.0, 170.0, -135.0),  # Left eye left corner (subject's left)
            (225.0, 170.0, -135.0),  # Right eye right corner
            (-150.0, -150.0, -125.0),  # Left mouth corner
            (150.0, -150.0, -125.0),  # Right mouth corner
        ],
        dtype=np.float64,
    )
    return model_points, image_points


def _rotation_matrix_to_euler_xyz(R: np.ndarray) -> Tuple[float, float, float]:
    """Convert rotation matrix to Euler angles (x, y, z) in degrees.

    Convention: rotations around X (pitch), Y (yaw), Z (roll). This function
    expects a proper rotation matrix.
    """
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


def estimate_head_pose(landmarks: Dict) -> Optional[Tuple[float, float]]:
    """Estimate (yaw_deg, pitch_deg) from landmarks.

    Returns None if prerequisites are missing.
    Yaw is positive to the right; pitch is positive down.
    """
    if cv2 is None:
        return None
    sel = _select_keypoints(landmarks)
    if sel is None:
        return None
    model_points, image_points = sel
    w = int(landmarks.get("image_w", 0))
    h = int(landmarks.get("image_h", 0))
    if w <= 0 or h <= 0:
        return None

    # Camera intrinsics approximation
    focal_length = float(w)
    center = (w / 2.0, h / 2.0)
    camera_matrix = np.array(
        [[focal_length, 0, center[0]], [0, focal_length, center[1]], [0, 0, 1]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    try:
        ok, rvec, tvec = cv2.solvePnP(
            model_points, image_points, camera_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
        )
        if not ok:
            return None
        R, _ = cv2.Rodrigues(rvec)
        pitch_x, yaw_y, _roll_z = _rotation_matrix_to_euler_xyz(R)
        # Align sign conventions: positive yaw to the right, positive pitch down.
        # With OpenCV's coordinates (x right, y down, z forward), the derived yaw_y
        # is positive when rotating to the left; invert to make + = right.
        yaw = -float(yaw_y)
        pitch = float(pitch_x)  # +x is down in image coordinates already
        return yaw, pitch
    except Exception:
        return None


def gaze_point_from_pose(
    yaw_deg: float, pitch_deg: float, yaw_range: float = 35.0, pitch_range: float = 25.0
) -> Tuple[float, float]:
    """Map yaw/pitch to normalised gaze coordinates.

    x = clamp(0.5 + yaw / (2*yaw_range), 0, 1)
    y = clamp(0.5 + pitch / (2*pitch_range), 0, 1)
    """
    def clamp(v: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, v)))

    x = 0.5 + float(yaw_deg) / (2.0 * float(yaw_range))
    y = 0.5 + float(pitch_deg) / (2.0 * float(pitch_range))
    return clamp(x, 0.0, 1.0), clamp(y, 0.0, 1.0)


def build_gaze_heatmap(
    points: List[Tuple[float, float]], grid_w: int = 32, grid_h: int = 18
) -> Dict:
    """Build a normalised 2D histogram heatmap over a fixed grid.

    Returns a dict with grid size, flattened row-major counts in [0,1], and
    mean (x,y) or None if no points.
    """
    if grid_w <= 0 or grid_h <= 0:
        grid_w, grid_h = 32, 18
    counts = np.zeros((grid_h, grid_w), dtype=np.float32)
    if points:
        for (x, y) in points:
            i = min(grid_w - 1, max(0, int(x * grid_w)))
            j = min(grid_h - 1, max(0, int(y * grid_h)))
            counts[j, i] += 1.0
        # Optional: light smoothing via a single 3x3 Gaussian-like pass
        kernel = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32)
        kernel /= float(kernel.sum())
        try:
            import scipy.signal  # type: ignore

            counts = scipy.signal.convolve2d(counts, kernel, mode="same", boundary="symm")  # type: ignore[attr-defined]
        except Exception:
            # Manual convolution (single pass) if scipy not present
            H, W = counts.shape
            out = np.zeros_like(counts)
            for y0 in range(H):
                for x0 in range(W):
                    acc = 0.0
                    for dy in (-1, 0, 1):
                        for dx in (-1, 0, 1):
                            yy = min(H - 1, max(0, y0 + dy))
                            xx = min(W - 1, max(0, x0 + dx))
                            acc += float(kernel[dy + 1, dx + 1]) * float(counts[yy, xx])
                    out[y0, x0] = acc
            counts = out
        m = float(np.max(counts)) if counts.size else 0.0
        if m > 0:
            counts = counts / m
    flat = counts.reshape(-1).tolist()
    if points:
        mx = float(np.mean([p[0] for p in points]))
        my = float(np.mean([p[1] for p in points]))
        mean_xy: Optional[List[float]] = [mx, my]
    else:
        mean_xy = None
    return {"grid_w": grid_w, "grid_h": grid_h, "counts": flat, "mean_xy": mean_xy}


def summarise_gaze(mean_xy: Optional[List[float]]) -> str:
    """Return a coarse textual summary like 'centre-right' from mean gaze.

    Threshold t=0.08 splits left/centre/right and up/centre/down.
    """
    if not mean_xy or len(mean_xy) != 2:
        return "no gaze"
    x, y = float(mean_xy[0]), float(mean_xy[1])
    t = 0.08
    horiz = "centre"
    vert = "centre"
    if x < 0.5 - t:
        horiz = "left"
    elif x > 0.5 + t:
        horiz = "right"
    if y < 0.5 - t:
        vert = "up"
    elif y > 0.5 + t:
        vert = "down"
    if horiz == "centre" and vert == "centre":
        return "centre"
    if vert == "centre":
        return horiz
    if horiz == "centre":
        return vert
    return f"{vert}-{horiz}"


def run_gaze_inference(video_path: str) -> Dict:
    """Compute gaze heatmap over a video sampled at 1 FPS using head-pose proxy.

    Contract on success (some face detections used):
      {
        "status": "ok",
        "samples_attempted": N,
        "samples_used": M,
        "video_seconds_attempted": N,
        "gaze": {
          "grid_w": int, "grid_h": int, "counts": [float...],
          "mean_xy": [mx, my],
          "dominant_zone": str,
          "fixation_centre_percent": float
        }
      }

    If no usable face across all samples, returns a 'no_face' payload and a
    friendly message. Never raises.
    """
    try:
        frames = extract_one_fps_frames(video_path)
    except Exception:
        frames = []

    samples_attempted = int(len(frames))
    points: List[Tuple[float, float]] = []

    for img in frames:
        lm = detect_landmarks(img)
        if not lm:
            continue
        hp = estimate_head_pose(lm)
        if not hp:
            continue
        yaw, pitch = hp
        x, y = gaze_point_from_pose(yaw, pitch)
        points.append((x, y))

    samples_used = int(len(points))
    if samples_attempted == 0 or samples_used == 0:
        return {
            "status": "no_face",
            "samples_attempted": samples_attempted,
            "samples_used": 0,
            "video_seconds_attempted": samples_attempted,
            "message": "No face detected for gaze estimation",
        }

    heat = build_gaze_heatmap(points, grid_w=32, grid_h=18)
    mean_xy = heat.get("mean_xy")
    dom = summarise_gaze(mean_xy if isinstance(mean_xy, list) else None)
    # Fixation centre share in the central 20% box
    centre_lo, centre_hi = 0.4, 0.6
    centre_hits = 0
    for (x, y) in points:
        if (centre_lo <= x <= centre_hi) and (centre_lo <= y <= centre_hi):
            centre_hits += 1
    fixation_pct = round(100.0 * (centre_hits / float(max(1, len(points)))), 1)

    return {
        "status": "ok",
        "samples_attempted": samples_attempted,
        "samples_used": samples_used,
        "video_seconds_attempted": samples_attempted,
        "gaze": {
            "grid_w": int(heat["grid_w"]),
            "grid_h": int(heat["grid_h"]),
            "counts": list(heat["counts"]),
            "mean_xy": heat["mean_xy"],
            "dominant_zone": dom,
            "fixation_centre_percent": fixation_pct,
        },
    }

