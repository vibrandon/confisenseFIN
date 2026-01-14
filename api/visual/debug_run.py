"""
One-click debug harness for visual pipelines.

Usage:
  python -m api.visual.debug_run --video path/to/video.mp4 [--step N]

Outputs under debug/:
  - debug/frames_with_bbox/####.jpg
  - debug/mosaic.jpg (every Nth frame with bbox and 48/160 patch)
  - debug/per_frame.csv

British English in labels and comments.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import List, Tuple

import numpy as np

try:
    import cv2  # type: ignore
except Exception:  # pragma: no cover
    cv2 = None  # type: ignore

from api.visual.face_detector import FaceDetConfig, detect_face_bbox
from api.visual.preprocess import load_preproc_config, crop_and_resize
from api.routes.visual_perceived import run_perceived_confidence_for_video
from api.visual.gaze import run as run_gaze


def _extract_frames(video_path: str) -> List[np.ndarray]:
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
        duration = int(total // max(1.0, fps))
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


def main(video_path: str, step: int = 6) -> None:
    out_dir = Path("debug")
    (out_dir / "frames_with_bbox").mkdir(parents=True, exist_ok=True)
    pre = load_preproc_config()
    det = FaceDetConfig()
    frames = _extract_frames(video_path)

    # CSV header (gaze path writes per-frame details when debug=1)
    csv_path = out_dir / "per_frame.csv"
    with csv_path.open("w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow([
            "frame","ts_ms","face","det_conf","bbox_x1","bbox_y1","bbox_x2","bbox_y2",
            "gaze_mode","gaze_x","gaze_y","grid_x","grid_y","reason_if_skipped"
        ])

    # Process frames for bbox visualisation and preprocessed patch
    mosaic_tiles: List[np.ndarray] = []
    for i, frame in enumerate(frames):
        ts_ms = i * 1000
        bbox, conf, info = detect_face_bbox(frame, det)
        reason = None
        if bbox is not None:
            x0, y0, x1, y1 = map(int, bbox)
            # Draw bbox
            vis = frame.copy()
            if cv2 is not None:
                cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 255, 0), 2)
            # Save frame with bbox
            cv2.imwrite(str(out_dir / "frames_with_bbox" / f"{i:04d}.jpg"), vis)
            # Preprocessed patch (for mosaic)
            patch = crop_and_resize(frame, bbox, out_size=(pre.image_size, pre.image_size), to_gray=pre.to_gray, cfg=pre)
            patch_u8 = np.clip((patch * 255.0), 0, 255).astype(np.uint8)
            mosaic_tiles.append(cv2.cvtColor(patch_u8, cv2.COLOR_RGB2BGR) if cv2 is not None else patch_u8)
        else:
            reason = (info or {}).get("why") if isinstance(info, dict) else "no_face"
        # Append CSV row
        with (out_dir / "per_frame.csv").open("a", newline="") as fcsv:
            writer = csv.writer(fcsv)
            writer.writerow([i, ts_ms, int(bbox is not None), conf, *(list(bbox) if bbox else [None, None, None, None]), None, None, None, None, None, reason])

    # Build mosaic of sampled patches
    if mosaic_tiles:
        cols = max(1, min(12, len(mosaic_tiles)))
        rows = int(np.ceil(len(mosaic_tiles) / cols))
        h, w = mosaic_tiles[0].shape[:2]
        grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)
        for idx, tile in enumerate(mosaic_tiles[::step]):
            r = (idx // cols)
            c = (idx % cols)
            y0, x0 = r * h, c * w
            grid[y0:y0 + h, x0:x0 + w] = tile
        cv2.imwrite(str(out_dir / "mosaic.jpg"), grid)

    # Run both pipelines to print a quick summary
    pc = run_perceived_confidence_for_video(video_path, args={})
    gz = run_gaze(video_path, debug=True)
    # Append per-frame gaze to CSV
    frames = gz.get("frames") or []
    for fr in frames:
        with (out_dir / "per_frame.csv").open("a", newline="") as fcsv:
            writer = csv.writer(fcsv)
            bb = fr.get("bbox") or [None, None, None, None]
            writer.writerow([
                fr.get("i"), int(fr.get("i", 0)) * 1000, int(bool(fr.get("face"))), fr.get("det_conf"),
                bb[0], bb[1], bb[2], bb[3], fr.get("gaze_mode"),
                (fr.get("gaze") or [None, None])[0], (fr.get("gaze") or [None, None])[1],
                fr.get("grid_x"), fr.get("grid_y"), (fr.get("reason") or fr.get("reason_if_skipped")),
            ])
    print("Perceived confidence:", pc)
    print("Gaze summary:", {k: v for k, v in gz.items() if k != "heatmap"})


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Debug run for visual pipelines")
    parser.add_argument("--video", required=True, help="Path to input video")
    parser.add_argument("--step", type=int, default=6, help="Mosaic sampling step")
    args = parser.parse_args()
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main(args.video, step=int(args.step))
