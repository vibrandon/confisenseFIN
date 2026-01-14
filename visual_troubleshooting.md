# Visual Confidence – Troubleshooting & Developer Notes

This document summarises the current visual pipelines (perceived confidence + gaze), key preprocessing, detector thresholds, and how to debug.

## Preprocessing

- Source: `api/visual/preprocess.py` reads `VISUAL_PREPROC.json` located next to the model weights.
- Defaults (when JSON is missing): 160×160, greyscale → repeated to 3 channels, ImageNet mean/std, bilinear resize, RGB channel order, value range [0,1], face margin ratio 0.12.
- JSON fields used:
  - `image_size`: output square size
  - `to_gray`: convert to greyscale before repeat
  - `mean` / `std`: per-channel normalisation
  - `interpolation`: nearest|bilinear|bicubic
  - `channel_order`: RGB|BGR (input interpretation before conversion)
  - `value_range`: [lo, hi] input value range before normalisation
  - `equalise_hist` / `clahe`: optional contrast equalisation for greyscale
  - `padding_mode`: edge|reflect (not currently used; bbox is clamped)
  - `face_margin_ratio`: bbox expansion prior to crop

Common gotchas:
- HWC vs CHW: `normalise_tensor()` converts HWC float to CHW tensor.
- BGR vs RGB: `crop_and_resize()` converts to RGB when `channel_order` is `RGB`.
- Double normalisation: ensure you do not normalise again downstream.
- Model mode: the route sets `eval()` and uses `torch.no_grad()`.

## Face Detection

- One detector for both pipelines: `api/visual/face_detector.py`.
- Prefers MediaPipe Face Detection; falls back to OpenCV Haar on failure or if MediaPipe is unavailable.
- Returns `(bbox_xyxy | None, conf: float, landmarks: dict | None)`.
- Config thresholds (overridable via query params):
  - `min_face_conf` (default 0.4)
  - `min_box_size` (default 40 px)
  - `face_margin_ratio` (default 0.12)

Query param overrides for routes:
- `?min_face_conf=0.3&min_box_size=32&face_margin_ratio=0.1`

## Routes

- Perceived confidence: `POST /visual/perceived-confidence`
  - Multi-part `file` upload or `path` form field.
  - Query `debug=1` to include per-frame details.
  - Response:
    {
      "score_0_10": float,
      "samples_total": int,
      "samples_used": int,
      "frames": [ { i, ts, face, det_conf, bbox, score_raw, score_0_10, reason } ],
      "notes": []
    }
  - Mapping to 0–10: raw P(confident) × 10 (temperature-calibrated if `temperature.json` is present). A note indicates the mapping when calibration is unknown.

- Gaze: `POST /visual/gaze`
  - Multi-part `file` upload or `path` form field.
  - Response:
    {
      "face_samples_total": int,
      "face_samples_used": int,
      "heatmap": { "bins": number[H][W], "width": int, "height": int },
      "heatmap_extent": { "x_min": -1, "x_max": 1, "y_min": -1, "y_max": 1 },
      "centre_ratio": float,
      "notes": [],
      "why_no_face": [reasons]
    }

Reasons in `why_no_face` include: `det_conf_low`, `box_too_small`, `no_face`, `no_landmarks`, `pose_failed`.

## Debugging

### One‑click harness

Run both pipelines and produce images + CSV:

```
python -m api.visual.debug_run --video api/tmp/your_video.mp4
```

Outputs in `debug/`:
- `frames_with_bbox/####.jpg` – frame with detected face bbox
- `mosaic.jpg` – every Nth preprocessed patch
- `per_frame.csv` – per-frame diagnostics:
  frame, ts_ms, face, det_conf, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
  yaw, pitch, roll, pc_raw, pc_0_10, gaze_x, gaze_y, heat_bin_x, heat_bin_y, reason_if_skipped

### Server logs

- Rotating structured logs: `api/logs/visual.log`
- One line per frame per request: route, frame index, detection, bbox, and score when available.

## Known Failure Modes

- Channel order mismatch (RGB vs BGR) – manifests as very low confidence scores. Confirm `VISUAL_PREPROC.json` and ensure `channel_order` is honoured.
- Model left in training mode – confirm `eval()` and `torch.no_grad()`.
- Normalisation mismatch – wrong mean/std or value range. Adjust JSON accordingly.
- Landmark failure on small faces – `why_no_face` may show `no_landmarks`; increase input resolution or reduce `min_box_size`.
- Detector threshold too high for low‑light – lower `min_face_conf` via query param.

## Sanity Checks

- Static face image video: expect near‑perfect face visibility, centre‑heavy heatmap, stable perceived score.
- Look left/right/up/down: 10s each direction should light up the corresponding quadrants.
- Downscale stress: reduce input resolution; detector should log `box_too_small` rather than silently failing.

