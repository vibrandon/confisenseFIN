from __future__ import annotations

import os
from pathlib import Path

import numpy as np

import pytest

from api.visual.preprocess import load_preproc_config, crop_and_resize, normalise_tensor


@pytest.mark.skipif(not Path('api/models/visual/v1/artifacts_visual').exists(), reason="visual artifacts not present")
def test_preprocess_identity_like_shape():
    import cv2  # type: ignore

    cfg = load_preproc_config()
    # Create a synthetic face-like patch (bright centre, darker edges)
    img = np.zeros((240, 320, 3), dtype=np.uint8)
    cv2.circle(img, (160, 120), 60, (200, 200, 200), -1)
    bbox = (80, 40, 240, 200)

    roi = crop_and_resize(img, bbox, out_size=(cfg.image_size, cfg.image_size), to_gray=cfg.to_gray, cfg=cfg)
    assert roi.shape[0] == cfg.image_size and roi.shape[1] == cfg.image_size
    x = normalise_tensor(roi, cfg=cfg)
    assert x.shape[0] == 3 and x.shape[1] == cfg.image_size and x.shape[2] == cfg.image_size


