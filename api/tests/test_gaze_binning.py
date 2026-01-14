from __future__ import annotations

from api.visual.gaze import _test_bin_total


def test_gaze_binning_total_counts():
    # 10 points scattered uniformly
    pts = [(i / 10.0, i / 10.0) for i in range(10)]
    total = _test_bin_total(pts, width=8, height=8)
    assert total == len(pts)

