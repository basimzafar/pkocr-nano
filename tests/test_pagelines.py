"""Line finding on a synthetic two-column page, the confidence cut-off and the progress bar."""

import importlib.util
from pathlib import Path

import cv2
import numpy as np

from pkocr.pagelines import find_lines
from pkocr.progress import Bar

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("self_train", ROOT / "scripts" / "self_train.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)


def two_column_page(lines=12, seed=0):
    rng = np.random.default_rng(seed)
    page = np.full((60 + lines * 40, 900), 235, np.uint8)
    for col_x in (40, 480):
        for i in range(lines):
            y, x = 40 + i * 40, col_x
            while x < col_x + 360:
                w = int(rng.integers(10, 35))
                page[y + int(rng.integers(0, 6)): y + 20, x: x + w] = 30
                x += w + int(rng.integers(5, 12))
    return page


def test_finds_lines_in_both_columns():
    boxes = find_lines(two_column_page())
    left = [b for b in boxes if b[2] < 460]
    right = [b for b in boxes if b[0] > 460]
    assert len(left) == 12 and len(right) == 12  # every line, and none spans the gap between columns
    for x0, y0, x1, y1 in boxes:
        assert 15 <= y1 - y0 <= 40


def test_pick_threshold_keeps_confident_clean_lines():
    conf = np.array([0.99, 0.97, 0.95, 0.6, 0.5])
    err = np.array([0, 0, 1, 5, 9], float)
    chars = np.array([50, 50, 50, 50, 50], float)
    cut, share, cer = S.pick_threshold(conf, err, chars, target=0.02)
    assert cut == 0.95 and share == 0.6 and cer <= 0.02
    assert S.pick_threshold(conf, np.full(5, 50.0), chars, target=0.02)[1] == 0.0


def test_bar_status():
    b = Bar("reading", 200, "lines")
    b.update(50)
    s = b.status()
    assert "50/200 lines" in s and "25.0%" in s
