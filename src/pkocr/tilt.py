"""Find how far a photographed or scanned page is turned, and turn it straight.

Newspaper lines are cut with straight boxes, so a page turned by 1.5 degrees gave almost no text (2026-12-25).
Books and ruled handwriting follow their lines and cope with about 3 degrees by themselves.
"""

from __future__ import annotations

import cv2
import numpy as np

from .pagelines import _rotate, clean_ink

MOST = 12.0  # degrees either way


def page_tilt(page: np.ndarray) -> float:
    """Degrees to turn the page (counter-clockwise, as turned() does) so that its text rows are sharpest."""
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY) if page.ndim == 3 else page
    f = min(1.0, 1600 / max(gray.shape))
    if f < 1:
        gray = cv2.resize(gray, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ink, letters = clean_ink(gray)
    if letters is None:
        return 0.0
    # Blurred first: turning blurs a little, so without this an angle of exactly 0 would look sharpest.
    ink = cv2.GaussianBlur(ink.astype(np.uint8) * 255, (0, 0), 1.0)
    h, w = ink.shape
    circle = np.zeros_like(ink)  # the same ink at every angle: corners would turn out of the picture
    cv2.ellipse(circle, (w // 2, h // 2), (w // 2, h // 2), 0, 0, 360, 255, -1)
    ink = cv2.min(ink, circle)

    def sharp(angle: float) -> float:
        return float((np.diff(_rotate(ink, angle, 0).sum(1, dtype=np.float64)) ** 2).sum())

    rough = max(np.arange(-MOST, MOST + 0.1, 0.5), key=sharp)
    return float(max(np.arange(rough - 0.5, rough + 0.51, 0.1), key=sharp))


def turned(page: np.ndarray, angle: float) -> np.ndarray:
    """The page turned by `angle` degrees counter-clockwise, on a sheet large enough for all of it."""
    h, w = page.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    size = int(np.ceil(h * s + w * c)), int(np.ceil(h * c + w * s))
    m[0, 2] += size[0] / 2 - w / 2
    m[1, 2] += size[1] / 2 - h / 2
    paper = np.percentile(page.reshape(h * w, -1), 80, axis=0)
    return cv2.warpAffine(page, m, size, flags=cv2.INTER_LINEAR, borderValue=tuple(float(v) for v in paper))
