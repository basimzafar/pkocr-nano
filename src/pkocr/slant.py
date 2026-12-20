"""Slanted-line effect: make a line image look like one cut from a tilted page or written on a slope.

On tilted pages a straight cut takes in part of the line above or below and loses a little of the line itself;
12 such lines made 16% of all print errors on the validation lines (2026-12-20). The effect leans the letters a
little, tilts the line, makes it a bit smaller and puts pieces of another line above or below it. Applied while
training. The image keeps its size, so widths and batches don't change.
"""

from __future__ import annotations

import cv2
import numpy as np

# rise: how far the line climbs or falls from end to end; cut: how much of one end may leave the picture
# (shares of the picture's and of the line's own height). neighbour_p: share of the slanted lines that get pieces of another line.
DEFAULTS = {"p": 0.3, "rise": 0.35, "lean": 0.2, "min_size": 0.6, "cut": 0.2, "neighbour_p": 0.5}


def settings(cfg: dict | None) -> dict:
    unknown = set(cfg or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown slant settings: {sorted(unknown)}")
    return {**DEFAULTS, **(cfg or {})}


def _rows_of_text(ink: np.ndarray) -> tuple[int, int]:
    """First and last row (exclusive) that hold a real share of the ink."""
    rows = ink.sum(1)
    on = np.flatnonzero(rows > 0.1 * rows.max()) if rows.max() > 0 else []
    return (int(on[0]), int(on[-1]) + 1) if len(on) else (0, len(ink))


def slant_effect(img: np.ndarray, rng: np.random.Generator, cfg: dict, other: np.ndarray | None = None) -> np.ndarray:
    """uint8 grayscale in, uint8 grayscale of the same size out. `other`: any other line image. For dark text
    on a lighter background."""
    h, w = img.shape
    paper = float(np.median(img))
    ink = np.clip(paper - img.astype(np.float32), 0, None)
    top, bottom = _rows_of_text(ink)
    size = rng.uniform(cfg["min_size"], 1.0)
    rise = rng.uniform(-1, 1) * min(cfg["rise"] * h, 0.15 * w)  # a short line climbs less
    lean = rng.uniform(-1, 1) * cfg["lean"]
    tall = (bottom - top) * size
    # y of the line's middle at the centre column: anywhere that loses at most `cut` of its own height at an end
    lo, hi = tall / 2 + abs(rise) / 2 - cfg["cut"] * tall, h - tall / 2 - abs(rise) / 2 + cfg["cut"] * tall
    middle = rng.uniform(lo, hi) if lo < hi else h / 2
    slope = rise / max(w, 1)
    left = rng.uniform(0, 1) * w * (1 - size)

    def place(src: np.ndarray, scale_x: float, scale_y: float, x0: float, y0: float, src_middle: float) -> np.ndarray:
        """`src` scaled, leaned and tilted; its middle row lands on the tilted line through (w / 2, y0)."""
        m = np.array([[scale_x, -lean * scale_y, x0 + lean * scale_y * src_middle],
                      [slope * scale_x, scale_y, y0 - scale_y * src_middle + slope * (x0 - w / 2)]], np.float32)
        return cv2.warpAffine(src, m, (w, h), flags=cv2.INTER_AREA if scale_y < 0.5 else cv2.INTER_LINEAR)

    out = place(ink, size, size, left, middle, (top + bottom) / 2)
    if other is not None and rng.random() < cfg["neighbour_p"]:
        ink2 = np.clip(float(np.median(other)) - other.astype(np.float32), 0, None)
        t2, b2 = _rows_of_text(ink2)
        s2 = tall / max(b2 - t2, 1)
        dark, dark2 = np.percentile(ink, 99), np.percentile(ink2, 99)
        ink2 *= min(dark / max(dark2, 1.0), 3.0)
        side = -1 if rng.random() < 0.6 else 1  # more often the line above, as on our pages
        gap = tall * rng.uniform(1.0, 1.35)
        x2 = -rng.uniform(0, 1) * max(other.shape[1] * s2 - w, 0)
        out = np.maximum(out, place(ink2, s2, s2, x2, middle + side * gap, (t2 + b2) / 2))
    return np.clip(paper - out, 0, 255).astype(np.uint8)
