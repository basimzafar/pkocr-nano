"""Put the line boxes of an Urdu page into reading order: columns right to left, each from top to bottom.

A box is (x0, y0, x1, y1). Columns are separated by x-ranges no line crosses. A line that crosses columns
(a headline) cuts the page into a part above and a part below it.
"""

from __future__ import annotations

import numpy as np


def _groups(lo: np.ndarray, hi: np.ndarray) -> list[list[int]]:
    """Index groups of intervals that overlap, in increasing order."""
    out, end = [], -np.inf
    for i in np.argsort(lo, kind="stable"):
        if lo[i] >= end:
            out.append([])
        out[-1].append(int(i))
        end = max(end, hi[i])
    return out


def reading_order(boxes: list[tuple[int, int, int, int]]) -> list[list[int]]:
    """Indices of the boxes in reading order, one list per stretch of a column."""
    if not boxes:
        return []
    b = np.array(boxes, dtype=float)
    h = float(np.median(b[:, 3] - b[:, 1]))
    # Boxes are padded and lines lean, so neighbours may overlap a little: compare their inner parts.
    dx = np.minimum(0.4 * h, 0.25 * (b[:, 2] - b[:, 0]))
    dy = 0.3 * (b[:, 3] - b[:, 1])
    x0, x1, y0, y1 = b[:, 0] + dx, b[:, 2] - dx, b[:, 1] + dy, b[:, 3] - dy

    def columns(idx):
        return [[idx[i] for i in g] for g in _groups(x0[idx], x1[idx])]

    def order(idx: list[int]) -> list[list[int]]:
        cols = columns(idx)
        if len(cols) > 1:
            return [part for c in reversed(cols) for part in order(c)]
        bands = [[idx[i] for i in g] for g in _groups(y0[idx], y1[idx])]
        parts: list[list[int]] = []
        for band in bands:  # keep bands together as long as the columns in them stay apart
            if parts and len(columns(parts[-1] + band)) >= max(len(columns(parts[-1])), len(columns(band))):
                parts[-1] += band
            else:
                parts.append(list(band))
        if len(parts) == 1:  # one column
            return [sorted(idx, key=lambda i: (b[i, 1] + b[i, 3], -b[i, 2]))]
        return [part for p in parts for part in order(p)]

    return order(list(range(len(b))))


def book_order(boxes: list[tuple[int, int, int, int]]) -> list[list[int]]:
    """Reading order of a book page: one list per column. Columns come from the long lines only, so a line that
    was cut in two isn't taken for two columns. Scraps beside the lines (the edge of the facing page) are left out."""
    if not boxes:
        return []
    b = np.array(boxes, dtype=float)
    width, mid = b[:, 2] - b[:, 0], (b[:, 1] + b[:, 3]) / 2
    long = np.flatnonzero(width >= 0.6 * np.percentile(width, 75))
    inset = 0.1 * width
    cols = [[int(long[i]) for i in g] for g in _groups((b[:, 0] + inset)[long], (b[:, 2] - inset)[long])]
    members = [list(c) for c in cols]
    for i in set(range(len(b))) - set(long.tolist()):
        best, most = None, 0.0
        for k, c in enumerate(cols):
            near = sorted(c, key=lambda j: abs(mid[j] - mid[i]))[:3]  # photographed lines lean: compare with neighbours
            inside = min(b[i, 2], b[near, 2].max()) - max(b[i, 0], b[near, 0].min())
            if inside > most:
                best, most = k, inside
        if best is not None and most >= 0.3 * width[i]:
            members[best].append(i)
    out = []
    for c in reversed(members):  # rightmost column first
        rows: list[list[int]] = []
        for i in sorted(c, key=lambda i: mid[i]):
            if rows and all(_beside(b[i], b[j]) for j in rows[-1]):
                rows[-1].append(i)
            else:
                rows.append([i])
        out.append([i for r in rows for i in sorted(r, key=lambda i: -b[i, 2])])
    return out


def _beside(a, b) -> bool:
    level = min(a[3], b[3]) - max(a[1], b[1]) > 0.5 * min(a[3] - a[1], b[3] - b[1])
    shared = min(a[2], b[2]) - max(a[0], b[0])
    return level and shared < 0.35 * min(a[2] - a[0], b[2] - b[0])


def same_line(a, b) -> bool:
    """Is box b the next piece, to the left, of the line of text in box a?"""
    ha, hb = a[3] - a[1], b[3] - b[1]
    overlap = min(a[3], b[3]) - max(a[1], b[1])
    return overlap > 0.6 * min(ha, hb) and max(ha, hb) < 1.6 * min(ha, hb) and -0.5 * ha < a[0] - b[2] < 1.5 * ha
