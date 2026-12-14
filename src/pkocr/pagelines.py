"""Find text-line boxes on a whole page image (book photo or newspaper page), without OCR.

Used for self-training (scripts/self_train.py): every box is read by the model afterwards and only
lines it reads with high confidence are kept, so this aims for clean single lines rather than
finding every line. Doubtful boxes (merged lines, fragments, photo pieces) are dropped.

Method: flatten uneven lighting, threshold, remove photos, specks and ruling lines. Recursive
XY-cut splits the page into text blocks at (nearly) blank gaps: column gaps wider than a letter,
and blank bands between paragraphs. Each block is then split into lines with the projection-profile
splitter of the labelling tool (scripts/label_lines.py: split_lines), which copes with Nastaliq
lines that touch. Lines of unusual height or shape are dropped.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np

_spec = importlib.util.spec_from_file_location(
    "_label_lines", Path(__file__).resolve().parents[2] / "scripts" / "label_lines.py")
_label_lines = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_label_lines)
split_lines = _label_lines.split_lines


def _ink_mask(gray: np.ndarray) -> np.ndarray:
    """Dark ink as a bool mask, robust to uneven lighting in phone photos."""
    h, w = gray.shape
    k = max(15, (min(h, w) // 25) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    flat = cv2.divide(gray, background, scale=255)
    _, ink = cv2.threshold(flat, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return ink > 0


def _components(ink: np.ndarray):
    return cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)


def letter_height(ink: np.ndarray) -> float | None:
    _, _, stats, _ = _components(ink)
    hs, ws = stats[1:, cv2.CC_STAT_HEIGHT], stats[1:, cv2.CC_STAT_WIDTH]
    keep = (hs >= 5) & (ws >= 3) & (hs < ink.shape[0] / 8)
    if keep.sum() < 20:
        return None
    return float(np.median(hs[keep]))


def clean_ink(gray: np.ndarray) -> tuple[np.ndarray, float | None]:
    ink = _ink_mask(gray)
    lh = letter_height(ink)
    if lh is None:
        return ink, None
    n, lab, stats, _ = _components(ink)
    hs, ws, area = stats[:, cv2.CC_STAT_HEIGHT], stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_AREA]
    drop = (hs > 6 * lh) | (ws > 30 * lh) | (area < 3)          # photos, frames, rules, specks
    drop |= (ws > 8 * lh) & (hs < 0.25 * lh)                    # thin horizontal rules
    drop[0] = False
    if drop.any():
        ink = ink & ~drop[lab]
    return ink, lh


def _runs(empty: np.ndarray) -> list[tuple[int, int]]:
    """(start, end) of runs of True, excluding runs touching either end."""
    out, i, n = [], 0, len(empty)
    while i < n:
        if empty[i]:
            j = i
            while j < n and empty[j]:
                j += 1
            if i > 0 and j < n:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def _xycut(ink: np.ndarray, lh: float, min_col_gap: float, min_row_gap: float,
           max_leaves: int = 20000) -> list[tuple[int, int, int, int]]:
    """Text blocks. A column (row) counts as blank when it holds under 3% ink of the block height
    (width): stray specks and long Nastaliq tails don't close a gap."""
    leaves, stack = [], [(0, 0, ink.shape[1], ink.shape[0])]
    while stack and len(leaves) < max_leaves:
        x0, y0, x1, y1 = stack.pop()
        sub = ink[y0:y1, x0:x1]
        rows, cols = sub.sum(1), sub.sum(0)
        r = np.flatnonzero(rows > 0)
        c = np.flatnonzero(cols > 0)
        if len(r) == 0:
            continue
        # trim to the ink
        y0, y1, x0, x1 = y0 + r[0], y0 + r[-1] + 1, x0 + c[0], x0 + c[-1] + 1
        sub = ink[y0:y1, x0:x1]
        rows, cols = sub.sum(1), sub.sum(0)
        col_gaps = [g for g in _runs(cols <= 0.03 * sub.shape[0]) if g[1] - g[0] >= min_col_gap]
        if col_gaps:
            a, b = max(col_gaps, key=lambda g: g[1] - g[0])
            m = (a + b) // 2
            stack += [(x0, y0, x0 + m, y1), (x0 + m, y0, x1, y1)]
            continue
        row_gaps = [g for g in _runs(rows <= 0.01 * sub.shape[1]) if g[1] - g[0] >= min_row_gap]
        if row_gaps:
            a, b = max(row_gaps, key=lambda g: g[1] - g[0])
            m = (a + b) // 2
            stack += [(x0, y0, x1, y0 + m), (x0, y0 + m, x1, y1)]
            continue
        leaves.append((x0, y0, x1, y1))
    return leaves


def find_lines(gray: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Line boxes (x0, y0, x1, y1) in page coordinates, top to bottom."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    ink, lh = clean_ink(gray)
    if lh is None:
        return []
    blocks = _xycut(ink, lh, min_col_gap=0.7 * lh, min_row_gap=0.8 * lh)
    lines = []
    for x0, y0, x1, y1 in blocks:
        if (x1 - x0) < 5 * lh or (y1 - y0) < 0.8 * lh:
            continue
        if y1 - y0 <= 2.2 * lh:  # already a single line: pad it like split_lines does
            pad = max(3, int(round(0.25 * lh)))
            lines.append((max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)))
            continue
        for a, b, c, d in split_lines(gray[y0:y1, x0:x1]):
            lines.append((x0 + a, y0 + b, x0 + c, y0 + d))
    cand = [b for b in lines if (b[2] - b[0]) >= 3 * (b[3] - b[1]) and (b[2] - b[0]) >= 5 * lh and (b[3] - b[1]) >= 0.8 * lh]
    if not cand:
        return []
    typical = float(np.median([b[3] - b[1] for b in cand]))
    boxes = []
    for x0, y0, x1, y1 in cand:
        bh = y1 - y0
        if not 0.6 * typical <= bh <= 1.7 * typical:
            continue
        if not 0.03 <= ink[y0:y1, x0:x1].mean() <= 0.6:
            continue
        boxes.append((x0, y0, x1, y1))  # split_lines has already padded them
    boxes.sort(key=lambda b: (b[1], -b[2]))
    return boxes
