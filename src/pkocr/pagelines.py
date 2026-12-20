"""Find text-line boxes on a whole page image (book photo or newspaper page), without OCR.

Used for self-training (scripts/self_train.py): every box is read by the model afterwards and only
lines it reads with high confidence are kept, so this aims for clean single lines rather than
finding every line. Doubtful boxes (merged lines, fragments, photo pieces) are dropped.

Method: flatten uneven lighting, threshold, remove photos, specks and ruling lines. Recursive
XY-cut splits the page into text blocks at (nearly) blank gaps: column gaps wider than a letter,
and blank bands between paragraphs. Each block is then split into lines with the projection-profile
splitter of the labelling tool (scripts/label_lines.py: split_lines), which copes with Nastaliq
lines that touch. Lines of unusual height or shape are dropped.

Book photos (curved, tilted phone pictures) use book_line_images instead: it follows each line's
curve and returns straightened line images.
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


def find_lines(gray: np.ndarray, everything: bool = False) -> list[tuple[int, int, int, int]]:
    """Line boxes (x0, y0, x1, y1) in page coordinates, top to bottom. `everything` also keeps short lines
    and headlines: for reading a page rather than collecting clean training lines."""
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    ink, lh = clean_ink(gray)
    if lh is None:
        return []
    blocks = _xycut(ink, lh, min_col_gap=0.7 * lh, min_row_gap=0.8 * lh)
    lines = []
    for x0, y0, x1, y1 in blocks:
        if (x1 - x0) < (1.5 if everything else 5) * lh or (y1 - y0) < 0.8 * lh:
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
    lowest, highest = (0.5, 5.0) if everything else (0.6, 1.7)
    typical = float(np.median([b[3] - b[1] for b in cand]))
    boxes = []
    if everything:  # the usual line height still comes from the clear lines
        cand = [b for b in lines if (b[2] - b[0]) >= 1.5 * lh and (b[3] - b[1]) >= 0.8 * lh]
    for x0, y0, x1, y1 in cand:
        bh = y1 - y0
        if not lowest * typical <= bh <= highest * typical:
            continue
        if not 0.03 <= ink[y0:y1, x0:x1].mean() <= 0.6:
            continue
        boxes.append((x0, y0, x1, y1))  # split_lines has already padded them
    boxes.sort(key=lambda b: (b[1], -b[2]))
    return boxes


# ----------------------------------------------------------------------------- book photos

def _smooth(v: np.ndarray, sigma: float) -> np.ndarray:
    k = max(3, int(sigma * 6) | 1)
    return cv2.GaussianBlur(v.astype(np.float32).reshape(1, -1), (k, 1), sigma).ravel()


def _peaks(v: np.ndarray, min_dist: int, floor: float) -> np.ndarray:
    """Local maxima above `floor`, at least `min_dist` apart (highest first wins)."""
    cand = np.flatnonzero((v[1:-1] >= v[:-2]) & (v[1:-1] > v[2:]) & (v[1:-1] > floor)) + 1
    taken: list[int] = []
    for i in cand[np.argsort(-v[cand])]:
        if all(abs(i - j) >= min_dist for j in taken):
            taken.append(int(i))
    return np.array(sorted(taken), dtype=int)


def _rotate(img: np.ndarray, angle: float, border: int) -> np.ndarray:
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=border)


def _skew(ink: np.ndarray) -> float:
    """Angle (degrees) that makes text rows sharpest: max variance of the row profile."""
    small = cv2.resize(ink.astype(np.uint8) * 255, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    best, best_a = -1.0, 0.0
    for a in np.arange(-6, 6.01, 0.25):
        v = _rotate(small, a, 0).sum(1, dtype=np.float64)
        s = float(np.var(np.diff(v)))
        if s > best:
            best, best_a = s, float(a)
    return best_a


def _columns(ink: np.ndarray, lh: float) -> list[tuple[int, int]]:
    """Column x-ranges. First split at empty vertical bands (page edges, wide gutters), then at clear
    valleys of the ink profile: on a slightly curved photo a narrow column gap still catches some ink,
    so it shows as a dip (under 45% of the column's ink level) rather than an empty band."""
    prof = _smooth(ink.sum(0), lh / 2)
    if prof.max() <= 0:
        return []
    on = prof > 0.02 * prof.max()
    segs, i, w = [], 0, len(prof)
    while i < w:
        if on[i]:
            j = i
            while j < w and (on[j] or (j + int(0.5 * lh) < w and on[j:j + int(0.5 * lh) + 1].any())):
                j += 1
            segs.append((i, j))
            i = j
        else:
            i += 1
    wide = prof
    out = []
    while segs:
        a, b = segs.pop()
        if b - a < 8 * lh:
            continue
        lo, hi = a + int(8 * lh), b - int(8 * lh)
        level = float(np.median(wide[a:b]))
        if hi > lo:
            k = lo + int(np.argmin(wide[lo:hi]))
            left, right = wide[a:k].mean(), wide[k:b].mean()
            if wide[k] < 0.45 * level and min(left, right) > 2 * wide[k]:
                segs += [(a, k), (k, b)]
                continue
        out.append((a, b))
    return sorted(out)


def _tracks(ink: np.ndarray, lh: float, min_points: int = 3):
    """Text-line centre curves in a column: list of (poly coeffs, x_start, x_end), plus line spacing."""
    h, w = ink.shape
    prof = _smooth(ink.sum(1), lh / 3)
    prof = prof - prof.mean()
    ac = np.correlate(prof, prof, "full")[h - 1:]
    lo, hi = int(1.3 * lh), min(int(6 * lh), h - 1)
    if hi <= lo + 2:
        return [], 0.0
    spacing = float(lo + np.argmax(ac[lo:hi]))
    sw = max(int(4 * lh), 24)
    centres, peaks = [], []
    for x in range(0, max(1, w - sw // 2), sw // 2):
        sl = ink[:, x:x + sw].sum(1)
        if sl.sum() < sw * lh * 0.3:
            centres.append(x + sw / 2), peaks.append(np.array([], int))
            continue
        v = _smooth(sl, spacing / 6)
        centres.append(x + sw / 2)
        peaks.append(_peaks(v, int(0.6 * spacing), 0.2 * np.percentile(v, 95)))
    # Greedy linking, left to right. Each track: list of (x, y).
    tracks: list[list[tuple[float, float]]] = []
    open_: list[list[tuple[float, float]]] = []
    for cx, pk in zip(centres, peaks):
        used, nxt = set(), []
        for t in open_:
            if len(t) >= 2:
                (xa, ya), (xb, yb) = t[-2], t[-1]
                pred = yb + (yb - ya) / max(xb - xa, 1) * (cx - xb)
            else:
                pred = t[-1][1]
            if len(pk):
                d = np.abs(pk - pred)
                d[list(used)] = 1e9
                k = int(np.argmin(d))
                if d[k] < 0.35 * spacing:
                    used.add(k)
                    t.append((cx, float(pk[k])))
                    nxt.append(t)
                    continue
            tracks.append(t)  # track ends
        for k, y in enumerate(pk):
            if k not in used:
                nxt.append([(cx, float(y))])
        open_ = nxt
    tracks += open_
    out = []
    for t in tracks:
        if len(t) < min_points:
            continue
        x = np.array([p[0] for p in t]); y = np.array([p[1] for p in t])
        deg = 2 if len(t) >= 6 else 1 if len(t) >= 3 else 0
        out.append((np.polyfit(x, y, deg), float(x.min() - sw / 2), float(x.max() + sw / 2)))
    return out, spacing


def book_line_images(gray: np.ndarray, everything: bool = False) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """Straightened line images of a book photo: [(image, (x0, y0, x1, y1) in deskewed page coords)].

    Deskew the page (angle with the sharpest row profile), split columns at empty bands or clear ink
    valleys, follow each text line's centre across its column (row-profile peaks in narrow slices,
    linked left to right, fitted with a quadratic), give every ink component to its nearest line,
    and cut the line out along its curve with the other lines' ink blanked. `everything` also keeps short lines.
    """
    h, w = gray.shape
    k = max(15, (min(h, w) // 25) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    flat = cv2.divide(gray, bg, scale=255)
    ink, lh = clean_ink(gray)
    if lh is None:
        return []
    angle = _skew(ink)
    ink = _rotate(ink.astype(np.uint8), angle, 0) > 0
    flat = _rotate(flat, angle, 255)
    out = []
    for cx0, cx1 in _columns(ink, lh):
        col = ink[:, cx0:cx1]
        tracks, spacing = _tracks(col, lh, 2 if everything else 3)
        if not tracks:
            continue
        n, lab, stats, cents = cv2.connectedComponentsWithStats(col.astype(np.uint8), connectivity=8)
        # Assign every component to the nearest line curve (by its centre).
        owner = np.full(n, -1)
        for c in range(1, n):
            cx, cy = cents[c]
            best, bd = -1, 0.55 * spacing
            for ti, (p, xa, xb) in enumerate(tracks):
                if not xa - lh <= cx <= xb + lh:
                    continue
                d = abs(cy - np.polyval(p, cx))
                if d < bd:
                    best, bd = ti, d
            owner[c] = best
        for ti, (p, xa, xb) in enumerate(tracks):
            members = np.flatnonzero(owner == ti)
            if len(members) == 0:
                continue
            mask = np.isin(lab, members)
            ys, xs = np.nonzero(mask)
            xa, xb = int(xs.min()), int(xs.max()) + 1
            if xb - xa < (1.5 if everything else 5) * lh:
                continue
            dy = ys - np.polyval(p, xs)
            top = int(np.floor(np.percentile(dy, 0.5))) - int(0.2 * lh)
            bot = int(np.ceil(np.percentile(dy, 99.5))) + int(0.2 * lh)
            if not 0.8 * lh <= bot - top <= 2.2 * spacing:
                continue
            mask = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            src = np.where(mask, flat[:, cx0:cx1], 255).astype(np.uint8)
            pad = int(0.3 * lh)
            xr = np.arange(max(0, xa - pad), min(col.shape[1], xb + pad), dtype=np.float32)
            yc = np.polyval(p, xr).astype(np.float32)
            rr = np.arange(top, bot, dtype=np.float32)
            map_x = np.broadcast_to(xr, (len(rr), len(xr))).astype(np.float32)
            map_y = (yc[None, :] + rr[:, None]).astype(np.float32)
            img = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderValue=255)
            yb = np.polyval(p, [xa, xb])
            out.append((img, (cx0 + xa, int(min(yb) + top), cx0 + xb, int(max(yb) + bot))))
    out.sort(key=lambda t: (t[1][1], -t[1][2]))
    return out
