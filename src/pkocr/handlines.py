"""Cut the lines out of photographed handwritten notebook pages (ruled paper).

The printed rules are the guide: each rule is followed across the page (it bends with the paper), and
the writing on it is cut out as a straightened strip.
"""

from __future__ import annotations

import cv2
import numpy as np

from .pagelines import _peaks, _smooth


def flatten(bgr: np.ndarray) -> np.ndarray:
    """Even out lighting and paper colour, per colour channel: paper becomes white."""
    out = []
    for c in cv2.split(bgr):
        paper = cv2.medianBlur(cv2.morphologyEx(c, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)), 61)
        out.append(cv2.divide(c, paper, scale=255))
    return cv2.merge(out)


def page_mask(bgr: np.ndarray) -> np.ndarray:
    """The sheet of paper: the largest bright area."""
    g = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (0, 0), 9)
    g = cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    _, m = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    _, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if len(stats) < 2:
        return np.ones(g.shape, bool)
    return cv2.erode((lab == 1 + np.argmax(stats[1:, 4])).astype(np.uint8), np.ones((15, 15), np.uint8)) > 0


def _terms(x: np.ndarray, k: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(x), x, x * x, k, k * x, k * x * x, k * k, k * k * x, k ** 3], axis=1)


class RuleGrid:
    """All ruled lines of a page as one smooth grid: rule number k is at y(x, k). Fitting them together
    means one smudged or overwritten rule can't send its own strip off course."""

    def __init__(self, dark: np.ndarray, page: np.ndarray):
        h, w = dark.shape
        self.h, self.w = h, w
        long = cv2.morphologyEx(((dark > 25) & page).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 25), np.uint8))
        sw = w // 14
        xs = list(range(0, w - sw + 1, sw // 2))
        prof = [_smooth(long[:, x:x + sw].sum(1), 1.5) for x in xs]
        total = np.mean([np.correlate(p - p.mean(), p - p.mean(), "full")[h - 1:] for p in prof], axis=0)
        lo, hi = h // 80, h // 20
        self.spacing = sp = float(lo + np.argmax(total[lo:hi]))
        px, py, pw = [], [], []
        for x, p in zip(xs, prof):
            for y in _peaks(p, int(0.5 * sp), 0.15 * p.max()):
                px.append(x + sw / 2), py.append(float(y)), pw.append(float(p[y]))
        x, y, weight = (np.array(v) for v in (px, py, pw))
        self.ok = len(x) >= 40
        if not self.ok:
            return
        # Start: a straight, evenly spaced grid (offset, slope, spacing) that the peaks agree with best.
        best = -1.0
        for step in np.arange(0.94, 1.061, 0.01) * sp:
            for slope in np.arange(-0.08, 0.0801, 0.004):
                r = (y - slope * (x - w / 2)) / step
                z = (weight * np.exp(2j * np.pi * r)).sum()
                if abs(z) > best:
                    best, start = abs(z), (step, slope, np.angle(z) / (2 * np.pi))
        step, slope, phase = start
        k = np.round((y - slope * (x - w / 2)) / step - phase)
        k0 = np.median(k)
        u = (x - w / 2) / w
        self.k0 = k0
        near = np.abs((y - slope * (x - w / 2)) / step - phase - k) < 0.25
        coef = np.zeros(9)
        coef[[0, 1, 3]] = (k0 + phase) * step, slope * w, step * 10
        # Refine: let the grid bend, reassigning every peak to its nearest rule each round. The freedom
        # grows from the page middle outwards, so far corners are only judged once the grid reaches them.
        for reach, cols in ((0.35, [0, 1, 2, 3, 4]), (0.5, [0, 1, 2, 3, 4, 6]), (0.7, [0, 1, 2, 3, 4, 5, 6, 7]),
                            (1.0, list(range(9))), (1.0, list(range(9))), (1.0, list(range(9)))):
            for _ in range(4):
                kk, res = self._nearest(coef, u, y)
                keep = (np.abs(res) < 0.22 * sp) & (np.abs(y - h / 2) < reach * h / 2 + 2 * sp)
                if keep.sum() < 25:
                    break
                a = _terms(u[keep], kk[keep])[:, cols]
                ww = np.sqrt(weight[keep]) / (1 + (res[keep] / (0.06 * sp)) ** 2)
                ridge = np.eye(len(cols)) * 1e-3
                sol = np.linalg.solve((a * ww[:, None]).T @ (a * ww[:, None]) + ridge, (a * ww[:, None]).T @ (y[keep] * ww))
                coef = np.zeros(9)
                coef[cols] = sol
        self.coef = coef
        _, res = self._nearest(coef, u, y)
        self.fit = float(weight[np.abs(res) < 0.1 * sp].sum() / weight.sum())  # share of rule ink on the grid

    @staticmethod
    def _nearest(coef, u, y):
        ks = np.arange(-60, 61) / 10.0
        grid = (_terms(np.repeat(u, len(ks)), np.tile(ks, len(u))) @ coef).reshape(len(u), len(ks))
        j = np.abs(grid - y[:, None]).argmin(1)
        return ks[j], y - grid[np.arange(len(u)), j]

    def curves(self) -> list[np.ndarray]:
        """y at every x, for every rule that lies inside the image, top to bottom."""
        if not self.ok:
            return []
        u = (np.arange(self.w) - self.w / 2) / self.w
        out, last = [], -1e9
        for k in np.arange(-60, 61) / 10.0:
            y = _terms(u, np.full(self.w, k)) @ self.coef
            mid = y[self.w // 2]
            if 0 < mid < self.h and mid > last + 0.5 * self.spacing:
                out.append(y.astype(np.float32))
                last = mid
        return out


def hand_line_images(bgr: np.ndarray) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    """[(strip, box)], top to bottom: grayscale, evenly lit, straightened along the rule. The rule stays in
    the picture: erasing it also erases the parts of letters that sit on it, so the model learns to ignore it."""
    h, w = bgr.shape[:2]
    page = page_mask(bgr)
    gray = flatten(bgr).min(axis=2)  # the strongest channel for any pen colour
    gray[~page] = 255
    dark = 255 - gray
    grid = RuleGrid(dark, page)
    if not grid.ok:
        return []
    sp = grid.spacing
    ruled = cv2.morphologyEx((dark > 25).astype(np.uint8), cv2.MORPH_OPEN, np.ones((1, 25), np.uint8))
    xs = np.arange(w, dtype=np.float32)
    up, down = int(1.0 * sp), int(0.42 * sp)
    out = []
    for y in grid.curves():
        map_y = y[None] + np.arange(-up, down, dtype=np.float32)[:, None]
        map_x = np.broadcast_to(xs, map_y.shape).astype(np.float32)
        strip = cv2.remap(gray, map_x, map_y, cv2.INTER_LINEAR, borderValue=255)
        rule = cv2.remap(ruled, map_x, map_y, cv2.INTER_NEAREST, borderValue=0)[up - 4: up + 5].any(0)
        if rule.mean() < 0.4:  # no printed rule here: off the page, or the blank top margin
            continue
        ink = strip[int(0.25 * sp): up - 4] < 178  # faint pen counts; writing showing through the paper is ~190+
        ink[:, (strip < 150).mean(0) > 0.8] = False  # page edge or shadow, not a letter
        ink = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        cols = np.flatnonzero(ink.sum(0) >= 2)
        if len(cols) < 1.2 * sp:
            continue
        # Specks far from the writing don't count: keep runs of ink that have enough ink near them.
        near = np.convolve(ink.sum(0), np.ones(int(2 * sp)), "same")
        cols = cols[near[cols] > 0.8 * sp]
        if len(cols) < 1.2 * sp:
            continue
        if ((strip[:, cols[0]: cols[-1] + 1] < 120).mean(1) > 0.8).sum() > 5:  # a dark object, not writing
            continue
        x0, x1 = max(0, int(cols[0]) - 10), min(w, int(cols[-1]) + 11)
        out.append((strip[:, x0:x1], (x0, int(y[x0] - up), x1, int(y[x1 - 1] + down))))
    return out
