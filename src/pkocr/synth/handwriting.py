"""Synthetic handwritten Urdu lines on ruled notebook paper, with exact labels.

No handwriting and no one else's model is involved: each word is drawn with one of our fonts, thinned to its
centre line, redrawn with a pen of even width, and bent, slanted, sized and placed a little differently every
time. The line then gets the things seen in strips cut by pkocr.handlines: the printed rule, the tails of the
line above, the tops of the line below, show-through and uneven paper.
"""

from __future__ import annotations

import cv2
import numpy as np

from .render import RenderError, Style, _layout, _require, visual_order

STRIP_H = 62           # like a strip cut from a 1080-pixel-wide page photo
RULE_AT = 0.70         # where the rule lies in such a strip
FONTS = [("Noto Naskh Arabic", 0.45), ("Gulzar", 0.2), ("Jameel Noori Nastaleeq", 0.2), ("Noto Nastaliq Urdu", 0.15)]
SCALE = 2              # words are drawn at twice the size, then reduced


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning: the one-pixel centre line of every stroke."""
    img = np.pad(mask.astype(np.uint8), 1)
    for _ in range(60):
        changed = False
        for first in (True, False):
            p2, p4 = np.roll(img, 1, 0), np.roll(img, -1, 1)
            p6, p8 = np.roll(img, -1, 0), np.roll(img, 1, 1)
            p3, p9 = np.roll(p2, -1, 1), np.roll(p2, 1, 1)
            p5, p7 = np.roll(p6, -1, 1), np.roll(p6, 1, 1)
            ring = [p2, p3, p4, p5, p6, p7, p8, p9]
            n = sum(ring)
            turns = sum(((a == 0) & (b == 1)).astype(np.uint8) for a, b in zip(ring, ring[1:] + ring[:1]))
            if first:
                free = (p2 * p4 * p6 == 0) & (p4 * p6 * p8 == 0)
            else:
                free = (p2 * p4 * p8 == 0) & (p2 * p6 * p8 == 0)
            drop = (img == 1) & (n >= 2) & (n <= 6) & (turns == 1) & free
            if drop.any():
                img[drop] = 0
                changed = True
        if not changed:
            break
    return img[1:-1, 1:-1]


def _word(text: str, style: Style) -> tuple[np.ndarray, int]:
    """(ink mask cropped left and right, baseline row)."""
    Pango, PangoCairo, cairo = _require()
    layout = _layout(cairo.Context(cairo.ImageSurface(cairo.FORMAT_A8, 1, 1)), text, style)
    if layout.get_unknown_glyphs_count():
        raise RenderError(text)
    _, logical = layout.get_pixel_extents()
    m = int(style.size_px)
    w, h = logical.width + 2 * m, logical.height + 2 * m
    surface = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    ctx = cairo.Context(surface)
    layout = _layout(ctx, text, style)
    ctx.move_to(m, m)
    PangoCairo.show_layout(ctx, layout)
    surface.flush()
    buf = np.frombuffer(surface.get_data(), np.uint8).reshape(h, surface.get_stride())[:, :w]
    cols = np.flatnonzero(buf.max(0) > 100)
    if len(cols) == 0:
        raise RenderError(text)
    x0, x1 = max(cols[0] - 12, 0), min(cols[-1] + 13, w)
    return buf[:, x0:x1] > 100, m + layout.get_baseline() // Pango.SCALE


def _smooth_noise(rng, shape, cell: float) -> np.ndarray:
    h, w = shape
    small = rng.normal(size=(max(2, int(h / cell) + 2), max(2, int(w / cell) + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def _pen_word(text: str, style: Style, pen: float, hand: dict, rng) -> tuple[np.ndarray, int]:
    """One handwritten word at SCALE: (ink 0..1, baseline row)."""
    mask, base = _word(text, style)
    line = thin(mask) if hand["thin"] else cv2.erode(mask.astype(np.uint8), np.ones((2, 2), np.uint8))
    h, w = line.shape
    # The pen: a smooth stroke around the centre line.
    if hand["thin"]:
        dist = cv2.distanceTransform(1 - line, cv2.DIST_L2, 5)
        width = pen * SCALE / 2 * (1 + 0.18 * _smooth_noise(rng, (h, w), 25))
        ink = np.clip(width - dist + 0.5, 0, 1)
    else:
        ink = line.astype(np.float32)
    # The hand: slant, size, stretch, tilt, and strokes that wander.
    sx, sy = hand["stretch"] * rng.uniform(0.92, 1.08), rng.uniform(0.9, 1.1)
    shear, tilt = hand["slant"] + rng.normal(0, 0.04), rng.normal(0, 0.025)
    out_w = int(w * sx + abs(shear) * h) + 8
    ys, xs = np.mgrid[0:h, 0:out_w].astype(np.float32)
    dy = (ys - base) / sy
    dx = (xs - out_w / 2 + shear * (ys - base)) / sx
    map_x = dx + w / 2 + hand["wobble"] * _smooth_noise(rng, (h, out_w), 16)
    map_y = base + dy + tilt * dx + hand["wobble"] * _smooth_noise(rng, (h, out_w), 16)
    ink = cv2.remap(ink.astype(np.float32), map_x.astype(np.float32), map_y.astype(np.float32), cv2.INTER_LINEAR)
    cols = np.flatnonzero(ink.max(0) > 0.3)
    if len(cols) == 0:
        raise RenderError(text)
    return ink[:, cols[0]: cols[-1] + 1], base


def _hand(rng) -> dict:
    """One writer's habits, fixed for a line."""
    names, p = zip(*FONTS)
    font = str(rng.choice(names, p=np.array(p) / sum(p)))
    size = {"Noto Naskh Arabic": 29, "Gulzar": 25, "Jameel Noori Nastaleeq": 31, "Noto Nastaliq Urdu": 21}[font]
    return {"font": font, "size": size * rng.uniform(0.8, 1.2) * SCALE, "pen": rng.uniform(1.3, 2.8), "thin": rng.random() < 0.93,
            "stretch": rng.uniform(0.85, 1.3), "slant": rng.normal(0, 0.13), "wobble": rng.uniform(0.5, 2.2),
            "gap": rng.uniform(3, 11), "lift": rng.uniform(-2, 7), "bounce": rng.uniform(0.3, 2.0)}


def _draw(words: list[str], hand: dict, rng) -> tuple[np.ndarray, int]:
    """Words right to left on one baseline: (ink at normal size, baseline row)."""
    style = Style(f"{hand['font']}, Noto Naskh Arabic, Noto Serif", hand["size"], 400, True)
    parts = [_pen_word(w, style, hand["pen"], hand, rng) for w in words]
    above = max(b for _, b in parts) + 8 * SCALE
    below = max(i.shape[0] - b for i, b in parts) + 8 * SCALE
    gaps = [max(1.0, hand["gap"] * rng.uniform(0.5, 1.7)) * SCALE for _ in parts]
    total = int(sum(i.shape[1] for i, _ in parts) + sum(gaps)) + 4
    canvas = np.zeros((above + below, total), np.float32)
    x = float(total)
    for (ink, b), gap in zip(parts, gaps):
        x -= ink.shape[1]
        y = above - b + int(round(np.clip(rng.normal(0, hand["bounce"]), -4, 4) * SCALE))
        x0 = max(int(x), 0)
        view = canvas[y: y + ink.shape[0], x0: x0 + ink.shape[1]]
        np.maximum(view, ink[: view.shape[0], : view.shape[1]], out=view)
        x -= gap
    x0 = max(int(x), 0)
    canvas = canvas[:, x0:]
    small = cv2.resize(canvas, (max(1, canvas.shape[1] // SCALE), canvas.shape[0] // SCALE), interpolation=cv2.INTER_AREA)
    return small, above // SCALE


def _paste(dst: np.ndarray, ink: np.ndarray, x: int, y: int) -> None:
    h, w = dst.shape
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + ink.shape[1], w), min(y + ink.shape[0], h)
    if x1 > x0 and y1 > y0:
        view = dst[y0:y1, x0:x1]
        np.maximum(view, ink[y0 - y: y1 - y, x0 - x: x1 - x], out=view)


def handwritten_line(text: str, neighbours: tuple[str, str], rng: np.random.Generator) -> tuple[np.ndarray, str]:
    """(uint8 strip, visual-order label). `neighbours`: text for the lines above and below."""
    hand = _hand(rng)
    words = text.split()
    ink, base = _draw(words, hand, rng)
    left, right = int(rng.integers(2, 14)), int(rng.integers(2, 14))
    w = ink.shape[1] + left + right
    page = np.zeros((STRIP_H, w), np.float32)
    rule = STRIP_H * RULE_AT + rng.normal(0, 1.2)
    baseline = int(round(rule - hand["lift"]))
    _paste(page, ink, left, baseline - base)
    spacing = STRIP_H / 1.42
    for other, offset in zip(neighbours, (-spacing, spacing)):
        if other and rng.random() < 0.85:
            near, b = _draw(other.split(), hand, rng)
            _paste(page, near, w - near.shape[1] - int(rng.integers(-40, 60)), int(round(baseline + offset)) - b)
    if rng.random() < 0.06:  # a word crossed out: scribble over blank space at the line's left end
        extra = int(rng.integers(25, 60))
        page = np.pad(page, ((0, 0), (extra, 0)))
        w += extra
        t = np.linspace(0, rng.uniform(5, 12) * np.pi, 150)
        pts = np.stack([6 + (extra - 12) * t / t[-1], baseline - 8 + 7 * np.sin(t)], 1).astype(np.int32)
        blot = np.zeros_like(page)
        cv2.polylines(blot, [pts], False, 1.0, int(rng.integers(1, 4)), cv2.LINE_AA)
        np.maximum(page, blot, out=page)

    pen_dark = rng.uniform(130, 235) * (1 + 0.12 * _smooth_noise(rng, page.shape, 40))
    img = 255.0 - 7 * np.abs(_smooth_noise(rng, page.shape, 30)) * rng.uniform(0, 1.6)
    if rng.random() < 0.93:  # printed rules
        xs = np.arange(w)
        for at in (rule, rule - spacing, rule + spacing):
            ys = at + 0.8 * _smooth_noise(rng, (1, w), 250)[0] + rng.normal(0, 0.004) * (xs - w / 2)
            d = np.abs(np.arange(STRIP_H)[:, None] - ys[None])
            img -= np.clip(rng.uniform(0.7, 1.4) - d + 0.4, 0, 1) * rng.uniform(40, 150)
    if rng.random() < 0.4:  # writing on the other side of the sheet
        img -= np.roll(cv2.GaussianBlur(page, (0, 0), 1.5)[:, ::-1], int(rng.integers(-15, 15)), 0) * rng.uniform(10, 45)
    img = np.minimum(img, 255 - page * pen_dark + 8)
    img = cv2.GaussianBlur(img.astype(np.float32), (0, 0), rng.uniform(0.35, 0.95))
    img = np.clip(img + rng.normal(0, rng.uniform(0.5, 5), img.shape), 0, 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(45, 92))])
    img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE) if ok else img
    style = Style("Noto Naskh Arabic, Noto Serif", 30, 400, True)
    return img, " ".join(visual_order(word, style) for word in reversed(words))


def dialogue_text(sentence: str, rng: np.random.Generator, max_chars: int = 78) -> str:
    """A run of words from a sentence, punctuated the way stories are: speech marks, dots, ! and ?"""
    words = [w for w in sentence.split() if not any("a" <= c.lower() <= "z" or c in "{}[]|=<>_\\#*~^`" for c in w)]
    if not words:
        return ""
    n = min(len(words), int(rng.integers(1, 10) if rng.random() < 0.3 else rng.integers(8, 20)))
    s = int(rng.integers(0, len(words) - n + 1))
    words = words[s: s + n]
    while len(words) > 1 and len(" ".join(words)) > max_chars:
        words.pop()
    for k in range(len(words)):
        if words[k][-1].isalpha() and rng.random() < 0.07:
            words[k] += str(rng.choice(["...", "۔", "!", "؟", "،"], p=[0.4, 0.25, 0.15, 0.1, 0.1]))
    if words[-1][-1].isalpha() and rng.random() < 0.3:
        words[-1] += str(rng.choice(["۔", "!", "؟", "..."], p=[0.55, 0.2, 0.1, 0.15]))
    if rng.random() < 0.22:
        words[0] = "“" + words[0]
    if rng.random() < 0.22:
        words[-1] += "”"
    return " ".join(words)
