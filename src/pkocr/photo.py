"""Photo effect: make a sharp line image look like a line cut from a WhatsApp book photo or a
low-resolution newspaper page. Applied while training, so the packed synthetic set stays as it is.

Measured on our practice pages: book lines are about 34-60 px tall and newspaper lines 14-26 px, with
about a fifth of the fine detail of the synthetic and UTRSet-Real lines. The effect shrinks the line to
such a height, blurs it, fades patches of ink, JPEG-compresses it at that size, and scales it back.
The image keeps its size, so widths and batches don't change.
"""

from __future__ import annotations

import cv2
import numpy as np

DEFAULTS = {"p": 0.5, "min_height": 18, "max_height": 46, "blur_max_sigma": 0.8, "fade_p": 0.4, "fade_max": 0.6,
            "jpeg_min_quality": 35, "jpeg_max_quality": 85}


def settings(cfg: dict | None) -> dict:
    unknown = set(cfg or {}) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown photo settings: {sorted(unknown)}")
    return {**DEFAULTS, **(cfg or {})}


def photo_effect(img: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    """uint8 grayscale in, uint8 grayscale of the same size out."""
    h, w = img.shape
    target = rng.uniform(cfg["min_height"], cfg["max_height"])
    # A line that is already small (our own pages) only loses a little more, or it would be unreadable.
    f = target / h if h > 1.5 * cfg["max_height"] or h == 48 else max(target / h, rng.uniform(0.7, 1.0))
    f = min(f, 1.0)
    x = cv2.resize(img, (max(4, round(w * f)), max(4, round(h * f))), interpolation=cv2.INTER_AREA).astype(np.float32)
    x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, cfg["blur_max_sigma"]))
    if rng.random() < cfg["fade_p"]:
        patches = rng.random((2, max(2, x.shape[1] // 25))).astype(np.float32)
        fade = cv2.resize(patches, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)
        paper = float(np.median(x))
        x = x + (paper - x) * fade * rng.uniform(0.2, cfg["fade_max"])
    x = np.clip(x, 0, 255).astype(np.uint8)
    quality = int(rng.integers(cfg["jpeg_min_quality"], cfg["jpeg_max_quality"] + 1))
    ok, enc = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if ok:
        x = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return cv2.resize(x, (w, h), interpolation=cv2.INTER_CUBIC)
