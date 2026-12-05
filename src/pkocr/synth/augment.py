"""Make clean renders look like real scanned or photographed book and newspaper lines.

Input: float32 ink coverage (0 paper .. 1 ink). Output: uint8 grayscale image
(0 black .. 255 white). Every step takes the numpy Generator `rng` so a sample
is fully determined by its seed.
"""

from __future__ import annotations

import cv2
import numpy as np


def _p(rng: np.random.Generator, prob: float) -> bool:
    return rng.random() < prob


def _ink_weight(ink: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    """Thicker (ink bleed, newsprint) or thinner (light print) strokes."""
    if _p(rng, cfg.get("ink_weight_p", 0.3)):
        k = int(rng.integers(2, 4))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        ink = cv2.dilate(ink, kernel) if rng.random() < 0.6 else cv2.erode(ink, kernel)
    return ink


def _neighbour_lines(ink: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    """Real line crops often include the tails of the lines above and below."""
    if not _p(rng, cfg.get("neighbour_lines_p", 0.3)):
        return ink
    h, w = ink.shape
    out = np.pad(ink, ((h // 3, h // 3), (0, 0)))
    for top in (True, False):
        if rng.random() < 0.6:
            visible = int(h * rng.uniform(0.1, 0.3))
            src = np.roll(ink, int(rng.integers(-w // 4, w // 4 + 1)), axis=1)
            if top:
                out[: h // 3][-visible:] = np.maximum(out[: h // 3][-visible:], src[-visible:])
            else:
                out[-(h // 3):][:visible] = np.maximum(out[-(h // 3):][:visible], src[:visible])
    # keep only part of the added margin so the line is not always centred
    y0 = int(rng.integers(0, h // 3 + 1))
    y1 = out.shape[0] - int(rng.integers(0, h // 3 + 1))
    return out[y0:y1]


def _geometry(ink: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    h, w = ink.shape
    pad = max(2, h // 8)
    ink = np.pad(ink, pad)
    h, w = ink.shape
    if _p(rng, cfg.get("rotate_p", 0.5)):
        angle = rng.uniform(-cfg.get("rotate_max_deg", 3.0), cfg.get("rotate_max_deg", 3.0))
        m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        cos, sin = abs(m[0, 0]), abs(m[0, 1])
        nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
        m[0, 2] += nw / 2 - w / 2
        m[1, 2] += nh / 2 - h / 2
        ink = cv2.warpAffine(ink, m, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
        h, w = ink.shape
    if _p(rng, cfg.get("perspective_p", 0.3)):
        d = cfg.get("perspective_max", 0.04)
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        jitter = rng.uniform(-d, d, size=(4, 2)) * np.float32([w * 0.25, h])
        m = cv2.getPerspectiveTransform(src, (src + jitter).astype(np.float32))
        ink = cv2.warpPerspective(ink, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)
    if _p(rng, cfg.get("stretch_p", 0.3)):
        sx = rng.uniform(0.85, 1.15)
        ink = cv2.resize(ink, (max(1, int(w * sx)), h), interpolation=cv2.INTER_LINEAR)
    return ink


def _paper(shape: tuple[int, int], rng: np.random.Generator, cfg: dict) -> np.ndarray:
    """Paper brightness with low-frequency stains/unevenness."""
    h, w = shape
    if rng.random() < cfg.get("newsprint_p", 0.4):
        base = rng.uniform(170, 225)       # greyish newsprint
    else:
        base = rng.uniform(215, 255)       # book paper
    paper = np.full(shape, base, np.float32)
    if _p(rng, cfg.get("paper_texture_p", 0.7)):
        small = rng.normal(0, 1, size=(max(2, h // 16), max(2, w // 16))).astype(np.float32)
        blotch = cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
        paper += blotch * rng.uniform(2, 12)
        paper += rng.normal(0, rng.uniform(0.5, 4), size=shape).astype(np.float32)  # fibre grain
    if _p(rng, cfg.get("gradient_p", 0.3)):  # uneven lighting (phone photos, page curl)
        gx = np.linspace(-1, 1, w, dtype=np.float32)[None, :] * rng.uniform(-25, 25)
        gy = np.linspace(-1, 1, h, dtype=np.float32)[:, None] * rng.uniform(-15, 15)
        paper += gx + gy
    return paper


def _show_through(ink: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    """Faint mirrored print from the other side of thin paper (common in newspapers)."""
    if not _p(rng, cfg.get("show_through_p", 0.15)):
        return np.zeros_like(ink)
    ghost = np.roll(ink[:, ::-1], int(rng.integers(0, ink.shape[1])), axis=1)
    return cv2.GaussianBlur(ghost, (0, 0), rng.uniform(0.8, 2.0)) * rng.uniform(0.05, 0.2)


def augment(ink: np.ndarray, rng: np.random.Generator, cfg: dict) -> np.ndarray:
    ink = _ink_weight(ink, rng, cfg)
    ink = _neighbour_lines(ink, rng, cfg)
    ink = _geometry(ink, rng, cfg)

    paper = _paper(ink.shape, rng, cfg)
    ink_tone = rng.uniform(0, cfg.get("ink_max_tone", 70))
    ghost = _show_through(ink, rng, cfg)
    img = paper * (1 - ink) + ink_tone * ink
    img = img * (1 - ghost) + ink_tone * ghost

    if _p(rng, cfg.get("blur_p", 0.4)):
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, cfg.get("blur_max_sigma", 1.5)))
    if _p(rng, cfg.get("motion_blur_p", 0.1)):
        k = int(rng.integers(3, 6))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        img = cv2.filter2D(img, -1, kernel)
    if _p(rng, cfg.get("low_res_p", 0.3)):  # low-DPI scan / zoomed photo
        h, w = img.shape
        f = rng.uniform(0.35, 0.7)
        small = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if _p(rng, cfg.get("noise_p", 0.5)):
        img += rng.normal(0, rng.uniform(2, cfg.get("noise_max_sigma", 12)), size=img.shape).astype(np.float32)
    if _p(rng, cfg.get("salt_pepper_p", 0.1)):
        mask = rng.random(img.shape)
        amount = rng.uniform(0.001, 0.01)
        img[mask < amount / 2] = 0
        img[mask > 1 - amount / 2] = 255
    if _p(rng, cfg.get("contrast_p", 0.4)):
        mean = img.mean()
        img = (img - mean) * rng.uniform(0.6, 1.3) + mean + rng.uniform(-20, 20)

    img = np.clip(img, 0, 255).astype(np.uint8)

    if _p(rng, cfg.get("binarize_p", 0.1)):  # photocopy / bi-level scan look
        # Adaptive, not global (Otsu): with uneven lighting a global threshold turns
        # whole dark regions black and hides the text.
        block = max(3, (img.shape[0] // 2) | 1)
        img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, block, 15)
    if _p(rng, cfg.get("jpeg_p", 0.4)):
        q = int(rng.integers(cfg.get("jpeg_min_quality", 25), 95))
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
        if ok:
            img = cv2.imdecode(enc, cv2.IMREAD_GRAYSCALE)
    return img


def clean(ink: np.ndarray) -> np.ndarray:
    """No augmentation: black text on white (for 'clean' curriculum samples and previews)."""
    return np.clip(255 - ink * 255, 0, 255).astype(np.uint8)
