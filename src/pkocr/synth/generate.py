"""Make one synthetic sample. Sample `index` with seed `seed` is always the same image and label."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .augment import augment, clean
from .render import RenderError, Style, available_families, render_line
from .text import TextSampler


@dataclass(frozen=True)
class Sample:
    image: np.ndarray   # uint8 grayscale, height = cfg.output.height
    script: str         # urdu / english / mixed
    font: str           # family name + weight, for error analysis
    text: str           # label, logical (reading) order, normalised


def _pick(options: list[dict], rng: np.random.Generator) -> dict:
    p = np.array([o["p"] for o in options], dtype=np.float64)
    return options[int(rng.choice(len(options), p=p / p.sum()))]


def check_fonts(cfg: dict) -> None:
    have = available_families()
    want = {o["family"] for group in ("urdu", "latin") for o in cfg["fonts"][group]}
    missing = want - have
    if missing:
        raise SystemExit(f"Fonts not found in {cfg['font_dir']}: {sorted(missing)}. "
                         f"Run scripts/download_fonts.py (available: {sorted(have)})")


def make_sample(index: int, cfg: dict, sampler: TextSampler) -> Sample:
    rng = np.random.default_rng([cfg["seed"], index])
    out = cfg["output"]
    for _ in range(20):
        script, text = sampler.sample(rng)
        latin = _pick(cfg["fonts"]["latin"], rng)
        urdu = _pick(cfg["fonts"]["urdu"], rng)
        if script == "english":
            families, font, rtl = latin["family"], latin["family"], False
            weight = int(rng.choice(latin["weights"]))
        elif script == "urdu":
            families, font, rtl = f"{urdu['family']}, {latin['family']}", urdu["family"], True
            weight = int(rng.choice(urdu["weights"]))
        else:  # mixed: Latin font first so English words use it; Urdu letters fall through to the Urdu font
            families, font, rtl = f"{latin['family']}, {urdu['family']}", f"{urdu['family']} + {latin['family']}", True
            weight = int(rng.choice(urdu["weights"]))
        size = float(rng.uniform(*cfg["fonts"]["size_px"]))
        try:
            ink = render_line(text, Style(families, size, weight, rtl))
        except RenderError:
            continue

        if rng.random() < cfg["augment"]["clean_p"]:
            img = clean(np.pad(ink, 4))
        else:
            img = augment(ink, rng, cfg["augment"])

        h, w = img.shape
        new_w = max(1, round(w * out["height"] / h))
        if new_w > out["max_width"]:
            continue
        interp = cv2.INTER_AREA if h > out["height"] else cv2.INTER_CUBIC
        img = cv2.resize(img, (new_w, out["height"]), interpolation=interp)
        return Sample(img, script, f"{font} {weight}", text)
    raise RuntimeError(f"sample {index}: could not render a line in 20 tries")
