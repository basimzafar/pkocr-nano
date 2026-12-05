"""Render one text line with Pango (HarfBuzz shaping + full bidi + font fallback).

Pango sees ONLY the fonts in our font directory (an isolated fontconfig setup),
so renders are the same on every machine and no system font sneaks in.

Call setup_fonts() once per process BEFORE anything else in this module.
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_pango = None  # (Pango, PangoCairo, cairo) once set up


class RenderError(Exception):
    """The line can't be rendered faithfully (e.g. a character has no glyph)."""


def setup_fonts(font_dir: Path) -> None:
    """Point fontconfig at font_dir only, then import Pango. Idempotent per process."""
    global _pango
    if _pango is not None:
        return
    font_dir = Path(font_dir).resolve()
    if not any(font_dir.glob("*.[ot]tf")):
        raise FileNotFoundError(f"No .ttf/.otf fonts in {font_dir}; run scripts/download_fonts.py")
    conf_dir = Path(tempfile.mkdtemp(prefix="pkocr-fc-"))
    cache = font_dir / ".fccache"
    cache.mkdir(exist_ok=True)
    (conf_dir / "fonts.conf").write_text(
        '<?xml version="1.0"?><!DOCTYPE fontconfig SYSTEM "fonts.dtd"><fontconfig>'
        f"<dir>{font_dir}</dir><cachedir>{cache}</cachedir></fontconfig>",
        encoding="utf-8",
    )
    os.environ["FONTCONFIG_FILE"] = str(conf_dir / "fonts.conf")

    import cairo
    import gi

    gi.require_version("Pango", "1.0")
    gi.require_version("PangoCairo", "1.0")
    from gi.repository import Pango, PangoCairo

    _pango = (Pango, PangoCairo, cairo)


def available_families() -> set[str]:
    Pango, PangoCairo, _ = _require()
    return {f.get_name() for f in PangoCairo.FontMap.get_default().list_families()}


def _require():
    if _pango is None:
        raise RuntimeError("call pkocr.synth.render.setup_fonts(font_dir) first")
    return _pango


@dataclass(frozen=True)
class Style:
    families: str       # Pango family list, first match per character wins, e.g. "Noto Serif, Noto Nastaliq Urdu"
    size_px: float      # font size in pixels
    weight: int = 400   # 400 regular, 700 bold
    rtl: bool = True    # paragraph (base) direction


def render_line(text: str, style: Style, pad: int = 4) -> np.ndarray:
    """Return a float32 ink-coverage image (0 = paper, 1 = full ink), tightly cropped plus `pad` px."""
    Pango, PangoCairo, cairo = _require()

    probe = cairo.ImageSurface(cairo.FORMAT_A8, 1, 1)
    layout = _layout(cairo.Context(probe), text, style)

    if layout.get_unknown_glyphs_count():
        raise RenderError(f"{layout.get_unknown_glyphs_count()} character(s) have no glyph in {style.families!r}")

    ink, logical = layout.get_pixel_extents()
    if ink.width <= 0 or ink.height <= 0:
        raise RenderError("nothing was drawn")

    # Draw with generous room: Nastaliq ink often goes outside the logical box.
    m = int(style.size_px)
    w, h = logical.width + 2 * m, logical.height + 2 * m
    surface = cairo.ImageSurface(cairo.FORMAT_A8, w, h)
    ctx = cairo.Context(surface)
    layout = _layout(ctx, text, style)
    ctx.move_to(m, m)
    PangoCairo.show_layout(ctx, layout)
    surface.flush()

    stride = surface.get_stride()
    buf = np.frombuffer(surface.get_data(), dtype=np.uint8).reshape(h, stride)[:, :w]
    ys, xs = np.nonzero(buf)
    if len(xs) == 0:
        raise RenderError("nothing was drawn")
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, h)
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, w)
    return buf[y0:y1, x0:x1].astype(np.float32) / 255.0


def visual_order(text: str, style: Style) -> str:
    """The characters of `text` in the left-to-right order Pango actually draws them.

    This is the exact CTC training target for the rendered image. Right-to-left runs
    are reversed and their mirrored characters swapped (an opening bracket in Urdu is
    drawn with the glyph of a closing one).
    """
    Pango, PangoCairo, cairo = _require()
    from bidi.algorithm import MIRRORED

    layout = _layout(cairo.Context(cairo.ImageSurface(cairo.FORMAT_A8, 1, 1)), text, style)
    raw = text.encode("utf-8")
    out = []
    it = layout.get_iter()
    while True:
        run = it.get_run_readonly()
        if run is not None:
            item = run.item
            seg = raw[item.offset: item.offset + item.length].decode("utf-8")
            if item.analysis.level % 2:
                seg = "".join(MIRRORED.get(c, c) for c in seg[::-1])
            out.append(seg)
        if not it.next_run():
            break
    return "".join(out)


def _layout(ctx, text: str, style: Style):
    Pango, PangoCairo, cairo = _require()
    opts = cairo.FontOptions()
    opts.set_antialias(cairo.ANTIALIAS_GRAY)
    opts.set_hint_style(cairo.HINT_STYLE_NONE)
    opts.set_hint_metrics(cairo.HINT_METRICS_OFF)
    PangoCairo.context_set_font_options(PangoCairo.create_context(ctx), opts)

    layout = PangoCairo.create_layout(ctx)
    PangoCairo.context_set_font_options(layout.get_context(), opts)
    # Base direction comes from the line type, not from its first letter:
    # an Urdu newspaper line that starts with "iPhone" is still a right-to-left line.
    layout.set_auto_dir(False)
    layout.get_context().set_base_dir(Pango.Direction.RTL if style.rtl else Pango.Direction.LTR)
    layout.context_changed()
    layout.set_alignment(Pango.Alignment.RIGHT if style.rtl else Pango.Alignment.LEFT)

    desc = Pango.FontDescription.from_string(style.families)
    desc.set_absolute_size(style.size_px * Pango.SCALE)
    desc.set_weight(Pango.Weight(style.weight))
    layout.set_font_description(desc)
    layout.set_single_paragraph_mode(True)
    layout.set_text(text, -1)
    return layout
