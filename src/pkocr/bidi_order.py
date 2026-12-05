"""Logical (reading) order <-> visual (left-to-right on the image) order.

The CTC recogniser reads a line image from left to right, so its training target
is the VISUAL order of the characters. Users need the LOGICAL order. Converting
visual -> logical is not a simple re-run of the bidi algorithm: that gets about
15% of mixed Urdu/English lines wrong around numbers and dates. `to_logical`
therefore tries candidate logical strings and keeps one that maps back to the
exact visual string (see tests/test_bidi_order.py).

Mirrored characters such as brackets are swapped in visual order, because an
opening bracket in right-to-left text is drawn with the glyph of a closing one.
"""

from __future__ import annotations

from bidi import algorithm as _uba

BASE = {True: "R", False: "L"}


def levels(text: str, rtl: bool) -> list[int]:
    """Unicode bidi embedding level of each character (even = LTR, odd = RTL)."""
    if not text:
        return []
    st = _uba.get_empty_storage()
    st["base_level"] = _uba.PARAGRAPH_LEVELS[BASE[rtl]]
    st["base_dir"] = BASE[rtl]
    _uba.get_embedding_levels(text, st)
    _uba.explicit_embed_and_overrides(st)
    _uba.resolve_weak_types(st)
    _uba.resolve_neutral_types(st, False)
    _uba.resolve_implicit_levels(st, False)
    return [c["level"] for c in st["chars"]]


def _mirror(ch: str) -> str:
    return _uba.MIRRORED.get(ch, ch)


def reorder(text: str, lv: list[int]) -> tuple[str, list[int]]:
    """Apply rule L2 (reverse runs from the highest level down) and mirroring.

    Returns the visual string and, for each visual position, the logical index.
    """
    order = list(range(len(text)))
    if lv:
        lowest_odd = min(lv) | 1
        for level in range(max(lv), lowest_odd - 1, -1):
            i = 0
            while i < len(order):
                if lv[order[i]] >= level:
                    j = i
                    while j < len(order) and lv[order[j]] >= level:
                        j += 1
                    order[i:j] = order[i:j][::-1]
                    i = j
                else:
                    i += 1
    vis = "".join(_mirror(text[k]) if lv[k] % 2 else text[k] for k in order)
    return vis, order


def to_visual(text: str, rtl: bool) -> str:
    return reorder(text, levels(text, rtl))[0]


def _candidates(visual: str, rtl: bool):
    # 1) Re-running the bidi algorithm on the visual string (right for most lines).
    yield to_visual(visual, rtl)
    if not rtl:
        return
    # 2) Read right-to-left, then put back each left-to-right run. The runs are found
    #    with levels computed on the reversed string, whose character types are the
    #    same as the logical string's except inside those runs.
    rev = "".join(_mirror(c) for c in visual[::-1])
    lv = levels(rev, rtl)
    out, i = [], 0
    while i < len(rev):
        j = i
        while j < len(rev) and (lv[j] % 2 == 0) == (lv[i] % 2 == 0):
            j += 1
        seg = rev[i:j]
        out.append("".join(_mirror(c) for c in seg[::-1]) if lv[i] % 2 == 0 else seg)
        i = j
    yield "".join(out)


def to_logical(visual: str, rtl: bool) -> str:
    """Best logical string for a visual string. Exact whenever a candidate round-trips."""
    first = None
    for cand in _candidates(visual, rtl):
        if first is None:
            first = cand
        if to_visual(cand, rtl) == visual:
            return cand
    return first
