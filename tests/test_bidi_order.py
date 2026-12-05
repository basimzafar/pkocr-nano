import pytest

from pkocr.bidi_order import levels, to_logical, to_visual


def ur(*codes):
    return "".join(chr(c) for c in codes)


KITAB = ur(0x06A9, 0x062A, 0x0627, 0x0628)      # "kitab" (book), 4 letters
MEIN = ur(0x0645, 0x06CC, 0x06BA)               # "mein"
URDU_2026 = ur(0x06F2, 0x06F0, 0x06F2, 0x06F6)  # 2026 in Urdu digits


def test_pure_urdu_is_reversed():
    assert to_visual(KITAB, rtl=True) == KITAB[::-1]


def test_english_unchanged():
    assert to_visual("The budget 2026", rtl=False) == "The budget 2026"


def test_english_run_inside_urdu_keeps_its_order():
    text = f"{MEIN} iPhone 15 {KITAB}"
    vis = to_visual(text, rtl=True)
    assert vis == f"{KITAB[::-1]} iPhone 15 {MEIN[::-1]}"


def test_urdu_digits_stay_left_to_right():
    vis = to_visual(f"{KITAB} {URDU_2026}", rtl=True)
    assert vis == f"{URDU_2026} {KITAB[::-1]}"


def test_brackets_are_mirrored_in_rtl():
    vis = to_visual(f"({KITAB})", rtl=True)
    assert vis == f"({KITAB[::-1]})"  # logical "(" is drawn as ")" on the right; read L->R it is "(" again


def test_levels_basic():
    assert set(levels(KITAB, True)) == {1}
    assert set(levels("abc", False)) == {0}


@pytest.mark.parametrize("text, rtl", [
    (f"{MEIN} iPhone 15 {KITAB}", True),
    (f"{KITAB} 2017-08-28 {MEIN}", True),
    (f"{KITAB} 13.3 {MEIN} human rights {KITAB}", True),
    (f"{KITAB} 19{chr(0x066A)} {MEIN}", True),
    ("Prices rose by 15% in 2026.", False),
    (f"{KITAB}", True),
    ("", True),
])
def test_round_trip(text, rtl):
    assert to_logical(to_visual(text, rtl), rtl) == text


def test_some_lines_are_ambiguous():
    # A number next to an English word inside an Urdu line: both orders draw the same
    # image, so no recogniser can tell them apart. to_logical returns one of them.
    a, b = f"{KITAB} 4 rights {MEIN}", f"{KITAB} rights 4 {MEIN}"
    assert to_visual(a, True) == to_visual(b, True)
    assert to_logical(to_visual(a, True), True) in (a, b)
