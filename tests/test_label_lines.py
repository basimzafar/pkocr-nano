"""Tests for scripts/label_lines.py (the parts that don't need a browser)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from pkocr.testset import load_testset

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("label_lines", ROOT / "scripts" / "label_lines.py")
L = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(L)

URDU = "".join(chr(c) for c in (0x0645, 0x06CC, 0x06BA)) + " " + "".join(chr(c) for c in (0x0646, 0x06D2))


def text_page(n_lines, line_h=18, gap=14, width=300, seed=0):
    """White page with n dark text-like bands (irregular 'words', a dot row below each line)."""
    rng = np.random.default_rng(seed)
    pitch = line_h + gap
    img = np.full((gap + n_lines * pitch, width), 255, np.uint8)
    for i in range(n_lines):
        y0 = gap + i * pitch
        x = 10
        while x < width - 30:
            w = int(rng.integers(8, 30))
            top = y0 + int(rng.integers(0, 5))
            img[top:y0 + line_h - 4, x:x + w] = 20
            x += w + int(rng.integers(4, 10))
        for dx in range(15, width - 30, 37):  # dots just below the line
            img[y0 + line_h - 2:y0 + line_h, dx:dx + 2] = 30
    return img, pitch


@pytest.mark.parametrize("n", [1, 3, 5])
def test_split_counts_lines(n):
    img, pitch = text_page(n)
    boxes = L.split_lines(img)
    assert len(boxes) == n
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        line_top, line_bot = 14 + i * pitch, 14 + i * pitch + 18
        assert y0 <= line_top and y1 >= line_bot, "box must contain the whole line incl. dots"
        assert y0 >= line_top - pitch // 2 and y1 <= line_bot + pitch // 2
        assert 0 <= x0 < x1 <= img.shape[1]


def test_split_touching_lines_and_blank():
    img, _ = text_page(4, line_h=22, gap=3)  # dense: almost no white between lines
    assert len(L.split_lines(img)) == 4
    assert L.split_lines(np.full((80, 200), 255, np.uint8)) == []


def test_split_color_input():
    img, _ = text_page(3)
    assert len(L.split_lines(np.dstack([img] * 3))) == 3


@pytest.mark.parametrize("text, script", [
    (URDU, "urdu"),
    ("The budget will be presented", "english"),
    (URDU + " iPhone 15", "mixed"),
    ("۲۰۲۶ " + URDU, "urdu"),
    ("2026", None),
])
def test_detect_script(text, script):
    assert L.detect_script(text) == script


def test_clean_text():
    assert L.clean_text("  a   b  ") == "a b"
    for bad in ("a\tb", "a\nb", "a\rb", "   "):
        with pytest.raises(ValueError):
            L.clean_text(bad)


@pytest.mark.parametrize("name, stem", [
    ("WhatsApp Image 2026-12-06 at 1.25.42 PM (1).jpeg", "whatsapp_image_2026-12-06_at_1_25_42_pm_1"),
    ("dailypakistan_Lahore_2026-11-09_p4.jpg", "dailypakistan_lahore_2026-11-09_p4"),
    ("جنگ p1.png", "p1"),
    ("جنگ.png", "page"),
])
def test_sanitize_stem(name, stem):
    assert L.sanitize_stem(name) == stem


def test_store_save_edit_delete_and_load(tmp_path):
    out = tmp_path / "out"
    store = L.Store(out)
    assert (out / "labels.tsv").read_text(encoding="utf-8") == "image\tscript\tsource\ttext\n"

    page = tmp_path / "My Page.jpg"
    img = np.random.default_rng(1).integers(0, 255, (100, 200, 3), dtype=np.uint8)
    a = store.save(page, img, [10, 20, 110, 40], "  " + URDU + "   x  ", "mixed", "newspaper")
    b = store.save(page, img, [10, 40, 110, 60], "Hello world", "english", "book")
    assert a["image"] == "lines/my_page_l01.png" and b["image"] == "lines/my_page_l02.png"
    assert a["text"] == URDU + " x"

    # original pixels, no resizing
    import cv2
    crop = cv2.imread(str(out / a["image"]), cv2.IMREAD_COLOR)
    assert crop.shape == (20, 100, 3) and np.array_equal(crop, img[20:40, 10:110])

    with pytest.raises(ValueError):
        store.save(page, img, [0, 0, 50, 50], "a\tb", "english", "book")
    with pytest.raises(ValueError):
        store.save(page, img, [0, 0, 50, 50], "ok", "pashto", "book")

    lines = load_testset(out)
    assert [ln.text for ln in lines] == [URDU + " x", "Hello world"]
    assert lines[0].script == "mixed" and lines[1].source == "book"

    store.update(a["image"], text="Fixed  text", script="english", box=[0, 0, 50, 10], image=img)
    assert cv2.imread(str(out / a["image"])).shape == (10, 50, 3)
    recs = [json.loads(x) for x in (out / "boxes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert recs[0]["box"] == [0, 0, 50, 10] and recs[0]["page"] == str(page)
    assert load_testset(out)[0].text == "Fixed text"

    store.delete(a["image"])
    assert not (out / a["image"]).exists()
    assert [ln.image.name for ln in load_testset(out)] == ["my_page_l02.png"]
    assert len((out / "boxes.jsonl").read_text(encoding="utf-8").splitlines()) == 1
    assert not list(out.glob("*.tmp"))

    # numbering continues after a deletion instead of reusing names in boxes/labels
    c = store.save(page, img, [10, 20, 110, 40], "Again", "english", "book")
    assert c["image"] == "lines/my_page_l03.png"


def test_append_to_file_without_trailing_newline(tmp_path):
    p = tmp_path / "labels.tsv"
    p.write_text("image\tscript\tsource\ttext\nlines/a.png\turdu\tbook\tx", encoding="utf-8")
    L.append_label(p, ["lines/b.png", "english", "book", 'say "hi"'])
    assert L.read_labels(p) == [["lines/a.png", "urdu", "book", "x"], ["lines/b.png", "english", "book", 'say "hi"']]
    with pytest.raises(ValueError):
        L.write_labels(p, [["lines/c.png", "urdu", "book", "a\tb"]])
    assert len(L.read_labels(p)) == 2  # failed rewrite left the file untouched


def test_wrong_header_rejected(tmp_path):
    p = tmp_path / "labels.tsv"
    p.write_text("img\ttext\n", encoding="utf-8")
    with pytest.raises(ValueError):
        L.append_label(p, ["lines/a.png", "urdu", "book", "x"])


# --------------------------------------------------------------------------- --split mode: progress and pace

def test_typing_pace_skips_breaks():
    # 4 lines 30 s apart, a 2 h break, then 3 lines 60 s apart
    t = [0, 30, 60, 90, 7290, 7350, 7410]
    active, timed = L.typing_pace(t, break_s=600)
    assert (active, timed) == (90 + 120, 5)


def test_progress_counts_quota_and_estimates_time():
    pages = [{"path": "a.jpg", "source": "book", "quota": 2}, {"path": "b.jpg", "source": "newspaper", "quota": 3}]
    lines = [{"page": "a.jpg", "created": 1000 + 40 * i} for i in range(4)]       # 2 over a's quota
    lines += [{"page": "b.jpg", "created": 1160 + 40 * i} for i in range(2)]
    p = L.progress(lines, pages, now=1400)
    assert (p["done"], p["target"], p["pages_done"]) == (4, 5, 1)
    assert p["by_source"] == {"book": {"done": 2, "target": 2}, "newspaper": {"done": 2, "target": 3}}
    assert p["sec_per_line"] == 40 and p["left_s"] == 40
    assert "4/5 lines" in L.progress_line(p) and "typing left" in L.progress_line(p)
    few = L.progress(lines[:3], pages, now=1400)
    assert few["sec_per_line"] is None and "estimating" in L.progress_line(few)


def _split_setup(tmp_path):
    real = tmp_path / "real"
    for name in ("t1.png", "t2.png", "f1.png"):
        img, _ = text_page(3)
        L.write_png(real / "pages" / name, img)
    (real / "splits.tsv").write_text("file\tsource\tgroup\tsplit\npages/t1.png\tbook\tx\ttest\n"
                                     "pages/t2.png\tnewspaper\tx\ttest\npages/f1.png\tbook\tx\tfinetune\n",
                                     encoding="utf-8")
    return real / "splits.tsv"


def test_split_pages_sources_and_no_mixing(tmp_path):
    splits = _split_setup(tmp_path)
    test = L.read_splits(splits, "test")
    assert [(p.name, s) for p, s in test] == [("t1.png", "book"), ("t2.png", "newspaper")]
    quota = {"book": 2, "newspaper": 3}
    app = L.App([p.resolve() for p, _ in test], tmp_path / "out", "book", {p.resolve(): s for p, s in test}, quota)
    st = app.state()
    assert [(pg["source"], pg["quota"]) for pg in st["pages"]] == [("book", 2), ("newspaper", 3)]
    assert st["progress"]["target"] == 5 and st["progress"]["done"] == 0
    app.store.save(app.pages[0], app.image(0), [0, 0, 100, 20], "abc", "english", "book")
    assert app.report()["done"] == 1
    # The finetune split must not write into a folder that holds test-page lines.
    fin = L.read_splits(splits, "finetune")
    with pytest.raises(SystemExit, match="outside this split"):
        L.App([p.resolve() for p, _ in fin], tmp_path / "out", "book", {p.resolve(): s for p, s in fin}, quota)
