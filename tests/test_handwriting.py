import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkocr.handlines import hand_line_images  # noqa: E402


def notebook_page(tilt: float = 0.01):
    """A ruled sheet on a dark table with blue 'words' above some of the rules."""
    img = np.full((1400, 1000, 3), 60, np.uint8)
    cv2.rectangle(img, (40, 100), (960, 1300), (225, 228, 230), -1)
    rng = np.random.default_rng(0)
    written = []
    for n, y in enumerate(range(200, 1250, 42)):
        cv2.line(img, (45, int(y - 450 * tilt)), (955, int(y + 450 * tilt)), (165, 165, 165), 2)
        if n % 3 != 2:  # every third line is left empty
            for x in range(150, 850, 60):
                yy = int(y + (x - 500) * tilt) - 6
                cv2.ellipse(img, (x, yy - 8), (20, 8), 0, 0, int(rng.integers(200, 340)), (150, 60, 40), 3, cv2.LINE_AA)
            written.append(y)
    return img, written


def test_finds_every_written_line_and_no_empty_one():
    img, written = notebook_page()
    lines = hand_line_images(img)
    assert len(lines) == len(written)
    centres = [(box[1] + box[3]) / 2 for _, box in lines]
    assert centres == sorted(centres)
    assert all(abs(c - y) < 25 for c, y in zip(centres, written))


def test_line_is_cut_to_its_full_width():
    img, _ = notebook_page()
    for strip, (x0, _, x1, _) in hand_line_images(img):
        assert x0 < 135 and x1 > 815
        assert strip.dtype == np.uint8 and strip.shape[1] == x1 - x0


def test_blank_photo_gives_no_lines():
    assert hand_line_images(np.full((800, 600, 3), 220, np.uint8)) == []


def test_drawn_line_label_matches_its_text():
    pytest.importorskip("gi")
    fonts = ROOT / "data/fonts"
    if not (fonts / "NotoNaskhArabic-Regular.ttf").exists():
        pytest.skip("fonts not downloaded")
    from pkocr.synth.handwriting import handwritten_line
    from pkocr.synth.render import setup_fonts
    setup_fonts(fonts)
    text = "وہ گھر گیا 25 بار۔"
    img, visual = handwritten_line(text, ("", ""), np.random.default_rng(3))
    again, _ = handwritten_line(text, ("", ""), np.random.default_rng(3))
    assert visual == "۔راب 25 ایگ رھگ ہو"
    assert img.ndim == 2 and (img < 150).any()
    assert np.array_equal(img, again)


def test_thinning_leaves_a_connected_thin_stroke():
    from pkocr.synth.handwriting import thin
    mask = np.zeros((40, 80), np.uint8)
    cv2.line(mask, (10, 20), (70, 20), 1, 9)
    line = thin(mask)
    assert line.sum(0).max() <= 2
    assert cv2.connectedComponents(line)[0] == 2


def test_drawing_right_after_cutting_does_not_hang(tmp_path):
    """Both stages in one process, as in a fresh run: OpenCV's threads used to block the forked helpers."""
    pytest.importorskip("gi")
    if not (ROOT / "data/corpus/ur.txt").exists() or not (ROOT / "data/fonts/NotoNaskhArabic-Regular.ttf").exists():
        pytest.skip("corpus or fonts missing")
    pages = tmp_path / "pages"
    pages.mkdir()
    for k in range(4):
        cv2.imwrite(str(pages / f"{k}.png"), notebook_page()[0])
    code = ("import sys; from pathlib import Path; sys.path.insert(0, 'scripts'); import train_handwriting as t; "
            f"o = Path({str(tmp_path)!r}); t.cut_pages(o / 'pages', o / 'lines'); t.draw_handwriting(o / 'drawn', 250, 1)")
    subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=True, timeout=120)
    assert len((tmp_path / "drawn/labels.tsv").read_text(encoding="utf-8").splitlines()) > 200
