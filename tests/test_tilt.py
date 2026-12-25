import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import read_pages  # noqa: E402
from pkocr.tilt import page_tilt, turned  # noqa: E402


def page_of_lines(seed: int = 0) -> np.ndarray:
    """Rows of letter-sized blobs on grey paper."""
    rng, img = np.random.default_rng(seed), np.full((900, 700, 3), 225, np.uint8)
    for y in range(60, 840, 36):
        x = 50
        while x < 630:
            w = int(rng.integers(6, 22))
            img[y - int(rng.integers(8, 15)): y, x: x + w] = 30
            x += w + int(rng.integers(3, 9))
    return img


@pytest.mark.parametrize("angle", [-9.0, -2.0, 0.0, 0.6, 5.0])
def test_tilt_is_found(angle):
    assert page_tilt(turned(page_of_lines(), angle)) == pytest.approx(-angle, abs=0.21)


def test_blank_page_is_left_alone():
    assert page_tilt(np.full((400, 300, 3), 240, np.uint8)) == 0.0


def test_turning_keeps_the_whole_page():
    page = page_of_lines()
    t = turned(page, 7)
    assert t.shape[0] > page.shape[0] and t.shape[1] > page.shape[1]
    assert (t < 128).sum() == pytest.approx((page < 128).sum(), rel=0.03)
    assert abs(int(t[0, 0, 0]) - 225) <= 1  # the new corners look like paper


class Reader:
    """Reads a strip as well as its width says; no helper."""
    helper = None

    def read_with_confidence(self, inks, helper_weights=None):
        return [("ا" * (im.shape[1] // 10), 0.95) for im in inks]


@pytest.mark.parametrize("good", ["as is", "straightened"])
def test_tilted_page_keeps_the_better_reading(monkeypatch, good):
    page = turned(page_of_lines(), 4)
    seen = []

    def cut(picture, kind):
        seen.append(picture is page)
        wide = 600 if (picture is page) == (good == "as is") else 100
        return [(np.full((48, wide), 200, np.uint8), (0, 0, wide, 48))]

    monkeypatch.setattr(read_pages, "cut", cut)
    _, blocks = read_pages.read_page(Reader(), page, "newspaper")
    assert seen == [True, False]
    assert blocks[0][0][2].shape[1] == 600


def test_straight_page_is_read_once(monkeypatch):
    seen = []
    monkeypatch.setattr(read_pages, "cut", lambda picture, kind: seen.append(kind) or [])
    read_pages.read_page(Reader(), page_of_lines(), "auto")
    assert seen == list(read_pages.TYPES)
