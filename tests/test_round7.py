import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import train_round7 as r7  # noqa: E402
from pkocr.codec import Codec  # noqa: E402


class FakeReader:
    """Reads every line as the visual text `reading`; without the helper it saw `seen`."""

    def __init__(self, reading: str, seen: str):
        self.codec = Codec(sorted(set(reading)))
        self.reading, self.seen = reading, seen

    def _look(self, inks):
        lp = np.full((2 * len(self.reading) + 1, self.codec.num_classes), np.log(0.01))
        lp[::2, 0] = np.log(0.9)
        lp[np.arange(len(self.reading)) * 2 + 1, self.codec.encode(self.reading)] = np.log(0.9)
        return [(lp, self.seen, [])] * len(inks)

    def word_signs(self, inks, helper_weights=None):
        return [(self.reading, np.arange(len(self.reading.split()))[:, None], [], [])] * len(inks)


def cut(tmp_path, monkeypatch, chance, **kw):
    (tmp_path / "in").mkdir()
    cv2.imwrite(str(tmp_path / "in/a.png"), np.random.default_rng(0).integers(0, 255, (48, 600), np.uint8))
    monkeypatch.setattr(r7.wordmarks, "chances", lambda rows, w: np.array(chance)[rows[:, 0]])
    reader = FakeReader("ابجد دهوز حطيک", "ابجد دهوز حطيج")
    r7.cut_likely(reader, None, [{"image": "a.png"}], tmp_path / "in", tmp_path / "out", "t", **kw)
    return [x.split("\t") for x in (tmp_path / "out/labels.tsv").read_text(encoding="utf-8").splitlines()[1:]]


def test_whole_line_uses_the_line_picture(tmp_path, monkeypatch):
    rows = cut(tmp_path, monkeypatch, [0.95, 0.95, 0.95], repeat_from=0.9)
    assert [r[0] for r in rows] == ["../in/a.png"] * r7.FIXED_TIMES  # its last word was put right by the helper


def test_doubtful_word_is_cut_away(tmp_path, monkeypatch):
    rows = cut(tmp_path, monkeypatch, [0.95, 0.2, 0.95])
    assert [r[4] for r in rows] == ["ابجد", "حطيک"]
    widths = [cv2.imread(str(tmp_path / "out" / r[0])).shape[1] for r in rows]
    assert all(120 < w < 240 for w in widths)
