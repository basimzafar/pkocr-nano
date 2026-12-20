"""Round 5: wrong typed answers are found, rare letters repeated, and the slant effect keeps the line."""

import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from train_round5 import MOST, times_listed, write_lines, wrong_answer  # noqa: E402

from pkocr.codec import Codec  # noqa: E402
from pkocr.data import Line, LineDataset, read_labels  # noqa: E402
from pkocr.slant import settings, slant_effect  # noqa: E402


def line(h=48, w=400, text="slanted line 12345"):
    img = np.full((h, w), 230, np.uint8)
    cv2.putText(img, text, (5, int(h * .7)), cv2.FONT_HERSHEY_SIMPLEX, h / 45, 20, max(1, h // 24))
    return img


def test_answers_of_another_picture_are_found():
    typed = "مہمان آجائے تو خدا کی برکت خیال کرتے ہیں"
    assert wrong_answer(typed, "اور اس کی تواضع میں کوئی کسر نہیں چھوڑتے۔")
    assert wrong_answer(typed + " " + typed, typed)
    assert not wrong_answer(typed, "مہمان آجاے تو خدا کی برکب خال کرنے ہیں۔")
    assert not wrong_answer("۱۰", "")


def test_lines_with_rare_letters_are_listed_more_often():
    times = times_listed(["کتاب کا نام" * 10] * 500 + ["ژ"] * 20 + ["q"])
    assert times[0] == 1 and times[500] == MOST and times[-1] == 1


def test_written_lines_read_back(tmp_path):
    img = tmp_path / "pics" / "a_1.png"
    img.parent.mkdir()
    cv2.imwrite(str(img), line())
    (tmp_path / "out").mkdir()
    write_lines(tmp_path / "out/x.tsv", [Line(img, "ڑک", "کڑ", "urdu", {"source": "book"})], [2])
    back = read_labels(tmp_path / "out/x.tsv")
    assert [ln.text for ln in back] == ["ڑک"] * 2 and back[0].image.resolve() == img.resolve()
    assert back[0].meta["source"] == "book"


def test_slant_keeps_size_and_most_of_the_ink():
    cfg = settings({"neighbour_p": 0.0})
    for h, w in ((48, 400), (30, 60), (120, 1500)):
        img = line(h, w)
        for seed in range(20):
            out = slant_effect(img, np.random.default_rng(seed), cfg)
            assert out.shape == img.shape and out.dtype == np.uint8
            # at least 0.6 of the size in both directions, and at most a little cut off
            assert (230.0 - out).clip(0).sum() > 0.25 * (230.0 - img).sum()


def test_neighbour_adds_ink_and_dataset_uses_it(tmp_path):
    img, other = line(), line(text="another line above")
    alone = slant_effect(img, np.random.default_rng(3), settings({"neighbour_p": 0.0}), other)
    both = slant_effect(img, np.random.default_rng(3), settings({"neighbour_p": 1.0}), other)
    assert both.astype(int).sum() < alone.astype(int).sum()
    cv2.imwrite(str(tmp_path / "a_1.png"), img)
    lines = [Line(tmp_path / "a_1.png", "12", "12", "english", {})]
    plain = LineDataset(lines, Codec(list("12")))[0][0]
    tilted = LineDataset(lines, Codec(list("12")), slant={"p": 1.0})[0][0]
    assert tilted.shape == plain.shape and not np.array_equal(tilted, plain)
