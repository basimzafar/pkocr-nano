"""The photo effect removes fine detail, keeps the size, and is repeatable for validation."""

import cv2
import numpy as np
import pytest

from pkocr.codec import Codec
from pkocr.data import Line, LineDataset
from pkocr.photo import photo_effect, settings


def line(h, w=400):
    img = np.full((h, w), 240, np.uint8)
    cv2.putText(img, "photo line 12345", (5, int(h * .7)), cv2.FONT_HERSHEY_SIMPLEX, h / 45, 20, max(1, h // 24))
    return img


@pytest.mark.parametrize("h", [18, 40, 48, 150])
def test_keeps_size_and_softens(h):
    img = line(h)
    out = photo_effect(img, np.random.default_rng(1), settings({"fade_p": 0.0}))
    assert out.shape == img.shape and out.dtype == np.uint8
    sharpness = lambda x: (np.diff(x.astype(float)) ** 2).mean()  # noqa: E731
    assert sharpness(out) < sharpness(img)
    assert out.min() < 190  # the text is still there


def test_dataset_fixed_seed_repeats_and_training_varies(tmp_path):
    p = tmp_path / "a_1.png"
    cv2.imwrite(str(p), line(48))
    lines, codec = [Line(p, "12", "12", "english", {})], Codec(list("12"))
    plain = LineDataset(lines, codec)[0][0]
    fixed = LineDataset(lines, codec, photo={"p": 1.0}, photo_seed=0)
    moving = LineDataset(lines, codec, photo={"p": 1.0})
    assert np.array_equal(fixed[0][0], fixed[0][0]) and not np.array_equal(fixed[0][0], plain)
    assert not np.array_equal(moving[0][0], moving[0][0])
    assert fixed[0][0].shape == plain.shape
    assert np.array_equal(LineDataset(lines, codec, photo={"p": 0.0})[0][0], plain)


def test_unknown_setting_is_refused():
    with pytest.raises(ValueError):
        settings({"blurr": 1})


def test_word_check(tmp_path):
    from pkocr.wordcheck import known_share, load_words
    corpus = tmp_path / "ur.txt"
    corpus.write_text("یہ کتاب ہے۔\n" * 30 + "نادر\n", encoding="utf-8")
    vocabulary = load_words(corpus, tmp_path / "words.txt")
    assert vocabulary == {"یہ", "کتاب", "ہے"}
    assert known_share(["یہ کتاپ ہے۔ 12 abc"], vocabulary) == (2, 3)
