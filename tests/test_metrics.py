import pytest

from pkocr.metrics import edit_distance, score
from pkocr.textnorm import normalize


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "abc") == 0
    assert edit_distance(["a", "b"], ["b"]) == 1


def test_perfect_prediction():
    c = score([("میں نے کتاب پڑھی", "میں نے کتاب پڑھی")])
    assert c.cer == 0 and c.wer == 0


def test_cer_is_corpus_level():
    # 1 error in 10 chars + 0 errors in 30 chars = 1/40, not the mean of per-line rates
    c = score([("a" * 10, "a" * 9 + "b"), ("b" * 30, "b" * 30)])
    assert c.cer == pytest.approx(1 / 40)


def test_wer():
    c = score([("the quick brown fox", "the quick brown box")])
    assert c.wer == pytest.approx(1 / 4)


def test_arabic_lookalikes_count_as_correct():
    # Arabic yeh/kaf/heh in the prediction vs Urdu forms in the reference
    ref = "کیا ہے"          # کیا ہے (Urdu code points)
    hyp = "كيا هے"          # same look, Arabic code points
    assert normalize(ref) == normalize(hyp)
    assert score([(ref, hyp)]).cer == 0


def test_invisible_marks_and_whitespace_ignored():
    assert normalize("  iPhone‏  15ـ ") == "iPhone 15"


def test_nfc():
    # alef + combining madda vs precomposed alef-madda
    assert normalize("آ") == "آ"
