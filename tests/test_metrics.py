import pytest

from pkocr.metrics import edit_distance, score
from pkocr.textnorm import normalize


def test_edit_distance():
    assert edit_distance("kitten", "sitting") == 3
    assert edit_distance("", "abc") == 3
    assert edit_distance("abc", "abc") == 0
    assert edit_distance(["a", "b"], ["b"]) == 1


def test_perfect_prediction():
    c = score([("\u0645\u06CC\u06BA \u0646\u06D2 \u06A9\u062A\u0627\u0628 \u067E\u0691\u06BE\u06CC", "\u0645\u06CC\u06BA \u0646\u06D2 \u06A9\u062A\u0627\u0628 \u067E\u0691\u06BE\u06CC")])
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
    ref = "\u06A9\u06CC\u0627 \u06C1\u06D2"          # \u06A9\u06CC\u0627 \u06C1\u06D2 (Urdu code points)
    hyp = "\u0643\u064A\u0627 \u0647\u06D2"          # same look, Arabic code points
    assert normalize(ref) == normalize(hyp)
    assert score([(ref, hyp)]).cer == 0


def test_invisible_marks_and_whitespace_ignored():
    assert normalize("  iPhone\u200F  15\u0640 ") == "iPhone 15"


def test_nfc():
    # alef + combining madda vs precomposed alef-madda
    assert normalize("\u0627\u0653") == "\u0622"


def test_arabic_digits_fold_to_urdu_digits():
    assert normalize("\u0662\u0660\u0662\u0666") == "\u06F2\u06F0\u06F2\u06F6"  # \u0662\u0660\u0662\u0666 -> \u06F2\u06F0\u06F2\u06F6


def test_composed_urdu_forms():
    # heh goal + hamza above composes to U+06C2; Persian U+06C0 folds to the same
    assert normalize("\u06C1\u0654") == "\u06C2"
    assert normalize("\u06C0") == "\u06C2"
