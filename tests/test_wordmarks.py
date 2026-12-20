"""Marking doubtful words: signs, reading order, and what counts as a wrong word."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from tune_word_marks import right_words  # noqa: E402

from pkocr.bidi_order import to_visual  # noqa: E402
from pkocr.wordmarks import counterparts, in_reading_order, signs, spans, words_of  # noqa: E402


def test_spacing_and_punctuation_are_not_mistakes_but_letters_are():
    assert right_words("ہوگئے ۔ وہ".split(), "ہو گئے۔ وہ".split()) == [True] * 3
    assert right_words("اس کا گھر ہے".split(), "اس کا گر ہے".split()) == [True, True, False, True]
    assert right_words("رکا ہے".split(), "رکھا ہے".split()) == [False, True]
    assert right_words("علامہ اقبال".split(), "علام اقبال".split()) == [False, True]


def test_counterparts_of_each_word():
    best = "the cat sat"
    assert counterparts(best, "the cot sat", spans(best)) == ["the", "cot", "sat"]
    assert counterparts(best, "the c at sat", spans(best)) == ["the", "c at", "sat"]


def test_words_in_reading_order_with_numbers():
    text = "سن 1947 میں iPhone نہیں تھا"
    visual = to_visual(text, rtl=True)
    words = [visual[s:e] for s, e in spans(visual)]
    assert [words[k] for k in in_reading_order(visual, text)] == [to_visual(w, rtl=True) if not w.isascii() else w
                                                                  for w in text.split()]


def test_the_word_the_readings_disagree_on_is_the_doubtful_one():
    visual, other = to_visual("اس کا گر ہے", rtl=True), to_visual("اس کا گھر ہے", rtl=True)
    peaks = [0.99] * len(visual)
    rows, others = signs([(visual, 0.0), (other, -0.1)], [other, visual], visual, peaks, lambda w: 1000)
    words = words_of(visual, rows, others)
    assert [w.text for w in words] == ["اس", "کا", "گر", "ہے"]
    assert int(np.argmin([w.chance for w in words])) == 2
    assert words[2].other == "گھر"
