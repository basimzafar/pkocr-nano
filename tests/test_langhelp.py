"""The language helper: counting, and choosing between close readings."""

import shutil

import numpy as np
import pytest

from pkocr.codec import Codec
from pkocr.langhelp import LanguageHelper, build

pytestmark = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
OFF = {"letters": 0.0, "words": 0.0, "per_letter": 0.0, "per_word": 0.0}


@pytest.fixture(scope="module")
def helper(tmp_path_factory):
    d = tmp_path_factory.mktemp("lang")
    codec = Codec(list(" abcdehrtw"))
    sp = codec.index[" "]
    line = bytes([sp, *codec.encode("the bread the water the cat"), sp, 0])
    (d / "t.text").write_bytes(line * 50)
    build(d / "t.text", d / "t.bin")
    return LanguageHelper(d / "t.bin", codec)


def frames(codec, steps):
    """steps: one {character or "" for blank: probability} per frame."""
    p = np.full((len(steps), codec.num_classes), 1e-7)
    for t, s in enumerate(steps):
        for ch, v in s.items():
            p[t, codec.index[ch] if ch else 0] = v
    return np.log(p / p.sum(1, keepdims=True)).astype(np.float32)


def test_likely_text_scores_higher(helper):
    assert helper.text_score("the cat") > helper.text_score("eht tca")


def test_without_weights_it_reads_what_the_model_sees(helper):
    lp = frames(helper.codec, [{"b": 1}, {"": 1}, {"b": 1}, {"b": 1}, {" ": 1}, {"a": 1}])
    assert helper.decode([lp], **OFF) == ["bb a"]  # repeats merge unless a blank separates them


def test_all_ways_to_write_a_reading_count_together(helper):
    # "a" (aa, a-, -a) = 0.64 beats the single best path, blank-blank = 0.36
    lp = frames(helper.codec, [{"": 0.6, "a": 0.4}, {"": 0.6, "a": 0.4}])
    assert helper.decode([lp], **OFF) == ["a"]


def test_close_call_goes_to_the_real_word_but_clear_letters_stay(helper):
    def word(c, e):
        return frames(helper.codec, [{"t": 1}, {"h": 1}, {"e": e, "c": c}, {" ": 1}, {"c": 1}, {"a": 1}, {"t": 1}])
    on = {"letters": 0.5, "words": 0.3}
    assert helper.decode([word(0.55, 0.45)], **OFF) == ["thc cat"]
    assert helper.decode([word(0.55, 0.45), word(1.0, 1e-9)], **on) == ["the cat", "thc cat"]


def test_missing_file_is_reported(helper, tmp_path):
    with pytest.raises(ValueError):
        LanguageHelper(tmp_path / "none.bin", helper.codec)


def test_full_stops_stay_as_the_model_saw_them():
    from pkocr.langhelp import keep_stops
    assert keep_stops("ab، cd", "ab۔ cd") == "ab۔ cd"
    assert keep_stops("ab۔ cd", "ab، cd") == "ab، cd"
    assert keep_stops("abc، de، f", "abx۔ de، f") == "abc۔ de، f"  # letters stay the helper's
    assert keep_stops("ab، cd", "ab cd") == "ab، cd"                # nothing seen there: the helper decides
