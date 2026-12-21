import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from read_pages import spaced, spaced_words  # noqa: E402
from pkocr.wordmarks import Word  # noqa: E402


def test_space_after_full_stop():
    assert spaced("گیا۔نوری قوت") == "گیا۔ نوری قوت"
    assert spaced("کیا؟وہ") == "کیا؟ وہ"


def test_space_left_alone_where_it_belongs():
    for text in ("گیا۔ نوری", "گیا۔", "آئے گے۔۔ جوزف", 'بولی۔"کیا', "تھا۔)", "Mr.Khan", "ٹھیک۔،"):
        assert spaced(text) == text


def test_marked_word_with_full_stop_inside_becomes_two():
    words = spaced_words([Word("گیا۔نوری", 0.4, "گیا"), Word("قوت", 0.95)])
    assert [w.text for w in words] == ["گیا۔", "نوری", "قوت"]
    assert [w.chance for w in words] == [0.4, 0.4, 0.95]
    assert [w.other for w in words] == ["گیا", None, None]
