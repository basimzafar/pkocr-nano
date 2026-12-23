import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from train_round6 import align, stretches  # noqa: E402


def frames(best: list[int], classes: int = 4) -> np.ndarray:
    lp = np.full((len(best), classes), np.log(0.01))
    lp[np.arange(len(best)), best] = np.log(0.97)
    return lp


def test_align_finds_each_letter():
    # a, a, blank, b, blank, b, blank, blank: "abb" needs the blank between the two b's
    assert align(frames([1, 1, 0, 2, 0, 2, 0, 0]), [1, 2, 2]) == [(0, 1), (3, 3), (5, 5)]


def test_align_gives_up_when_it_cannot_fit():
    assert align(frames([1, 2]), [1, 2, 3]) is None
    assert align(frames([1, 2]), []) is None


def test_stretches_keep_runs_of_likely_words():
    visual = "ab cd ef ghij"
    words = [(0, 2), (3, 5), (6, 8), (9, 13)]
    chance = np.array([0.95, 0.99, 0.3, 0.92])
    # the first two words together (4 letters); "ef" is doubtful; "ghij" alone has 4 letters
    assert stretches(chance, words, visual) == [(0, 5, [0, 1]), (9, 13, [3])]


def test_stretches_skip_short_runs():
    assert stretches(np.array([0.99, 0.2]), [(0, 2), (3, 5)], "ab cd") == []
