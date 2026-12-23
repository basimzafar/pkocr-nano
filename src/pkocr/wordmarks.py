"""Which words of a reading are probably wrong? Used to mark words for proofreading.

Each word gets a chance of being right from a few signs: how much the other close readings of the line agree on
it, whether it stays the same without the language helper and with a stronger one, how clearly its letters were
seen, whether our text collection knows it, its length, its neighbours. They are combined with a small logistic
formula fitted on validation lines with typed text (scripts/tune_word_marks.py). Right means the letters are
right: spacing and punctuation don't count. A wrong word that is itself common and looked clear isn't caught.
"""

from __future__ import annotations

from dataclasses import dataclass
from difflib import SequenceMatcher

import numpy as np

from .bidi_order import levels, reorder
from .codec import has_arabic, visual_to_text

READINGS = 24       # close readings compared per line
HELPERS = ({"letters": 0.0, "words": 0.0, "per_letter": 0.0, "per_word": 0.0},  # without the language helper
           {"letters": 0.3, "words": 0.6, "per_letter": 2.4})                   # with a stronger one
# Constant, then one per sign, fitted on validation lines (2026-12-22, hand5 with data/language/v1.bin; handwriting
# read with langhelp.HANDWRITING) by scripts/train_round6.py stage 1, as scripts/tune_word_marks.py does
WEIGHTS = (-12.689, 0.265, -0.966, 1.295, -0.264, 0.09, -2.034, 0.23, 0.613, 0.84, 10.155, -0.004, 0.121, 1.736)
PROBABLY_WRONG, CHECK = 0.5, 0.9  # words with a lower chance of being right get the strong / the light mark


@dataclass
class Word:
    text: str
    chance: float            # of being right, 0..1
    other: str | None = None  # what the next best reading has here instead


def spans(text: str) -> list[tuple[int, int]]:
    """(start, end) of every word."""
    out, start = [], None
    for i, c in enumerate(text + " "):
        if c != " " and start is None:
            start = i
        elif c == " " and start is not None:
            out.append((start, i))
            start = None
    return out


def counterparts(best: str, other: str, words: list[tuple[int, int]]) -> list[str]:
    """What `other` has in place of each word of `best`."""
    ops = SequenceMatcher(None, best, other, autojunk=False).get_opcodes()
    out = []
    for s, e in words:
        a, b = None, 0
        for tag, i1, i2, j1, j2 in ops:
            if i2 < s or i1 > e or (tag == "equal" and (i2 == s or i1 == e)):
                continue
            if tag == "equal":
                lo, hi = j1 + max(s - i1, 0), j1 + min(e, i2) - i1
            else:
                lo, hi = j1, j2
            a, b = lo if a is None else min(a, lo), max(b, hi)
        out.append(" ".join(other[a or 0: b].split()))
    return out


def signs(readings: list[tuple[str, float]], rereads: list[str], seen: str, peaks: list[float],
          known) -> tuple[np.ndarray, list[str | None]]:
    """(one row of signs per word of the best reading, the other reading of each word). All in visual order.
    `rereads`: the line read with each of HELPERS; `seen`/`peaks`: the letters the model saw on its own and how clearly; `known(word)`: count in our text."""
    best = readings[0][0]
    words = spans(best)
    if not words:
        return np.zeros((0, 13)), []
    score = np.array([s for _, s in readings])
    weight = np.exp(score - score[0])
    weight /= weight.sum()
    agree, rivals = np.full(len(words), weight[0]), [{} for _ in words]
    for (text, _), w in zip(readings[1:], weight[1:]):
        for k, ((s, e), part) in enumerate(zip(words, counterparts(best, text, words))):
            if part == best[s:e]:
                agree[k] += w
            else:
                rivals[k][part] = rivals[k].get(part, 0.0) + w
    clear = np.zeros(len(best))  # a letter the helper changed or added was not seen at all: 0
    for tag, i1, i2, j1, _ in SequenceMatcher(None, best, seen, autojunk=False).get_opcodes():
        if tag == "equal":
            clear[i1:i2] = peaks[j1: j1 + i2 - i1]
    agree = np.clip(agree, 0.001, 0.999)
    odds = np.log(agree / (1 - agree))
    around = np.pad(odds, 1, mode="edge")
    same = [[part == best[s:e] for part, (s, e) in zip(counterparts(best, text, words), words)] for text in rereads]
    rows = []
    for k, (s, e) in enumerate(words):
        count = known(best[s:e])
        rows.append((odds[k], clear[s:e].min(), clear[s:e].mean(), np.log(1.001 - clear[s:e].min()), np.log1p(count),
                     count == 0, min(e - s, 10), *(v[k] for v in same), float(np.mean(peaks)) if peaks else 0.0,
                     (around[k] + around[k + 2]) / 2, (k == 0) + (k == len(words) - 1), not best[s:e].isalpha()))
    return np.array(rows, dtype=float), [max(r, key=r.get) if r else None for r in rivals]


def chances(rows: np.ndarray, weights=None) -> np.ndarray:
    w = np.asarray(WEIGHTS if weights is None else weights)
    return 1 / (1 + np.exp(-(w[0] + rows @ w[1:])))


def in_reading_order(visual: str, text: str) -> list[int]:
    """For each word of `text` (reading order): which word of `visual` it is."""
    words = spans(visual)
    vis, order = reorder(text, levels(text, has_arabic(visual)))
    if vis != visual or len(spans(text)) != len(words):  # rare: order not recoverable
        n = len(spans(text))
        return [max(0, min(len(words) - 1, n - 1 - i if has_arabic(visual) else i)) for i in range(n)]
    owner = np.zeros(len(text), int)
    for k, (s, e) in enumerate(words):
        owner[order[s:e]] = k
    return [int(owner[s]) for s, _ in spans(text)]


def words_of(visual: str, rows: np.ndarray, others: list[str | None]) -> list[Word]:
    """The words in reading order with their chance of being right."""
    text, p = visual_to_text(visual), chances(rows) if len(rows) else []
    return [Word(text[s:e], float(p[k]), visual_to_text(others[k]) if others[k] else None)
            for (s, e), k in zip(spans(text), in_reading_order(visual, text))]
