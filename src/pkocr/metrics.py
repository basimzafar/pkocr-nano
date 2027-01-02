"""Character and word error rates.

Both are corpus-level: total edit distance divided by total reference length,
so long lines count more than short ones (the standard way OCR papers report it).
Texts are compared in logical (reading) order after pkocr.textnorm.normalize.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

from .textnorm import normalize


def edit_distance(ref: Sequence, hyp: Sequence) -> int:
    """Levenshtein distance between two sequences (characters or words)."""
    if len(ref) < len(hyp):
        ref, hyp = hyp, ref
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


@dataclass
class ErrorCounts:
    char_errors: int = 0
    chars: int = 0
    word_errors: int = 0
    words: int = 0
    lines: int = 0

    def add(self, reference: str, prediction: str, script: str | None = None) -> None:
        """`script`: the line's script; "arabic" lines keep their own letters (see pkocr.textnorm)."""
        ref, hyp = normalize(reference, script), normalize(prediction, script)
        self.char_errors += edit_distance(ref, hyp)
        self.chars += len(ref)
        ref_w, hyp_w = ref.split(), hyp.split()
        self.word_errors += edit_distance(ref_w, hyp_w)
        self.words += len(ref_w)
        self.lines += 1

    @property
    def cer(self) -> float:
        return self.char_errors / max(self.chars, 1)

    @property
    def wer(self) -> float:
        return self.word_errors / max(self.words, 1)


def score(pairs: Iterable[tuple[str, str]]) -> ErrorCounts:
    """Score (reference, prediction) pairs."""
    counts = ErrorCounts()
    for ref, hyp in pairs:
        counts.add(ref, hyp)
    return counts
