"""How many of the words a model reads are real Urdu words? A rough check for pages without typed text.

Misread letters usually give a string that is no word, so a better reader gets a higher share. It is not
an error rate: names and rare words count against a correct reading, and a wrong but real word counts
for it. Only compare models on the same lines.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from .progress import Bar

_MARKS = re.compile("[ؐ-ًؚ-ٰٟۖ-ۭ]")
_WORD = re.compile("[ؠ-يٱ-ۓە]{2,}")


def words(text: str) -> list[str]:
    return _WORD.findall(_MARKS.sub("", text))


def load_words(corpus: Path, cache: Path, min_count: int = 20) -> set[str]:
    """Words seen at least `min_count` times in the text corpus (cached after the first time)."""
    if not cache.exists():
        counts, size = Counter(), corpus.stat().st_size
        bar, done = Bar("building the Urdu word list", size // 2 ** 20, "MB"), 0
        with open(corpus, "rb") as f:
            for n, raw in enumerate(f):
                done += len(raw)
                counts.update(words(raw.decode("utf-8")))
                if n % 5000 == 0:
                    bar.update(done // 2 ** 20)
        tmp = cache.with_suffix(".tmp")
        tmp.write_text("\n".join(sorted(w for w, c in counts.items() if c >= min_count)), encoding="utf-8")
        tmp.replace(cache)
        bar.finish("")
    return set(cache.read_text(encoding="utf-8").split("\n"))


def known_share(texts: list[str], vocabulary: set[str]) -> tuple[int, int]:
    """(known words, all words)"""
    found = [w for t in texts for w in words(t)]
    return sum(w in vocabulary for w in found), len(found)
