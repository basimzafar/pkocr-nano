"""Choose the text for each synthetic line: Urdu, English or mixed.

Corpora are plain UTF-8 files, one sentence per line (made by scripts/prepare_corpus.py).
Each corpus is held as one big string plus an offsets array, so worker processes
created with fork share it without copying.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..textnorm import normalize

URDU_DIGITS = "".join(chr(0x06F0 + i) for i in range(10))
LATIN_DIGITS = "0123456789"


class Corpus:
    def __init__(self, path: Path):
        self.path = Path(path)
        text = self.path.read_text(encoding="utf-8")
        lines = [ln for ln in text.split("\n") if ln.strip()]
        if not lines:
            raise ValueError(f"{path} is empty")
        self._blob = "\n".join(lines)
        lengths = np.fromiter((len(ln) + 1 for ln in lines), dtype=np.int64, count=len(lines))
        self._starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        self._ends = self._starts + lengths - 1

    def __len__(self) -> int:
        return len(self._starts)

    def sentence(self, rng: np.random.Generator) -> str:
        i = int(rng.integers(len(self)))
        return self._blob[self._starts[i]: self._ends[i]]


def _word_window(words: list[str], rng: np.random.Generator, min_w: int, max_w: int) -> list[str]:
    n = int(rng.integers(min_w, max_w + 1))
    n = min(n, len(words))
    start = int(rng.integers(0, len(words) - n + 1))
    return words[start: start + n]


def _fit(words: list[str], max_chars: int) -> list[str]:
    while len(words) > 1 and len(" ".join(words)) > max_chars:
        words = words[:-1]
    return words


def random_number(rng: np.random.Generator, urdu_digits: bool) -> str:
    """Numbers as they appear in newspapers: years, prices, dates, percentages, counts."""
    kind = rng.choice(["year", "count", "price", "date", "percent", "decimal"],
                      p=[0.25, 0.25, 0.15, 0.15, 0.1, 0.1])
    if kind == "year":
        s = str(int(rng.integers(1900, 2031)))
    elif kind == "count":
        s = str(int(10 ** rng.uniform(0, 4)))
    elif kind == "price":
        s = f"{int(10 ** rng.uniform(2, 7)):,}"
    elif kind == "date":
        sep = rng.choice(["/", "-"])
        s = f"{int(rng.integers(1, 29))}{sep}{int(rng.integers(1, 13))}{sep}{int(rng.integers(1990, 2031))}"
    elif kind == "percent":
        s = f"{int(rng.integers(1, 100))}%"
    else:
        s = f"{rng.uniform(0, 100):.{int(rng.integers(1, 3))}f}"
    if urdu_digits:
        s = s.translate(str.maketrans(LATIN_DIGITS, URDU_DIGITS))
        s = s.replace("%", chr(0x066A))  # Urdu percent sign; "," and "." stay as printed in Urdu papers
    return s


class TextSampler:
    """Draw (script, text) pairs according to the `text` section of the synth config."""

    def __init__(self, cfg: dict, urdu: Corpus, english: Corpus, charset: set[str]):
        self.cfg = cfg
        self.urdu = urdu
        self.english = english
        self.charset = charset
        mix = cfg["script_mix"]
        self.scripts = list(mix)
        p = np.array([mix[s] for s in self.scripts], dtype=np.float64)
        self.script_p = p / p.sum()

    def sample(self, rng: np.random.Generator) -> tuple[str, str]:
        for _ in range(50):
            script = str(rng.choice(self.scripts, p=self.script_p))
            text = normalize(getattr(self, f"_{script}")(rng))
            if text and all(c in self.charset for c in text):
                return script, text
        raise RuntimeError("could not sample a valid line in 50 tries; check corpora and charset")

    # --- one method per script type ---------------------------------------
    def _words(self, corpus: Corpus, rng: np.random.Generator) -> list[str]:
        words = corpus.sentence(rng).split()
        return _word_window(words, rng, self.cfg["min_words"], self.cfg["max_words"])

    def _urdu(self, rng: np.random.Generator) -> str:
        words = self._words(self.urdu, rng)
        if rng.random() < self.cfg["number_p"]:
            pos = int(rng.integers(0, len(words) + 1))
            words.insert(pos, random_number(rng, urdu_digits=rng.random() < self.cfg["urdu_digits_p"]))
        return " ".join(_fit(words, self.cfg["max_chars"]))

    def _english(self, rng: np.random.Generator) -> str:
        words = self._words(self.english, rng)
        if rng.random() < self.cfg["number_p"]:
            words.insert(int(rng.integers(0, len(words) + 1)), random_number(rng, urdu_digits=False))
        text = " ".join(_fit(words, self.cfg["max_chars"]))
        if rng.random() < self.cfg.get("english_upper_p", 0.05):  # headline style
            text = text.upper()
        return text

    def _mixed(self, rng: np.random.Generator) -> str:
        words = self._words(self.urdu, rng)
        for _ in range(int(rng.integers(1, self.cfg["mixed_max_insertions"] + 1))):
            if rng.random() < 0.3:
                insert = [random_number(rng, urdu_digits=False)]
            else:
                insert = _word_window(self.english.sentence(rng).split(), rng, 1, 3)
            pos = int(rng.integers(0, len(words) + 1))
            words[pos:pos] = insert
        return " ".join(_fit(words, self.cfg["max_chars"]))
