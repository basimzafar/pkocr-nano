"""Fit and test the marking of doubtful words (pkocr.wordmarks).

    python scripts/tune_word_marks.py           # fit on validation lines, print the weights
    python scripts/tune_word_marks.py --test    # how many wrong words are marked on the test lines

Validation: held-out UTRSet-Real books, UHWR val and held-out PUCIT-OHUL writers. The test lines are only counted.
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_language_helper import HAND, UTR, utr_split  # noqa: E402

from pkocr import wordmarks  # noqa: E402
from pkocr.codec import visual_to_text  # noqa: E402
from pkocr.data import load_image, read_labels  # noqa: E402
from pkocr.progress import Bar  # noqa: E402
from pkocr.recognizer import Recognizer  # noqa: E402
from pkocr.textnorm import normalize  # noqa: E402

cv2.setNumThreads(0)


def right_words(ref: list[str], got: list[str]) -> list[bool]:
    """For each word read: are its letters right? Spacing and punctuation differences don't count: the letters of
    the two lines are aligned without them. A missing letter counts against the word it belongs in."""
    a = [(c, k) for k, w in enumerate(got) for c in w if c.isalnum()]
    b = [(c, k) for k, w in enumerate(ref) for c in w if c.isalnum()]
    d = [list(range(len(b) + 1))]
    for i, (g, _) in enumerate(a, 1):
        row, up = [i], d[-1]
        for j, (r, _) in enumerate(b, 1):
            row.append(min(up[j] + 1, row[-1] + 1, up[j - 1] + (g != r)))
        d.append(row)
    out, i, j = [True] * len(got), len(a), len(b)
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (a[i - 1][0] != b[j - 1][0]):
            if a[i - 1][0] != b[j - 1][0]:
                out[a[i - 1][1]] = False
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out[a[i - 1][1]] = False
            i -= 1
        else:  # a letter was missed: before it is a[i - 1], after it a[i]
            starts = j == 1 or b[j - 2][1] != b[j - 1][1]
            near = a[i][1] if i < len(a) and (starts or not i) else a[i - 1][1] if i else None
            if near is not None:
                out[near] = False
            j -= 1
    return out


def collect(reader: Recognizer, lines, title: str):
    """(signs, is it right, is the other reading right) per word read."""
    lines = sorted(lines, key=lambda ln: ln.image.stat().st_size)
    rows, right, other_right, bar = [], [], [], Bar(title, len(lines), "lines")
    for b in range(0, len(lines), 32):
        part = lines[b: b + 32]
        for ln, (visual, r, others, _) in zip(part, reader.word_signs([load_image(ln.image) for ln in part])):
            text = visual_to_text(visual)
            got = [normalize(text[s:e]) for s, e in wordmarks.spans(text)]
            if not len(r) or not got:
                continue
            ref = normalize(ln.text).split()
            where = wordmarks.in_reading_order(visual, text)
            good = right_words(ref, got)
            for k, (w, g) in enumerate(zip(where, good)):
                rows.append(r[w])
                right.append(g)
                alt = normalize(visual_to_text(others[w])) if others[w] else None
                other_right.append(bool(alt) and not g and right_words(ref, got[:k] + [alt] + got[k + 1:])[k])
        bar.update(b + len(part))
    bar.finish("")
    return np.array(rows), np.array(right), np.array(other_right)


def fit(x: np.ndarray, y: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Logistic regression by Newton's method."""
    a = np.c_[np.ones(len(x)), x]
    w = np.zeros(a.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-a @ w))
        h = (a * (weight * p * (1 - p))[:, None]).T @ a + 1e-3 * np.eye(len(w))
        w += np.linalg.solve(h, a.T @ (weight * (y - p)) - 1e-3 * w)
    return w


def table(sets: dict, weights, cuts) -> None:
    print("| Lines | Words wrong | Mark below | Words marked | Wrong words caught | Marked words really wrong | 2nd choice right |")
    print("|---|---|---|---|---|---|---|")
    for name, (x, y, o) in sets.items():
        p = wordmarks.chances(x, weights)
        for c in cuts:
            m = p < c
            print(f"| {name} | {1 - y.mean():.1%} | {c} | {m.mean():.1%} | {(m & ~y).sum() / (~y).sum():.1%} | "
                  f"{(m & ~y).sum() / max(m.sum(), 1):.1%} | {(m & o).sum() / max((m & ~y).sum(), 1):.1%} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=ROOT / "runs/crnn_v2_ft_hand4_001/best.pt")
    ap.add_argument("--helper", type=Path, default=ROOT / "data/language/v1.bin")
    ap.add_argument("--test", action="store_true")
    args = ap.parse_args()
    reader = Recognizer(args.model, helper=args.helper)
    split = "test" if args.test else "val"
    lines = {"UTRSet print": read_labels(ROOT / UTR / "test/labels.tsv") if args.test else utr_split()[1],
             "UHWR handwriting": read_labels(ROOT / HAND / f"uhwr_{split}.tsv"),
             "PUCIT-OHUL handwriting": read_labels(ROOT / HAND / f"ohul_{split}.tsv")}
    sets = {k: collect(reader, v, k) for k, v in lines.items()}
    if args.test:
        table(sets, None, (wordmarks.PROBABLY_WRONG, wordmarks.CHECK))
        return
    x, y = (np.concatenate([s[i] for s in sets.values()]) for i in (0, 1))
    weight = np.concatenate([np.full(len(s[1]), 1000 / len(s[1])) for s in sets.values()])  # each set counts the same
    w = fit(x, y.astype(float), weight)
    print("WEIGHTS =", tuple(round(float(v), 3) for v in w))
    table(sets, w, (0.5, 0.6, 0.7, 0.8, 0.9))


if __name__ == "__main__":
    main()
