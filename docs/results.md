# Results

All numbers are on the **real held-out test set** (`data/test/`), scored with `pkocr.metrics`
(corpus-level CER/WER after `pkocr.textnorm.normalize`). Lower is better.

If the test set or the normalisation changes, say so here, because older numbers are then not directly comparable.

## v1 targets (PRD section 4)

| | CER target | Stretch |
|---|---|---|
| Urdu (Nastaliq) | ≤ 5% | ≤ 2% |
| English | ≤ 2% | ≤ 1% |
| Mixed | ≤ 7% | ≤ 3% |

## Summary

| Date | System | Test set | All CER | Urdu CER | English CER | Mixed CER | Urdu WER | Notes |
|---|---|---|---|---|---|---|---|---|
| | Tesseract `urd+eng` (benchmark) | v1, ___ lines | | | | | | Fill in at end of M1 |

## Detailed runs

*(Paste the output of `scripts/benchmark_tesseract.py`, and later our own evaluation script, below.)*
