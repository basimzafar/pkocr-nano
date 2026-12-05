# Real test set: format and labelling guide

This is the **held-out real test set** used for every result we report (PRD section 4).
It is **never trained on**: no line, page or scan from here may appear in any training data.

The images are scans of copyrighted books and newspapers, so **this folder is not committed to git**
(only this README is). Keep it backed up separately, e.g. in a shared drive.

## Target

| | Minimum for M1 | Goal |
|---|---|---|
| Total lines | 500 | 1,000+ |
| Sources | books **and** newspapers, ~50/50 | 20+ different books and newspapers |
| Scripts | ~60% Urdu, ~20% English, ~20% mixed | |
| Fonts | Mostly Nastaliq, some Naskh | |
| Quality | Mix of clean scans, average scans and phone photos | |

Take **only a few lines from each page** and use many different pages and publications. 500 lines from
20 sources is far more useful than 500 lines from 2 books.

## Folder layout

```
data/test/
  README.md
  labels.tsv
  lines/
    jang_2026-11-03_p1_l04.png
    book_umrao-jaan_p12_l07.png
    ...
```

## labels.tsv

UTF-8, **tab-separated**, with this exact header:

```
image	script	source	text
lines/jang_2026-11-03_p1_l04.png	urdu	newspaper	وزیراعظم نے آج اجلاس کی صدارت کی
lines/dawn_2026-11-03_p2_l01.png	english	newspaper	The budget will be presented on Friday
lines/jang_2026-11-04_p3_l11.png	mixed	newspaper	میں نے iPhone 15 خریدا
```

- `script`: `urdu`, `english` or `mixed` (any line with both scripts, even one English word, is `mixed`)
- `source`: `book` or `newspaper`
- `text`: the transcription (rules below). No tabs inside the text.

## How to cut lines

1. Scan at **300 DPI** (or photograph flat, in good light).
2. Crop **one text line per image**, with a small margin (a few pixels) above and below.
   Include the full height of the Nastaliq letters and dots. Don't cut off descenders.
3. Save as PNG. Name it `<publication>_<date-or-page>_l<line>.png`.
4. Don't straighten, sharpen or clean the image. The test set should look like real input.

## Transcription rules

1. Type **exactly what is printed**, including spelling mistakes in the original.
2. Type in **normal reading order**: Urdu right to left, English left to right, as you would type it
   in a word processor. Don't try to match the visual order.
3. Use **Urdu letters**, not Arabic look-alikes, where you can: `ی` not `ي`, `ک` not `ك`, `ہ` not `ه`.
   (Scoring also normalises these, so a mistake here is not fatal.)
4. Diacritics (zer, zabar, pesh, shadd): include them **only if they are printed**.
5. Digits: type them as printed. `۲۰۲۶` stays Urdu digits and `2026` stays English digits.
6. Urdu punctuation as printed: `۔` (full stop), `،` (comma), `؟` (question mark).
7. One space between words. No space before `۔` `،` `؟`.
8. If you can't read a word, **remove that line** from the set rather than guessing.

## Before using it

Check that the file loads and every image exists:

```bash
python -c "from pkocr.testset import load_testset; print(len(load_testset('data/test')), 'lines OK')"
```

Then run the benchmark:

```bash
python scripts/benchmark_tesseract.py --testset data/test
```
