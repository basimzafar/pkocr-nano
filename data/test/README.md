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

## Using the labelling tool

`scripts/label_lines.py` is a small local web page for cutting lines and typing their text. It writes
exactly the format above (`lines/*.png` + `labels.tsv`), plus `boxes.jsonl` (page path and box of every
saved line, so lines can be reviewed or re-cut). It does **no OCR**: every transcription is typed by a person.

**Typing the held-out test pages** (the 42 `test` pages in `data/real/splits.tsv`): from PowerShell in the
repo folder run

```powershell
powershell -ExecutionPolicy Bypass -File scripts\label_test_pages.ps1
```

It starts the tool in WSL and opens it in Edge with a profile and cache kept in `.edge_labelling` (on E:).
Each page has a target: 20 lines per book page, 30 per newspaper page (1,060 in all; change with
`--quota-book` / `--quota-newspaper`). Lines above a page's target don't count. The top bar and the
PowerShell window show lines done, your pace (seconds per line) and the typing time left; pauses over
10 minutes count as breaks. Everything is saved as you go: stop and restart whenever you like.
`-Split finetune` does the same for the fine-tuning pages, into `data/real/finetune_lines`; the tool
refuses to mix pages of the two splits in one folder.

Other pages:

```bash
# in WSL, from the repo with the venv active
python scripts/label_lines.py --pages data/real/newspapers/pages --out data/test --source newspaper
python scripts/label_lines.py --pages /path/to/book_photos --pages /path/to/more --out data/test --source book --port 8765
```

Then open <http://localhost:8765> in the Windows browser (the server only listens on 127.0.0.1).

1. Pick a page on the left. The number next to it is how many lines you already took from it
   (orange above 8: move on to another page). Wheel zooms; right/middle-drag or Space+drag pans.
2. **Region mode (R)**: drag a rectangle around a block of text **inside one column**. It is split into
   proposed line boxes (orange). **Single line mode (L)**: drag a box around one line yourself.
   Drag a box's edges to fix it; click a box to select it.
3. Type the selected line (rules below). The script (urdu / english / mixed) is set from the letters
   you type; change it by hand if needed. Set the Source (book / newspaper) in the toolbar.
   **Enter** saves and moves to the next line. **Skip** drops a line you can't read. You don't have to
   type every proposed line: take a few and go to the next page.
4. Saved lines are listed on the right with Edit and Delete. The top bar counts lines per script and
   source against the targets above.

Line files are named `<page-name>_lNN.png` (lowercase ASCII). Rename page images to something
meaningful (e.g. `jang_2026-11-03_p1.jpg`, `book_umrao-jaan_p12.jpg`) **before** labelling them.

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
