"""Copy the book photos into data/real/books/ and decide which real pages are for fine-tuning and
which are held out for testing. Writes data/real/splits.tsv (one row per page).

    python scripts/make_real_splits.py --books /mnt/e/forcoding/ocr_training/modeltrain

Rules:
- Split by whole page, never by line: no page is in both sets.
- Newspapers: per paper, the most recent issues (whole issues) until >= 5 test pages, so test pages
  come from issues the model never saw in fine-tuning. The rest are fine-tuning pages.
- Books: the Ibn-e-Safi pages are test only (a book never seen in fine-tuning). Ten pages of the
  mixed "other books" group, including the hardest photos, are test too. بازی گر and the remaining
  other-book pages are fine-tuning pages. The Punjabi (Shahmukhi) play is excluded and not copied.
The source folder is only read, never changed. Book numbers are the index in sorted filename order
(the numbering used on the review contact sheets).
"""

import argparse
import csv
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "data" / "real"

BAZIGAR = list(range(12, 22)) + list(range(34, 55))          # novel بازی گر, کتابیات پبلی کیشنز
IBNESAFI = list(range(56, 66))                                # Ibn-e-Safi, ڈیڑھ متوالے series
PUNJABI = [67] + list(range(71, 80))                          # Shahmukhi play: excluded
OTHER = list(range(0, 12)) + list(range(22, 34)) + [55, 66, 68, 69, 70]
OTHER_TEST = [0, 5, 11, 22, 24, 29, 30, 55, 68, 69]          # 22: show-through, 68-69: blurry
NEWS_TEST_PER_PAPER = 5


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--books", type=Path, required=True, help="folder of the original book photos")
    args = ap.parse_args()

    photos = sorted(p for p in args.books.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(photos) != 80:
        raise SystemExit(f"expected the 80 reviewed photos, found {len(photos)}")
    groups = {**{i: "bazigar" for i in BAZIGAR}, **{i: "ibnesafi" for i in IBNESAFI},
              **{i: "punjabi" for i in PUNJABI}, **{i: "other" for i in OTHER}}
    assert sorted(groups) == list(range(80)), "every photo needs exactly one group"

    splits = []  # (file relative to data/real, source, group, split)
    out = REAL / "books" / "pages"
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for i, src in enumerate(photos):
        g = groups[i]
        if g == "punjabi":
            split = "excluded"
        elif g == "ibnesafi" or i in OTHER_TEST:
            split = "test"
        else:
            split = "finetune"
        name = f"book_{g}_{i:02d}{src.suffix.lower().replace('.jpeg', '.jpg')}"
        digest = sha256(src)
        if split != "excluded":
            dst = out / name
            if not dst.exists() or sha256(dst) != digest:
                shutil.copy2(src, dst)
            splits.append((f"books/pages/{name}", "book", g, split))
        manifest.append((f"pages/{name}" if split != "excluded" else "", src.name, i, g, split, digest))
    with open(REAL / "books" / "manifest.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["file", "original", "number", "group", "split", "sha256"])
        w.writerows(manifest)

    with open(REAL / "newspapers" / "manifest.tsv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if r["selected"] == "yes"]
    for paper in sorted({r["paper"] for r in rows}):
        mine = [r for r in rows if r["paper"] == paper]
        test_dates, n = set(), 0
        for date in sorted({r["date"] for r in mine}, reverse=True):
            if n >= NEWS_TEST_PER_PAPER:
                break
            test_dates.add(date)
            n += sum(r["date"] == date for r in mine)
        for r in sorted(mine, key=lambda r: r["file"]):
            splits.append((f"newspapers/{r['file']}", "newspaper", paper,
                           "test" if r["date"] in test_dates else "finetune"))

    with open(REAL / "splits.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["file", "source", "group", "split"])
        w.writerows(sorted(splits))
    for src in ("book", "newspaper"):
        for s in ("finetune", "test"):
            print(f"{src:9} {s:8} {sum(1 for r in splits if r[1] == src and r[3] == s):3} pages")
    print(f"excluded (Punjabi, not copied): {len(PUNJABI)}")


if __name__ == "__main__":
    main()
