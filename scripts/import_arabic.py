"""Bring the Arabic line collections into this project: line pictures at the model's height plus label files.

    python scripts/import_arabic.py --source /mnt/e/arabic_ocr_dataset

Reads two collections (see docs/data_sources.md):
  printed_500k         computer-made lines of Arabic Wikipedia text in 15 typefaces (CC BY-SA 4.0)
  handwritten_amidda   real handwritten lines: manuscripts and modern handwriting, eight collections (AMIDDA)

Writes data/arabic/{printed,handwritten}/ with images/ (grayscale PNGs 48 pixels high) and
  train.tsv  lines to learn from
  val.tsv    lines that choose the best checkpoint (never learned from)
  test.tsv   lines that score the finished model (never learned from, never used to choose)
The printed collection has 2,000 check lines: the first 1,000 become val, the rest test. The handwritten test
split is AMIDDA's own; val is every 6th line of its validation split (about 1,100 lines, all eight collections).

The training pictures are then packed into one file per part (scripts/pack_dataset.py): on a hard disk, half a
million separate files read in random order would keep training waiting.

Left out: lines with letters the model can't write after cleaning (Greek, accented Latin, ...) and lines with
Persian or Urdu letters (پ چ گ ی ک ...), so every Arabic label is pure Arabic. Counts go to data/arabic/import.json.
Shows live progress and time left. Run it again after a stop: finished parts are skipped.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkocr.codec import Codec  # noqa: E402
from pkocr.data import HEIGHT, png_size  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.textnorm import URDU_ONLY, normalize  # noqa: E402

OUT = ROOT / "data/arabic"
NOT_ARABIC = URDU_ONLY | set("\u067E\u0686\u0698\u06AF")  # Urdu-only letters and the Persian ones (پ چ ژ گ)
HAND_VAL_EVERY = 6


def clean(text: str, chars: set) -> tuple[str | None, str]:
    """(label, "") or (None, why it was left out)."""
    text = normalize(unicodedata.normalize("NFC", text), "arabic")
    if not text:
        return None, "empty"
    if any(c in NOT_ARABIC for c in text):
        return None, "Persian or Urdu letters"
    if any(c not in chars for c in text):
        return None, "letters the model can't write"
    return text, ""


def convert(job: tuple[str, str]) -> int:
    """Source picture -> grayscale PNG at the model height (the same resize the model's loader does).
    Returns its width (0 if the picture can't be read)."""
    src, dst = job
    img = cv2.imdecode(np.fromfile(src, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None or img.shape[0] < 4 or img.shape[1] < 4:
        return 0
    h, w = img.shape
    if h != HEIGHT:
        img = cv2.resize(img, (max(8, round(w * HEIGHT / h)), HEIGHT),
                         interpolation=cv2.INTER_AREA if h > HEIGHT else cv2.INTER_CUBIC)
    return img.shape[1] if cv2.imwrite(dst, img) else 0


def write_tsv(path: Path, rows: list[tuple]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write("image\tscript\tsource\tcollection\twidth\ttext\n")
        for image, source, collection, width, text in rows:
            f.write(f"{image}\tarabic\t{source}\t{collection}\t{width}\t{text}\n")
    tmp.replace(path)


def import_part(name: str, items: list[dict], chars: set, pool) -> dict:
    """items: {src, image, split, source, collection, text}. Writes the pictures and train/val/test.tsv."""
    out = OUT / name
    if (out / "test.tsv").exists():  # written last: the part is done
        print(f"  {name}: already done ({out})")
        return json.loads((out / "counts.json").read_text())
    (out / "images").mkdir(parents=True, exist_ok=True)
    counts: dict = {"lines": len(items), "left out": {}}
    kept = []
    for it in items:
        text, why = clean(it["text"], chars)
        if text is None:
            counts["left out"][why] = counts["left out"].get(why, 0) + 1
        else:
            kept.append({**it, "text": text})
    jobs = [(it["src"], str(out / it["image"])) for it in kept if not (out / it["image"]).exists()]
    bar = Bar(f"making {name} line pictures", len(jobs), "lines")
    widths = {}
    for k, width in enumerate(pool.imap(convert, jobs, chunksize=256), 1):
        if width:
            widths[jobs[k - 1][1]] = width
        if k % 500 == 0 or k == len(jobs):
            bar.update(k)
    bar.finish(f"{len(widths):,} of {len(jobs):,} pictures made")
    rows: dict[str, list] = {"train": [], "val": [], "test": []}
    unreadable = 0
    for it in kept:
        dst = out / it["image"]
        width = widths.get(str(dst)) or (png_width(dst) if dst.exists() else 0)
        if width:
            rows[it["split"]].append((it["image"], it["source"], it["collection"], width, it["text"]))
        else:
            unreadable += 1
    counts["left out"]["picture can't be read"] = unreadable
    for split in ("train", "val", "test"):  # test.tsv last
        write_tsv(out / f"{split}.tsv", rows[split])
        counts[split] = len(rows[split])
    (out / "counts.json").write_text(json.dumps(counts, indent=2, ensure_ascii=False))
    print(f"  {name}: {counts['train']:,} train, {counts['val']:,} val, {counts['test']:,} test lines; "
          f"left out: {counts['left out']}")
    return counts


def png_width(path: Path) -> int:
    size = png_size(path)
    return size[0] if size else 0


def printed_items(src: Path) -> list[dict]:
    items = []
    with open(src / "gt_logical.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            stem = Path(r["path"]).stem                      # train_0000128 / val_0000012
            if stem.startswith("val_"):
                split = "val" if int(stem.split("_")[1]) % 2 == 0 else "test"
            else:
                split = "train"
            items.append({"src": str(src / r["path"]), "image": f"images/{stem}.png", "split": split,
                          "source": "arabic print", "collection": "printed_500k", "text": r["logical_gt"]})
    return items


def handwritten_items(src: Path) -> list[dict]:
    items, n_val = [], 0
    with open(src / "gt_logical.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            split = {"train": "train", "test": "test", "validation": "val"}[r["split"]]
            if split == "val":
                n_val += 1
                if n_val % HAND_VAL_EVERY:
                    continue  # the rest of AMIDDA's validation split is simply not used
            stem = Path(r["path"]).stem
            items.append({"src": str(src / r["path"]), "image": f"images/{r['split']}_{stem}.png", "split": split,
                          "source": "arabic handwriting", "collection": r["dataset"], "text": r["logical_gt"]})
    return items


def run(source: Path) -> dict:
    for need in (source / "printed_500k/gt_logical.jsonl", source / "handwritten_amidda/gt_logical.jsonl"):
        if not need.exists():
            sys.exit(f"Missing: {need}")
    chars = set(Codec.from_file().chars)
    OUT.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn" if sys.platform == "win32" else "fork").Pool() as pool:
        counts = {"printed": import_part("printed", printed_items(source / "printed_500k"), chars, pool),
                  "handwritten": import_part("handwritten", handwritten_items(source / "handwritten_amidda"),
                                             chars, pool)}
    (OUT / "import.json").write_text(json.dumps({"source": str(source), **counts}, indent=2, ensure_ascii=False))
    for name in ("printed", "handwritten"):  # the training lines' pictures in one file each (see pack_dataset.py)
        if (OUT / name / "packed/meta.json").exists():
            print(f"  {name}: already packed")
            continue
        print(f"  packing the {name} training pictures into one file (quick to read on a hard disk)...", flush=True)
        subprocess.run([sys.executable, str(ROOT / "scripts/pack_dataset.py"), "--labels", str(OUT / name / "train.tsv"),
                        "--out", str(OUT / name / "packed")], check=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("/mnt/e/arabic_ocr_dataset"))
    args = ap.parse_args()
    t0 = time.time()
    run(args.source)
    print(f"Done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
