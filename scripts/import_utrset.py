"""Convert UTRSet-Real (UTRNet paper, ICDAR 2023) into our line-set format, for scoring and fine-tuning.

    python scripts/import_utrset.py --src data/external/utrset_real/UTRSet-Real

UTRSet-Real: ~11,000 real printed Urdu text lines (scans of books, from Rekhta and private collections),
transcribed by people. Source: https://github.com/abdur75648/UTRNet-High-Resolution-Urdu-Text-Recognition
(Google Drive link "UTRSet-Real"). Licence CC BY-NC(-SA) 4.0 for research; commercial use needs the
authors' permission (the project owner has a commercial agreement, 2026-12-13). Kept in data/external/,
which is not committed.

The download has train/ and test/, each with gt.txt ("<image>\\t<text>") and the line images.
For each, this writes <split>/labels.tsv with columns image, script, source, text (the format of
data/test/README.md; source is "book"). Lines are left out, and counted, when the text has a character
the model has no output for (it could never get them right; ~1% of lines), the image is missing, or the
gt.txt line is malformed. The test split is never trained on.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkocr.codec import Codec, has_arabic  # noqa: E402
from pkocr.testset import COLUMNS  # noqa: E402
from pkocr.textnorm import normalize  # noqa: E402


def script_of(text: str) -> str:
    latin = any("a" <= c.lower() <= "z" for c in text)
    return "mixed" if latin and has_arabic(text) else "english" if latin else "urdu"


def convert(split_dir: Path, charset: set[str]) -> tuple[int, Counter]:
    rows, skipped = [], Counter()
    for n, line in enumerate((split_dir / "gt.txt").read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split("\t", 1)
        if len(parts) != 2 or not parts[1].strip():
            skipped["malformed gt.txt line"] += 1
            continue
        image, text = parts[0].strip(), normalize(parts[1])
        if not (split_dir / image).is_file():
            skipped["image missing"] += 1
            continue
        if any(c not in charset and c != " " for c in text):
            skipped["character outside the model's charset"] += 1
            continue
        if "\t" in text:
            skipped["tab in text"] += 1
            continue
        rows.append("\t".join((image, script_of(text), "book", text)))
    (split_dir / "labels.tsv").write_text("\t".join(COLUMNS) + "\n" + "".join(r + "\n" for r in rows), encoding="utf-8")
    return len(rows), skipped


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", type=Path, default=ROOT / "data/external/utrset_real/UTRSet-Real")
    args = ap.parse_args()
    charset = set(Codec.from_file().chars)
    for split in ("train", "test"):
        kept, skipped = convert(args.src / split, charset)
        extra = ", ".join(f"{v} {k}" for k, v in skipped.items()) or "none"
        print(f"{split}: {kept:,} lines -> {args.src / split / 'labels.tsv'}  (left out: {extra})")


if __name__ == "__main__":
    main()
