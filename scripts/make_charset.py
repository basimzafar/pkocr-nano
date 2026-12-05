"""Write configs/charset.txt from pkocr.charset.ALL.

    python scripts/make_charset.py           # refuses to overwrite an existing file
    python scripts/make_charset.py --force   # only before any model is trained on it

Once a model is trained, only APPEND to configs/charset.txt by hand.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pkocr.charset import ALL, DEFAULT_PATH, describe  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--force", action="store_true")
args = ap.parse_args()

if DEFAULT_PATH.exists() and not args.force:
    sys.exit(f"{DEFAULT_PATH} exists; pass --force to overwrite (never after training has started)")

assert len(set(ALL)) == len(ALL), "duplicate characters in pkocr.charset.ALL"
header = [
    "# PKoCR character set: model class order. APPEND ONLY once training has started.",
    "# Format: U+XXXX<TAB>glyph<TAB>Unicode name. Class 0 is reserved for the CTC blank (not listed).",
    f"# {len(ALL)} characters",
]
DEFAULT_PATH.write_text("\n".join(header + [describe(c) for c in ALL]) + "\n", encoding="utf-8")
print(f"wrote {len(ALL)} characters to {DEFAULT_PATH}")
