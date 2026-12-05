"""Contact sheet of random synthetic samples with their labels, for checking by eye.

    python scripts/preview_synthetic.py --data data/synthetic/v1 --n 30 --out preview.png

Each sample shows the image, then its label drawn cleanly underneath (same reading order).
If the two don't say the same thing, the generator has a bug.
"""

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkocr.synth.augment import clean  # noqa: E402
from pkocr.synth.render import RenderError, Style, render_line, setup_fonts  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=1400)
    ap.add_argument("--font-dir", type=Path, default=ROOT / "data" / "fonts")
    ap.add_argument("--out", type=Path, default=Path("preview.png"))
    args = ap.parse_args()

    setup_fonts(args.font_dir)
    rows = []
    for d in sorted((args.data / "labels").glob("*.tsv")):
        rows += [ln.split("\t") for ln in d.read_text(encoding="utf-8").splitlines() if ln]
    random.Random(args.seed).shuffle(rows)

    blocks = []
    for image, script, font, text, *_ in rows[: args.n]:
        img = cv2.imread(str(args.data / image), cv2.IMREAD_GRAYSCALE)
        try:
            label = clean(render_line(text, Style("Noto Naskh Arabic, Noto Serif", 26, 400, script != "english")))
        except RenderError as e:
            label = np.full((30, 400), 255, np.uint8)
            cv2.putText(label, f"label not renderable: {e}", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1)
        tag = np.full((18, args.width), 255, np.uint8)
        cv2.putText(tag, f"{image}  [{script}]  {font}", (5, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 110, 1)
        parts = [tag]
        for part in (img, label):
            if part.shape[1] > args.width:
                part = cv2.resize(part, (args.width, round(part.shape[0] * args.width / part.shape[1])), interpolation=cv2.INTER_AREA)
            row = np.full((part.shape[0], args.width), 255, np.uint8)
            if script == "english":
                row[:, : part.shape[1]] = part
            else:  # right-align right-to-left lines
                row[:, args.width - part.shape[1]:] = part
            parts.append(row)
        parts.append(np.full((10, args.width), 200, np.uint8))
        blocks.append(np.vstack(parts))

    cv2.imwrite(str(args.out), np.vstack(blocks))
    print(f"wrote {args.out} ({min(args.n, len(rows))} samples)")


if __name__ == "__main__":
    main()
