"""Build the language helper (pkocr.langhelp) from our own text collection, data/corpus.

    python scripts/build_language_helper.py
    python scripts/build_language_helper.py --arabic data/corpus/ar.txt --out data/language/v2.bin   # with Arabic

Sentences that share 6 words in a row with any validation or test line are left out, so scores stay honest.
The typed lines of the handwriting sets are not counted: several writers copied the same passages, so they
hold parts of the validation and test text (about 4 points of false gain when tried, 2026-12-19).
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkocr.bidi_order import to_visual  # noqa: E402
from pkocr.codec import Codec, has_arabic  # noqa: E402
from pkocr.data import read_labels  # noqa: E402
from pkocr.langhelp import build  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.textnorm import normalize  # noqa: E402

UTR = "data/external/utrset_real/UTRSet-Real"
HAND = "data/handwriting/real_v1"
RUN = 6
_s: dict = {}


def runs_of_words(text: str):
    w = text.split()
    return (hash(" ".join(w[i:i + RUN])) for i in range(len(w) - RUN + 1))


def utr_split(every: int = 10):
    """(training lines, validation lines) of UTRSet-Real, split by book as in the fine-tunes."""
    lines = read_labels(ROOT / UTR / "train/labels.tsv")
    book = lambda ln: ln.image.name.split("_")[0]  # noqa: E731
    held = set(sorted({book(ln) for ln in lines})[::every])
    return [ln for ln in lines if book(ln) not in held], [ln for ln in lines if book(ln) in held]


def encode(job: tuple[list[str], str | None]) -> tuple[bytes, int]:
    lines, script = job
    out, dropped, index, sp = bytearray(), 0, _s["index"], _s["index"][" "]
    for raw in lines:
        text = normalize(raw, script)
        if not text:
            continue
        if text in _s["held_lines"] or any(r in _s["banned"] for r in runs_of_words(text)):
            dropped += 1
            continue
        codes = [index.get(c) for c in to_visual(text, rtl=has_arabic(text))]
        out.append(sp)
        for c in codes:  # a character we can't read breaks the line in two
            out.extend((c,) if c else (sp, 0, sp))
        out.extend((sp, 0))
    return bytes(out), dropped


def chunks(path: Path, every: int, script: str | None = None, size: int = 4000):
    part = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if n % every == 0:
                part.append(line)
                if len(part) == size:
                    yield part, script
                    part = []
    yield part, script


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data/language/v1.bin")
    ap.add_argument("--english-every", type=int, default=8, help="use every Nth English line")
    ap.add_argument("--arabic", type=Path, help="Arabic text, one line each (from scripts/train_arabic.py)")
    args = ap.parse_args()
    t0 = time.time()
    held = utr_split()[1] + read_labels(ROOT / UTR / "test/labels.tsv")
    for s in ("uhwr_val", "uhwr_test", "ohul_val", "ohul_test"):
        held += read_labels(ROOT / HAND / f"{s}.tsv")
    if args.arabic:  # the Arabic check and test lines
        for s in ("printed/val", "printed/test", "handwritten/val", "handwritten/test"):
            held += read_labels(ROOT / f"data/arabic/{s}.tsv")
    _s["index"] = Codec.from_file().index
    _s["banned"] = {r for ln in held for r in runs_of_words(normalize(ln.text, ln.script))}
    _s["held_lines"] = {normalize(ln.text, ln.script) for ln in held}  # short lines have no run of 6 words

    args.out.parent.mkdir(parents=True, exist_ok=True)
    text_file = args.out.with_suffix(".text")
    jobs = [(ROOT / "data/corpus/ur.txt", 1, None), (ROOT / "data/corpus/en.txt", args.english_every, None)]
    total = 1_757_300 // 4000 + 3_518_903 // args.english_every // 4000 + 2
    if args.arabic:
        jobs.append((args.arabic, 1, "arabic"))
        with open(args.arabic, encoding="utf-8") as f:
            total += sum(1 for _ in f) // 4000 + 1
    dropped, bar = 0, Bar("preparing the text", total, "parts")
    with mp.get_context("fork").Pool() as pool, open(text_file, "wb") as f:
        done = 0
        for path, every, script in jobs:
            for b, d in pool.imap(encode, chunks(path, every, script)):
                f.write(b)
                dropped += d
                done += 1
                bar.update(min(done, total))
    bar.finish(f"{text_file.stat().st_size / 1e6:,.0f} million characters, {dropped:,} sentences left out "
               f"because they overlap test or validation lines")
    bar = Bar("counting letters and words", 9, "steps")
    build(text_file, args.out, on_step=lambda a, _: bar.update(a))
    bar.finish(f"{args.out.stat().st_size / 1e6:,.0f} MB -> {args.out}")
    info = {"characters": text_file.stat().st_size, "left_out": dropped, "english_every": args.english_every,
            "arabic": str(args.arabic) if args.arabic else None}
    args.out.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    text_file.unlink()
    print(f"Done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
