"""Benchmark Tesseract on the real test set: the external baseline PKoCR must beat.

Tesseract is used ONLY here, as a yardstick (PRD section 0). Nothing in src/
imports or calls it, and its output is never used as training labels.

Usage:
    python scripts/benchmark_tesseract.py --testset data/test
    python scripts/benchmark_tesseract.py --testset data/test --tessdata-dir path/to/tessdata_best

Writes outputs/benchmarks/tesseract_<timestamp>.json (every line's prediction,
for error analysis) and prints a markdown table to paste into docs/results.md.
"""

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pkocr.metrics import ErrorCounts  # noqa: E402
from pkocr.testset import SCRIPTS, SOURCES, TestLine, load_testset  # noqa: E402


def tesseract_version() -> str:
    out = subprocess.run(["tesseract", "--version"], capture_output=True, text=True, check=True)
    return (out.stdout or out.stderr).splitlines()[0].strip()


def run_tesseract(line: TestLine, lang: str, psm: int, tessdata_dir: str | None) -> str:
    cmd = ["tesseract", str(line.image), "stdout", "-l", lang, "--psm", str(psm)]
    if tessdata_dir:
        cmd += ["--tessdata-dir", tessdata_dir]
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}  # we parallelise across lines instead
    out = subprocess.run(cmd, capture_output=True, check=True, env=env)
    return out.stdout.decode("utf-8", errors="replace").strip()


def table(groups: dict[str, ErrorCounts]) -> str:
    rows = ["| Subset | Lines | CER | WER |", "|---|---|---|---|"]
    for name, c in groups.items():
        if c.lines:
            rows.append(f"| {name} | {c.lines} | {c.cer:.2%} | {c.wer:.2%} |")
    return "\n".join(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--testset", type=Path, default=Path("data/test"))
    ap.add_argument("--lang", default="urd+eng")
    ap.add_argument("--psm", type=int, default=7, help="7 = treat image as a single text line")
    ap.add_argument("--tessdata-dir", default=None, help="e.g. a tessdata_best checkout")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/benchmarks"))
    args = ap.parse_args()

    lines = load_testset(args.testset)
    if not lines:
        sys.exit(f"No lines in {args.testset / 'labels.tsv'}")
    version = tesseract_version()
    print(f"{version} | lang={args.lang} psm={args.psm} | {len(lines)} lines", file=sys.stderr)

    with ThreadPoolExecutor(args.workers) as pool:
        preds = list(pool.map(lambda l: run_tesseract(l, args.lang, args.psm, args.tessdata_dir), lines))

    groups = {"**All**": ErrorCounts()}
    groups.update({f"script={s}": ErrorCounts() for s in SCRIPTS})
    groups.update({f"source={s}": ErrorCounts() for s in SOURCES})
    records = []
    for line, pred in zip(lines, preds):
        for key in ("**All**", f"script={line.script}", f"source={line.source}"):
            groups[key].add(line.text, pred)
        records.append({"image": str(line.image), "script": line.script, "source": line.source,
                        "reference": line.text, "prediction": pred})

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"tesseract_{stamp}.json"
    summary = {name.strip("*"): {"lines": c.lines, "cer": c.cer, "wer": c.wer}
               for name, c in groups.items() if c.lines}
    out.write_text(json.dumps({
        "engine": version, "lang": args.lang, "psm": args.psm, "tessdata_dir": args.tessdata_dir,
        "testset": str(args.testset), "date": stamp, "summary": summary, "lines": records,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n### Tesseract benchmark ({stamp})\n")
    print(f"`{version}`, `-l {args.lang} --psm {args.psm}`"
          + (f", tessdata: `{args.tessdata_dir}`" if args.tessdata_dir else "") + "\n")
    print(table(groups))
    print(f"\nPer-line predictions: {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
