"""Learn from real handwriting with typed text (UHWR and PUCIT-OHUL), in one command.

    python scripts/train_handwriting_real.py --sets /mnt/e/forcoding/ocr_training/PKoCR_Nano-1.0/data/external/handwriting

Stage 1/3  import: every line image is made grayscale and 48 px tall, its text normalised; lines with
           characters the model has no letter for (about 1-2%) are left out. Each set keeps its own
           train / validation / test split:
             UHWR        train.txt / val.txt / test.txt as supplied
             PUCIT-OHUL  train_lines / test_lines as supplied; every 20th writer of train_lines is held out
                         for validation
Stage 2/3  fine-tune (configs/crnn_v2_ft_hand3.yaml): real handwriting, drawn handwriting and printed lines.
           The best checkpoint is chosen on the validation lines; the test lines are never used for it.
Stage 3/3  score the old and new model: characters and words wrong on both handwriting test sets (typed
           text, so these are real error rates), on your own handwritten test pages (real-word share)
           and on printed text.

The project owner confirmed permission to use both sets for this project, commercial use included (2026-12-18).
Every stage shows live progress and time left. Run the same command again after a stop: finished stages
are skipped and a stopped fine-tune resumes from its last save.
"""

import argparse
import json
import os
import re
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import cv2
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from self_train import UTR, fine_tune, load_model, score  # noqa: E402
from train_handwriting import score_handwriting, write  # noqa: E402

from pkocr.charset import load_charset  # noqa: E402
from pkocr.data import LineDataset, read_labels  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.textnorm import normalize  # noqa: E402
from pkocr.training import evaluate  # noqa: E402

cv2.setNumThreads(0)  # see train_handwriting.py: no OpenCV threads before any fork
_X = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"


def stage(n: int, title: str) -> None:
    print(f"\n=== stage {n}/3: {title} ===", flush=True)


def xlsx_rows(path: Path):
    """Cell values of the first sheet, row by row, as {column letter: text}. No spreadsheet library needed."""
    z = zipfile.ZipFile(path)
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).iter(_X + "si"):
            shared.append("".join(t.text or "" for t in si.iter(_X + "t")))
    sheet = sorted(n for n in z.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))[0]
    for row in ET.fromstring(z.read(sheet)).iter(_X + "row"):
        out = {}
        for c in row.iter(_X + "c"):
            col, v = re.match(r"[A-Z]+", c.get("r")).group(), c.find(_X + "v")
            if c.get("t") == "s" and v is not None:
                out[col] = shared[int(v.text)]
            elif c.get("t") == "inlineStr":
                out[col] = "".join(t.text or "" for t in c.iter(_X + "t"))
            elif v is not None:
                out[col] = v.text
        yield out


def sources(sets: Path) -> dict[str, list[tuple[Path, str, str]]]:
    """{split name: [(image, text, source)]} for both sets, as the sets themselves split them."""
    out = {}
    u = sets / "uhwr/UHWR"
    for split in ("train", "val", "test"):
        rows = [ln.rstrip("\n").split("\t", 1) for ln in (u / f"{split}.txt").read_text(encoding="utf-8").splitlines()]
        out[f"uhwr_{split}"] = [(u / p, t, "uhwr") for p, t in (r for r in rows if len(r) == 2)]
    o = sets / "pucit_ohul/PUCIT_OHUL_Dataset"
    for split in ("train", "test"):
        pairs = []
        for r in list(xlsx_rows(o / f"{split}_labels.xlsx"))[1:]:
            name, text = r.get("A"), r.get("B")
            if name and text and (o / f"{split}_lines" / f"{name}.png").exists():
                pairs.append((o / f"{split}_lines" / f"{name}.png", text, "pucit-ohul"))
        if split == "train":  # every 20th writer (file names are writer-line) becomes validation
            writers = sorted({p.stem.split("-")[0] for p, _, _ in pairs}, key=int)
            held = set(writers[::20])
            out["ohul_val"] = [x for x in pairs if x[0].stem.split("-")[0] in held]
            pairs = [x for x in pairs if x[0].stem.split("-")[0] not in held]
        out[f"ohul_{split}"] = pairs
    return out


def import_sets(sets: Path, out: Path) -> None:
    charset = set(load_charset())
    parts = sources(sets)
    total = sum(len(v) for v in parts.values())
    bar, done, report = Bar("importing handwriting", total, "lines"), 0, {}
    for name, items in parts.items():
        (out / name).mkdir(parents=True, exist_ok=True)
        rows, skipped = [], 0
        for img_path, text, source in items:
            done += 1
            text = normalize(text)
            img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
            if not text or img is None or any(c not in charset for c in text):
                skipped += 1
                continue
            h, w = img.shape
            img = cv2.resize(img, (max(4, round(w * 48 / h)), 48), interpolation=cv2.INTER_AREA)
            rel = f"{name}/{source}{img_path.stem.replace('_', '-')}_{len(rows):05d}.png"
            cv2.imwrite(str(out / rel), img)
            rows.append(f"{rel}\turdu\t{source}\t{text}\n")
            if done % 200 == 0:
                bar.update(done)
        write(out / f"{name}.tsv", "image\tscript\tsource\ttext\n" + "".join(rows))
        report[name] = {"lines": len(rows), "left_out": skipped}
    write(out / "import.json", json.dumps(report, indent=2))
    bar.finish(", ".join(f"{k} {v['lines']:,}" for k, v in report.items()))


def score_typed(checkpoints: list[Path], lines: Path, run_dir: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for ck in checkpoints:
        model, codec = load_model(ck, device)
        for name in ("uhwr_test", "ohul_test"):
            ds = LineDataset(read_labels(lines / f"{name}.tsv"), codec)
            bar = Bar(f"{ck.parent.name} on {name}", 1, "batches")

            def tick(b, n, bar=bar):
                bar.total = n
                bar.update(b)

            r = evaluate(model, ds, codec, device, num_workers=4, on_batch=tick)["summary"]["all"]
            bar.finish(f"characters wrong {r['cer']:.2%}, words wrong {r['wer']:.2%}")
            results.setdefault(str(ck), {})[name] = r
    write(run_dir / "score_handwriting_typed.json", json.dumps(results, indent=2))
    print("\nHandwriting test lines with typed text (never trained on). Lower is better:\n")
    print("| Model | UHWR characters wrong | UHWR words wrong | PUCIT-OHUL characters wrong | PUCIT-OHUL words wrong |")
    print("|---|---|---|---|---|")
    for ck, r in results.items():
        u, o = r["uhwr_test"], r["ohul_test"]
        print(f"| {Path(ck).parent.name} | {u['cer']:.2%} | {u['wer']:.2%} | {o['cer']:.2%} | {o['wer']:.2%} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", type=Path, default=ROOT / "data/external/handwriting", help="the unpacked datasets")
    ap.add_argument("--lines", type=Path, default=ROOT / "data/handwriting/real_v1", help="imported lines go here")
    ap.add_argument("--own-lines", type=Path, default=ROOT / "data/handwriting/lines_v1",
                    help="lines of your own handwritten pages (from train_handwriting.py)")
    ap.add_argument("--pages-root", type=Path, default=ROOT / "data/real", help="printed pages, for the score")
    ap.add_argument("--init", type=Path, default=ROOT / "runs/crnn_v2_ft_hand2_001/best.pt", help="the 'before' model")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/crnn_v2_ft_hand3.yaml")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs/crnn_v2_ft_hand3_001")
    ap.add_argument("--skip-printed-score", action="store_true")
    args = ap.parse_args()
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, v.resolve())
    t0 = time.time()

    stage(1, "importing the handwriting sets")
    if (args.lines / "import.json").exists():
        print(f"  already done ({args.lines})")
    else:
        import_sets(args.sets, args.lines)
    for k, v in json.loads((args.lines / "import.json").read_text(encoding="utf-8")).items():
        print(f"  {k}: {v['lines']:,} lines ({v['left_out']} left out)")

    import yaml
    steps = yaml.safe_load(args.config.read_text(encoding="utf-8"))["train"]["total_steps"]
    stage(2, f"fine-tuning ({steps:,} steps)")
    fine_tune(args.config, args.run_dir)

    stage(3, "scoring")
    checkpoints = [args.init, args.run_dir / "best.pt"]
    score_typed(checkpoints, args.lines, args.run_dir)
    if (args.own_lines / "found.jsonl").exists():
        score_handwriting(checkpoints, args.own_lines, args.run_dir)
    if not args.skip_printed_score:
        score(checkpoints, ROOT / UTR / "test/labels.tsv", args.run_dir, args.pages_root)
    print(f"\nAll done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
