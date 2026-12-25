"""Training round 7: learn from all our own pages again, now with the language helper's corrections. Nothing to type.

    python scripts/train_round7.py --pages-root /mnt/e/forcoding/ocr_training/PKoCR_Nano-1.0/data/real

Stage 1/5  fit the word marks (which words are probably wrong) for hand6 on validation lines -> data/round7/marks.json
Stage 2/5  hand6 and the language helper read our handwritten practice pages; stretches where every word is very
           likely right are cut out and labelled with that reading -> data/handwriting/kept_v4
Stage 3/5  the same for our printed practice pages (books and newspapers) -> data/pseudo/v5
Stage 4/5  fine-tune hand6 (configs/crnn_v2_ft_hand7.yaml)
Stage 5/5  score hand6 and the new model on the same test lines and pages, with and without the language helper

Labels come from our own model and its language helper (PRD section 0). Held-out handwritten pages, test splits and
test pages are never trained on. Every stage shows live progress and time left. Run the same command again after a
stop: finished stages are skipped and a stopped fine-tune resumes from its last save.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_language_helper import HAND, UTR  # noqa: E402
from self_train import fine_tune, load_width, score, script_of  # noqa: E402
from train_handwriting import read_found, score_handwriting  # noqa: E402
from train_handwriting_real import score_typed  # noqa: E402
from train_round6 import FIXED_TIMES, KEEP, align, fit_marks, score_helper, stretches  # noqa: E402

from pkocr import wordmarks  # noqa: E402
from pkocr.codec import has_arabic, visual_to_text  # noqa: E402
from pkocr.data import to_ink  # noqa: E402
from pkocr.langhelp import HANDWRITING  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.recognizer import Recognizer  # noqa: E402
from pkocr.textnorm import normalize  # noqa: E402

cv2.setNumThreads(0)  # see train_handwriting.py: no OpenCV threads before any fork


def stage(n: int, title: str) -> None:
    print(f"\n=== stage {n}/5: {title} ===", flush=True)


def cut_likely(reader: Recognizer, marks: np.ndarray, found: list[dict], lines: Path, out: Path, title: str,
               helper_weights: dict | None = None, repeat_from: float | None = None, batch: int = 32) -> dict:
    """Cut out the stretches whose words are all very likely right, labelled with the helper's reading. Stretches with
    a word the helper changed are listed FIXED_TIMES times from the chance `repeat_from` (None: never)."""
    (out / "parts").mkdir(parents=True, exist_ok=True)
    found = sorted(found, key=lambda f: load_width(lines / f["image"]))  # similar widths together: less padding
    rows, count = [], {"lines": len(found), "words": 0, "words_kept": 0, "words_put_right": 0, "lines_not_aligned": 0}
    bar = Bar(title, len(found), "lines")
    for b in range(0, len(found), batch):
        part = found[b: b + batch]
        strips = [cv2.imread(str(lines / f["image"]), cv2.IMREAD_GRAYSCALE) for f in part]
        inks = [to_ink(s) for s in strips]
        for f, strip, (lp, seen, _), (visual, signs, _, _) in zip(part, strips, reader._look(inks),
                                                                  reader.word_signs(inks, helper_weights)):
            words = wordmarks.spans(visual)
            count["words"] += len(words)
            if not words or not len(signs):
                continue
            chance = wordmarks.chances(signs, marks)
            runs = stretches(chance, words, visual)
            if not runs:
                continue
            frames = align(lp, reader.codec.encode(visual))
            if frames is None:
                count["lines_not_aligned"] += 1
                continue
            changed = [w != visual[s:e] for w, (s, e) in zip(wordmarks.counterparts(visual, seen, words), words)]
            per_frame = strip.shape[1] / len(lp)  # pixels of the strip per output step
            for k, (s, e, run) in enumerate(runs):
                reading = visual[s:e]
                text = normalize(visual_to_text(reading))
                if not has_arabic(text) or "\t" in text:
                    continue
                if len(run) == len(words):  # the whole line: no need for a second picture
                    image = Path(os.path.relpath(lines / f["image"], out)).as_posix()
                else:  # cut halfway between the stretch and the letters next to it
                    left = 0 if s == 0 else (frames[s - 1][1] + frames[s][0] + 1) / 2
                    right = len(lp) if e == len(visual) else (frames[e - 1][1] + frames[e][0] + 1) / 2
                    piece = strip[:, max(0, int(left * per_frame)): min(strip.shape[1], int(np.ceil(right * per_frame)))]
                    if piece.shape[1] < 8:
                        continue
                    image = f"parts/{Path(f['image']).stem}_{k}.png"
                    cv2.imwrite(str(out / image), piece)
                fixed = [i for i in run if changed[i]]
                again = repeat_from is not None and bool(fixed) and all(chance[i] >= repeat_from for i in fixed)
                source = f.get("source", "handwritten pages")
                rows += [f"{image}\t{script_of(text)}\t{source}\t{text}\t{reading}\n"] * (FIXED_TIMES if again else 1)
                count["words_kept"] += len(run)
                count["words_put_right"] += len(fixed)
        bar.update(b + len(part), f"{count['words_kept']:,} of {count['words']:,} words kept")
    count |= {"training_lines": len(rows), "keep": KEEP, "repeat_from": repeat_from}
    (out / "filter.json").write_text(json.dumps(count, indent=2))
    tmp = out / "labels.tmp"  # labels.tsv marks the stage as done: written last
    tmp.write_text("image\tscript\tsource\ttext\tvisual\n" + "".join(rows), encoding="utf-8")
    tmp.replace(out / "labels.tsv")
    bar.finish(f"{count['words_kept']:,} of {count['words']:,} words kept, {count['words_put_right']:,} of them put "
               f"right by the helper, {len(rows):,} training lines")
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages-root", type=Path, default=ROOT / "data/real", help="printed pages and splits.tsv")
    ap.add_argument("--model", type=Path, default=ROOT / "runs/crnn_v2_ft_hand6_001/best.pt")
    ap.add_argument("--helper", type=Path, default=ROOT / "data/language/v1.bin")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/crnn_v2_ft_hand7.yaml")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs/crnn_v2_ft_hand7_001")
    args = ap.parse_args()
    for k, v in vars(args).items():
        setattr(args, k, v.resolve())
    own_lines, print_lines = ROOT / "data/handwriting/lines_v1", ROOT / "data/pseudo/v4"
    out, kept, printed = ROOT / "data/round7", ROOT / "data/handwriting/kept_v4", ROOT / "data/pseudo/v5"
    for need in (args.pages_root / "splits.tsv", args.model, args.helper, own_lines / "found.jsonl",
                 print_lines / "found.jsonl", ROOT / HAND / "import.json", ROOT / "data/round5/uhwr.tsv"):
        if not need.exists():
            sys.exit(f"Missing: {need}")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t0, reader = time.time(), None

    stage(1, "fitting the word marks for this model")
    if (out / "marks.json").exists():
        saved = json.loads((out / "marks.json").read_text())
        marks, repeat_from = np.array(saved["weights"]), saved["repeat_from"]
        print(f"  already done ({out / 'marks.json'})")
    else:
        reader = Recognizer(args.model, helper=args.helper)
        marks, repeat_from = fit_marks(reader, out)

    stage(2, "reading your handwritten practice pages again")
    if (kept / "labels.tsv").exists():
        print(f"  already done ({kept})")
    else:
        reader = reader or Recognizer(args.model, helper=args.helper)
        practice = [f for f in read_found(own_lines) if f["split"] == "practice"]
        cut_likely(reader, marks, practice, own_lines, kept, "reading handwriting", HANDWRITING, repeat_from)

    stage(3, "reading your printed practice pages again")
    if (printed / "labels.tsv").exists():
        print(f"  already done ({printed})")
    else:
        reader = reader or Recognizer(args.model, helper=args.helper)
        cut_likely(reader, marks, read_found(print_lines), print_lines, printed, "reading printed pages")
    del reader
    torch.cuda.empty_cache()

    stage(4, f"fine-tuning ({cfg['train']['total_steps']:,} steps)")
    fine_tune(args.config, args.run_dir)

    stage(5, "scoring")
    checkpoints = [args.model, args.run_dir / "best.pt"]
    score_typed(checkpoints, ROOT / HAND, args.run_dir)
    score_handwriting(checkpoints, own_lines, args.run_dir)
    score(checkpoints, ROOT / UTR / "test/labels.tsv", args.run_dir, args.pages_root)
    score_helper(checkpoints, args.helper, args.run_dir)
    print(f"\nAll done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
