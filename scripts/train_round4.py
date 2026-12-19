"""One more round on our own pages: better handwriting, newspapers won back. One command, nothing to type.

    python scripts/train_round4.py --pages-root /mnt/e/forcoding/ocr_training/PKoCR_Nano-1.0/data/real

Stage 1/4  crnn_v2_ft_hand3 (our best handwriting reader) reads our handwritten practice pages again; the parts
           that read as real Urdu words are cut out and labelled with its reading -> data/handwriting/kept_v2
Stage 2/4  crnn_v2_ft_photo (our best newspaper reader) reads our printed practice pages again; only confident
           lines are kept -> data/pseudo/v4
Stage 3/4  fine-tune hand3 (configs/crnn_v2_ft_hand4.yaml) on those, real and drawn handwriting, and printed lines
Stage 4/4  score the print model, hand3 and the new model on handwriting and printed text

Labels come from our own models or from people (PRD section 0). Test pages and test splits are never trained on.
Every stage shows live progress and time left. Run the same command again after a stop: finished stages are
skipped and a stopped fine-tune resumes from its last save.
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from self_train import UTR, find_all_lines, fine_tune, read_and_filter, score  # noqa: E402
from train_handwriting import keep_readable, score_handwriting  # noqa: E402
from train_handwriting_real import score_typed  # noqa: E402

from pkocr.progress import duration  # noqa: E402

cv2.setNumThreads(0)  # see train_handwriting.py: no OpenCV threads before any fork


def stage(n: int, title: str) -> None:
    print(f"\n=== stage {n}/4: {title} ===", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages-root", type=Path, default=ROOT / "data/real", help="printed pages and splits.tsv")
    ap.add_argument("--hand-model", type=Path, default=ROOT / "runs/crnn_v2_ft_hand3_001/best.pt")
    ap.add_argument("--print-model", type=Path, default=ROOT / "runs/crnn_v2_ft_photo_001/best.pt")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/crnn_v2_ft_hand4.yaml")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs/crnn_v2_ft_hand4_001")
    args = ap.parse_args()
    for k, v in vars(args).items():
        setattr(args, k, v.resolve())
    own_lines, kept = ROOT / "data/handwriting/lines_v1", ROOT / "data/handwriting/kept_v2"
    typed, pseudo = ROOT / "data/handwriting/real_v1", ROOT / "data/pseudo/v4"
    for need in (args.pages_root / "splits.tsv", args.hand_model, args.print_model, own_lines / "found.jsonl",
                 typed / "import.json"):
        if not need.exists():
            sys.exit(f"Missing: {need}")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    calib_every = next(r["val_every"] for r in cfg["data"]["real"] if "utrset" in r["labels"].lower())
    t0 = time.time()

    stage(1, "reading your handwritten practice pages again")
    if (kept / "labels.tsv").exists():
        print(f"  already done ({kept})")
    else:
        keep_readable(args.hand_model, own_lines, kept, 0.8)

    stage(2, "reading your printed practice pages again")
    if (pseudo / "labels.tsv").exists():
        print(f"  already done ({pseudo})")
    else:
        if not (pseudo / "found.jsonl").exists():
            find_all_lines(args.pages_root, args.pages_root / "splits.tsv", pseudo)
        read_and_filter(args.print_model, pseudo, 0.03, calib_every)

    stage(3, f"fine-tuning ({cfg['train']['total_steps']:,} steps)")
    fine_tune(args.config, args.run_dir)

    stage(4, "scoring")
    checkpoints = [args.print_model, args.hand_model, args.run_dir / "best.pt"]
    score_typed(checkpoints, typed, args.run_dir)
    score_handwriting(checkpoints, own_lines, args.run_dir)
    score(checkpoints, ROOT / UTR / "test/labels.tsv", args.run_dir, args.pages_root)
    print(f"\nAll done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
