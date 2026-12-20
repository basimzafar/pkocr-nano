"""Training round 5: cleaner typed answers, rarer letters, slanted lines, longer. One command, nothing to type.

    python scripts/train_round5.py --pages-root /mnt/e/forcoding/ocr_training/PKoCR_Nano-1.0/data/real

Stage 1/3  crnn_v2_ft_hand4 reads the typed training lines. Lines whose typed answer clearly belongs to another
           picture are left out, and lines with rarer letters are listed 2 or 3 times -> data/round5
Stage 2/3  fine-tune hand4 (configs/crnn_v2_ft_hand5.yaml)
Stage 3/3  score hand4 and the new model on the same test lines and pages

The model's reading is only compared with the typed answer here; it is never used as an answer itself. Test
pages and test splits are never trained on. Every stage shows live progress and time left. Run the same command
again after a stop: finished stages are skipped and a stopped fine-tune resumes from its last save.
"""

import argparse
import json
import os
import sys
import time
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_language_helper import HAND, utr_split  # noqa: E402
from self_train import UTR, fine_tune, score  # noqa: E402
from train_handwriting import score_handwriting  # noqa: E402
from train_handwriting_real import score_typed  # noqa: E402

from pkocr.data import Line, load_image, read_labels  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.recognizer import Recognizer  # noqa: E402

cv2.setNumThreads(0)  # see train_handwriting.py: no OpenCV threads before any fork

MATCH = 0.5    # below this likeness to the model's reading, the typed answer is for another picture
MIN_LETTERS = 8  # shorter lines can't be judged
COMMON = 0.01  # a letter that makes up less than this share of all letters is rare
MOST = 3       # times a line can be listed


def stage(n: int, title: str) -> None:
    print(f"\n=== stage {n}/3: {title} ===", flush=True)


def letters(text: str) -> str:
    return "".join(c for c in text if c.isalnum())


def wrong_answer(typed: str, read: str) -> bool:
    """Does the typed text belong to another picture (or was it typed twice)?"""
    t, r = letters(typed), letters(read)
    if len(t) < MIN_LETTERS:
        return False
    half = len(t) // 2
    if len(t) % 2 == 0 and len(t) >= 2 * MIN_LETTERS and t[:half] == t[half:]:
        return True
    return SequenceMatcher(None, t, r, autojunk=False).ratio() < MATCH


def times_listed(texts: list[str]) -> list[int]:
    """1 for ordinary lines, up to MOST for lines with a rare letter. Letters seen under 20 times (foreign signs
    and typing slips) don't count."""
    count = Counter(c for t in texts for c in letters(t))
    total = sum(count.values())
    often = {c: min(MOST, round((COMMON * total / n) ** 0.5)) for c, n in count.items() if n >= 20}
    return [max([1, *(often.get(c, 1) for c in letters(t))]) for t in texts]


def write_lines(path: Path, lines: list[Line], times: list[int]) -> None:
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8", newline="\n") as f:
        f.write("image\tscript\tsource\ttext\n")
        for ln, n in zip(lines, times):
            f.write(f"{Path(os.path.relpath(ln.image, path.parent)).as_posix()}\t{ln.script}\t"
                    f"{ln.meta.get('source', '')}\t{ln.text}\n" * n)
    tmp.replace(path)


def prepare(checkpoint: Path, helper: Path, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    train, val = utr_split()
    sets = {"print": train, "uhwr": read_labels(ROOT / HAND / "uhwr_train.tsv"),
            "ohul": read_labels(ROOT / HAND / "ohul_train.tsv")}
    write_lines(out / "print_val.tsv", val, [1] * len(val))
    reader = Recognizer(checkpoint, helper=helper)
    record = {"model": str(checkpoint), "left_out": {}}
    for name, lines in sets.items():
        lines = sorted(lines, key=lambda ln: (ln.image.stat().st_size, ln.image.name))
        good, bad, bar = [], [], Bar(f"checking {name}", len(lines), "lines")
        for b in range(0, len(lines), 32):
            part = lines[b: b + 32]
            for ln, read in zip(part, reader.read_images([load_image(ln.image) for ln in part])):
                if wrong_answer(ln.text, read):
                    bad.append({"image": ln.image.name, "typed": ln.text, "read": read})
                else:
                    good.append(ln)
            bar.update(b + len(part))
        times = times_listed([ln.text for ln in good])
        write_lines(out / f"{name}.tsv", good, times)
        record["left_out"][name] = bad
        bar.finish(f"{len(good):,} lines kept, {len(bad)} left out (wrong typed answer), "
                   f"{sum(n > 1 for n in times):,} with rarer letters repeated")
    (out / "check.json").write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages-root", type=Path, default=ROOT / "data/real", help="printed pages and splits.tsv")
    ap.add_argument("--model", type=Path, default=ROOT / "runs/crnn_v2_ft_hand4_001/best.pt")
    ap.add_argument("--helper", type=Path, default=ROOT / "data/language/v1.bin")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/crnn_v2_ft_hand5.yaml")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs/crnn_v2_ft_hand5_001")
    args = ap.parse_args()
    for k, v in vars(args).items():
        setattr(args, k, v.resolve())
    own_lines, out = ROOT / "data/handwriting/lines_v1", ROOT / "data/round5"
    for need in (args.pages_root / "splits.tsv", args.model, args.helper, own_lines / "found.jsonl",
                 ROOT / HAND / "import.json", ROOT / "data/pseudo/v4/labels.tsv",
                 ROOT / "data/handwriting/kept_v2/labels.tsv"):
        if not need.exists():
            sys.exit(f"Missing: {need}")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t0 = time.time()

    stage(1, "checking the typed answers of the training lines")
    if (out / "check.json").exists():
        print(f"  already done ({out})")
    else:
        prepare(args.model, args.helper, out)

    stage(2, f"fine-tuning ({cfg['train']['total_steps']:,} steps)")
    fine_tune(args.config, args.run_dir)

    stage(3, "scoring")
    checkpoints = [args.model, args.run_dir / "best.pt"]
    score_typed(checkpoints, ROOT / HAND, args.run_dir)
    score_handwriting(checkpoints, own_lines, args.run_dir)
    score(checkpoints, ROOT / UTR / "test/labels.tsv", args.run_dir, args.pages_root)
    print(f"\nAll done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
