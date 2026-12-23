"""Training round 6: learn the style of our own handwritten pages. One command, nothing to type.

    python scripts/train_round6.py --pages-root /mnt/e/forcoding/ocr_training/PKoCR_Nano-1.0/data/real

Stage 1/4  fit the word marks (which words are probably wrong) for hand5 on validation lines with typed text, as
           scripts/tune_word_marks.py does -> data/round6/marks.json
Stage 2/4  hand5 reads the practice lines of our handwritten pages with the language helper's handwriting weights.
           Stretches where every word is very likely right are cut out, labelled with that reading. Stretches with a
           word the helper put right (the model alone misread it) are listed twice, if such words proved
           right often enough on the validation lines -> data/handwriting/kept_v3
Stage 3/4  fine-tune hand5 (configs/crnn_v2_ft_hand6.yaml)
Stage 4/4  score hand5 and the new model on the same test lines and pages, with and without the language helper

Labels come from our own model and its language helper (PRD section 0). The held-out handwritten pages, the test
splits and the test pages are never trained on. Every stage shows live progress and time left. Run the same
command again after a stop: finished stages are skipped and a stopped fine-tune resumes from its last save.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_language_helper import HAND, UTR, utr_split  # noqa: E402
from self_train import fine_tune, load_model, score  # noqa: E402
from train_handwriting import read_found, score_handwriting  # noqa: E402
from train_handwriting_real import score_typed  # noqa: E402
from tune_language_helper import errors, log_probs  # noqa: E402
from tune_word_marks import collect, fit, table  # noqa: E402

from pkocr import wordmarks  # noqa: E402
from pkocr.codec import visual_to_text  # noqa: E402
from pkocr.data import read_labels, to_ink  # noqa: E402
from pkocr.langhelp import HANDWRITING, WEIGHTS, LanguageHelper  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.recognizer import Recognizer  # noqa: E402
from pkocr.textnorm import normalize  # noqa: E402

cv2.setNumThreads(0)  # see train_handwriting.py: no OpenCV threads before any fork

KEEP = 0.9        # a word is kept when its chance of being right is at least this (it would get no mark)
MIN_LETTERS = 4   # shorter stretches are not worth cutting out
FIXED_TIMES = 2   # times a stretch with a word the helper put right is listed, when such words are trusted enough
TRUST = 0.93      # how often a kept word the helper changed must be right (on validation lines) to be listed again
WITHOUT_HELPER = 7  # column of wordmarks.signs: does the word stay the same when read without the helper


def stage(n: int, title: str) -> None:
    print(f"\n=== stage {n}/4: {title} ===", flush=True)


# ----------------------------------------------------------------------------- stage 1

def fit_marks(reader: Recognizer, out: Path) -> tuple[np.ndarray, float | None]:
    """Word-mark weights for this model, fitted on validation lines; how right kept words are, from the same lines;
    from which chance a stretch with a word the helper changed is listed again (None: never)."""
    lines = {"UTRSet print": utr_split()[1],
             "UHWR handwriting": read_labels(ROOT / HAND / "uhwr_val.tsv"),
             "PUCIT-OHUL handwriting": read_labels(ROOT / HAND / "ohul_val.tsv")}
    sets = {k: collect(reader, v, f"{k} val", HANDWRITING if "handwriting" in k else None) for k, v in lines.items()}
    x, y = (np.concatenate([s[i] for s in sets.values()]) for i in (0, 1))
    weight = np.concatenate([np.full(len(s[1]), 1000 / len(s[1])) for s in sets.values()])  # each set counts the same
    w = fit(x, y.astype(float), weight)
    table(sets, w, (0.5, 0.9))
    right = {}
    for k, (xs, ys, _) in sets.items():
        kept = wordmarks.chances(xs, w) >= KEEP
        right[k] = {"words_kept": float(kept.mean()), "kept_words_right": float(ys[kept].mean())}
        print(f"  {k}: {kept.mean():.0%} of the words would be kept, {ys[kept].mean():.1%} of those are right")
    # handwriting only: words the helper changed, kept at each chance, and how often they are right
    xs = np.concatenate([s[0] for k, s in sets.items() if "handwriting" in k])
    ys = np.concatenate([s[1] for k, s in sets.items() if "handwriting" in k])
    p, changed, repeat_from = wordmarks.chances(xs, w), xs[:, WITHOUT_HELPER] == 0, None
    for t in (KEEP, 0.95, 0.97):
        k = (p >= t) & changed
        share = float(ys[k].mean()) if k.sum() >= 30 else 0.0
        print(f"  handwriting words the helper changed, chance {t}+: {k.sum():,}, {share:.1%} right")
        if repeat_from is None and share >= TRUST:
            repeat_from = t
    print(f"  stretches with such a word are listed {FIXED_TIMES} times from chance {repeat_from}" if repeat_from
          else "  such words are not trusted enough: every stretch is listed once")
    out.mkdir(parents=True, exist_ok=True)
    (out / "marks.json").write_text(json.dumps({"weights": [round(float(v), 3) for v in w], "keep": KEEP,
                                                "repeat_from": repeat_from, "validation": right}, indent=2))
    print("WEIGHTS =", tuple(round(float(v), 3) for v in w))
    return w, repeat_from


# ----------------------------------------------------------------------------- stage 2

def align(lp: np.ndarray, target: list[int]) -> list[tuple[int, int]] | None:
    """CTC forced alignment: (first, last) output step of each target class. lp: (steps, classes), blank = 0."""
    steps, ext = len(lp), [0]
    for c in target:
        ext += [c, 0]
    states = len(ext)
    if not target or steps < len(target):
        return None
    ext = np.array(ext)
    skip = np.zeros(states, bool)
    skip[2:] = (ext[2:] != 0) & (ext[2:] != ext[:-2])
    neg = -1e30
    score = np.full(states, neg)
    score[0], score[1] = lp[0, 0], lp[0, ext[1]]
    back = np.zeros((steps, states), np.int8)
    for t in range(1, steps):
        stay, step = score, np.r_[neg, score[:-1]]
        jump = np.where(skip, np.r_[neg, neg, score[:-2]], neg)
        choice = np.stack([stay, step, jump])
        back[t] = choice.argmax(0)
        score = choice.max(0) + lp[t, ext]
    s = states - 1 if score[-1] >= score[-2] else states - 2
    if score[s] <= neg / 2:
        return None
    path = np.empty(steps, int)
    for t in range(steps - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans = []
    for i in range(len(target)):
        hit = np.flatnonzero(path == 2 * i + 1)
        if not len(hit):
            return None
        spans.append((int(hit[0]), int(hit[-1])))
    return spans


def stretches(chance: np.ndarray, words: list[tuple[int, int]], visual: str) -> list[tuple[int, int, list[int]]]:
    """(first char, end char, word numbers) of each run of neighbouring words that are all very likely right."""
    out, run = [], []
    for k in [*range(len(words)), None]:
        if k is not None and chance[k] >= KEEP:
            run.append(k)
            continue
        if run:
            s, e = words[run[0]][0], words[run[-1]][1]
            if sum(c.isalpha() for c in visual[s:e]) >= MIN_LETTERS:
                out.append((s, e, run))
        run = []
    return out


def cut_practice(reader: Recognizer, marks: np.ndarray, repeat_from: float | None, lines: Path, out: Path) -> None:
    found = [f for f in read_found(lines) if f["split"] == "practice"]
    (out / "parts").mkdir(parents=True, exist_ok=True)
    rows, words_all, words_kept, fixed_kept, unaligned = [], 0, 0, 0, 0
    bar = Bar("reading your practice pages", len(found), "lines")
    for n, f in enumerate(found, 1):
        strip = cv2.imread(str(lines / f["image"]), cv2.IMREAD_GRAYSCALE)
        ink = to_ink(strip)
        (lp, seen, _), = reader._look([ink])
        (visual, signs, _, _), = reader.word_signs([ink], HANDWRITING)
        words = wordmarks.spans(visual)
        words_all += len(words)
        if not words or not len(signs):
            bar.update(n)
            continue
        chance = wordmarks.chances(signs, marks)
        changed = [part != visual[s:e] for part, (s, e) in zip(wordmarks.counterparts(visual, seen, words), words)]
        frames = align(lp, reader.codec.encode(visual))
        if frames is None:
            unaligned += 1
            bar.update(n)
            continue
        per_frame = strip.shape[1] / len(lp)  # pixels of the strip per output step
        for k, (s, e, run) in enumerate(stretches(chance, words, visual)):
            # cut halfway between the stretch and the letters next to it
            left = 0 if s == 0 else (frames[s - 1][1] + frames[s][0] + 1) / 2
            right = len(lp) if e == len(visual) else (frames[e - 1][1] + frames[e][0] + 1) / 2
            part = strip[:, max(0, int(left * per_frame)): min(strip.shape[1], int(np.ceil(right * per_frame)))]
            if part.shape[1] < 8:
                continue
            rel = f"parts/{Path(f['image']).stem}_{k}.png"
            cv2.imwrite(str(out / rel), part)
            text = visual[s:e]
            fixed = [i for i in run if changed[i]]
            again = repeat_from is not None and bool(fixed) and all(chance[i] >= repeat_from for i in fixed)
            rows.append(f"{rel}\turdu\thandwritten pages\t{normalize(visual_to_text(text))}\t{text}\n"
                        * (FIXED_TIMES if again else 1))
            words_kept += len(run)
            fixed_kept += len(fixed)
        bar.update(n, f"{words_kept:,} of {words_all:,} words kept")
    (out / "labels.tsv").write_text("image\tscript\tsource\ttext\tvisual\n" + "".join(rows), encoding="utf-8")
    training_lines = sum(r.count("\n") for r in rows)
    record = {"lines": len(found), "words": words_all, "words_kept": words_kept, "words_put_right": fixed_kept,
              "stretches": len(rows), "training_lines": training_lines, "lines_not_aligned": unaligned,
              "keep": KEEP, "fixed_times": FIXED_TIMES, "repeat_from": repeat_from}
    (out / "filter.json").write_text(json.dumps(record, indent=2))
    bar.finish(f"{words_kept:,} of {words_all:,} words kept ({words_kept / max(words_all, 1):.0%}), "
               f"{fixed_kept:,} of them put right by the helper, {len(rows):,} stretches cut out, "
               f"{training_lines:,} training lines")


# ----------------------------------------------------------------------------- stage 4

def score_helper(checkpoints: list[Path], helper: Path, run_dir: Path) -> None:
    """Test lines read with the language helper: handwriting with its handwriting weights, print with its own."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sets = {"UTRSet print": (read_labels(ROOT / UTR / "test/labels.tsv"), WEIGHTS),
            "UHWR handwriting": (read_labels(ROOT / HAND / "uhwr_test.tsv"), HANDWRITING),
            "PUCIT-OHUL handwriting": (read_labels(ROOT / HAND / "ohul_test.tsv"), HANDWRITING)}
    res = {}
    for ck in checkpoints:
        model, codec = load_model(ck, device)
        lh = LanguageHelper(helper, codec)
        res[ck.parent.name] = {}
        for k, (lines, w) in sets.items():
            e = errors(lines, lh.decode(log_probs(model, codec, lines, device, f"{ck.parent.name}: {k}"), **w))
            res[ck.parent.name][k] = {"cer": e.cer, "wer": e.wer}
        del model
    print("\nTest lines with the language helper (never trained on). Characters / words wrong, lower is better:\n")
    print("| Model | " + " | ".join(sets) + " |\n|---|" + "---|" * len(sets))
    for name, r in res.items():
        print(f"| {name} | " + " | ".join(f"{r[k]['cer']:.2%} / {r[k]['wer']:.1%}" for k in sets) + " |")
    (run_dir / "score_with_helper.json").write_text(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages-root", type=Path, default=ROOT / "data/real", help="printed pages and splits.tsv")
    ap.add_argument("--model", type=Path, default=ROOT / "runs/crnn_v2_ft_hand5_001/best.pt")
    ap.add_argument("--helper", type=Path, default=ROOT / "data/language/v1.bin")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/crnn_v2_ft_hand6.yaml")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs/crnn_v2_ft_hand6_001")
    args = ap.parse_args()
    for k, v in vars(args).items():
        setattr(args, k, v.resolve())
    own_lines, out, kept = ROOT / "data/handwriting/lines_v1", ROOT / "data/round6", ROOT / "data/handwriting/kept_v3"
    for need in (args.pages_root / "splits.tsv", args.model, args.helper, own_lines / "found.jsonl",
                 ROOT / HAND / "import.json", ROOT / "data/pseudo/v4/labels.tsv", ROOT / "data/round5/uhwr.tsv"):
        if not need.exists():
            sys.exit(f"Missing: {need}")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t0 = time.time()
    reader = None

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
        cut_practice(reader, marks, repeat_from, own_lines, kept)
    del reader
    torch.cuda.empty_cache()

    stage(3, f"fine-tuning ({cfg['train']['total_steps']:,} steps)")
    fine_tune(args.config, args.run_dir)

    stage(4, "scoring")
    checkpoints = [args.model, args.run_dir / "best.pt"]
    score_typed(checkpoints, ROOT / HAND, args.run_dir)
    score_handwriting(checkpoints, own_lines, args.run_dir)
    score_helper(checkpoints, args.helper, args.run_dir)
    score(checkpoints, ROOT / UTR / "test/labels.tsv", args.run_dir, args.pages_root)
    print(f"\nAll done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
