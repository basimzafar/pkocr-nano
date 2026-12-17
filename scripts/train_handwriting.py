"""Teach the model handwriting: one command, nothing to type.

    python scripts/train_handwriting.py --pages /mnt/e/forcoding/ocr_training/handwritten

Stage 1/6  cut the lines out of the photographed pages (pkocr.handlines). Every 6th page, starting with the
           3rd, is kept aside as a test page and never trained on.
Stage 2/6  draw handwriting-like lines with known text from our own corpus and fonts (pkocr.synth.handwriting)
Stage 3/6  round 1: fine-tune on them, mixed with the printed lines so printed text isn't forgotten
Stage 4/6  the round-1 model reads the practice pages; the parts of lines that read as real Urdu words are cut
           out and labelled with the model's own reading
Stage 5/6  round 2: fine-tune again with those real handwritten parts added
Stage 6/6  score the old model and both rounds on the test handwriting pages and on printed text

The pages have no typed text, so handwriting is scored by the share of words read that are real Urdu words
(pkocr.wordcheck). That compares models; it is not an error rate.

Every stage shows live progress and time left. Run the same command again after a stop: finished stages are
skipped and a stopped fine-tune resumes from its last save.
"""

import argparse
import json
import multiprocessing as mp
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

from self_train import UTR, fine_tune, load_model, read_with_confidence, score  # noqa: E402

from pkocr.charset import load_charset  # noqa: E402
from pkocr.codec import has_arabic, visual_to_text  # noqa: E402
from pkocr.data import to_ink  # noqa: E402
from pkocr.handlines import hand_line_images  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.textnorm import normalize  # noqa: E402
from pkocr.wordcheck import known_share, load_words  # noqa: E402

# Stage 2 forks helper processes. If OpenCV has started its own threads by then (stage 1), the helpers wait
# for those threads forever, because a fork doesn't copy them.
cv2.setNumThreads(0)

SHARD = 250
_state: dict = {}


def stage(n: int, title: str) -> None:
    print(f"\n=== stage {n}/6: {title} ===", flush=True)


def write(path: Path, text: str) -> None:
    """All or nothing, so a stop can't leave a half-written file that looks finished."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- stage 1

def cut_pages(pages: Path, out: Path) -> None:
    files = sorted(p for p in pages.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    if len(files) < 4:
        sys.exit(f"{pages}: found {len(files)} page photos, need at least 4")
    (out / "lines").mkdir(parents=True, exist_ok=True)
    found, bar = [], Bar("cutting lines", len(files), "pages")
    for k, f in enumerate(files, 1):
        img = cv2.imread(str(f))
        if img is None:
            print(f"\n  skipped unreadable page {f.name}")
            continue
        for n, (strip, box) in enumerate(hand_line_images(img), 1):
            rel = f"lines/hand{k:03d}_l{n:03d}.png"
            cv2.imwrite(str(out / rel), strip)
            found.append({"image": rel, "page": f.name, "split": "test" if k % 6 == 3 else "practice",
                          "box": [int(v) for v in box]})
        bar.update(k, f"{len(found):,} lines")
    write(out / "found.jsonl", "".join(json.dumps(f) + "\n" for f in found))
    tests = len({f["page"] for f in found if f["split"] == "test"})
    bar.finish(f"{len(found):,} lines on {len(files)} pages ({tests} pages kept aside for testing)")


# ----------------------------------------------------------------------------- stage 2

def _start_worker() -> None:
    from pkocr.synth.render import setup_fonts  # Pango must start after the fork
    setup_fonts(ROOT / "data/fonts")


def _draw_shard(args: tuple[int, int, Path]) -> int:
    from pkocr.synth.handwriting import dialogue_text, handwritten_line
    from pkocr.synth.render import RenderError
    shard, seed, out = args
    corpus, charset, rows = _state["corpus"], _state["charset"], []
    for i in range(SHARD):
        rng = np.random.default_rng([seed, shard, i])
        for _ in range(50):
            text, above, below = (normalize(dialogue_text(corpus.sentence(rng), rng)) for _ in range(3))
            if not text or not has_arabic(text) or any(c not in charset for c in text):
                continue
            try:
                img, visual = handwritten_line(text, (above, below), rng)
            except RenderError:
                continue
            img = cv2.resize(img, (max(4, round(img.shape[1] * 48 / img.shape[0])), 48), interpolation=cv2.INTER_AREA)
            if img.shape[1] > 2000:
                continue
            rel = f"images/hw{shard:04d}_{i:03d}.png"
            cv2.imwrite(str(out / rel), img)
            rows.append(f"{rel}\turdu\thandwriting\t{text}\t{visual}\n")
            break
    write(out / "shards" / f"{shard:04d}.tsv", "".join(rows))
    return len(rows)


def draw_handwriting(out: Path, count: int, seed: int) -> None:
    from pkocr.synth.text import Corpus
    for d in ("images", "shards"):
        (out / d).mkdir(parents=True, exist_ok=True)
    shards = -(-count // SHARD)
    todo = [s for s in range(shards) if not (out / "shards" / f"{s:04d}.tsv").exists()]
    print("  loading the text collection...", flush=True)
    _state.update(corpus=Corpus(ROOT / "data/corpus/ur.txt"), charset=set(load_charset()))
    bar, done = Bar("drawing handwriting", len(todo) * SHARD, "lines"), 0
    with mp.get_context("fork").Pool(max(1, (os.cpu_count() or 2) - 2), _start_worker) as pool:
        for _ in pool.imap_unordered(_draw_shard, [(s, seed, out) for s in todo]):
            done += SHARD
            bar.update(done)
    _state.clear()
    rows = "".join((out / "shards" / f"{s:04d}.tsv").read_text(encoding="utf-8") for s in range(shards))
    write(out / "labels.tsv", "image\tscript\tsource\ttext\tvisual\n" + rows)
    bar.finish(f"{rows.count(chr(10)):,} lines -> {out}")


# ----------------------------------------------------------------------------- stage 4

def confident_runs(peaks: np.ndarray, classes: np.ndarray, codec, vocabulary, min_conf: float) -> list[tuple[int, int, str]]:
    """Parts of one line worth learning from: (first frame, last frame, visual-order text) for every run of
    neighbouring words that are all real Urdu words read with confidence. One short word proves little
    (many wrong readings happen to be short words), so a run needs a word of 4+ letters and 7+ letters in all."""
    chars = []  # [character, first frame, last frame, confidence]
    prev = 0
    for t, c in enumerate(classes):
        if c and c != prev:
            chars.append([codec.chars[c - 1], t, t, peaks[t]])
        elif c and chars:
            chars[-1][2], chars[-1][3] = t, max(chars[-1][3], peaks[t])
        prev = c
    words, word = [], []
    for ch in chars + [[" ", len(classes) - 1, len(classes) - 1, 1.0]]:
        if ch[0] == " ":
            if word:
                words.append((word, ch[1]))  # with the frame of the space after it
            word = []
        else:
            word.append(ch)
    runs, run = [], []

    def close():
        letters = [sum(c[0].isalpha() for c in w) for w, _, _ in run]
        if run and max(letters) >= 4 and sum(letters) >= 7:
            runs.append((run[0][1], run[-1][2], " ".join("".join(c[0] for c in w) for w, _, _ in run)))
        run.clear()

    before = 0
    for word, after in words:
        known, total = known_share([visual_to_text("".join(c[0] for c in word))], vocabulary)
        good = total == 1 and known == 1 and np.mean([c[3] for c in word]) >= min_conf and min(c[3] for c in word) >= 0.4
        if good:
            run.append((word, before, after))
        else:
            close()
        before = after
    close()
    return runs


@torch.no_grad()
def keep_readable(init: Path, lines: Path, out: Path, min_conf: float) -> int:
    """Cut the readable parts out of the practice lines, labelled with the model's own reading."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    found = [f for f in read_found(lines) if f["split"] == "practice"]
    model, codec = load_model(init, device)
    model.eval()
    vocabulary = load_words(ROOT / "data/corpus/ur.txt", ROOT / "data/corpus/ur_words.txt")
    (out / "parts").mkdir(parents=True, exist_ok=True)
    rows, bar = [], Bar("reading your practice pages", len(found), "lines")
    for n, f in enumerate(found, 1):
        strip = cv2.imread(str(lines / f["image"]), cv2.IMREAD_GRAYSCALE)
        x = torch.from_numpy(to_ink(strip))[None, None].to(device)
        probs = model(x).float().softmax(-1)[:, 0].cpu().numpy()
        scale = strip.shape[1] / len(probs)  # pixels of the strip per output frame
        for k, (t0, t1, visual) in enumerate(confident_runs(probs.max(-1), probs.argmax(-1), codec, vocabulary, min_conf)):
            part = strip[:, max(0, int(t0 * scale)): int((t1 + 1) * scale) + 1]
            rel = f"parts/{Path(f['image']).stem}_{k}.png"
            cv2.imwrite(str(out / rel), part)
            rows.append(f"{rel}\turdu\thandwritten pages\t{normalize(visual_to_text(visual))}\t{visual}\n")
        bar.update(n, f"{len(rows):,} readable parts")
    write(out / "filter.json", json.dumps({"init": str(init), "min_confidence": min_conf, "lines": len(found),
                                           "parts": len(rows)}, indent=2))
    write(out / "labels.tsv", "image\tscript\tsource\ttext\tvisual\n" + "".join(rows))
    bar.finish(f"{len(rows):,} readable parts of {len(found):,} lines kept")
    return len(rows)


def read_found(lines: Path) -> list[dict]:
    return [json.loads(x) for x in (lines / "found.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


# ----------------------------------------------------------------------------- stage 6

def score_handwriting(checkpoints: list[Path], lines: Path, run_dir: Path) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    found = [f for f in read_found(lines) if f["split"] == "test"]
    vocabulary = load_words(ROOT / "data/corpus/ur.txt", ROOT / "data/corpus/ur_words.txt")
    results = {}
    for ck in checkpoints:
        model, codec = load_model(ck, device)
        got = read_with_confidence(model, codec, [lines / f["image"] for f in found], device, f"{ck.parent.name} reading")
        known, total = known_share([visual_to_text(v) for v, _ in got], vocabulary)
        texts = [visual_to_text(v) for v, _ in got]
        long_known, long_total = known_share([" ".join(w for w in t.split() if len(w) >= 4) for t in texts], vocabulary)
        results[str(ck)] = {"long_share": long_known / max(long_total, 1), "known_words": known, "words": total, "share": known / max(total, 1),
                            "mean_confidence": float(np.mean([c for _, c in got]))}
    write(run_dir / "score_handwriting.json", json.dumps(results, indent=2))
    print(f"\nYour handwritten test pages, {len(found):,} lines (never trained on). Share of words read that are real "
          "Urdu words. Higher is better:\n")
    print("| Model | Real words | Real words, 4+ letters | Words read |\n|---|---|---|---|")
    for ck, r in results.items():
        print(f"| {Path(ck).parent.name} | {r['share']:.2%} | {r['long_share']:.2%} | {r['words']:,} |")


def steps(config: Path) -> int:
    return yaml.safe_load(config.read_text(encoding="utf-8"))["train"]["total_steps"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages", type=Path, default=ROOT.parent / "handwritten", help="folder of handwritten page photos")
    ap.add_argument("--pages-root", type=Path, default=ROOT / "data/real", help="printed pages, for the score")
    ap.add_argument("--init", type=Path, default=ROOT / "runs/crnn_v2_ft_photo_001/best.pt", help="the 'before' model")
    ap.add_argument("--lines", type=Path, default=ROOT / "data/handwriting/lines_v1")
    ap.add_argument("--drawn", type=Path, default=ROOT / "data/handwriting/drawn_v1")
    ap.add_argument("--kept", type=Path, default=ROOT / "data/handwriting/kept_v1")
    ap.add_argument("--count", type=int, default=100000, help="handwriting-like lines to draw")
    ap.add_argument("--config1", type=Path, default=ROOT / "configs/crnn_v2_ft_hand1.yaml")
    ap.add_argument("--config2", type=Path, default=ROOT / "configs/crnn_v2_ft_hand2.yaml")
    ap.add_argument("--run1", type=Path, default=ROOT / "runs/crnn_v2_ft_hand1_001")
    ap.add_argument("--run2", type=Path, default=ROOT / "runs/crnn_v2_ft_hand2_001")
    ap.add_argument("--min-conf", type=float, default=0.8)
    ap.add_argument("--skip-printed-score", action="store_true")
    args = ap.parse_args()
    for k, v in vars(args).items():
        if isinstance(v, Path):
            setattr(args, k, v.resolve())
    t0 = time.time()

    stage(1, "cutting the lines out of your handwritten pages")
    if (args.lines / "found.jsonl").exists():
        print(f"  already done ({args.lines})")
    else:
        cut_pages(args.pages, args.lines)

    stage(2, f"drawing {args.count:,} handwriting-like lines with known text")
    if (args.drawn / "labels.tsv").exists():
        print(f"  already done ({args.drawn})")
    else:
        draw_handwriting(args.drawn, args.count, seed=20261216)

    stage(3, f"round 1, learning from the drawn lines ({steps(args.config1):,} steps)")
    fine_tune(args.config1, args.run1)

    stage(4, "reading your practice pages and keeping the parts that make sense")
    if (args.kept / "labels.tsv").exists():
        kept = len((args.kept / "labels.tsv").read_text(encoding="utf-8").splitlines()) - 1
        print(f"  already done ({kept:,} parts kept)")
    else:
        kept = keep_readable(args.run1 / "best.pt", args.lines, args.kept, args.min_conf)

    checkpoints = [args.init, args.run1 / "best.pt"]
    stage(5, f"round 2, adding your real handwriting ({steps(args.config2):,} steps)")
    if kept < 30:
        print(f"  skipped: only {kept} parts were readable enough to learn from")
    else:
        fine_tune(args.config2, args.run2)
        checkpoints.append(args.run2 / "best.pt")

    stage(6, "scoring")
    final = checkpoints[-1].parent
    if not args.skip_printed_score:
        score(checkpoints, ROOT / UTR / "test/labels.tsv", final, args.pages_root)
    score_handwriting(checkpoints, args.lines, final)
    print(f"\nAll done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
