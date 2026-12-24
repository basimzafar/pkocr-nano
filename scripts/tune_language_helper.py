"""Choose how strongly the language helper (pkocr.langhelp) counts, then score it.

    python scripts/tune_language_helper.py                 # choose on validation lines
    python scripts/tune_language_helper.py --test          # score the weights in langhelp.py on the test lines
    python scripts/tune_language_helper.py --handwriting   # own weights for handwriting: choose, then score

Weights are chosen on validation lines only: held-out UTRSet-Real books, UHWR val and held-out PUCIT writers,
each set counting the same. The real-word share of our own pages is no fair test of it, because the helper
prefers real words by design, right or wrong.

--handwriting chooses on the two handwriting validation sets alone (more lines each), then scores the chosen
weights and the current ones (langhelp.WEIGHTS) on the handwriting test lines, which were not used for choosing.
The result goes to <model folder>/score_helper_handwriting.json.
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_language_helper import HAND, UTR, utr_split  # noqa: E402
from self_train import load_model  # noqa: E402

from pkocr.codec import visual_to_text  # noqa: E402
from pkocr.data import LineDataset, collate, read_labels  # noqa: E402
from pkocr.langhelp import WEIGHTS, LanguageHelper  # noqa: E402
from pkocr.metrics import ErrorCounts  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402

KEYS = ("letters", "words", "per_letter", "per_word")


@torch.no_grad()
def log_probs(model, codec, lines, device, title, photo=None):
    ds = LineDataset(lines, codec, photo=photo, photo_seed=0)
    order = np.argsort(ds.widths())
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, order.tolist()), batch_size=32, collate_fn=collate,
                                         num_workers=4)
    out, bar = [None] * len(lines), Bar(title, len(loader), "batches")
    model.eval()
    for b, (x, widths, _, _, idx) in enumerate(loader, 1):
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x.to(device))
        lp = logits.float().log_softmax(-1).cpu().numpy()
        n = model.output_lengths(widths).clamp(max=lp.shape[0]).numpy()
        for k, i in enumerate(idx.tolist()):
            out[i] = lp[: n[k], k].copy()
        bar.update(b)
    bar.finish("")
    return out


def errors(lines, visuals) -> ErrorCounts:
    e = ErrorCounts()
    for ln, v in zip(lines, visuals):
        e.add(ln.text, visual_to_text(v))
    return e


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, default=ROOT / "runs/crnn_v2_ft_hand6_001/best.pt")
    ap.add_argument("--helper", type=Path, default=ROOT / "data/language/v1.bin")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--handwriting", action="store_true", help="own weights for handwriting (see above)")
    ap.add_argument("--lines", type=int, help="validation lines per set while choosing (default 500, 1000 with --handwriting)")
    args = ap.parse_args()
    if args.test and args.handwriting:
        ap.error("--handwriting scores on the test lines by itself: leave out --test")
    args.lines = args.lines or (1000 if args.handwriting else 500)
    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"model {args.model.parent.name}", flush=True)
    model, codec = load_model(args.model, device)
    lh = LanguageHelper(args.helper, codec)
    greedy = lambda lps: [codec.decode_greedy(x.argmax(-1)) for x in lps]  # noqa: E731
    split = "test" if args.test else "val"
    sets = {}
    if not args.handwriting:
        sets["UTRSet print"] = (read_labels(ROOT / UTR / "test/labels.tsv") if args.test else utr_split()[1], None)
    if args.test:
        sets["UTRSet photo-like"] = (sets["UTRSet print"][0], {"p": 1.0})
    sets["UHWR handwriting"] = (read_labels(ROOT / HAND / f"uhwr_{split}.tsv"), None)
    sets["PUCIT-OHUL handwriting"] = (read_labels(ROOT / HAND / f"ohul_{split}.tsv"), None)
    if not args.test:
        rng = np.random.default_rng(0)
        sets = {k: ([v[i] for i in rng.permutation(len(v))[: args.lines]], p) for k, (v, p) in sets.items()}
    data = {k: (v, log_probs(model, codec, v, device, k, p)) for k, (v, p) in sets.items()}
    before = {k: errors(v, greedy(lps)) for k, (v, lps) in data.items()}

    def run(w, beam=24):
        return {k: errors(v, lh.decode(lps, beam=beam, **w)) for k, (v, lps) in data.items()}

    if args.test:
        t = time.time()
        after = run(WEIGHTS)
        took = time.time() - t
        print(f"\nTest lines (never used for training, counting or choosing). Weights {WEIGHTS}. "
              f"{took / sum(len(v) for v, _ in data.values()) * 1000:.1f} ms per line extra.\n")
        print("| Lines | Characters wrong before | after | Words wrong before | after |\n|---|---|---|---|---|")
        for k in data:
            print(f"| {k} | {before[k].cer:.2%} | {after[k].cer:.2%} | {before[k].wer:.2%} | {after[k].wer:.2%} |")
        res = {k: {"cer": [before[k].cer, after[k].cer], "wer": [before[k].wer, after[k].wer]} for k in data}
        (args.model.parent / "score_language_helper.json").write_text(json.dumps({"weights": WEIGHTS, "sets": res}, indent=2))
        return

    # relative change of character and word errors, averaged over the sets: below 0 is better
    cost = lambda r: np.mean([r[k].cer / before[k].cer + r[k].wer / before[k].wer for k in data]) / 2 - 1  # noqa: E731
    show = lambda r: "  ".join(f"{k.split()[0]} {r[k].cer:.2%}/{r[k].wer:.2%}" for k in data)  # noqa: E731
    print(f"without the helper (characters/words wrong): {show(before)}")
    words = (0.0, 0.3, 0.6, 1.0) if args.handwriting else (0.0, 0.3, 0.6)  # handwriting may want more say for words
    grid = [dict(zip(KEYS, g)) for g in itertools.product((0.0, 0.3, 0.6), words, (0.0, 0.8), (0.0,))]
    if args.handwriting:
        grid.insert(0, dict(WEIGHTS))  # start from the current weights: kept unless something beats them
    best, best_cost, best_r, tried, t0 = None, np.inf, None, set(), time.time()
    bar, n = Bar("choosing weights", len(grid) + 60, "settings"), 0

    def attempt(w):
        nonlocal best, best_cost, best_r, n
        key = tuple(round(w[k], 3) for k in KEYS)
        if key in tried:
            return False
        tried.add(key)
        r = run(w)
        n += 1
        bar.update(min(n, bar.total), f"best {min(best_cost, 0):+.1%} errors")
        if cost(r) < best_cost - 1e-5:
            best, best_cost, best_r = dict(zip(KEYS, key)), cost(r), r
            return True
        return False

    for w in grid:
        attempt(w)
    step = {"letters": 0.15, "words": 0.15, "per_letter": 0.4, "per_word": 0.5}
    while max(step["letters"], step["words"]) > 0.03 and n < len(grid) + 60:
        moved = False
        for k in KEYS:
            for d in (step[k], -step[k]):
                if best[k] + d >= 0 or k.startswith("per"):
                    moved |= attempt({**best, k: best[k] + d})
        if not moved:
            step = {k: s / 2 for k, s in step.items()}
    bar.finish(f"{n} settings in {duration(time.time() - t0)}")
    print(f"best: {best}  errors {best_cost:+.1%}\n  {show(best_r)}")
    if args.handwriting:
        print(f"  current weights {WEIGHTS}: {show(run(WEIGHTS))}")
        score_handwriting(args, model, codec, device, lh, best, greedy, t_start)
        return
    for beam in (8, 64):
        print(f"  with a beam of {beam}: {show(run(best, beam))}")
    for off in ("letters", "words"):
        print(f"  without {off}: {show(run({**best, off: 0.0}))}")


def score_handwriting(args, model, codec, device, lh, chosen, greedy, t_start) -> None:
    """The chosen and the current weights on the handwriting test lines (never used for choosing)."""
    print("\nScoring on the handwriting test lines...", flush=True)
    sets = {"UHWR handwriting": read_labels(ROOT / HAND / "uhwr_test.tsv"),
            "PUCIT-OHUL handwriting": read_labels(ROOT / HAND / "ohul_test.tsv")}
    data = {k: (v, log_probs(model, codec, v, device, f"{k} test")) for k, v in sets.items()}
    tries = [("without the helper", None), ("current setting", dict(WEIGHTS)), ("handwriting setting", chosen)]
    res, bar, done = {}, Bar("decoding test lines", len(tries) * len(data), "runs"), 0
    for name, w in tries:
        res[name] = {}
        for k, (v, lps) in data.items():
            res[name][k] = errors(v, greedy(lps) if w is None else lh.decode(lps, **w))
            done += 1
            bar.update(done, name)
    bar.finish("")
    print(f"\nHandwriting test lines, {args.model.parent.name}. Lower is better.\n")
    print("| Setting | UHWR characters wrong | words wrong | PUCIT-OHUL characters wrong | words wrong |\n|---|---|---|---|---|")
    for name, w in tries:
        u, o = res[name]["UHWR handwriting"], res[name]["PUCIT-OHUL handwriting"]
        print(f"| {name} | {u.cer:.2%} | {u.wer:.2%} | {o.cer:.2%} | {o.wer:.2%} |")
    cur, new = res["current setting"], res["handwriting setting"]
    better = all(new[k].cer <= cur[k].cer and new[k].wer <= cur[k].wer for k in data) and chosen != dict(WEIGHTS)
    print(f"\ncurrent setting:     {WEIGHTS}\nhandwriting setting: {chosen}")
    print("The handwriting setting is better on both test sets: worth using for handwritten pages." if better else
          "The handwriting setting is not better on both test sets: keep the current one.")
    out = {"model": str(args.model), "current": WEIGHTS, "handwriting": chosen, "better": better,
           "sets": {name: {k: {"cer": e.cer, "wer": e.wer} for k, e in r.items()} for name, r in res.items()}}
    (args.model.parent / "score_helper_handwriting.json").write_text(json.dumps(out, indent=2))
    print(f"Saved in {args.model.parent / 'score_helper_handwriting.json'}. All done in {duration(time.time() - t_start)}.")


if __name__ == "__main__":
    main()
