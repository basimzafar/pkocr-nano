"""Line checker: a small network that reads a whole line of text and judges how much it reads like real Urdu (or
English). The language helper only looks a few letters or two words back; the checker sees the whole line. It picks
among the helper's best readings of each line. The OCR model itself is not changed.

    python scripts/line_checker.py                 # trial: 12 minutes of training, then scores
    python scripts/line_checker.py --minutes 180   # full run

Stage 1/3  prepare the text: our own text collection (data/corpus), without any sentence that shares 6 words in a
           row with a validation or test line -> data/linechecker/text.npy (kept for later runs)
Stage 2/3  train the checker for --minutes -> data/linechecker/checker_<minutes>m.pt (a stopped run resumes)
Stage 3/3  score: the helper's 32 best readings of every validation and test line; how strongly the checker counts
           is chosen on the validation lines only, then the test lines are scored with that choice

Trained from scratch on our own text: no outside model and no pretrained weights (PRD section 0).
"""

import argparse
import json
import math
import multiprocessing as mp
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_language_helper import HAND, UTR, chunks, runs_of_words, utr_split  # noqa: E402
from self_train import load_model  # noqa: E402
from tune_language_helper import log_probs  # noqa: E402

from pkocr.codec import Codec, visual_to_text  # noqa: E402
from pkocr.data import read_labels  # noqa: E402
from pkocr.langhelp import HANDWRITING, WEIGHTS, LanguageHelper  # noqa: E402
from pkocr.metrics import ErrorCounts  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.textnorm import normalize  # noqa: E402

OUT = ROOT / "data/linechecker"
KEEP, BEAM = 32, 64          # readings per line from the helper
SEQ, BATCH = 256, 128        # letters per training piece, pieces per step
_s: dict = {}


def stage(n: int, title: str) -> None:
    print(f"\n=== stage {n}/3: {title} ===", flush=True)


# ----------------------------------------------------------------------------- stage 1

def encode(lines: list[str]) -> tuple[bytes, int]:
    """Lines in reading order as class numbers, each line started by 0. A letter we can't read counts as a break."""
    out, dropped, index = bytearray(), 0, _s["index"]
    for raw in lines:
        text = normalize(raw)
        if not text:
            continue
        if any(r in _s["banned"] for r in runs_of_words(text)):
            dropped += 1
            continue
        out.append(0)
        out.extend(index.get(c, 0) for c in text)
    return bytes(out), dropped


def prepare(english_every: int = 8) -> np.ndarray:
    path = OUT / "text.npy"
    if path.exists():
        print(f"  already done ({path})")
        return np.load(path, mmap_mode="r")
    held = utr_split()[1] + read_labels(ROOT / UTR / "test/labels.tsv")
    for s in ("uhwr_val", "uhwr_test", "ohul_val", "ohul_test"):
        held += read_labels(ROOT / HAND / f"{s}.tsv")
    _s["index"] = Codec.from_file().index
    _s["banned"] = {r for ln in held for r in runs_of_words(normalize(ln.text))}
    jobs = [(ROOT / "data/corpus/ur.txt", 1), (ROOT / "data/corpus/en.txt", english_every)]
    total = 1_757_300 // 4000 + 3_518_903 // english_every // 4000 + 2
    parts, dropped, done, bar = [], 0, 0, Bar("preparing the text", total, "parts")
    with mp.get_context("fork").Pool(6) as pool:
        for p, every in jobs:
            for b, d in pool.imap(encode, chunks(p, every)):
                parts.append(b)
                dropped += d
                done += 1
                bar.update(min(done, total))
    text = np.frombuffer(b"".join(parts), np.uint8)
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "text.tmp.npy", text)
    (OUT / "text.tmp.npy").replace(path)
    bar.finish(f"{len(text) / 1e6:,.0f} million letters, {dropped:,} sentences left out because they overlap test or "
               f"validation lines")
    return text


# ----------------------------------------------------------------------------- stage 2

class Checker(nn.Module):
    def __init__(self, classes: int, size: int = 768, layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(classes, 256)
        self.rnn = nn.LSTM(256, size, layers, batch_first=True, dropout=0.1 if layers > 1 else 0.0)
        self.out = nn.Linear(size, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(self.rnn(self.embed(x))[0])


def train(text: np.ndarray, classes: int, minutes: float, path: Path, device) -> Checker:
    checker = Checker(classes).to(device)
    opt = torch.optim.AdamW(checker.parameters(), lr=2e-3, weight_decay=0.01)
    spent, step = 0.0, 0
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        checker.load_state_dict(saved["model"])
        if saved["done"]:
            print(f"  already done ({path})")
            return checker.eval()
        opt.load_state_dict(saved["opt"])
        spent, step = saved["spent"], saved["step"]
        print(f"  resuming after {duration(spent)} of training")

    def save(done: bool) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"model": checker.state_dict(), "opt": opt.state_dict(), "spent": spent, "step": step, "done": done,
                    "classes": classes, "minutes": minutes}, tmp)
        tmp.replace(path)

    rng = np.random.default_rng(step)
    total, start, last_save, last_draw, loss_avg = minutes * 60, time.time() - spent, time.time(), 0.0, None
    live = sys.stdout.isatty()
    checker.train()
    while spent < total:
        starts = rng.integers(0, len(text) - SEQ - 1, BATCH)
        x = torch.from_numpy(np.stack([text[s: s + SEQ + 1] for s in starts]).astype(np.int64)).to(device)
        frac = spent / total
        lr = 2e-3 * min(1.0, (step + 1) / 300) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = checker(x[:, :-1])
        loss = nn.functional.cross_entropy(logits.float().reshape(-1, classes), x[:, 1:].reshape(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(checker.parameters(), 1.0)
        opt.step()
        step += 1
        loss_avg = loss.item() if loss_avg is None else 0.98 * loss_avg + 0.02 * loss.item()
        spent = time.time() - start
        now = time.time()
        if now - last_draw >= (1 if live else 30):
            last_draw = now
            msg = (f"training the line checker: {min(spent / total, 1):6.1%}  step {step:,}  loss {loss_avg:.3f}  "
                   f"elapsed {duration(spent)}  left ~{duration(total - spent)}  "
                   f"finish ~{time.strftime('%H:%M', time.localtime(now + total - spent))}")
            print(("\r\x1b[K" + msg) if live else msg, end="" if live else "\n", flush=True)
        if now - last_save > 300:
            save(False)
            last_save = now
    save(True)
    print(("\r\x1b[K" if live else "") + f"training the line checker: done, {step:,} steps, loss {loss_avg:.3f} "
          f"({loss_avg / math.log(2):.2f} bits per letter) -> {path}", flush=True)
    return checker.eval()


# ----------------------------------------------------------------------------- stage 3

@torch.no_grad()
def line_scores(checker: Checker, codec: Codec, texts: list[str], device, batch: int = 256) -> np.ndarray:
    """How likely each line is, as the checker sees it (natural log), break before and after included."""
    out = np.zeros(len(texts))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for b in range(0, len(order), batch):
        idx = order[b: b + batch]
        seqs = [[0] + [codec.index.get(c, 0) for c in normalize(texts[i])] + [0] for i in idx]
        x = torch.zeros(len(seqs), max(map(len, seqs)), dtype=torch.long)
        mask = torch.zeros(x.shape)
        for k, s in enumerate(seqs):
            x[k, : len(s)] = torch.tensor(s)
            mask[k, 1: len(s)] = 1
        x = x.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = checker(x[:, :-1])
        lp = logits.float().log_softmax(-1).gather(2, x[:, 1:, None])[..., 0]
        out[idx] = (lp * mask[:, 1:].to(device)).sum(1).cpu().numpy()
    return out


def readings(model, codec, helper, checker, lines, weights, device, title) -> dict:
    """For every line, its readings: helper score, checker score, length, letters and words wrong."""
    lps = log_probs(model, codec, lines, device, title)
    best = helper.decode_several(lps, KEEP, beam=BEAM, cut=1e-5, **weights)
    del lps
    n = len(lines)
    h, c, length = np.full((n, KEEP), -np.inf), np.zeros((n, KEEP)), np.zeros((n, KEEP))
    ce, we = np.zeros((n, KEEP)), np.zeros((n, KEEP))
    chars = words = 0
    texts, where = [], []
    bar = Bar(f"{title}: comparing readings", n, "lines")
    for i, (ln, rs) in enumerate(zip(lines, best)):
        for k, (visual, score) in enumerate(rs):
            text = visual_to_text(visual)
            e = ErrorCounts()
            e.add(ln.text, text)
            h[i, k], length[i, k], ce[i, k], we[i, k] = score, len(text), e.char_errors, e.word_errors
            texts.append(text)
            where.append((i, k))
            if k == 0:
                chars, words = chars + e.chars, words + e.words
        bar.update(i + 1)
    bar.finish("")
    ii, kk = np.array(where).T
    c[ii, kk] = line_scores(checker, codec, texts, device)
    return {"h": h, "c": c, "len": length, "ce": ce, "we": we, "chars": chars, "words": words}


def pick(r: dict, lam: float, mu: float) -> tuple[float, float]:
    """(characters wrong, words wrong) when each line takes the reading with the best helper + checker score."""
    k = np.argmax(r["h"] + lam * r["c"] + mu * r["len"], axis=1)
    rows = np.arange(len(k))
    return r["ce"][rows, k].sum() / r["chars"], r["we"][rows, k].sum() / r["words"]


def choose(group: list[dict]) -> tuple[float, float]:
    best = None
    for lam in np.arange(0, 2.01, 0.1):
        for mu in np.arange(-2, 2.01, 0.25):
            cer = sum(pick(r, lam, mu)[0] * r["chars"] for r in group) / sum(r["chars"] for r in group)
            if best is None or cer < best[0] - 1e-9:
                best = (cer, float(lam), float(mu))
    return best[1], best[2]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--minutes", type=float, default=12, help="training time (default 12: the trial)")
    ap.add_argument("--model", type=Path, default=ROOT / "runs/crnn_v2_ft_hand6_001/best.pt")
    ap.add_argument("--helper", type=Path, default=ROOT / "data/language/v1.bin")
    ap.add_argument("--lines", type=int, help="only this many lines of each set: a quick check of the script")
    args = ap.parse_args()
    for need in (args.model, args.helper, ROOT / "data/corpus/ur.txt"):
        if not need.exists():
            sys.exit(f"Missing: {need}")
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    stage(1, "preparing the text")
    text = prepare()

    stage(2, f"training the line checker ({args.minutes:g} minutes)")
    OUT.mkdir(parents=True, exist_ok=True)
    model, codec = load_model(args.model, device)
    checker = train(text, codec.num_classes, args.minutes, OUT / f"checker_{args.minutes:g}m.pt", device)
    del text

    stage(3, "scoring")
    helper = LanguageHelper(args.helper, codec)
    model.eval()
    sets = {
        "UTRSet print": (utr_split()[1], read_labels(ROOT / UTR / "test/labels.tsv"), WEIGHTS, "print"),
        "UHWR handwriting": (read_labels(ROOT / HAND / "uhwr_val.tsv"), read_labels(ROOT / HAND / "uhwr_test.tsv"),
                             HANDWRITING, "hand"),
        "PUCIT-OHUL handwriting": (read_labels(ROOT / HAND / "ohul_val.tsv"), read_labels(ROOT / HAND / "ohul_test.tsv"),
                                   HANDWRITING, "hand"),
    }
    if args.lines:
        sets = {k: (v[: args.lines], t[: args.lines], w, g) for k, (v, t, w, g) in sets.items()}
    val = {k: readings(model, codec, helper, checker, v, w, device, f"{k} (validation)") for k, (v, _, w, _) in sets.items()}
    chosen = {g: choose([val[k] for k, s in sets.items() if s[3] == g]) for g in ("print", "hand")}
    test = {k: readings(model, codec, helper, checker, t, w, device, f"{k} (test)") for k, (_, t, w, _) in sets.items()}

    res = {"minutes": args.minutes, "chosen": chosen, "sets": {}}
    print(f"\nHow strongly the checker counts, chosen on validation lines: print {chosen['print']}, "
          f"handwriting {chosen['hand']} (strength, per-letter bonus)\n")
    print("Test lines (never used for training or choosing). Characters / words wrong, lower is better:\n")
    print("| Lines | Helper now | Helper + line checker | Best reading in the list |\n|---|---|---|---|")
    for k, s in sets.items():
        r = test[k]
        now, new = pick(r, 0.0, 0.0), pick(r, *chosen[s[3]])
        rows = np.arange(len(r["ce"]))
        best = r["ce"].min(1).sum() / r["chars"]
        print(f"| {k} | {now[0]:.2%} / {now[1]:.1%} | **{new[0]:.2%} / {new[1]:.1%}** | {best:.2%} |")
        res["sets"][k] = {"now": now, "checker": new, "best_in_list": best, "lines": int(len(rows))}
    (OUT / f"scores_{args.minutes:g}m.json").write_text(json.dumps(res, indent=2))
    gain = np.mean([v["now"][0] - v["checker"][0] for v in res["sets"].values()])
    print(f"\nOn average {gain * 100:.2f} points fewer characters wrong. "
          + ("Worth a longer run." if gain >= 0.002 else "Too small to be worth a longer run."))
    print(f"Saved in {OUT / f'scores_{args.minutes:g}m.json'}. All done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
