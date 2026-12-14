"""Self-training on our own practice pages, then fine-tuning and scoring, in one command.

    python scripts/self_train.py --pages-root /mnt/e/forcoding/ocr_training/PKoCR_Nano-1.0/data/real

Stage 1/4  find the text lines on the "finetune" pages of data/real/splits.tsv (never the "test" pages);
           book photos are deskewed and each curved line is straightened
Stage 2/4  read every line with the current model; keep only lines it reads with high confidence.
           The confidence cut-off is set on held-out UTRSet-Real books (real lines with known text,
           not trained on): the lowest cut-off at which the kept held-out lines have at most
           --target-cer character errors (default 3%).
Stage 3/4  fine-tune (configs/crnn_v2_ft_self.yaml): synthetic + UTRSet-Real + the kept lines
Stage 4/4  score the old and the new model on the UTRSet-Real test lines

Every stage shows live progress and time left. Run it again after a stop: finished stages are
skipped and a stopped fine-tune resumes from its last save.
No transcriptions are typed: the kept lines are labelled with the model's own reading.
"""

import argparse
import contextlib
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
sys.path.insert(0, str(ROOT / "src"))

from pkocr.codec import Codec, has_arabic, visual_to_text  # noqa: E402
from pkocr.data import STRIDE, load_image, read_labels  # noqa: E402
from pkocr.metrics import ErrorCounts  # noqa: E402
from pkocr.pagelines import book_line_images, find_lines  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.provenance import write_entry  # noqa: E402
from pkocr.textnorm import normalize  # noqa: E402
from pkocr.training import Trainer, build_model, evaluate  # noqa: E402

UTR = "data/external/utrset_real/UTRSet-Real"


def stage(n: int, title: str) -> None:
    print(f"\n=== stage {n}/4: {title} ===", flush=True)


@contextlib.contextmanager
def quiet_stderr():
    """Silence libjpeg's "Premature end of JPEG file" warnings (C-level stderr) while reading pages."""
    fd = os.dup(2)
    with open(os.devnull, "w") as null:
        os.dup2(null.fileno(), 2)
        try:
            yield
        finally:
            os.dup2(fd, 2)
            os.close(fd)


# ----------------------------------------------------------------------------- stage 1

def find_all_lines(pages_root: Path, splits: Path, out: Path) -> None:
    rows = [ln.split("\t") for ln in splits.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
    pages = [(pages_root / r[0], r[1]) for r in rows if len(r) >= 4 and r[3] == "finetune"]
    (out / "lines").mkdir(parents=True, exist_ok=True)
    found, bar = [], Bar("finding lines", len(pages), "pages")
    for k, (page, source) in enumerate(pages, 1):
        with quiet_stderr():
            gray = cv2.imread(str(page), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            print(f"\n  skipped unreadable page {page}")
            continue
        if source == "book":  # phone photos: follow each curved line and straighten it
            lines = book_line_images(gray)
        else:  # flat newspaper scans: plain boxes
            lines = [(gray[y0:y1, x0:x1], (x0, y0, x1, y1)) for x0, y0, x1, y1 in find_lines(gray)]
        for n, (img, box) in enumerate(lines, 1):
            rel = f"lines/{page.stem}_l{n:03d}.png"
            cv2.imwrite(str(out / rel), img)
            found.append({"image": rel, "page": str(page), "source": source, "box": [int(v) for v in box]})
        bar.update(k, f"{len(found):,} lines")
    (out / "found.jsonl").write_text("".join(json.dumps(f) + "\n" for f in found), encoding="utf-8")
    bar.finish(f"{len(found):,} lines on {len(pages)} pages -> {out / 'lines'}")


# ----------------------------------------------------------------------------- stage 2

class _Images(torch.utils.data.Dataset):
    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return load_image(self.paths[i]), i


def _collate(batch):
    imgs, idx = zip(*batch)
    width = -(-max(im.shape[1] for im in imgs) // STRIDE) * STRIDE
    x = torch.zeros(len(imgs), 1, imgs[0].shape[0], width)
    for k, im in enumerate(imgs):
        x[k, 0, :, : im.shape[1]] = torch.from_numpy(im)
    return x, torch.tensor([im.shape[1] for im in imgs]), list(idx)


@torch.no_grad()
def read_with_confidence(model, codec: Codec, paths: list[Path], device, title: str) -> list[tuple[str, float]]:
    """(visual-order text, confidence) per image. Confidence: the mean peak probability of the
    characters of the greedy reading. On held-out real lines this keeps far more lines at the same
    error rate than the lowest character's probability (39% vs 27% at 3% CER)."""
    order = np.argsort([load_width(p) for p in paths])  # similar widths together: less padding
    loader = torch.utils.data.DataLoader(_Images([paths[i] for i in order]), batch_size=64, collate_fn=_collate,
                                         num_workers=4)
    out: list[tuple[str, float]] = [("", 0.0)] * len(paths)
    bar, done = Bar(title, len(paths), "lines"), 0
    model.eval()
    for x, widths, idx in loader:
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        probs = logits.float().softmax(-1).cpu().numpy()  # (T, N, C)
        lengths = model.output_lengths(widths).clamp(max=probs.shape[0]).numpy()
        for k, j in enumerate(idx):
            p = probs[: lengths[k], k]
            best, peak = p.argmax(-1), p.max(-1)
            chars, confs, prev = [], [], 0
            for t, c in enumerate(best):
                if c != 0 and c != prev:
                    chars.append(codec.chars[c - 1])
                    confs.append(peak[t])
                elif c != 0 and confs:
                    confs[-1] = max(confs[-1], peak[t])
                prev = c
            out[order[j]] = ("".join(chars), float(np.mean(confs)) if confs else 0.0)
        done += len(idx)
        bar.update(done)
    bar.finish(f"{len(paths):,} lines read")
    return out


def load_width(path: Path) -> int:
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
        return round(w * 48 / max(h, 1))
    return 0


def pick_threshold(confs: np.ndarray, errors: np.ndarray, chars: np.ndarray, target: float) -> tuple[float, float, float]:
    """Lowest confidence cut-off whose kept lines have CER <= target. Returns (cut-off, kept share, kept CER)."""
    order = np.argsort(-confs)
    cum_err, cum_chars = np.cumsum(errors[order]), np.cumsum(chars[order])
    cer = cum_err / np.maximum(cum_chars, 1)
    ok = np.flatnonzero(cer <= target)
    if len(ok) == 0:
        return 1.01, 0.0, 0.0
    k = ok[-1]
    return float(confs[order][k]), (k + 1) / len(confs), float(cer[k])


def script_of(text: str) -> str:
    latin = any("a" <= c.lower() <= "z" for c in text)
    return "mixed" if latin and has_arabic(text) else "english" if latin else "urdu"


def read_and_filter(init: Path, out: Path, target_cer: float, calib_every: int) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(init, map_location="cpu", weights_only=False)
    codec = Codec(state["charset"])
    model = build_model(state["config"], codec)
    model.load_state_dict(state["model"])
    model.to(device)

    # Calibrate on held-out UTRSet-Real books (the same books the fine-tunes hold out for validation).
    calib = read_labels(ROOT / UTR / "train/labels.tsv")
    book = lambda ln: ln.image.name.split("_")[0]  # noqa: E731
    held = set(sorted({book(ln) for ln in calib})[::calib_every])
    calib = [ln for ln in calib if book(ln) in held]
    got = read_with_confidence(model, codec, [ln.image for ln in calib], device, "calibrating on held-out real lines")
    errors, chars = [], []
    for ln, (visual, _) in zip(calib, got):
        e = ErrorCounts()
        e.add(ln.text, visual_to_text(visual))
        errors.append(e.char_errors)
        chars.append(e.chars)
    cut, share, cer = pick_threshold(np.array([c for _, c in got]), np.array(errors, float), np.array(chars, float), target_cer)
    print(f"  confidence cut-off {cut:.3f}: keeps {share:.0%} of held-out real lines, whose CER is {cer:.2%}")

    found = [json.loads(x) for x in (out / "found.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    got = read_with_confidence(model, codec, [out / f["image"] for f in found], device, "reading your pages")
    rows, by_source = [], {}
    for f, (visual, conf) in zip(found, got):
        text = normalize(visual_to_text(visual))
        if conf < cut or len(text.replace(" ", "")) < 3 or not has_arabic(text) or "\t" in visual:
            continue
        rows.append("\t".join((f["image"], script_of(text), f["source"], text, visual, f"{conf:.4f}")))
        by_source[f["source"]] = by_source.get(f["source"], 0) + 1
    (out / "labels.tsv").write_text("image\tscript\tsource\ttext\tvisual\tconfidence\n" + "".join(r + "\n" for r in rows),
                                    encoding="utf-8")
    (out / "filter.json").write_text(json.dumps({"init": str(init), "cutoff": cut, "target_cer": target_cer,
                                                 "calibration_kept_share": share, "calibration_kept_cer": cer,
                                                 "found": len(found), "kept": len(rows), "kept_by_source": by_source},
                                                indent=2), encoding="utf-8")
    print(f"  kept {len(rows):,} of {len(found):,} lines ({', '.join(f'{k} {v:,}' for k, v in sorted(by_source.items()))}) "
          f"-> {out / 'labels.tsv'}")


# ----------------------------------------------------------------------------- stages 3 and 4

def fine_tune(config: Path, run_dir: Path) -> None:
    if (run_dir / "last.pt").exists():
        last = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
        cfg = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8"))
        if last["step"] >= cfg["train"]["total_steps"]:
            print(f"  already finished ({run_dir})")
            return
        print(f"  resuming from step {last['step']:,}")
        trainer = Trainer(cfg, run_dir, resume=True)
    else:
        trainer = Trainer(yaml.safe_load(config.read_text(encoding="utf-8")), run_dir, resume=False)
    trainer.fit()
    write_entry(run_dir)


def score(checkpoints: list[Path], labels: Path, run_dir: Path) -> None:
    from pkocr.data import LineDataset
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    for ck in checkpoints:
        state = torch.load(ck, map_location="cpu", weights_only=False)
        codec = Codec(state["charset"])
        model = build_model(state["config"], codec)
        model.load_state_dict(state["model"])
        model.to(device)
        ds = LineDataset(read_labels(labels), codec)
        bar = Bar(f"scoring {ck.parent.name}", 1, "batches")

        def tick(b, n, bar=bar):
            bar.total = n
            bar.update(b)

        r = evaluate(model, ds, codec, device, num_workers=4, on_batch=tick)["summary"]["all"]
        bar.finish(f"CER {r['cer']:.2%}, WER {r['wer']:.2%}")
        results[str(ck)] = r
    (run_dir / "score_utrset_test.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nUTRSet-Real test, {next(iter(results.values()))['lines']:,} lines (never trained on):\n")
    print("| Model | Characters wrong (CER) | Words wrong (WER) |\n|---|---|---|")
    for ck, r in results.items():
        print(f"| {Path(ck).parent.name}/{Path(ck).name} | {r['cer']:.2%} | {r['wer']:.2%} |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pages-root", type=Path, default=ROOT / "data/real",
                    help="folder holding splits.tsv and the page folders it lists")
    ap.add_argument("--init", type=Path, default=ROOT / "runs/crnn_v2_ft_utr_001/best.pt",
                    help="model that reads the pages (and the 'before' model in the score)")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/crnn_v2_ft_self.yaml")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs/crnn_v2_ft_self_001")
    ap.add_argument("--out", type=Path, default=ROOT / "data/pseudo/v1", help="kept line images + labels.tsv")
    ap.add_argument("--target-cer", type=float, default=0.03, help="error rate allowed in the kept lines")
    args = ap.parse_args()

    t0 = time.time()
    print("Self-training: 4 stages. Rough times: finding lines ~20s, reading ~1 min, "
          "fine-tuning ~20-30 min, scoring ~1 min. Each stage shows its own time left.")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    calib_every = next(r["val_every"] for r in cfg["data"]["real"] if "utrset" in r["labels"].lower())

    stage(1, "finding text lines on your practice pages")
    if (args.out / "found.jsonl").exists():
        print(f"  already done ({args.out / 'found.jsonl'})")
    else:
        find_all_lines(args.pages_root, args.pages_root / "splits.tsv", args.out)

    stage(2, "reading the lines and keeping the confident ones")
    if (args.out / "labels.tsv").exists():
        print(f"  already done ({args.out / 'labels.tsv'})")
    else:
        read_and_filter(args.init, args.out, args.target_cer, calib_every)

    stage(3, "fine-tuning")
    fine_tune(args.config, args.run_dir)

    stage(4, "scoring on the UTRSet-Real test lines")
    score([args.init, args.run_dir / "best.pt"], ROOT / UTR / "test/labels.tsv", args.run_dir)
    print(f"\nAll done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
