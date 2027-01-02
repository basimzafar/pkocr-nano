"""CRNN training loop: mixed precision, CTC, resumable checkpoints, provenance record.

Provenance (PRD section 0): a run either starts from random initialisation with a logged
seed, resumes from its OWN last checkpoint, or is fine-tuned from a checkpoint of an earlier run
of this project (`init_from`, which must have its provenance.json, so the chain leads back to
random initialisation). There is no option to load weights from anywhere else.

Real lines (`data.real`, e.g. UTRSet-Real from scripts/import_utrset.py) are mixed into training:
each step's batch is all real with probability `fraction`, else all synthetic. Whole books
(file-name prefix before the first "_") are held out for validation, and the best checkpoint is
chosen on them; the real test split is never used here.

`data.photo` (pkocr.photo) makes a share of the training lines look like low-resolution photos. The
held-out books are then read both as they are and photo-like, and the average picks the checkpoint.
`data.slant` (pkocr.slant) tilts a share of the training lines, some with pieces of another line showing.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from .codec import Codec, visual_to_text
from .data import LineDataset, MixedBatchSampler, MixedDataset, PackedImages, StepBatchSampler, collate, read_labels
from .metrics import ErrorCounts
from .models.crnn import CRNN
from .progress import Progress

ROOT = Path(__file__).resolve().parents[2]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return c + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


# A new character's output starts as a copy of the character it looks like (then training tells them apart).
LOOKS_LIKE = {"\u064A": "\u06CC", "\u0649": "\u06CC", "\u0643": "\u06A9", "\u0647": "\u06C1",
              "\u0629": "\u06C3", **{chr(0x0660 + i): chr(0x06F0 + i) for i in range(10)}}


def grow_output(old: dict, new: dict, n_old: int, twins: list, old_index: dict) -> dict:
    """Old weights for a model with more output classes: tensors whose first dimension is the class count
    (the output layer) are widened; the new rows copy their twin's row (or stay as freshly initialised)."""
    out = {}
    for k, v in old.items():
        target = new[k]
        if v.shape == target.shape:
            out[k] = v
            continue
        if v.dim() == 0 or v.shape[0] != n_old or v.shape[1:] != target.shape[1:]:
            raise SystemExit(f"init_from: cannot grow {k} from {tuple(v.shape)} to {tuple(target.shape)}")
        grown = target.clone()
        grown[:n_old] = v
        for j, twin in enumerate(twins):
            if twin in old_index:  # a lower bias: the model keeps its old reading until training moves it
                grown[n_old + j] = v[old_index[twin]] - (2.0 if k.endswith("bias") else 0.0)
        out[k] = grown
    return out


def build_model(cfg: dict, codec: Codec) -> CRNN:
    m = cfg["model"]
    return CRNN(codec.num_classes, tuple(m["channels"]), m["lstm_hidden"], m["lstm_layers"], m["dropout"],
                width_stride=m.get("width_stride", 4))


def lr_at(step: int, cfg: dict) -> float:
    t = cfg["train"]
    if step < t["warmup_steps"]:
        return t["lr"] * (step + 1) / t["warmup_steps"]
    progress = min(1.0, (step - t["warmup_steps"]) / max(1, t["total_steps"] - t["warmup_steps"]))
    return t["min_lr"] + 0.5 * (t["lr"] - t["min_lr"]) * (1 + math.cos(math.pi * progress))


def real_sets(cfg: dict) -> list[dict]:
    real = cfg["data"].get("real") or []
    return [real] if isinstance(real, dict) else list(real)


def ctc_loss(model: CRNN, logits: torch.Tensor, widths: torch.Tensor, targets: torch.Tensor,
             target_lengths: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits.float(), dim=-1)
    input_lengths = model.output_lengths(widths).clamp(max=logits.shape[0])
    return F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0, reduction="mean", zero_infinity=True)


@torch.no_grad()
def evaluate(model: CRNN, dataset: LineDataset, codec: Codec, device: torch.device, batch_size: int = 64,
             amp: bool = True, num_workers: int = 2, limit: int | None = None, on_batch=None) -> dict:
    """Greedy-decode a dataset. Returns per-subset CER/WER (reading order) and per-line predictions."""
    model.eval()
    n = len(dataset) if limit is None else min(limit, len(dataset))
    order = np.argsort([ln.image.name for ln in dataset.lines[:n]])  # deterministic
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, order.tolist()), batch_size=batch_size,
                                         collate_fn=collate, num_workers=num_workers)
    # "all": strict, against the true reading order.
    # "all_order_adjusted": against the best reading order recoverable from a perfect reading of the
    #   image. A few mixed lines are ambiguous (e.g. "15 iPhone" and "iPhone 15" inside an Urdu line draw
    #   the same image); this shows how much of "all" is due to that rather than to misread characters.
    # "visual_order": what the model is trained on (left-to-right image order).
    groups: dict[str, ErrorCounts] = {"all": ErrorCounts(), "all_order_adjusted": ErrorCounts(),
                                      "visual_order": ErrorCounts()}
    records = []
    for b, (x, widths, _, _, idx) in enumerate(loader, 1):
        if on_batch:
            on_batch(b, len(loader))
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp and device.type == "cuda"):
            logits = model(x.to(device, non_blocking=True))
        best = logits.argmax(-1).cpu().numpy()  # (T, N)
        lengths = model.output_lengths(widths).clamp(max=best.shape[0]).numpy()
        for k, i in enumerate(idx.tolist()):
            ln = dataset.lines[i]
            visual = codec.decode_greedy(best[: lengths[k], k])
            text = visual_to_text(visual)
            groups["all"].add(ln.text, text, ln.script)
            groups["all_order_adjusted"].add(visual_to_text(ln.visual), text, ln.script)
            groups["visual_order"].add(ln.visual, visual, ln.script)
            for key in (f"script={ln.script}", f"source={ln.meta['source']}" if "source" in ln.meta else None):
                if key:
                    groups.setdefault(key, ErrorCounts()).add(ln.text, text, ln.script)
            records.append({"image": str(ln.image), "script": ln.script, "reference": ln.text, "prediction": text})
    model.train()
    return {"summary": {k: {"lines": c.lines, "cer": c.cer, "wer": c.wer} for k, c in groups.items()}, "lines": records}


class Trainer:
    def __init__(self, cfg: dict, run_dir: Path, resume: bool):
        self.cfg = cfg
        self.run_dir = Path(run_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        t = cfg["train"]
        self.amp = t["amp"] and self.device.type == "cuda"

        self.codec = Codec.from_file(ROOT / cfg["data"]["charset"])
        labels = ROOT / cfg["data"]["train_labels"]
        print("loading the line list (takes a minute or two for 3M lines)...", flush=True)
        lines = read_labels(labels)
        n_val = cfg["data"]["val_count"]
        if len(lines) <= n_val:
            raise SystemExit(f"{labels}: {len(lines)} lines, need more than val_count={n_val}")
        # The last val_count lines are held out for validation. Synthetic samples are
        # independent draws, so this split is unbiased.
        # data.packed: read images from scripts/pack_dataset.py output (needed on a hard disk).
        self.packed = PackedImages(ROOT / cfg["data"]["packed"], labels) if cfg["data"].get("packed") else None
        self.train_set = LineDataset(lines[:-n_val], self.codec, packed=self.packed, row_start=0,
                                     photo=cfg["data"].get("photo"), slant=cfg["data"].get("slant"))
        self.val_set = LineDataset(lines[-n_val:], self.codec, packed=self.packed, row_start=len(lines) - n_val)
        if self.packed:  # training only needs the arrays: free ~3 GB of Line objects (WSL has 8 GB)
            self.train_set.release_lines()
            del lines
            gc.collect()

        # data.real: one real line set or a list of them, each {labels, fraction, val_every}.
        # val_every N > 0 holds out every Nth book for validation; 0 holds out nothing.
        # val_labels (optional): a separate file of validation lines for that set.
        self.real_sets: list[tuple[LineDataset, float]] = []
        self.real_val = None
        self.photo_val = None
        val_lines = []
        for real in real_sets(cfg):
            real_lines = read_labels(ROOT / real["labels"])
            book = lambda ln: ln.image.name.split("_")[0]  # noqa: E731
            books = sorted({book(ln) for ln in real_lines})
            val_books = set(books[::real["val_every"]]) if real.get("val_every") else set()
            # packed (optional): the set's pictures packed by scripts/pack_dataset.py (needed on a hard disk
            # for large sets: 500,000 separate files read in random order would keep training waiting)
            packed = PackedImages(ROOT / real["packed"], ROOT / real["labels"]) if real.get("packed") else None
            if packed and val_books:
                raise SystemExit(f"{real['labels']}: a packed set can't hold out books (use val_labels)")
            self.real_sets.append((LineDataset([ln for ln in real_lines if book(ln) not in val_books], self.codec,
                                               packed=packed, photo=cfg["data"].get("photo"),
                                               slant=cfg["data"].get("slant")),
                                   real["fraction"]))
            if packed:
                self.real_sets[-1][0].release_lines()
            val_lines += [ln for ln in real_lines if book(ln) in val_books]
            print(f"real lines {real['labels']}: {len(self.real_sets[-1][0]):,} train, "
                  f"{len(real_lines) - len(self.real_sets[-1][0]):,} validation ({len(val_books)} of {len(books)} books held out)")
            if real.get("val_labels"):  # a dataset's own validation split, never trained on
                extra = read_labels(ROOT / real["val_labels"])
                val_lines += extra
                print(f"  + {len(extra):,} validation lines from {real['val_labels']}")
        if val_lines:
            self.real_val = LineDataset(val_lines, self.codec)
            if cfg["data"].get("photo"):  # the same held-out lines with a fixed photo effect on every line
                self.photo_val = LineDataset(val_lines, self.codec, photo={**cfg["data"]["photo"], "p": 1.0}, photo_seed=0)

        self.model = build_model(cfg, self.codec).to(self.device)
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=t["lr"], weight_decay=t["weight_decay"])
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.amp)
        self.step = 0
        self.best_cer = float("inf")
        self.init_from = None

        if resume:
            self._load(self.run_dir / "last.pt")
        else:
            if (self.run_dir / "last.pt").exists():
                raise SystemExit(f"{self.run_dir} already has a checkpoint; use --resume or a new --run-dir")
            if cfg.get("init_from"):
                self._init_from(ROOT / cfg["init_from"])
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._write_provenance(labels)

        print(f"device={self.device} amp={self.amp} params={sum(p.numel() for p in self.model.parameters()):,} "
              f"train={len(self.train_set):,} val={len(self.val_set):,} step={self.step}")

    def _init_from(self, path: Path) -> None:
        """Start from the weights of an earlier run of this project (fresh optimiser and schedule)."""
        prov = path.parent / "provenance.json"
        if not prov.exists():
            raise SystemExit(f"init_from {path}: no provenance.json beside it; only this project's own runs can be fine-tuned")
        state = torch.load(path, map_location="cpu", weights_only=False)
        old = state["charset"]
        if old != self.codec.chars[: len(old)]:
            raise SystemExit(f"init_from {path}: different charset (new characters may only be appended)")
        added = self.codec.chars[len(old):]
        if added:  # grow the output layer; each new class starts as a copy of the class it looks like
            state["model"] = grow_output(state["model"], self.model.state_dict(), len(old) + 1,
                                         [LOOKS_LIKE.get(c) for c in added], {c: i + 1 for i, c in enumerate(old)})
            print(f"init_from: {len(added)} new characters added to the model's output: {''.join(added)}")
        self.model.load_state_dict(state["model"])
        parent = json.loads(prov.read_text(encoding="utf-8"))
        self.init_from = {"checkpoint": str(path), "sha256": _sha256(path), "step": state["step"],
                          "parent_run": parent.get("run_dir"), "parent_initialisation": parent.get("initialisation"),
                          "parent_seed": parent.get("seed")}

    # --- provenance -------------------------------------------------------------------
    def _write_provenance(self, labels: Path) -> None:
        meta_file = labels.parent / "meta.json"
        record = {
            "run_dir": str(self.run_dir),
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": git_commit(),
            "initialisation": "fine-tuned" if self.init_from else "random",
            "init_from": self.init_from,
            "real_labels": [str(ROOT / r["labels"]) for r in real_sets(self.cfg)] or None,
            "real_labels_sha256": [_sha256(ROOT / r["labels"]) for r in real_sets(self.cfg)] or None,
            "seed": self.cfg["seed"],
            "pretrained_weights_loaded": None,
            "model": f"CRNN (src/pkocr/models/crnn.py), width_stride={self.model.width_stride}",
            "parameters": sum(p.numel() for p in self.model.parameters()),
            "config": self.cfg,
            "train_labels": str(labels),
            "train_labels_sha256": _sha256(labels),
            "dataset_meta": json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else None,
            "packed_images": self.packed.meta if self.packed else None,
            "charset_sha256": _sha256(ROOT / self.cfg["data"]["charset"]),
            "torch": torch.__version__,
            "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        }
        if record["dataset_meta"]:
            record["dataset_meta"].pop("config", None)  # keep the record short; the sha identifies it
        (self.run_dir / "provenance.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        (self.run_dir / "config.yaml").write_text(yaml.safe_dump(self.cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")

    # --- checkpoints ------------------------------------------------------------------
    def _save(self, name: str) -> None:
        state = {
            "model": self.model.state_dict(), "opt": self.opt.state_dict(), "scaler": self.scaler.state_dict(),
            "step": self.step, "best_cer": self.best_cer, "config": self.cfg, "charset": self.codec.chars,
            "run_dir": str(self.run_dir), "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                                                  "python": random.getstate()},
        }
        tmp = self.run_dir / f"{name}.tmp"
        torch.save(state, tmp)
        tmp.replace(self.run_dir / name)

    def _load(self, path: Path) -> None:
        if not (self.run_dir / "provenance.json").exists():
            raise SystemExit(f"{self.run_dir} has no provenance.json: only runs started by this trainer can be resumed")
        # Load on the CPU: the saved random-number state must stay there. load_state_dict copies the
        # weights and optimiser state to the GPU itself.
        state = torch.load(path, map_location="cpu", weights_only=False)
        if state["charset"] != self.codec.chars:
            raise SystemExit("charset changed since this run started; start a new run")
        self.model.load_state_dict(state["model"])
        self.opt.load_state_dict(state["opt"])
        self.scaler.load_state_dict(state["scaler"])
        self.step, self.best_cer = state["step"], state["best_cer"]
        torch.set_rng_state(state["rng"]["torch"])
        np.random.set_state(state["rng"]["numpy"])
        random.setstate(state["rng"]["python"])

    # --- loop -------------------------------------------------------------------------
    def fit(self) -> None:
        t = self.cfg["train"]
        torch.manual_seed(self.cfg["seed"] + self.step)
        widths = self.train_set.widths()
        lengths = self.train_set.label_lengths()
        sampler = StepBatchSampler(widths, lengths, t["batch_size"], t["max_pixels"], self.cfg["seed"],
                                   start_step=self.step, curriculum=t.get("curriculum"),
                                   contiguous=t.get("contiguous_batches", False))
        data = self.train_set
        if self.real_sets:
            print("measuring the real line images...", flush=True)
            samplers, fractions, parts = [sampler], [1 - sum(f for _, f in self.real_sets)], [self.train_set]
            for k, (ds, f) in enumerate(self.real_sets, 1):
                samplers.append(StepBatchSampler(ds.widths(), ds.label_lengths(), t["batch_size"], t["max_pixels"],
                                                 self.cfg["seed"] + k, start_step=self.step, bucket_size=256))
                fractions.append(f)
                parts.append(ds)
            if fractions[0] < 0:
                raise SystemExit("data.real fractions add up to more than 1")
            data = MixedDataset(parts)
            sampler = MixedBatchSampler(samplers, fractions, data.starts[:-1].tolist(), self.cfg["seed"],
                                        start_step=self.step)
        loader = torch.utils.data.DataLoader(data, batch_sampler=sampler, collate_fn=collate,
                                             num_workers=t["num_workers"], pin_memory=self.device.type == "cuda",
                                             persistent_workers=t["num_workers"] > 0)
        try:
            from torch.utils.tensorboard import SummaryWriter
            tb = SummaryWriter(self.run_dir / "tb")
        except ImportError:
            tb = None

        progress = Progress(self.run_dir / "train.log", t["total_steps"], t["eval_every"],
                            lambda step: sampler.pixels_between(step, t["total_steps"]), start_step=self.step)
        progress.log(f"training from step {self.step:,} to {t['total_steps']:,}; waiting for the first batches...")
        self.model.train()
        t0, seen, run_loss = time.time(), 0, 0.0
        for x, widths_b, targets, target_lengths, _ in loader:
            if self.step >= t["total_steps"]:
                break
            lr = lr_at(self.step, self.cfg)
            for g in self.opt.param_groups:
                g["lr"] = lr
            x = x.to(self.device, non_blocking=True)
            with torch.autocast(self.device.type, dtype=torch.float16, enabled=self.amp):
                logits = self.model(x)
            loss = ctc_loss(self.model, logits, widths_b, targets, target_lengths)
            self.opt.zero_grad(set_to_none=True)
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.opt)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), t["grad_clip"])
            self.scaler.step(self.opt)
            self.scaler.update()
            self.step += 1
            seen += x.shape[0]
            step_loss = loss.item()
            run_loss += step_loss
            progress.step(self.step, x.numel(), step_loss)

            if self.step % t["log_every"] == 0:
                dt = time.time() - t0
                avg = run_loss / t["log_every"]
                progress.log(f"step {self.step:>7}  loss {avg:.4f}  lr {lr:.2e}  {seen / dt:,.0f} lines/s  {progress.eta()}")
                if tb:
                    tb.add_scalar("train/loss", avg, self.step)
                    tb.add_scalar("train/lr", lr, self.step)
                    tb.add_scalar("train/lines_per_s", seen / dt, self.step)
                t0, seen, run_loss = time.time(), 0, 0.0

            if self.step % t["eval_every"] == 0 or self.step == t["total_steps"]:
                t_eval = progress.evaluating()
                res = evaluate(self.model, self.val_set, self.codec, self.device, amp=self.amp,
                               limit=t.get("eval_limit"), num_workers=min(2, t["num_workers"]))
                s = res["summary"]
                msg = "  ".join(f"{k} {v['cer']:.2%}" for k, v in s.items() if k.startswith("script=") or k == "all")
                key = s["all"]["cer"]
                if self.real_val is not None:  # the best checkpoint is chosen on held-out real books
                    res_real = evaluate(self.model, self.real_val, self.codec, self.device, amp=self.amp,
                                        num_workers=min(2, t["num_workers"]))
                    key = res_real["summary"]["all"]["cer"]
                    parts = "".join(f"{k[7:]} {v['cer']:.2%}  " for k, v in res_real["summary"].items()
                                    if k.startswith("source=") and self.cfg["data"].get("show_sources"))
                    msg = f"held-out {key:.2%}  {parts}|  synthetic: {msg}" if parts else f"real {key:.2%}  |  synthetic: {msg}"
                    if self.photo_val is not None:  # then the average of sharp and photo-like lines decides
                        blurred = evaluate(self.model, self.photo_val, self.codec, self.device, amp=self.amp,
                                           num_workers=min(2, t["num_workers"]))["summary"]["all"]["cer"]
                        msg = f"photo-like {blurred:.2%}  {msg}"
                        key = (key + blurred) / 2
                    if tb:
                        tb.add_scalar("val_cer/real", key, self.step)
                        tb.add_text("val/real_examples", "\n\n".join(
                            f"REF: {r['reference']}  \nOUT: {r['prediction']}" for r in res_real["lines"][:8]), self.step)
                progress.log(f"step {self.step:>7}  VAL CER  {msg}")
                if tb:
                    for k, v in s.items():
                        tb.add_scalar(f"val_cer/{k}", v["cer"], self.step)
                        tb.add_scalar(f"val_wer/{k}", v["wer"], self.step)
                    tb.add_text("val/examples", "\n\n".join(
                        f"REF: {r['reference']}  \nOUT: {r['prediction']}" for r in res["lines"][:8]), self.step)
                if key < self.best_cer:
                    self.best_cer = key
                    self._save("best.pt")
                self._save("last.pt")
                progress.evaluated(t_eval)
                t0 += time.time() - t_eval  # don't count the check as training time
            elif self.step % t["save_every"] == 0:
                self._save("last.pt")

        self._save("last.pt")
        if tb:
            tb.close()
        progress.log(f"finished at step {self.step}; best validation CER {self.best_cer:.2%}")
