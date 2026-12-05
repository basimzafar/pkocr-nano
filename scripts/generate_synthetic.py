"""Generate synthetic text-line images + labels (Milestone 2).

    python scripts/generate_synthetic.py --config configs/synth_v1.yaml --out data/synthetic/v1 --count 3000000

Output:
    <out>/images/0000/00000000.png ...   1,000 images per folder
    <out>/labels/0000.tsv ...            one labels file per folder (written last, atomically)
    <out>/labels.tsv                     all labels: image, script, font, text, visual (when complete)
                                         text = reading order; visual = left-to-right order in the image
    <out>/meta.json                      config, seed, git commit, font & corpus hashes (provenance)

Interrupted? Run the same command again: finished folders are skipped. Sample i is
always the same image, so a resumed dataset equals one generated in a single run.
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkocr.charset import load_charset  # noqa: E402
from pkocr.synth.generate import check_fonts, make_sample  # noqa: E402
from pkocr.synth.render import setup_fonts  # noqa: E402
from pkocr.synth.text import Corpus, TextSampler  # noqa: E402

HEADER = "image\tscript\tfont\ttext\tvisual\n"
_state: dict = {}


def resolve(path: str) -> Path:
    p = Path(path)
    return p if p.is_absolute() else ROOT / p


def load_corpora(cfg: dict) -> None:
    """Load corpora. Done in the parent before fork, so workers share the memory."""
    urdu = Corpus(resolve(cfg["corpora"]["urdu"]))
    english = Corpus(resolve(cfg["corpora"]["english"]))
    _state["cfg"] = cfg
    _state["sampler"] = TextSampler(cfg["text"], urdu, english, set(load_charset()))


def init_worker(cfg: dict) -> None:
    """Start Pango in each worker. Pango/GLib must NOT be started before fork: it deadlocks."""
    if not _state:  # spawn start method: nothing inherited
        load_corpora(cfg)
    setup_fonts(resolve(cfg["font_dir"]))
    check_fonts(cfg)


def write_shard(args: tuple[int, int, Path]) -> int:
    shard, count, out = args
    cfg, sampler = _state["cfg"], _state["sampler"]
    size = cfg["output"]["shard_size"]
    folder = out / "images" / f"{shard:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index in range(shard * size, min((shard + 1) * size, count)):
        s = make_sample(index, cfg, sampler)
        rel = f"images/{shard:04d}/{index:08d}.png"
        cv2.imwrite(str(out / rel), s.image)
        rows.append(f"{rel}\t{s.script}\t{s.font}\t{s.text}\t{s.visual}\n")
    tmp = out / "labels" / f"{shard:04d}.tsv.tmp"
    tmp.write_text("".join(rows), encoding="utf-8")
    os.replace(tmp, out / "labels" / f"{shard:04d}.tsv")
    return len(rows)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return commit + ("-dirty" if dirty else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, default=ROOT / "configs/synth_v1.yaml")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--count", type=int, required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    out = args.out
    (out / "labels").mkdir(parents=True, exist_ok=True)

    meta_path = out / "meta.json"
    if meta_path.exists():
        old = json.loads(meta_path.read_text(encoding="utf-8"))
        if old["config"] != cfg or old["count"] != args.count:
            sys.exit(f"{out} was started with a different config or --count; use a new --out folder")

    load_corpora(cfg)
    size = cfg["output"]["shard_size"]
    shards = (args.count + size - 1) // size
    todo = [s for s in range(shards) if not (out / "labels" / f"{s:04d}.tsv").exists()]
    print(f"{args.count:,} samples in {shards} shards; {shards - len(todo)} already done; "
          f"{len(todo)} to go with {args.workers} workers", file=sys.stderr)

    meta = {
        "count": args.count,
        "config_file": str(args.config),
        "config": cfg,
        "git_commit": git_commit(),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "fonts": {p.name: sha256(p) for p in sorted(resolve(cfg["font_dir"]).glob("*.[ot]tf"))},
        "corpora": {k: {"file": v, "sha256": sha256(resolve(v)), "sentences": len(getattr(_state["sampler"], k))}
                    for k, v in cfg["corpora"].items()},
        "charset_sha256": sha256(ROOT / "configs/charset.txt"),
    }
    if not meta_path.exists():
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    start = time.time()
    done = 0
    method = "fork" if "fork" in mp.get_all_start_methods() else "spawn"
    with mp.get_context(method).Pool(args.workers, init_worker, (cfg,)) as pool:
        for n in pool.imap_unordered(write_shard, [(s, args.count, out) for s in todo]):
            done += n
            rate = done / (time.time() - start)
            left = (sum(min(size, args.count - s * size) for s in todo) - done) / max(rate, 1e-9)
            print(f"\r{done:,} images, {rate:,.0f}/s, ~{left / 60:,.0f} min left   ", end="", file=sys.stderr)
    print(file=sys.stderr)

    with (out / "labels.tsv").open("w", encoding="utf-8") as f:
        f.write(HEADER)
        for s in range(shards):
            f.write((out / "labels" / f"{s:04d}.tsv").read_text(encoding="utf-8"))
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"done: {out / 'labels.tsv'}", file=sys.stderr)


if __name__ == "__main__":
    main()
