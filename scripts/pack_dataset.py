"""Pack a line dataset's PNG files into one large file, sorted by image width.

Why: on a spinning hard disk, reading millions of small files in random order runs at ~150 files/s, so
training would wait on the disk (and the trainer's start-up width scan alone would take hours). Packed in
width order, the lines of one training batch (similar widths) sit next to each other in one file, so a
batch is a single short read.

The PNG bytes are copied unchanged, so the model sees exactly the same pixels as from the folder.

    python scripts/pack_dataset.py --labels data/synthetic/v2/labels.tsv --out data/synthetic/v2/packed

Output (in --out):
    images.bin   the PNG files, back to back, sorted by (width, row)
    index.npz    per line, in the same order: row (0-based data row of labels.tsv), offset, length, width
    meta.json    line count, labels.tsv sha256 (the trainer checks it), creation time

Two passes, both close to sequential on disk:
  1. read the PNGs in inode order (roughly the order they were written) and append each to a temporary
     file for its width band;
  2. sort each band in memory and append it to images.bin.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

HEIGHT = 48
STRIDE = 4
BAND = 16  # px of width per temporary band file
MAX_BANDS = 512


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def png_size(data: bytes) -> tuple[int, int]:
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    return struct.unpack(">II", data[16:24])


def model_width(w: int, h: int) -> int:
    """Width after load_image resizes to HEIGHT (same rule as pkocr.data.load_image)."""
    return w if h == HEIGHT else max(STRIDE, round(w * HEIGHT / h))


class Progress:
    """One live status line (rewritten in place about once a second) with rate and time left."""

    def __init__(self, label: str, total: float, unit: str = "files"):
        self.label, self.total, self.unit = label, total, unit
        self.t0 = self.last = time.time()

    @staticmethod
    def _fmt(s: float) -> str:
        s = int(s)
        return f"{s // 3600}h{s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"

    def update(self, done: float, force: bool = False) -> None:
        now = time.time()
        if not force and now - self.last < 1.0:
            return
        self.last = now
        el = now - self.t0
        rate = done / el if el > 0 else 0
        left = (self.total - done) / rate if rate > 0 else 0
        if self.unit == "GB":
            what = f"{done / 1e9:,.1f}/{self.total / 1e9:,.1f} GB, {rate / 1e6:,.0f} MB/s"
        else:
            what = f"{done:,.0f}/{self.total:,.0f} {self.unit}, {rate:,.0f}/s"
        pct = 100 * done / self.total if self.total else 100
        sys.stdout.write(f"\r{self.label}: {pct:5.1f}%  {what}  elapsed {self._fmt(el)}  left ~{self._fmt(left)}   ")
        sys.stdout.flush()

    def done(self, done: float) -> None:
        self.update(done, force=True)
        sys.stdout.write("\n")
        sys.stdout.flush()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    root = args.labels.parent
    out = args.out
    if (out / "index.npz").exists():
        sys.exit(f"{out} already has a packed dataset; delete it first to re-pack")
    tmp = out / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    with open(args.labels, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        col = next(reader).index("image")
        row_of = {r[col]: i for i, r in enumerate(reader)}
    n = len(row_of)
    print(f"{n:,} lines in {args.labels} ({time.time() - t0:.0f}s)", flush=True)

    # Pass 1: list files with their inode numbers (cheap: no stat), then read in inode order.
    entries = []  # (inode, relative path)
    dirs = sorted((d for d in os.scandir(root / "images") if d.is_dir()), key=lambda e: e.name)
    prog = Progress("step 1/4 listing folders", len(dirs), "folders")
    for k, d in enumerate(dirs):
        for e in os.scandir(d.path):
            if e.name.endswith(".png"):
                entries.append((e.inode(), f"images/{d.name}/{e.name}"))
        prog.update(k + 1)
    prog.done(len(dirs))
    for e in os.scandir(root / "images"):  # pictures directly in images/ (scripts/import_arabic.py)
        if e.name.endswith(".png") and e.is_file():
            entries.append((e.inode(), f"images/{e.name}"))
    entries.sort()
    missing = set(row_of) - {p for _, p in entries}
    if missing:
        sys.exit(f"{len(missing)} labelled images not found, e.g. {next(iter(missing))}")
    print(f"{len(entries):,} PNG files listed ({time.time() - t0:.0f}s)", flush=True)

    band_files: dict[int, object] = {}
    band_pos: dict[int, int] = {}
    rec_row = np.empty(n, np.int32)
    rec_band = np.empty(n, np.int16)
    rec_off = np.empty(n, np.int64)  # offset inside the band file
    rec_len = np.empty(n, np.int32)
    rec_w = np.empty(n, np.int32)
    k = 0
    t1 = time.time()
    prog = Progress("step 2/4 reading images", n)
    for _, rel in entries:
        row = row_of.get(rel)
        if row is None:
            continue  # unlabelled file
        with open(root / rel, "rb") as f:
            data = f.read()
        w, h = png_size(data)
        w = model_width(w, h)
        b = min(w // BAND, MAX_BANDS - 1)
        if b not in band_files:
            band_files[b] = open(tmp / f"band_{b:03d}.bin", "wb", buffering=1 << 20)
            band_pos[b] = 0
        band_files[b].write(data)
        rec_row[k], rec_band[k], rec_off[k], rec_len[k], rec_w[k] = row, b, band_pos[b], len(data), w
        band_pos[b] += len(data)
        k += 1
        prog.update(k)
    for f in band_files.values():
        f.close()
    prog.done(k)
    assert k == n, (k, n)

    # Pass 2: per band, sort by (width, row) and append to images.bin.
    order_all = np.lexsort((rec_row, rec_w))  # global (width, row) order; bands are width ranges
    index_off = np.empty(n, np.int64)
    pos = 0  # python int: summing int32 lengths in numpy would overflow at 2 GB
    total = int(rec_len.astype(np.int64).sum())
    prog = Progress("step 3/4 writing images.bin", total, "GB")
    with open(out / "images.bin", "wb", buffering=1 << 22) as dst:
        for b in sorted(band_files):
            sel = order_all[rec_band[order_all] == b]
            buf = (tmp / f"band_{b:03d}.bin").read_bytes()
            for i in sel:
                o, ln = int(rec_off[i]), int(rec_len[i])
                dst.write(buf[o: o + ln])
                index_off[i] = pos
                pos += ln
                prog.update(pos)
            del buf
            (tmp / f"band_{b:03d}.bin").unlink()
    tmp.rmdir()
    prog.done(pos)

    np.savez(out / "index.npz", row=rec_row[order_all], offset=index_off[order_all],
             length=rec_len[order_all], width=rec_w[order_all])
    meta = {"lines": n, "labels": str(args.labels), "labels_sha256": sha256(args.labels),
            "bytes": pos, "created": time.strftime("%Y-%m-%d %H:%M:%S"), "order": "width, then row"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Spot check: random lines read back from images.bin equal their original files.
    rng = np.random.default_rng(0)
    rows_rel = {v: p for p, v in row_of.items()}
    idx = np.load(out / "index.npz")
    check = rng.choice(n, size=min(2000, n), replace=False)
    prog = Progress("step 4/4 verifying random lines", len(check), "lines")
    with open(out / "images.bin", "rb") as f:
        for c, j in enumerate(check):
            f.seek(int(idx["offset"][j]))
            if f.read(int(idx["length"][j])) != (root / rows_rel[int(idx["row"][j])]).read_bytes():
                sys.exit(f"\nMISMATCH at packed position {j}: packing is NOT valid, do not train on it")
            prog.update(c + 1)
    prog.done(len(check))
    print(f"OK: {n:,} lines, {pos / 1e9:.1f} GB packed, {len(check):,} random lines verified identical. "
          f"Total time {Progress._fmt(time.time() - t0)}. Output: {out}", flush=True)


if __name__ == "__main__":
    main()
