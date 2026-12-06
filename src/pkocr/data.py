"""Line-image datasets and width-bucketed, step-deterministic batching.

Label files are tab-separated with a header. Recognised columns:
    image   path relative to the label file's folder           (required)
    text    reading-order transcription                         (required)
    script  urdu / english / mixed                              (optional; default from the text)
    visual  left-to-right image order (synthetic data has it)   (optional; computed if absent)
Other columns (font, source) are kept as metadata.
"""

from __future__ import annotations

import csv
import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .bidi_order import to_visual
from .codec import Codec, has_arabic
from .textnorm import normalize

HEIGHT = 48
STRIDE = 4  # CRNN downsamples width by 4: one output step per 4 input pixels


@dataclass(frozen=True)
class Line:
    image: Path
    text: str
    visual: str
    script: str
    meta: dict


def png_width(path: Path) -> int | None:
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">I", head[16:20])[0]
    return None


def read_labels(path: Path) -> list[Line]:
    path = Path(path)
    root = path.parent
    lines = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            text = normalize(row["text"])
            script = row.get("script") or ("english" if not has_arabic(text) else "urdu")
            visual = row.get("visual") or to_visual(text, rtl=script != "english")
            meta = {k: v for k, v in row.items() if k not in ("image", "text", "visual", "script")}
            lines.append(Line(root / row["image"], text, visual, script, meta))
    return lines


def load_image(path: Path, height: int = HEIGHT) -> np.ndarray:
    """Grayscale image resized to `height`, as float32 ink map (1 = black ink, 0 = white paper)."""
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape
    if h != height:
        new_w = max(STRIDE, round(w * height / h))
        img = cv2.resize(img, (new_w, height), interpolation=cv2.INTER_AREA if h > height else cv2.INTER_CUBIC)
    return 1.0 - img.astype(np.float32) / 255.0


class LineDataset(torch.utils.data.Dataset):
    """Line images + CTC targets.

    __getitem__ (which runs in the DataLoader worker processes) reads only numpy arrays, never
    the `lines` list. Touching millions of Python objects in forked workers updates their
    reference counts, which makes every worker gradually copy them all; with 3M lines and
    several workers that alone can exhaust RAM. Numpy arrays have no per-item refcounts, so
    the workers keep sharing one copy.
    """

    def __init__(self, lines: list[Line], codec: Codec, height: int = HEIGHT):
        self.lines = lines  # main process only (evaluation, curriculum lengths)
        self.codec = codec
        self.height = height
        self._paths = np.array([str(ln.image).encode("utf-8") for ln in lines], dtype=np.bytes_)
        encoded = [codec.encode(ln.visual) for ln in lines]
        self._target_lengths = np.fromiter((len(t) for t in encoded), dtype=np.int64, count=len(encoded))
        self._target_starts = np.concatenate([[0], np.cumsum(self._target_lengths)[:-1]]).astype(np.int64)
        dtype = np.int16 if codec.num_classes < 2 ** 15 else np.int32
        self._targets = np.fromiter((c for t in encoded for c in t), dtype=dtype, count=int(self._target_lengths.sum()))

    def label_lengths(self) -> np.ndarray:
        return self._target_lengths

    def __len__(self) -> int:
        return len(self.lines)

    def widths(self) -> np.ndarray:
        """Image widths after resizing to `height` (fast for PNGs: reads only the header)."""
        out = np.empty(len(self.lines), dtype=np.int32)
        for i, ln in enumerate(self.lines):
            w = png_width(ln.image)
            if w is None or ln.image.suffix.lower() != ".png" or self.height != HEIGHT:
                w = load_image(ln.image, self.height).shape[1]
            out[i] = w
        return out

    def __getitem__(self, i: int):
        path = Path(self._paths[i].decode("utf-8"))
        s, n = self._target_starts[i], self._target_lengths[i]
        return load_image(path, self.height), self._targets[s: s + n].tolist(), i


def collate(batch):
    imgs, targets, idx = zip(*batch)
    width = max(im.shape[1] for im in imgs)
    width = -(-width // STRIDE) * STRIDE
    x = torch.zeros(len(imgs), 1, imgs[0].shape[0], width)
    for k, im in enumerate(imgs):
        x[k, 0, :, : im.shape[1]] = torch.from_numpy(im)
    widths = torch.tensor([im.shape[1] for im in imgs], dtype=torch.long)
    target_lengths = torch.tensor([len(t) for t in targets], dtype=torch.long)
    flat = torch.tensor([c for t in targets for c in t], dtype=torch.long)
    return x, widths, flat, target_lengths, torch.tensor(idx)


class StepBatchSampler(torch.utils.data.Sampler):
    """Infinite stream of width-similar batches. Batch number s depends only on (seed, s),
    so training resumes exactly where it stopped. Optional curriculum: until a given
    step, only lines whose label is at most `max_len` characters are used.
    """

    def __init__(self, widths: np.ndarray, label_lengths: np.ndarray, batch_size: int, max_pixels: int,
                 seed: int, start_step: int = 0, curriculum: list[dict] | None = None, bucket_size: int = 2048):
        self.widths = widths
        self.batch_size = batch_size
        self.max_pixels = max_pixels
        self.seed = seed
        self.start_step = start_step
        self.stages = []  # (until_step, buckets)
        for stage in (curriculum or []) + [{"until": None, "max_len": None}]:
            keep = np.arange(len(widths)) if stage["max_len"] is None else np.flatnonzero(label_lengths <= stage["max_len"])
            if len(keep) == 0:
                raise ValueError(f"curriculum stage {stage} selects no lines")
            keep = keep[np.argsort(widths[keep], kind="stable")]
            buckets = [keep[i: i + bucket_size] for i in range(0, len(keep), bucket_size)]
            self.stages.append((stage["until"], buckets))

    def batch(self, step: int) -> list[int]:
        buckets = next(b for until, b in self.stages if until is None or step < until)
        rng = np.random.default_rng([self.seed, step])
        sizes = np.array([len(b) for b in buckets], dtype=np.float64)
        bucket = buckets[int(rng.choice(len(buckets), p=sizes / sizes.sum()))]
        widest = int(self.widths[bucket].max()) * HEIGHT
        n = max(1, min(self.batch_size, self.max_pixels // max(widest, 1), len(bucket)))
        return rng.choice(bucket, size=n, replace=False).tolist()

    def __iter__(self):
        step = self.start_step
        while True:
            yield self.batch(step)
            step += 1
