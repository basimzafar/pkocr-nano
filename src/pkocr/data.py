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
import hashlib
import json
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .bidi_order import to_visual
from .codec import Codec, has_arabic
from .photo import photo_effect, settings
from .slant import settings as slant_settings
from .slant import slant_effect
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


def png_size(path: Path) -> tuple[int, int] | None:
    """(width, height) from a PNG header, or None if not a PNG."""
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", head[16:24])
    return None


def read_labels(path: Path) -> list[Line]:
    path = Path(path)
    root = path.parent
    lines = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            text = normalize(row["text"], row.get("script"))
            script = row.get("script") or ("english" if not has_arabic(text) else "urdu")
            visual = row.get("visual") or to_visual(text, rtl=script != "english")
            meta = {k: v for k, v in row.items() if k not in ("image", "text", "visual", "script")}
            lines.append(Line(root / row["image"], text, visual, script, meta))
    return lines


def read_picture(path: Path, flags: int = cv2.IMREAD_COLOR) -> np.ndarray | None:
    """cv2.imread that also opens paths with non-English letters on Windows (None if it can't be read)."""
    try:
        return cv2.imdecode(np.fromfile(str(path), np.uint8), flags)
    except (OSError, cv2.error):
        return None


def load_image(path: Path, height: int = HEIGHT) -> np.ndarray:
    """Grayscale image resized to `height`, as float32 ink map (1 = black ink, 0 = white paper)."""
    img = read_picture(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return to_ink(img, height)


def text_is_lighter(img: np.ndarray) -> bool:
    """True for light text on a darker background: the pixels furthest from the background (the
    median) are lighter than it. Dark text on dim or tinted paper is not inverted."""
    d = img.astype(np.float32) - np.median(img)
    far = np.abs(d) > np.percentile(np.abs(d), 85)
    return bool(far.any() and d[far].mean() > 0)


def to_ink(img: np.ndarray, height: int = HEIGHT) -> np.ndarray:
    """Resize to `height` and map to ink (1 = ink, 0 = paper).

    Light-on-dark lines are inverted, and contrast is stretched so the background (the median) becomes
    white and the darkest 1% black: scans of yellowed or tinted paper then look like the clean synthetic
    lines. Chosen on UTRSet-Real *train* lines with crnn_v2_001 (CER 29.3% -> 27.7%; inversion alone
    made no difference). Synthetic lines are almost unchanged.
    """
    if text_is_lighter(img):
        img = 255 - img
    h, w = img.shape
    if h != height:
        new_w = max(STRIDE, round(w * height / h))
        img = cv2.resize(img, (new_w, height), interpolation=cv2.INTER_AREA if h > height else cv2.INTER_CUBIC)
    img = img.astype(np.float32)
    lo, bg = np.percentile(img, 1), np.median(img)
    if bg - lo > 10:  # leave blank or nearly blank images alone
        img = np.clip((img - lo) / (bg - lo), 0.0, 1.0) * 255.0
    return 1.0 - img / 255.0


class PackedImages:
    """A dataset packed by scripts/pack_dataset.py: all PNGs in one file, sorted by width.

    Refuses to load if labels.tsv changed since packing (rows would no longer match).
    """

    def __init__(self, folder: Path, labels: Path):
        self.folder = Path(folder)
        meta = json.loads((self.folder / "meta.json").read_text(encoding="utf-8"))
        h = hashlib.sha256()
        with open(labels, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        if h.hexdigest() != meta["labels_sha256"]:
            raise SystemExit(f"{labels} changed since {self.folder} was packed; re-run scripts/pack_dataset.py")
        self.meta = meta
        idx = np.load(self.folder / "index.npz")
        n = meta["lines"]
        self.offset = np.empty(n, np.int64)
        self.length = np.empty(n, np.int32)
        self.width = np.empty(n, np.int32)
        self.offset[idx["row"]] = idx["offset"]  # by labels.tsv data row
        self.length[idx["row"]] = idx["length"]
        self.width[idx["row"]] = idx["width"]
        self.path = self.folder / "images.bin"


class LineDataset(torch.utils.data.Dataset):
    """Line images + CTC targets.

    __getitem__ (which runs in the DataLoader worker processes) reads only numpy arrays, never
    the `lines` list. Touching millions of Python objects in forked workers updates their
    reference counts, which makes every worker gradually copy them all; with 3M lines and
    several workers that alone can exhaust RAM. Numpy arrays have no per-item refcounts, so
    the workers keep sharing one copy.
    """

    def __init__(self, lines: list[Line], codec: Codec, height: int = HEIGHT,
                 packed: PackedImages | None = None, row_start: int = 0, photo: dict | None = None,
                 photo_seed: int | None = None, slant: dict | None = None):
        """`packed`: read images from a packed file instead of the PNG folder. `row_start`: data row of
        labels.tsv that lines[0] came from (e.g. the validation lines start at len(all) - val_count).
        `photo`: settings of pkocr.photo, applied to a share `p` of the lines. Random each time a line is
        read, or always the same per line when `photo_seed` is given (for validation and tests).
        `slant`: settings of pkocr.slant, likewise for a share `p` of the lines (before the photo effect)."""
        self.slant = slant_settings(slant) if slant is not None else None
        self.photo = settings(photo) if photo is not None else None
        self.photo_seed = photo_seed
        self.lines = lines  # main process only (evaluation, curriculum lengths)
        self.codec = codec
        self.height = height
        self._packed_path = None
        if packed is not None:
            if height != HEIGHT:
                raise ValueError("packed datasets store widths for the standard height")
            rows = slice(row_start, row_start + len(lines))
            if rows.stop > len(packed.offset):
                raise ValueError("lines extend past the packed dataset")
            self._packed_path = str(packed.path)
            self._offset, self._length = packed.offset[rows].copy(), packed.length[rows].copy()
            self._width = packed.width[rows].copy()
        self._fd, self._fd_pid = None, None
        self._paths = np.array([str(ln.image).encode("utf-8") for ln in lines], dtype=np.bytes_)
        encoded = [codec.encode(ln.visual) for ln in lines]
        self._target_lengths = np.fromiter((len(t) for t in encoded), dtype=np.int64, count=len(encoded))
        self._target_starts = np.concatenate([[0], np.cumsum(self._target_lengths)[:-1]]).astype(np.int64)
        dtype = np.int16 if codec.num_classes < 2 ** 15 else np.int32
        self._targets = np.fromiter((c for t in encoded for c in t), dtype=dtype, count=int(self._target_lengths.sum()))

    def label_lengths(self) -> np.ndarray:
        return self._target_lengths

    def __len__(self) -> int:
        return len(self._target_lengths)

    def release_lines(self) -> None:
        """Free the Line objects (several GB for 3M lines) once only the arrays are needed. Packed
        datasets only: widths and images then come from the packed index."""
        if self._packed_path is None:
            raise ValueError("release_lines() needs a packed dataset")
        self.lines = None
        self._paths = np.array([], dtype=np.bytes_)  # PNG paths: unused when reading the packed file

    def widths(self) -> np.ndarray:
        """Image widths after resizing to `height` (fast for PNGs: reads only the header)."""
        if self._packed_path is not None:
            return self._width.copy()
        out = np.empty(len(self.lines), dtype=np.int32)
        for i, ln in enumerate(self.lines):
            if ln.meta.get("width"):  # measured when the lines were imported (scripts/import_arabic.py)
                out[i] = int(ln.meta["width"])
                continue
            size = png_size(ln.image)
            if size is None or size[1] != self.height:  # not a PNG at the model height: load it to resize
                out[i] = load_image(ln.image, self.height).shape[1]
            else:
                out[i] = size[0]
        return out

    def _target(self, i: int) -> list[int]:
        s, n = self._target_starts[i], self._target_lengths[i]
        return self._targets[s: s + n].tolist()

    def __getitem__(self, i: int):
        if self._packed_path is not None:
            return self.__getitems__([i])[0]
        path = Path(self._paths[i].decode("utf-8"))
        if self.photo is None and self.slant is None:
            return load_image(path, self.height), self._target(i), i
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise FileNotFoundError(path)
        return to_ink(self._effects(img, i, self._any_image), self.height), self._target(i), i

    def _any_image(self, rng: np.random.Generator) -> np.ndarray | None:
        path = self._paths[int(rng.integers(len(self._paths)))].decode("utf-8")
        return cv2.imread(path, cv2.IMREAD_GRAYSCALE)

    def _effects(self, img: np.ndarray, i: int, another) -> np.ndarray:
        """The slant and photo effects, each on its share of the lines. `another(rng)`: some other line image."""
        if self.photo is None and self.slant is None:
            return img
        # torch's generator is seeded differently in every worker process
        seed = [self.photo_seed, int(i)] if self.photo_seed is not None else int(torch.randint(2 ** 62, (1,)))
        rng = np.random.default_rng(seed)
        if self.slant is not None and rng.random() < self.slant["p"] and not text_is_lighter(img):
            other = another(rng)
            img = slant_effect(img, rng, self.slant, None if other is None or text_is_lighter(other) else other)
        return photo_effect(img, rng, self.photo) if self.photo is not None and rng.random() < self.photo["p"] else img

    def __getitems__(self, indices: list[int]) -> list:
        """A whole batch at once (the DataLoader calls this). From a packed file, lines that lie close
        together are fetched with one read, so a width-similar batch costs about one disk seek."""
        if self._packed_path is None:
            return [self[i] for i in indices]
        if self._fd is None or self._fd_pid != os.getpid():  # one file handle per worker process
            self._fd, self._fd_pid = os.open(self._packed_path, os.O_RDONLY), os.getpid()
        idx = np.asarray(indices)
        order = idx[np.argsort(self._offset[idx], kind="stable")]
        images = {}
        k = 0
        while k < len(order):  # group into runs with gaps under 1 MB and read each run once
            j = k + 1
            while (j < len(order) and self._offset[order[j]] - (self._offset[order[j - 1]] + self._length[order[j - 1]]) < (1 << 20)
                   and self._offset[order[j]] + self._length[order[j]] - self._offset[order[k]] < (16 << 20)):
                j += 1
            start = int(self._offset[order[k]])
            end = int(self._offset[order[j - 1]] + self._length[order[j - 1]])
            buf = os.pread(self._fd, end - start, start)
            last = None  # the line before it in the file serves as its neighbour
            for i in order[k:j]:
                o = int(self._offset[i]) - start
                img = cv2.imdecode(np.frombuffer(buf, np.uint8, int(self._length[i]), o), cv2.IMREAD_GRAYSCALE)
                images[int(i)] = to_ink(self._effects(img, int(i), lambda rng, last=last: last), self.height)
                last = img
            k = j
        return [(images[int(i)], self._target(int(i)), int(i)) for i in indices]

    def __getstate__(self):  # file handles don't cross process boundaries
        state = self.__dict__.copy()
        state["_fd"], state["_fd_pid"] = None, None
        return state


class MixedDataset(torch.utils.data.Dataset):
    """Several LineDatasets end to end: index i < len(parts[0]) is parts[0][i], and so on.
    Batches from MixedBatchSampler come from one part, so packed batches stay one disk read."""

    def __init__(self, parts: list[LineDataset]):
        self.parts = parts
        self.starts = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self) -> int:
        return int(self.starts[-1])

    def _locate(self, i: int) -> tuple[int, int]:
        k = int(np.searchsorted(self.starts, i, side="right")) - 1
        return k, i - int(self.starts[k])

    def __getitem__(self, i: int):
        return self.__getitems__([i])[0]

    def __getitems__(self, indices: list[int]) -> list:
        groups: dict[int, list[tuple[int, int]]] = {}
        for pos, i in enumerate(indices):
            k, j = self._locate(int(i))
            groups.setdefault(k, []).append((pos, j))
        out = [None] * len(indices)
        for k, items in groups.items():
            got = self.parts[k].__getitems__([j for _, j in items])
            for (pos, _), (img, target, _) in zip(items, got):
                out[pos] = (img, target, int(indices[pos]))
        return out


class MixedBatchSampler(torch.utils.data.Sampler):
    """Each step draws its whole batch from one part of a MixedDataset: part k with probability
    fractions[k], decided by (seed, step) so a resumed run continues the same sequence."""

    def __init__(self, samplers: list["StepBatchSampler"], fractions: list[float], starts: list[int], seed: int,
                 start_step: int = 0):
        self.samplers, self.starts, self.seed, self.start_step = samplers, starts, seed, start_step
        self.p = np.asarray(fractions, dtype=np.float64) / np.sum(fractions)

    def batch(self, step: int) -> list[int]:
        k = int(np.random.default_rng([self.seed, 7919, step]).choice(len(self.samplers), p=self.p))
        return [self.starts[k] + i for i in self.samplers[k].batch(step)]

    def pixels_between(self, start: int, end: int) -> float:
        return float(sum(p * s.pixels_between(start, end) for p, s in zip(self.p, self.samplers)))

    def __iter__(self):
        step = self.start_step
        while True:
            yield self.batch(step)
            step += 1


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
                 seed: int, start_step: int = 0, curriculum: list[dict] | None = None, bucket_size: int = 2048,
                 contiguous: bool = False):
        """contiguous: take each batch as a random run of consecutive lines (in width order) inside its
        bucket instead of a random subset of the bucket. With a packed dataset (stored in width order)
        a batch is then one short disk read; the lines are still random content of about equal width."""
        self.contiguous = contiguous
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

    def pixels_between(self, start: int, end: int) -> float:
        """Expected pixels in batches start..end-1 (for time estimates)."""
        if not hasattr(self, "_mean_pixels"):
            self._mean_pixels = []
            for _, buckets in self.stages:
                size = np.array([len(b) for b in buckets], dtype=np.float64)
                widest = np.array([self.widths[b].max() for b in buckets], dtype=np.float64) * HEIGHT
                n = np.clip(self.max_pixels // np.maximum(widest, 1), 1, np.minimum(self.batch_size, size))
                # a contiguous batch is about as wide as its bucket's average line
                width = np.array([self.widths[b].mean() for b in buckets]) * HEIGHT if self.contiguous else widest
                self._mean_pixels.append(float((size / size.sum() * n * width).sum()))
        total, at = 0.0, start
        for (until, _), mean in zip(self.stages, self._mean_pixels):
            stop = end if until is None else min(until, end)
            if stop > at:
                total, at = total + (stop - at) * mean, stop
        return total

    def batch(self, step: int) -> list[int]:
        buckets = next(b for until, b in self.stages if until is None or step < until)
        rng = np.random.default_rng([self.seed, step])
        sizes = np.array([len(b) for b in buckets], dtype=np.float64)
        bucket = buckets[int(rng.choice(len(buckets), p=sizes / sizes.sum()))]
        widest = int(self.widths[bucket].max()) * HEIGHT
        n = max(1, min(self.batch_size, self.max_pixels // max(widest, 1), len(bucket)))
        if self.contiguous:
            start = int(rng.integers(0, len(bucket) - n + 1))
            return bucket[start: start + n].tolist()
        return rng.choice(bucket, size=n, replace=False).tolist()

    def __iter__(self):
        step = self.start_step
        while True:
            yield self.batch(step)
            step += 1
