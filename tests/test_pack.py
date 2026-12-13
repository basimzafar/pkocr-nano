"""Packed dataset: pack_dataset.py output gives the same images and widths as the PNG folder."""

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from pkocr.codec import Codec
from pkocr.data import LineDataset, PackedImages, StepBatchSampler, read_labels

ROOT = Path(__file__).resolve().parents[1]


def make_dataset(root: Path, n: int = 120) -> Path:
    rng = np.random.default_rng(0)
    (root / "images" / "0000").mkdir(parents=True)
    rows = ["image\tscript\ttext\tvisual"]
    for i in range(n):
        h = 48 if i % 10 else 60  # a few lines need resizing to 48 px
        w = int(rng.integers(20, 700))
        img = rng.integers(0, 256, size=(h, w), dtype=np.uint8)
        cv2.imwrite(str(root / "images" / "0000" / f"{i:05d}.png"), img)
        text = "abc"[: 1 + i % 3]
        rows.append(f"images/0000/{i:05d}.png\tenglish\t{text}\t{text}")
    (root / "labels.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8")
    return root / "labels.tsv"


@pytest.fixture(scope="module")
def packed(tmp_path_factory):
    root = tmp_path_factory.mktemp("ds")
    labels = make_dataset(root)
    subprocess.run([sys.executable, str(ROOT / "scripts" / "pack_dataset.py"), "--labels", str(labels),
                    "--out", str(root / "packed")], check=True, capture_output=True)
    return labels, root / "packed"


def test_packed_matches_folder(packed):
    labels, out = packed
    codec = Codec(list("abc"))
    lines = read_labels(labels)
    pk = PackedImages(out, labels)
    split = 100
    for part, start in ((lines[:split], 0), (lines[split:], split)):
        plain = LineDataset(part, codec)
        fast = LineDataset(part, codec, packed=pk, row_start=start)
        assert np.array_equal(plain.widths(), fast.widths())
        idx = list(range(len(part)))[::-1]
        got = fast.__getitems__(idx)
        for i, (img, target, j) in zip(idx, got):
            ref_img, ref_target, _ = plain[i]
            assert j == i and target == ref_target
            assert np.array_equal(img, ref_img)
        assert np.array_equal(fast[3][0], plain[3][0])


def test_packed_order_is_width_sorted(packed):
    _, out = packed
    idx = np.load(out / "index.npz")
    assert np.all(np.diff(idx["width"]) >= 0)
    assert np.all(idx["offset"][1:] == idx["offset"][:-1] + idx["length"][:-1])


def test_packed_rejects_changed_labels(packed, tmp_path):
    labels, out = packed
    other = tmp_path / "labels.tsv"
    other.write_text(labels.read_text(encoding="utf-8") + "images/0000/00000.png\tenglish\ta\ta\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        PackedImages(out, other)


def test_contiguous_batches_deterministic_and_in_bucket():
    rng = np.random.default_rng(1)
    widths = rng.integers(10, 500, size=5000).astype(np.int32)
    lengths = rng.integers(1, 40, size=5000)
    a = StepBatchSampler(widths, lengths, 32, 10**9, seed=3, contiguous=True, bucket_size=256)
    b = StepBatchSampler(widths, lengths, 32, 10**9, seed=3, contiguous=True, bucket_size=256)
    order = np.argsort(widths, kind="stable")
    pos = np.empty_like(order)
    pos[order] = np.arange(len(order))
    for step in range(50):
        batch = a.batch(step)
        assert batch == b.batch(step)
        p = np.sort(pos[batch])
        assert len(batch) == 32 and np.all(np.diff(p) == 1)  # one contiguous run in width order


def test_dark_background_is_inverted():
    from pkocr.data import to_ink
    light = np.full((48, 100), 230, np.uint8)
    light[20:28, 10:90] = 20                      # dark text on light paper
    assert np.allclose(to_ink(light), to_ink(255 - light))  # same ink map for light text on dark
    tinted = (light.astype(np.float32) * 0.45 + 10).astype(np.uint8)  # same line on dim, dark paper
    assert np.median(tinted) < 128
    assert to_ink(tinted)[24, 50] > 0.9 and to_ink(tinted)[5, 50] < 0.1  # text stays ink, paper becomes white


def test_mixed_sampler_offsets_and_share():
    from pkocr.data import MixedBatchSampler
    rng = np.random.default_rng(0)
    a = StepBatchSampler(rng.integers(10, 400, 3000).astype(np.int32), rng.integers(1, 30, 3000), 16, 10**9, seed=1)
    b = StepBatchSampler(rng.integers(10, 400, 500).astype(np.int32), rng.integers(1, 30, 500), 16, 10**9, seed=2)
    m = MixedBatchSampler([a, b], [0.7, 0.3], [0, 3000], seed=5)
    batches = [m.batch(s) for s in range(1000)]
    real = [bt for bt in batches if bt[0] >= 3000]
    assert all(all(i >= 3000 for i in bt) or all(i < 3000 for i in bt) for bt in batches)  # one part per batch
    assert all(i < 3500 for bt in real for i in bt)
    assert 0.25 < len(real) / 1000 < 0.35
    assert MixedBatchSampler([a, b], [0.7, 0.3], [0, 3000], seed=5).batch(123) == batches[123]
