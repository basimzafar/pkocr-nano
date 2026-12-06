import numpy as np
import pytest

torch = pytest.importorskip("torch")

from pkocr.codec import Codec, visual_to_text  # noqa: E402
from pkocr.data import StepBatchSampler, collate  # noqa: E402
from pkocr.models.crnn import CRNN  # noqa: E402
from pkocr.training import ctc_loss, lr_at  # noqa: E402


def test_codec_round_trip():
    codec = Codec.from_file()
    assert codec.num_classes == len(codec.chars) + 1
    ids = codec.encode("Hello 15")
    assert 0 not in ids
    # greedy decode: repeats merge, blanks separate genuine doubles
    seq = []
    for k in ids:
        seq += [k, k, 0]
    assert codec.decode_greedy(np.array(seq)) == "Hello 15"
    with pytest.raises(ValueError, match="not in the charset"):
        codec.encode(chr(0x4E2D))


def test_visual_to_text_detects_direction():
    kitab = "".join(chr(c) for c in (0x06A9, 0x062A, 0x0627, 0x0628))
    assert visual_to_text(kitab[::-1]) == kitab
    assert visual_to_text("plain English") == "plain English"


@pytest.mark.parametrize("stride, steps, lengths_expected", [(4, 50, [30, 50, 16]), (2, 100, [60, 100, 32])])
def test_crnn_shapes_and_loss(stride, steps, lengths_expected):
    codec = Codec.from_file()
    model = CRNN(codec.num_classes, channels=(8, 16, 16, 16, 32, 32), lstm_hidden=16, width_stride=stride)
    batch = [(np.random.rand(48, w).astype(np.float32), codec.encode(t), i)
             for i, (w, t) in enumerate([(120, "abc"), (200, "hello"), (64, "x")])]
    x, widths, targets, lengths, idx = collate(batch)
    assert x.shape == (3, 1, 48, 200)
    logits = model(x)
    assert logits.shape == (steps, 3, codec.num_classes)
    assert model.output_lengths(widths).tolist() == lengths_expected
    loss = ctc_loss(model, logits, widths, targets, lengths)
    loss.backward()
    assert torch.isfinite(loss)


def test_odd_width_padding_stride2():
    # collate pads every batch to a multiple of 4, so every width yields enough steps at either stride
    codec = Codec.from_file()
    model = CRNN(codec.num_classes, channels=(8, 16, 16, 16, 32, 32), lstm_hidden=16, width_stride=2)
    x, widths, *_ = collate([(np.random.rand(48, 37).astype(np.float32), codec.encode("ab"), 0)])
    assert model(x).shape[0] >= int(model.output_lengths(widths)[0])


def test_step_sampler_is_deterministic_and_respects_curriculum():
    rng = np.random.default_rng(0)
    widths = rng.integers(50, 1500, size=5000)
    lengths = rng.integers(1, 70, size=5000)
    cur = [{"until": 10, "max_len": 15}]
    a = StepBatchSampler(widths, lengths, 32, 48 * 1500 * 32, seed=3, curriculum=cur, bucket_size=256)
    b = StepBatchSampler(widths, lengths, 32, 48 * 1500 * 32, seed=3, curriculum=cur, bucket_size=256, start_step=5)
    assert a.batch(7) == b.batch(7)
    for s in range(10):
        assert all(lengths[i] <= 15 for i in a.batch(s))
    assert max(lengths[i] for s in range(10, 60) for i in a.batch(s)) > 15
    small = StepBatchSampler(widths, lengths, 32, 48 * 1500 * 4, seed=3, bucket_size=256)
    assert all(len(small.batch(s)) <= 32 for s in range(50))
    assert min(len(small.batch(s)) for s in range(200)) < 32  # wide buckets get smaller batches


def test_lr_schedule():
    cfg = {"train": {"lr": 1e-3, "min_lr": 1e-5, "warmup_steps": 10, "total_steps": 110}}
    assert lr_at(0, cfg) == pytest.approx(1e-4)
    assert lr_at(10, cfg) == pytest.approx(1e-3)
    assert lr_at(110, cfg) == pytest.approx(1e-5)
