import numpy as np
import pytest

from pkocr import progress as P
from pkocr.data import StepBatchSampler


def test_expected_pixels_match_real_batches():
    rng = np.random.default_rng(0)
    lengths = rng.integers(1, 100, 20000)
    widths = lengths * 12 + rng.integers(0, 30, 20000)
    s = StepBatchSampler(widths, lengths, 64, 1_000_000, 1, curriculum=[{"until": 500, "max_len": 15}], contiguous=True)
    for a, b in ((0, 500), (500, 2500), (0, 2500)):
        real = sum(len(i) * widths[i].max() * 48 for i in (s.batch(k) for k in range(a, b)))
        assert s.pixels_between(a, b) == pytest.approx(real, rel=0.06)
    assert s.pixels_between(2500, 2500) == 0


def test_estimate_counts_pixels_and_checks(tmp_path, monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(P.time, "time", lambda: now[0])
    p = P.Progress(tmp_path / "train.log", 1000, 100, lambda step: (1000 - step) * 50)
    for k in range(1, 100):
        now[0] += 0.1
        p.step(k, 10, 1.0)  # 100 pixels/s
    now[0] += 0.1
    p.step(100, 10, 1.0)
    t = p.evaluating()
    now[0] += 20
    p.evaluated(t)
    assert p.remaining() == pytest.approx(900 * 50 / 100 + 9 * 20)
    p.log("hello")
    assert "hello" in (tmp_path / "train.log").read_text(encoding="utf-8")


def test_duration():
    assert [P.duration(s) for s in (59, 3700, 90000)] == ["0m", "1h 01m", "1d 1h 00m"]
