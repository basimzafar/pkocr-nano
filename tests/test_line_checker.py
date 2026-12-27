import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import line_checker as lc  # noqa: E402
from pkocr.codec import Codec  # noqa: E402


def test_encode_starts_lines_and_breaks_on_unknown_letters():
    lc._s.update(index={"ا": 1, "ب": 2, " ": 3}, banned=set())
    text, dropped = lc.encode(["اب ا\n", "", "اxب\n"])
    assert list(text) == [0, 1, 2, 3, 1, 0, 1, 0, 2] and dropped == 0


def test_lines_overlapping_held_out_text_are_left_out():
    held = "ایک دو تین چار پانچ چھ"
    lc._s.update(index={}, banned=set(lc.runs_of_words(held)))
    assert lc.encode([held + " سات\n", "ایک دو\n"])[1] == 1


def test_pick_and_choose():
    r = {"h": np.array([[0.0, -1.0], [0.0, -0.5]]), "c": np.array([[-9.0, -1.0], [-1.0, -9.0]]),
         "len": np.zeros((2, 2)), "ce": np.array([[4.0, 0.0], [0.0, 3.0]]), "we": np.array([[1.0, 0.0], [0.0, 1.0]]),
         "chars": 10, "words": 4}
    assert lc.pick(r, 0.0, 0.0) == (0.4, 0.25)  # the helper alone takes the first reading of each line
    lam, mu = lc.choose([r])
    assert lc.pick(r, lam, mu) == (0.0, 0.0)


def test_line_scores_prefer_what_the_checker_learned():
    codec = Codec(["ا", "ب"])
    torch.manual_seed(0)
    checker = lc.Checker(codec.num_classes, size=32, layers=1)
    opt = torch.optim.Adam(checker.parameters(), 0.05)
    x = torch.tensor([[0, 1, 2, 1, 2, 1, 2, 0] * 4])
    for _ in range(150):
        loss = torch.nn.functional.cross_entropy(checker(x[:, :-1])[0], x[0, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    s = lc.line_scores(checker.eval(), codec, ["ابابab", "ابابابا"[:6], "ببببب"], torch.device("cpu"))
    assert s[1] > s[2]
