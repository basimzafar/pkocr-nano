"""Stop and resume: a resumed run picks up its own model, optimiser and step, on the CPU and on the GPU."""

import copy

import pytest
import torch

from pkocr.training import Trainer
from test_pack import make_dataset


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_resume_continues_from_last_checkpoint(tmp_path, monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no GPU")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: device == "cuda")
    charset = tmp_path / "charset.txt"
    charset.write_text("U+0061\nU+0062\nU+0063\n", encoding="utf-8")
    cfg = {
        "seed": 1,
        "data": {"charset": str(charset), "train_labels": str(make_dataset(tmp_path)), "val_count": 20},
        "model": {"channels": [8, 8, 8, 8, 8, 8], "lstm_hidden": 8, "lstm_layers": 1, "dropout": 0.1, "width_stride": 2},
        "train": {"batch_size": 8, "max_pixels": 500000, "lr": 0.001, "min_lr": 0.0001, "weight_decay": 0.0001,
                  "warmup_steps": 2, "total_steps": 4, "grad_clip": 5.0, "amp": True, "num_workers": 0,
                  "log_every": 2, "eval_every": 4, "save_every": 2},
    }
    run = tmp_path / "run"
    first = Trainer(cfg, run, resume=False)
    first.fit()

    cfg = copy.deepcopy(cfg)
    cfg["train"]["total_steps"] = 6
    second = Trainer(cfg, run, resume=True)
    assert second.step == 4 and second.best_cer == first.best_cer
    for a, b in zip(first.model.state_dict().values(), second.model.state_dict().values()):
        assert a.device == b.device and torch.equal(a, b)
    for a, b in zip(first.opt.state.values(), second.opt.state.values()):
        assert a["exp_avg"].device == b["exp_avg"].device and torch.equal(a["exp_avg"], b["exp_avg"])
    second.fit()
    assert second.step == 6
