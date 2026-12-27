"""Combine our last models (hand5, hand6, hand7) and test whether the mix reads better than hand6 alone.

    python scripts/combine_models.py

Two ways of combining:
  blend    one model whose weights are the average of the models' weights. Each model was fine-tuned from the one
           before it, so their weights are close and an average still works. Reads as fast as one model.
  team     all models read every line and their letter chances are averaged. About 2-3 times slower to read.

Every way is scored on the validation lines first and the best one is chosen there; then all are scored on the test
lines, which are never used for training or choosing. With the language helper (its print weights for print, its
handwriting weights for handwriting), and without it. Results: data/combine/scores.json; the blends are saved there too
(data/combine/blend_*.pt) so the chosen one can be used straight away.
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from build_language_helper import HAND, UTR, utr_split  # noqa: E402
from self_train import load_model  # noqa: E402
from tune_language_helper import errors, log_probs  # noqa: E402

from pkocr.data import read_labels  # noqa: E402
from pkocr.langhelp import HANDWRITING, WEIGHTS, LanguageHelper  # noqa: E402
from pkocr.progress import duration  # noqa: E402

OUT = ROOT / "data/combine"
NAMES = {"hand5": "crnn_v2_ft_hand5_001", "hand6": "crnn_v2_ft_hand6_001", "hand7": "crnn_v2_ft_hand7_001"}
BLENDS = {"blend 6+7": ("hand6", "hand7"), "blend 5+6+7": ("hand5", "hand6", "hand7")}
TEAMS = {"team 6+7": ("hand6", "hand7"), "team 5+6+7": ("hand5", "hand6", "hand7")}


def blend(models: list) -> torch.nn.Module:
    out = copy.deepcopy(models[0])
    state = out.state_dict()
    for k, v in state.items():
        if v.is_floating_point():
            state[k] = sum(m.state_dict()[k].float() for m in models).div(len(models)).to(v.dtype)
        # whole numbers (BatchNorm's count of batches seen) are kept from the first model
    out.load_state_dict(state)
    return out.eval()


def team(lps_each: list[list[np.ndarray]]) -> list[np.ndarray]:
    """Average of the models' log chances per frame, made into chances again."""
    out = []
    for frames in zip(*lps_each):
        n = min(len(f) for f in frames)
        m = np.mean([f[:n].astype(np.float32) for f in frames], axis=0)
        m -= np.log(np.exp(m - m.max(1, keepdims=True)).sum(1, keepdims=True)) + m.max(1, keepdims=True)
        out.append(m)
    return out


def score(lines, lps, helper, weights, codec) -> dict:
    greedy = [codec.decode_greedy(x.argmax(-1)) for x in lps]
    e0, e1 = errors(lines, greedy), errors(lines, helper.decode(lps, **weights))
    return {"helper": [e1.cer, e1.wer], "alone": [e0.cer, e0.wer], "chars": e1.chars}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--helper", type=Path, default=ROOT / "data/language/v1.bin")
    ap.add_argument("--lines", type=int, help="only this many lines of each set: a quick check of the script")
    args = ap.parse_args()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, codec = {}, None
    for k, run in NAMES.items():
        models[k], codec = load_model(ROOT / "runs" / run / "best.pt", device)
        models[k].eval()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, parts in BLENDS.items():
        models[name] = blend([models[p] for p in parts])
        state = torch.load(ROOT / "runs" / NAMES["hand6"] / "best.pt", map_location="cpu", weights_only=False)
        state = {"model": models[name].state_dict(), "config": state["config"], "charset": state["charset"],
                 "made_from": [NAMES[p] for p in parts]}
        torch.save(state, OUT / f"blend_{'_'.join(p[-1] for p in parts)}.pt")
    helper = LanguageHelper(args.helper, codec)
    sets = {
        "UTRSet print": (utr_split()[1], read_labels(ROOT / UTR / "test/labels.tsv"), WEIGHTS),
        "UHWR handwriting": (read_labels(ROOT / HAND / "uhwr_val.tsv"), read_labels(ROOT / HAND / "uhwr_test.tsv"), HANDWRITING),
        "PUCIT-OHUL handwriting": (read_labels(ROOT / HAND / "ohul_val.tsv"), read_labels(ROOT / HAND / "ohul_test.tsv"),
                                   HANDWRITING),
    }
    ways = ["hand6", "hand5", "hand7", *BLENDS, *TEAMS]
    res = {"validation": {}, "test": {}}
    for part, col in (("validation", 0), ("test", 1)):
        print(f"\n--- {part} lines ---", flush=True)
        for s, cols in sets.items():
            lines, weights = cols[col][: args.lines], cols[2]
            lps = {k: log_probs(models[k], codec, lines, device, f"{s}: {k}") for k in [*NAMES, *BLENDS]}
            for t, parts in TEAMS.items():
                lps[t] = team([lps[p] for p in parts])
            res[part][s] = {k: score(lines, lps[k], helper, weights, codec) for k in ways}
            del lps

    mean = lambda part, k, key: float(np.mean([res[part][s][k][key][0] for s in sets]))  # noqa: E731
    chosen = min(ways, key=lambda k: mean("validation", k, "helper"))
    res["chosen"] = chosen
    (OUT / "scores.json").write_text(json.dumps(res, indent=2))

    print(f"\nChosen on the validation lines: {chosen}\n")
    print("Test lines (never used for training or choosing). Characters / words wrong with the language helper, "
          "lower is better:\n")
    print("| Way | " + " | ".join(sets) + " | Average characters wrong | Without helper, average |")
    print("|---|" + "---|" * (len(sets) + 2))
    for k in ways:
        cells = " | ".join(f"{res['test'][s][k]['helper'][0]:.2%} / {res['test'][s][k]['helper'][1]:.1%}" for s in sets)
        bold = "**" if k == chosen else ""
        print(f"| {bold}{k}{bold} | {cells} | {mean('test', k, 'helper'):.2%} | {mean('test', k, 'alone'):.2%} |")
    gain = mean("test", "hand6", "helper") - mean("test", chosen, "helper")
    print(f"\n{chosen} against hand6 on the test lines: {gain * 100:+.2f} points fewer characters wrong on average.")
    print(f"Saved in {OUT / 'scores.json'}. All done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
