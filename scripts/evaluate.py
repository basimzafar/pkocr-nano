"""Evaluate a trained checkpoint on a labelled line set (real test set or synthetic).

    python scripts/evaluate.py --checkpoint runs/crnn_v1_001/best.pt --labels data/test/labels.tsv

Prints a markdown table (same layout as the Tesseract benchmark) to paste into docs/results.md,
and writes every line's prediction to outputs/eval/ for error analysis.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkocr.codec import Codec  # noqa: E402
from pkocr.data import LineDataset, read_labels  # noqa: E402
from pkocr.models.crnn import CRNN  # noqa: E402
from pkocr.training import evaluate  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--labels", type=Path, default=ROOT / "data/test/labels.tsv")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "outputs/eval")
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    codec = Codec(state["charset"])
    m = state["config"]["model"]
    model = CRNN(codec.num_classes, tuple(m["channels"]), m["lstm_hidden"], m["lstm_layers"], m["dropout"])
    model.load_state_dict(state["model"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    dataset = LineDataset(read_labels(args.labels), codec)
    res = evaluate(model, dataset, codec, device, batch_size=args.batch_size, num_workers=args.workers)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.checkpoint.parent.name}_{args.checkpoint.stem}_{stamp}.json"
    out.write_text(json.dumps({"checkpoint": str(args.checkpoint), "step": state["step"], "labels": str(args.labels),
                               **res}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n### {args.checkpoint.parent.name}/{args.checkpoint.name} (step {state['step']:,}) on `{args.labels}`\n")
    print("| Subset | Lines | CER | WER |\n|---|---|---|---|")
    for k, v in res["summary"].items():
        name = {"all": "**All**", "all_order_adjusted": "All, order-adjusted (see README)",
                "visual_order": "Visual order (model view)"}.get(k, k)
        print(f"| {name} | {v['lines']} | {v['cer']:.2%} | {v['wer']:.2%} |")
    print(f"\nPer-line predictions: {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
