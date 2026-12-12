"""Train the CRNN recogniser from scratch.

    python scripts/train.py --config configs/crnn_v1.yaml --run-dir runs/crnn_v1_001
    python scripts/train.py --run-dir runs/crnn_v1_001 --resume        # continue after a stop

Watch progress:  tensorboard --logdir runs
When finished, copy runs/<name>/provenance_entry.md into docs/provenance.md.
"""

import argparse
import os
import sys
from pathlib import Path

# Varying batch shapes (width-bucketed lines) fragment the CUDA cache; expandable segments keep the
# peak near what is actually used, so the 12 GB card doesn't spill into slow shared memory.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkocr.training import Trainer  # noqa: E402
from pkocr.provenance import write_entry  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, help="required for a new run; a resumed run uses its saved config")
    ap.add_argument("--run-dir", type=Path, required=True)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--total-steps", type=int, help="override train.total_steps (e.g. for a quick test)")
    args = ap.parse_args()

    if args.resume:
        cfg = yaml.safe_load((args.run_dir / "config.yaml").read_text(encoding="utf-8"))
    elif args.config:
        cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    else:
        ap.error("--config is required for a new run")
    if args.total_steps:
        cfg["train"]["total_steps"] = args.total_steps

    trainer = Trainer(cfg, args.run_dir, resume=args.resume)
    trainer.fit()
    print(f"provenance draft: {write_entry(args.run_dir)}")


if __name__ == "__main__":
    main()
