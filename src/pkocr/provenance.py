"""Draft a docs/provenance.md entry from a run directory (provenance.json + checkpoints)."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_entry(run_dir: Path) -> Path:
    run_dir = Path(run_dir)
    p = json.loads((run_dir / "provenance.json").read_text(encoding="utf-8"))
    last = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
    best = run_dir / "best.pt"
    data = p.get("dataset_meta") or {}
    corpora = ", ".join(f"{k}: {v['file']} ({v['sentences']:,} sentences)" for k, v in data.get("corpora", {}).items())
    run_id = f"RUN-{time.strftime('%Y%m%d')}-NN"
    lines = [
        f"### {run_id}: {run_dir.name}",
        "",
        "| Field | Value |",
        "|---|---|",
        f"| Date started / ended | {p['started']} / {time.strftime('%Y-%m-%d %H:%M:%S')} |",
        "| Who ran it | |",
        f"| Git commit | `{p['git_commit']}` |",
        f"| Config file | `{run_dir / 'config.yaml'}` |",
        f"| Model / architecture | {p['model']}, {p['parameters']:,} parameters |",
        (f"| Initialisation | **Fine-tuned** from `{p['init_from']['checkpoint']}` (step {p['init_from']['step']:,}, "
         f"sha256 `{p['init_from']['sha256'][:16]}…`), itself initialised **{p['init_from']['parent_initialisation']}** "
         f"(seed `{p['init_from']['parent_seed']}`); this run's seed = `{p['seed']}` |"
         if p.get("init_from") else f"| Initialisation | **Random**, seed = `{p['seed']}` |"),
        "| Pretrained weights loaded | **None** |",
        f"| Training data | `{p['train_labels']}` (sha256 `{p['train_labels_sha256'][:16]}…`), "
        f"synthetic, {data.get('count', '?'):,} lines, generator commit `{data.get('git_commit', '?')}`; {corpora} |"
        if isinstance(data.get("count"), int) else
        f"| Training data | `{p['train_labels']}` (sha256 `{p['train_labels_sha256'][:16]}…`) |",
        *([f"| Real training data | " + "; ".join(
            f"`{a}` (sha256 `{b[:16]}…`)" for a, b in zip(
                p["real_labels"] if isinstance(p["real_labels"], list) else [p["real_labels"]],
                p["real_labels_sha256"] if isinstance(p["real_labels_sha256"], list) else [p["real_labels_sha256"]]))
           + " |"] if p.get("real_labels") else []),
        f"| Hardware | {p['gpu']} |",
        f"| Training time | {last['step']:,} steps |",
        f"| Final checkpoint | `{best.name}` sha256 `{_sha256(best) if best.exists() else 'n/a'}` |",
        f"| Test-set result | best validation CER {last['best_cer']:.2%} ({'held-out real books' if p.get('real_labels') else 'synthetic'}); "
        "real test set: run scripts/evaluate.py |",
        "| Status | VALID / ABANDONED / INVALID (reason) |",
        "| Notes | |",
        "",
    ]
    out = run_dir / "provenance_entry.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out
