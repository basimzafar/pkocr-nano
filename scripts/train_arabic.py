"""Arabic round: teach hand6 to read Arabic as well as Urdu and English. Nothing to type.

    python scripts/train_arabic.py --source /mnt/e/arabic_ocr_dataset

Stage 1/5  bring in the Arabic lines (scripts/import_arabic.py) -> data/arabic
Stage 2/5  fine-tune hand6 with 15 new characters (configs/crnn_v2_ft_arabic1.yaml) -> runs/crnn_v2_ft_arabic1_001
Stage 3/5  build the language helper again with Arabic text added -> data/language/v2.bin
Stage 4/5  score Urdu and English: hand6 and the new model on the same test lines, alone and with their helpers
Stage 5/5  score Arabic the same way, on printed and handwritten test lines, then say whether the new model can
           replace hand6 (only if no Urdu or English score got worse by more than 0.3 points)

Test lines are never trained on and never used to choose a checkpoint. Every stage shows live progress and time
left. Run the same command again after a stop: finished stages are skipped and a stopped fine-tune resumes from its
last save.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import replace
import sys
import time
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

import import_arabic  # noqa: E402
from build_language_helper import HAND, UTR  # noqa: E402
from self_train import fine_tune, load_model  # noqa: E402
from tune_language_helper import log_probs  # noqa: E402

from pkocr.codec import visual_to_text  # noqa: E402
from pkocr.data import read_labels  # noqa: E402
from pkocr.langhelp import HANDWRITING, WEIGHTS, LanguageHelper  # noqa: E402
from pkocr.metrics import ErrorCounts  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.textnorm import line_language, settle_language  # noqa: E402

ARABIC = ROOT / "data/arabic"
TOLERANCE = 0.003   # an Urdu or English score may get worse by at most 0.3 points
LEAK_LIMIT = 0.005  # at most 0.5% of Urdu test lines may come out in Arabic letters


def stage(n: int, title: str) -> None:
    print(f"\n=== stage {n}/5: {title} ===", flush=True)


def write_arabic_text(out: Path) -> int:
    """The Arabic training lines' text, one per line, for the language helper (check and test lines left out)."""
    lines = 0
    tmp = out.with_suffix(".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        for part in ("printed", "handwritten"):
            for ln in read_labels(ARABIC / part / "train.tsv"):
                f.write(ln.text + "\n")
                lines += 1
    tmp.replace(out)
    return lines


def test_sets() -> dict[str, tuple[list, dict]]:
    """name -> (test lines, helper weights)."""
    return {
        "UTRSet print (Urdu/English)": (read_labels(ROOT / UTR / "test/labels.tsv"), WEIGHTS),
        "UHWR handwriting (Urdu)": (read_labels(ROOT / HAND / "uhwr_test.tsv"), HANDWRITING),
        "PUCIT-OHUL handwriting (Urdu)": (read_labels(ROOT / HAND / "ohul_test.tsv"), HANDWRITING),
        "Arabic print": (read_labels(ARABIC / "printed/test.tsv"), WEIGHTS),
        "Arabic handwriting": (read_labels(ARABIC / "handwritten/test.tsv"), HANDWRITING),
    }


def read_sets(checkpoint: Path, helper: Path, sets: dict, name: str) -> dict:
    """Each test set read by one model, alone and with its helper, as the reader writes it (one language's letters
    per line). Returns {set: {"alone": {...}, "helper": {...}, "in arabic letters": share, per collection...}}."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, codec = load_model(checkpoint, device)
    lh = LanguageHelper(helper, codec)
    res = {}
    for set_name, (lines, weights) in sets.items():
        # only the pictures go in: hand6 has no classes for the Arabic letters of the answers
        lps = log_probs(model, codec, [replace(ln, visual="") for ln in lines], device, f"{name}: {set_name}")
        bar = Bar(f"{name}: {set_name} with the language helper", len(lps), "lines")
        helped = []
        for b in range(0, len(lps), 256):
            helped += lh.decode(lps[b: b + 256], **weights)
            bar.update(len(helped))
        bar.finish(f"{len(helped):,} lines")
        r = {}
        for how, visuals in (("alone", [codec.decode_greedy(lp.argmax(-1)) for lp in lps]), ("helper", helped)):
            total, parts, arabic_lines = ErrorCounts(), {}, 0
            for ln, v in zip(lines, visuals):
                raw = visual_to_text(v)
                arabic_lines += line_language(raw) == "arabic"
                text = settle_language(raw)
                total.add(ln.text, text, ln.script)
                parts.setdefault(ln.meta.get("collection", "all"), ErrorCounts()).add(ln.text, text, ln.script)
            r[how] = {"lines": total.lines, "cer": total.cer, "wer": total.wer,
                      "in_arabic_letters": arabic_lines / max(total.lines, 1),
                      "collections": {k: {"lines": c.lines, "cer": c.cer} for k, c in parts.items()} if len(parts) > 1 else None}
        res[set_name] = r
    del model, lh
    torch.cuda.empty_cache()
    return res


def report(results: dict, names: list[str], sets: list[str]) -> None:
    print("\nCharacters wrong / words wrong, lower is better (model alone | with its language helper):\n")
    print("| Test set | " + " | ".join(names) + " |\n|---|" + "---|" * len(names))
    for s in sets:
        cells = []
        for n in names:
            a, h = results[n][s]["alone"], results[n][s]["helper"]
            cells.append(f"{a['cer']:.2%} / {a['wer']:.1%} \\| {h['cer']:.2%} / {h['wer']:.1%}")
        print(f"| {s} ({results[names[0]][s]['alone']['lines']:,} lines) | " + " | ".join(cells) + " |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("/mnt/e/arabic_ocr_dataset"), help="the Arabic collections")
    ap.add_argument("--model", type=Path, default=ROOT / "runs/crnn_v2_ft_hand6_001/best.pt")
    ap.add_argument("--helper", type=Path, default=ROOT / "data/language/v1.bin", help="hand6's language helper")
    ap.add_argument("--new-helper", type=Path, default=ROOT / "data/language/v2.bin")
    ap.add_argument("--config", type=Path, default=ROOT / "configs/crnn_v2_ft_arabic1.yaml")
    ap.add_argument("--run-dir", type=Path, default=ROOT / "runs/crnn_v2_ft_arabic1_001")
    args = ap.parse_args()
    for k in ("model", "helper", "new_helper", "config", "run_dir"):
        setattr(args, k, getattr(args, k).resolve())
    for need in (args.model, args.helper, ROOT / UTR / "test/labels.tsv", ROOT / HAND / "uhwr_test.tsv",
                 ROOT / "data/round5/uhwr.tsv", ROOT / "data/corpus/ur.txt"):
        if not need.exists():
            sys.exit(f"Missing: {need}")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    t0 = time.time()

    stage(1, "bringing in the Arabic lines")
    import_arabic.run(args.source)

    stage(2, f"fine-tuning ({cfg['train']['total_steps']:,} steps)")
    fine_tune(args.config, args.run_dir)
    new = args.run_dir / "best.pt"

    stage(3, "building the language helper with Arabic text")
    if args.new_helper.exists():
        print(f"  already done ({args.new_helper})")
    else:
        text = ROOT / "data/corpus/ar.txt"
        print(f"  {write_arabic_text(text):,} Arabic lines -> {text}")
        subprocess.run([sys.executable, str(ROOT / "scripts/build_language_helper.py"), "--arabic", str(text),
                        "--out", str(args.new_helper)], check=True)

    sets = test_sets()
    urdu = [s for s in sets if not s.startswith("Arabic")]
    arabic = [s for s in sets if s.startswith("Arabic")]
    out = args.run_dir / "score_arabic_round.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    names = [args.model.parent.name, args.run_dir.name]

    stage(4, "scoring Urdu and English")
    for ck, helper, name in ((args.model, args.helper, names[0]), (new, args.new_helper, names[1])):
        if not all(s in results.get(name, {}) for s in urdu):
            results.setdefault(name, {}).update(read_sets(ck, helper, {s: sets[s] for s in urdu}, name))
            out.write_text(json.dumps(results, indent=2))
    report(results, names, urdu)
    leak = max(results[names[1]][s]["alone"]["in_arabic_letters"] for s in urdu)
    print(f"\nUrdu test lines the new model writes in Arabic letters: at most {leak:.2%} of a set "
          f"(hand6: {max(results[names[0]][s]['alone']['in_arabic_letters'] for s in urdu):.2%}).")

    stage(5, "scoring Arabic")
    for ck, helper, name in ((args.model, args.helper, names[0]), (new, args.new_helper, names[1])):
        if not all(s in results.get(name, {}) for s in arabic):
            results.setdefault(name, {}).update(read_sets(ck, helper, {s: sets[s] for s in arabic}, name))
            out.write_text(json.dumps(results, indent=2))
    report(results, names, arabic)
    print("\nArabic handwriting by collection, characters wrong (new model alone | with its helper):\n")
    print("| Collection | Lines | Alone | With helper |\n|---|---|---|---|")
    hand = results[names[1]]["Arabic handwriting"]
    for k, c in sorted(hand["alone"]["collections"].items()):
        print(f"| {k} | {c['lines']:,} | {c['cer']:.2%} | {hand['helper']['collections'][k]['cer']:.2%} |")
    print("\n(hand6 never saw the Arabic letters ي ة ه ك ى or Arabic digits, so its Arabic scores are only a baseline.)")

    worse = [f"{s} ({how})" for s in urdu for how in ("alone", "helper")
             if results[names[1]][s][how]["cer"] > results[names[0]][s][how]["cer"] + TOLERANCE]
    if worse or leak > LEAK_LIMIT:
        why = (f"worse on: {', '.join(worse)}" if worse else "") + \
              (f"{'; ' if worse else ''}{leak:.2%} of Urdu lines come out in Arabic letters" if leak > LEAK_LIMIT else "")
        verdict = f"KEEP hand6: the new model is {why}."
    else:
        verdict = "The new model can REPLACE hand6: Urdu and English held up, and it reads Arabic."
    results["verdict"] = verdict
    out.write_text(json.dumps(results, indent=2))
    print(f"\n{verdict}\nScores saved to {out}\nAll done in {duration(time.time() - t0)}.")


if __name__ == "__main__":
    main()
