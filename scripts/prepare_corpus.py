"""Turn raw text into a clean one-sentence-per-line corpus for the synthetic generator.

Inputs can be Wikipedia "cirrussearch content" dumps (*.json.gz, plain text already
extracted by Wikipedia) or plain .txt files. See data/corpus/README.md for downloads.

    python scripts/prepare_corpus.py --lang ur --out data/corpus/ur.txt urwiki-*-cirrussearch-content.json.gz
    python scripts/prepare_corpus.py --lang en --out data/corpus/en.txt simplewiki-*-cirrussearch-content.json.gz

Every sentence is normalised (pkocr.textnorm) and kept only if all its characters are
in configs/charset.txt, so the generator never has to drop characters from a label.
"""

import argparse
import gzip
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Iterator

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pkocr.charset import load_charset  # noqa: E402
from pkocr.textnorm import normalize  # noqa: E402

URDU_STOP = chr(0x06D4)      # Urdu full stop
URDU_QUESTION = chr(0x061F)
SENTENCE_END = re.compile(f"(?<=[.!?{URDU_STOP}{URDU_QUESTION}])\\s+|\\n+")
ARABIC_LETTER = re.compile("[" + chr(0x0621) + "-" + chr(0x06FF) + "]")
LATIN_LETTER = re.compile("[A-Za-z]")


def documents(path: Path) -> Iterator[str]:
    if path.name.endswith(".json.gz") or path.name.endswith(".json"):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as f:
            try:
                for line in f:
                    if line.startswith('{"index"'):
                        continue
                    try:
                        doc = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if doc.get("namespace", 0) == 0 and doc.get("text"):
                        yield doc["text"]
            except (EOFError, gzip.BadGzipFile):
                print(f"warning: {path} ended early (partial download?); using what was read", file=sys.stderr)
    else:
        yield path.read_text(encoding="utf-8")


def script_ok(sentence: str, lang: str, min_share: float) -> bool:
    ar = len(ARABIC_LETTER.findall(sentence))
    la = len(LATIN_LETTER.findall(sentence))
    letters = ar + la
    if letters < 3:
        return False
    return (ar if lang == "ur" else la) / letters >= min_share


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", type=Path)
    ap.add_argument("--lang", choices=["ur", "en"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--min-chars", type=int, default=15)
    ap.add_argument("--max-chars", type=int, default=400)
    ap.add_argument("--min-script-share", type=float, default=0.95,
                    help="share of letters that must be in the corpus language's script")
    ap.add_argument("--max-sentences", type=int, default=5_000_000)
    args = ap.parse_args()

    charset = set(load_charset())
    seen: set[bytes] = set()
    kept = dropped_chars = dropped_other = 0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as out:
        for path in args.inputs:
            for doc in documents(path):
                for raw in SENTENCE_END.split(doc):
                    s = normalize(raw)
                    if not (args.min_chars <= len(s) <= args.max_chars) or not script_ok(s, args.lang, args.min_script_share):
                        dropped_other += 1
                        continue
                    if any(c not in charset for c in s):
                        dropped_chars += 1
                        continue
                    key = hashlib.blake2b(s.encode(), digest_size=8).digest()
                    if key in seen:
                        dropped_other += 1
                        continue
                    seen.add(key)
                    out.write(s + "\n")
                    kept += 1
                    if kept >= args.max_sentences:
                        break
                if kept >= args.max_sentences:
                    break

    print(f"{args.out}: kept {kept:,} sentences; dropped {dropped_chars:,} with characters outside the charset, "
          f"{dropped_other:,} too short/long/wrong script/duplicate")


if __name__ == "__main__":
    main()
