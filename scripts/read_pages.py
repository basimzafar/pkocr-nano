"""Read whole pages: a photo or scan, or a folder of them, to text files. Nothing to type.

    python scripts/read_pages.py E:/scans --out E:/scans_text

For every page it writes
    <page>.txt    the text, in reading order (columns right to left)
    <page>.html   for proofreading: each line's picture next to its text, unsure lines marked

The kind of page (book, newspaper, handwriting on ruled paper) is found by trying all three and keeping the
one that reads best; --type skips that. Pages already read are skipped, so a stopped run can be repeated.
Windows paths work with forward slashes (E:/folder). Pictures only: save PDF pages as images first.
"""

import argparse
import base64
import html
import re
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkocr.data import to_ink  # noqa: E402
from pkocr.handlines import hand_line_images  # noqa: E402
from pkocr.pagelines import book_line_images, find_lines  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.readingorder import book_order, reading_order, same_line  # noqa: E402
from pkocr.recognizer import Recognizer  # noqa: E402

PICTURES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
TYPES = ("book", "newspaper", "handwriting")
UNSURE = 0.90    # below this a line is marked for checking
NO_TEXT = 0.60   # below this it is most likely a picture or a stain: left out of the .txt


def local(path: str) -> Path:
    """E:/folder or E:\\folder -> /mnt/e/folder when running inside WSL."""
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", path)
    return Path(f"/mnt/{m[1].lower()}/" + m[2].replace("\\", "/")) if m and sys.platform != "win32" else Path(path)


def shown(path: Path) -> str:
    """The path as Windows knows it, for messages."""
    return re.sub(r"^/mnt/([a-z])/", lambda m: m[1].upper() + ":/", str(path))


def cut(page: np.ndarray, kind: str) -> list[tuple[np.ndarray, tuple[int, int, int, int]]]:
    if kind == "handwriting":
        return hand_line_images(page)
    gray = cv2.cvtColor(page, cv2.COLOR_BGR2GRAY)
    if kind == "book":
        return book_line_images(gray, everything=True)
    return [(gray[b:d, a:c], (a, b, c, d)) for a, b, c, d in find_lines(gray, everything=True)]


def read_lines(reader: Recognizer, strips: list[np.ndarray], batch: int = 48) -> list[tuple[str, float]]:
    inks = [to_ink(s) for s in strips]
    out = [("", 0.0)] * len(inks)
    order = sorted(range(len(inks)), key=lambda i: inks[i].shape[1])
    for k in range(0, len(order), batch):
        part = order[k: k + batch]
        for i, r in zip(part, reader.read_with_confidence([inks[i] for i in part])):
            out[i] = r
    return out


def read_page(reader: Recognizer, page: np.ndarray, kind: str = "auto"):
    """(kind, [stretches of a column: [(text, confidence, strip)]]), in reading order."""
    best = None
    for k in TYPES if kind == "auto" else (kind,):
        lines = cut(page, k)
        got = read_lines(reader, [s for s, _ in lines])
        # letters read with confidence: a wrong line finder gives broken lines, which read badly
        value = sum(len(t) * max(0.0, c - 0.7) for t, c in got)
        if best is None or value > best[0]:
            best = (value, k, lines, got)
    _, kind, lines, got = best
    boxes = [b for _, b in lines]
    if kind == "handwriting":
        blocks = [list(range(len(lines)))]
    else:
        # Pictures and stains read badly: don't let them decide where the columns are.
        real = [i for i, (t, c) in enumerate(got) if c >= NO_TEXT and t.strip()]
        order = book_order if kind == "book" else reading_order
        blocks = [[real[i] for i in block] for block in order([boxes[i] for i in real])]
        seen = {i for block in blocks for i in block}
        blocks.append([i for i in range(len(lines)) if i not in seen])  # shown at the end for proofreading
        got = [r if i in seen else (r[0], 0.0) for i, r in enumerate(got)]
    return kind, [[(got[i][0], got[i][1], lines[i][0], boxes[i]) for i in block] for block in blocks]


def to_text(blocks) -> str:
    out = []
    for block in blocks:
        rows, last = [], None
        for text, conf, _, box in block:
            if conf < NO_TEXT or not text.strip():
                continue
            if last is not None and same_line(last, box):
                rows[-1] += " " + text
            else:
                rows.append(text)
            last = box
        if rows:
            out.append("\n".join(rows))
    return "\n\n".join(out) + "\n"


def to_html(title: str, blocks) -> str:
    rows = []
    for block in blocks:
        for text, conf, strip, _ in block:
            kind = "skip" if conf < NO_TEXT or not text.strip() else "check" if conf < UNSURE else "ok"
            h = min(64, strip.shape[0])
            small = cv2.resize(strip, (max(1, round(strip.shape[1] * h / strip.shape[0])), h), interpolation=cv2.INTER_AREA)
            data = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode()
            note = {"skip": "left out of the text", "check": "please check", "ok": ""}[kind]
            rows.append(f'<div class="{kind}"><img src="data:image/jpeg;base64,{data}"><p dir="auto">{html.escape(text)}</p>'
                        f"<small>{conf:.0%} {note}</small></div>")
        rows.append("<hr>")
    return f"""<!doctype html><html lang="ur"><meta charset="utf-8"><title>{html.escape(title)}</title><style>
body{{font-family:sans-serif;max-width:900px;margin:20px auto;padding:0 12px;background:#fff;color:#111}}
div{{padding:8px 12px;margin:6px 0;border-right:6px solid #ccc;text-align:right}}
div.check{{background:#fff3cd;border-color:#e0a800}} div.skip{{opacity:.45}}
img{{max-width:100%}} p{{font:22px/2 "Jameel Noori Nastaleeq","Noto Nastaliq Urdu","Urdu Typesetting",serif;margin:4px 0}}
small{{color:#555}}</style><h1 dir="auto">{html.escape(title)}</h1>
<p dir="ltr" style="font:15px sans-serif">Yellow lines: the model was unsure, check these first. The percentage is how sure it was, not how correct the line is.</p>
{"".join(rows)}</html>"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", help="a picture or a folder of pictures")
    ap.add_argument("--out", help="folder for the text (default: <pages>_text next to it)")
    ap.add_argument("--type", choices=("auto", *TYPES), default="auto")
    ap.add_argument("--model", type=Path, default=ROOT / "runs/crnn_v2_ft_hand4_001/best.pt")
    ap.add_argument("--helper", type=Path, default=ROOT / "data/language/v1.bin")
    ap.add_argument("--no-helper", action="store_true", help="read without the language helper")
    ap.add_argument("--again", action="store_true", help="read pages again that were read before")
    args = ap.parse_args()
    src = local(args.pages)
    if not src.exists():
        sys.exit(f"Not found: {src}")
    out = local(args.out) if args.out else src.parent / f"{src.stem if src.is_file() else src.name}_text"
    files = [src] if src.is_file() else sorted(p for p in src.iterdir() if p.suffix.lower() in PICTURES)
    if not files:
        sys.exit(f"No pictures in {src} ({', '.join(sorted(PICTURES))})")
    names = [p.stem for p in files]  # two pictures may differ only in their ending: a.jpg, a.png
    names = [p.name if names.count(p.stem) > 1 else p.stem for p in files]
    todo = [(p, n) for p, n in zip(files, names) if args.again or not (out / f"{n}.txt").exists()]
    print(f"{len(files)} pages, {len(files) - len(todo)} already read. Text goes to {shown(out)}")
    if not todo:
        return
    out.mkdir(parents=True, exist_ok=True)
    print("loading the model...", flush=True)
    reader = Recognizer(args.model, helper=None if args.no_helper else args.helper)
    t0, unsure, total, failed = time.time(), 0, 0, []
    bar = Bar("reading pages", len(todo), "pages", plain_every=10)
    for n, (path, name) in enumerate(todo, 1):
        page = cv2.imread(str(path), cv2.IMREAD_COLOR)
        kind, blocks = read_page(reader, page, args.type) if page is not None else ("", [])
        lines = [x for b in blocks for x in b if x[1] >= NO_TEXT and x[0].strip()]
        if not lines:
            failed.append(path.name)
        else:
            (out / f"{name}.html").write_text(to_html(name, blocks), encoding="utf-8")
            (out / f"{name}.txt").write_text(to_text(blocks), encoding="utf-8")  # last: marks the page as done
        total += len(lines)
        unsure += sum(x[1] < UNSURE for x in lines)
        bar.update(n, f"{path.name}: {kind or 'nothing read'}, {len(lines)} lines")
    bar.finish(f"{total:,} lines, {unsure:,} marked for checking")
    for name in failed:
        print(f"  no text found: {name}")
    print(f"Done in {duration(time.time() - t0)}. Open the .html files in {shown(out)} to proofread.")


if __name__ == "__main__":
    main()
