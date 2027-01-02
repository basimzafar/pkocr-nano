"""Read whole pages: a photo or scan, or a folder of them, to text files. Nothing to type.

    python scripts/read_pages.py E:/scans --out E:/scans_text

For every page it writes
    <page>.txt    the text, in reading order (columns right to left)
    <page>.html   for proofreading: each line's picture next to its text, doubtful words marked
                  (orange: probably wrong, yellow: worth a check)

The kind of page (book, newspaper, handwriting on ruled paper) is found by trying all three and keeping the
one that reads best; --type skips that. A tilted page is also read straightened, keeping the better reading.
Urdu and Arabic lines are each written in their own letters, decided line by line; --language arabic (or urdu)
writes every such line in that language's letters.
Pages already read are skipped, so a stopped run can be repeated.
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

from pkocr.data import read_picture, to_ink  # noqa: E402
from pkocr.handlines import hand_line_images  # noqa: E402
from pkocr.langhelp import HANDWRITING  # noqa: E402
from pkocr.pagelines import book_line_images, find_lines  # noqa: E402
from pkocr.progress import Bar, duration  # noqa: E402
from pkocr.readingorder import book_order, reading_order, same_line  # noqa: E402
from pkocr.recognizer import Recognizer  # noqa: E402
from pkocr.tilt import page_tilt, turned  # noqa: E402
from pkocr.wordmarks import CHECK, PROBABLY_WRONG, Word  # noqa: E402

PICTURES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
TYPES = ("book", "newspaper", "handwriting")
# Degrees of tilt from which a page is also read straightened
LEVEL_FROM = {"book": 3.0, "newspaper": 0.3, "handwriting": 3.0}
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


def read_lines(reader: Recognizer, strips: list[np.ndarray], batch: int = 48, words: bool = False,
               helper_weights: dict | None = None) -> list:
    """(text, confidence) per strip, and its words with their chance of being right if `words`."""
    read = reader.read_words if words else reader.read_with_confidence
    inks = [to_ink(s) for s in strips]
    out = [("", 0.0, []) if words else ("", 0.0)] * len(inks)
    order = sorted(range(len(inks)), key=lambda i: inks[i].shape[1])
    for k in range(0, len(order), batch):
        part = order[k: k + batch]
        for i, r in zip(part, read([inks[i] for i in part], helper_weights)):
            out[i] = r
    return out


def spaced(text: str) -> str:
    """A space after every full stop and question mark that runs into the next word: گیا۔نوری -> گیا۔ نوری."""
    return re.sub(r"([۔؟])(?=[^\s۔؟.!:،؛\"'”“’‘)\]])", r"\1 ", text)


def spaced_words(words: list[Word]) -> list[Word]:
    """The same for the marked words of a line: a word with a full stop inside becomes two."""
    out = []
    for w in words:
        parts = spaced(w.text).split(" ")
        out += [w] if len(parts) == 1 else [Word(p, w.chance, w.other if k == 0 else None) for k, p in enumerate(parts)]
    return out


def read_page(reader: Recognizer, page: np.ndarray, kind: str = "auto"):
    """(kind, [stretches of a column: [(text, confidence, strip, box, words)]]), in reading order."""
    best, tilt = None, page_tilt(page)
    kinds = TYPES if kind == "auto" else (kind,)
    level = turned(page, tilt) if any(abs(tilt) >= LEVEL_FROM[k] for k in kinds) else None
    for k, picture in [(k, p) for k in kinds for p in ((page, level) if abs(tilt) >= LEVEL_FROM[k] else (page,))]:
        lines = cut(picture, k)
        got = read_lines(reader, [s for s, _ in lines])
        # letters read with confidence: a wrong line finder gives broken lines, which read badly
        value = sum(len(t) * max(0.0, c - 0.7) for t, c in got)
        if best is None or value > best[0]:
            best = (value, k, lines, got)
    _, kind, lines, got = best
    boxes = [b for _, b in lines]
    hand = kind == "handwriting"
    if reader.helper:
        # Handwritten pages: read again with the helper's own weights for handwriting, keeping those readings.
        read = read_lines(reader, [s for s, _ in lines], words=True, helper_weights=HANDWRITING if hand else None)
        marks = [w for _, _, w in read]
        if hand:
            got = [(spaced(t), c) for t, c, _ in read]
            marks = [spaced_words(w) for w in marks]
    else:
        marks = [[]] * len(lines)
    if hand:
        blocks = [list(range(len(lines)))]
    else:
        # Pictures and stains read badly: don't let them decide where the columns are.
        real = [i for i, (t, c) in enumerate(got) if c >= NO_TEXT and t.strip()]
        order = book_order if kind == "book" else reading_order
        blocks = [[real[i] for i in block] for block in order([boxes[i] for i in real])]
        seen = {i for block in blocks for i in block}
        blocks.append([i for i in range(len(lines)) if i not in seen])  # shown at the end for proofreading
        got = [r if i in seen else (r[0], 0.0) for i, r in enumerate(got)]
    return kind, [[(got[i][0], got[i][1], lines[i][0], boxes[i], marks[i]) for i in block] for block in blocks]


def to_text(blocks) -> str:
    out = []
    for block in blocks:
        rows, last = [], None
        for text, conf, _, box, _ in block:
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


def marked(text: str, words: list[Word]) -> str:
    """The line as HTML with its doubtful words marked; the next best reading shows when pointing at one."""
    if not words:
        return html.escape(text)
    out = []
    for w in words:
        t = html.escape(w.text)
        if w.chance < CHECK and any(c.isalnum() for c in w.text):
            hint = f' title="or: {html.escape(w.other)}"' if w.other else ""
            t = f'<mark class="{"bad" if w.chance < PROBABLY_WRONG else "look"}"{hint}>{t}</mark>'
        out.append(t)
    return " ".join(out)


def to_html(title: str, blocks) -> str:
    rows = []
    for block in blocks:
        for text, conf, strip, _, words in block:
            kind = "skip" if conf < NO_TEXT or not text.strip() else "ok"
            h = min(64, strip.shape[0])
            small = cv2.resize(strip, (max(1, round(strip.shape[1] * h / strip.shape[0])), h), interpolation=cv2.INTER_AREA)
            data = base64.b64encode(cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])[1]).decode()
            rows.append(f'<div class="{kind}"><img src="data:image/jpeg;base64,{data}"><p dir="rtl">{marked(text, words)}</p>'
                        + ("<small>left out of the text</small>" if kind == "skip" else "") + "</div>")
        rows.append("<hr>")
    return f"""<!doctype html><html lang="ur"><meta charset="utf-8"><title>{html.escape(title)}</title><style>
body{{font-family:sans-serif;max-width:900px;margin:20px auto;padding:0 12px;background:#fff;color:#111}}
div{{padding:8px 12px;margin:6px 0;border-right:6px solid #ccc;text-align:right}}
div.skip{{opacity:.45}} mark{{color:inherit;border-radius:4px;padding:0 3px}} mark.look{{background:#fff1a8}} mark.bad{{background:#ffb27a}}
img{{max-width:100%}} p{{font:22px/2 "Jameel Noori Nastaleeq","Noto Nastaliq Urdu","Urdu Typesetting",serif;margin:4px 0}}
small{{color:#555}}</style><h1 dir="auto">{html.escape(title)}</h1>
<p dir="ltr" style="font:15px sans-serif"><mark class="bad">Orange</mark>: probably wrong. <mark class="look">Yellow</mark>: worth a check. Point at a marked word to see the next best reading. Some misread words are not marked: about one in four in handwriting, one in three in print.</p>
{"".join(rows)}</html>"""


def main() -> None:
    for stream in (sys.stdout, sys.stderr):  # Urdu text on any console, also on Windows
        stream.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pages", help="a picture or a folder of pictures")
    ap.add_argument("--out", help="folder for the text (default: <pages>_text next to it)")
    ap.add_argument("--type", choices=("auto", *TYPES), default="auto")
    ap.add_argument("--language", choices=("auto", "urdu", "arabic"), default="auto",
                    help="auto: each line's own letters decide whether it is Urdu or Arabic")
    ap.add_argument("--model", type=Path, default=ROOT / "runs/crnn_v2_ft_hand6_001/best.pt")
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
    reader = Recognizer(args.model, helper=None if args.no_helper else args.helper,
                        language=None if args.language == "auto" else args.language)
    t0, bad, look, words, total, failed = time.time(), 0, 0, 0, 0, []
    bar = Bar("reading pages", len(todo), "pages", plain_every=10)
    for n, (path, name) in enumerate(todo, 1):
        page = read_picture(path)
        kind, blocks = read_page(reader, page, args.type) if page is not None else ("", [])
        lines = [x for b in blocks for x in b if x[1] >= NO_TEXT and x[0].strip()]
        if not lines:
            failed.append(path.name)
        else:
            (out / f"{name}.html").write_text(to_html(name, blocks), encoding="utf-8")
            (out / f"{name}.txt").write_text(to_text(blocks), encoding="utf-8")  # last: marks the page as done
        total += len(lines)
        chance = [w.chance for x in lines for w in x[4] if any(c.isalnum() for c in w.text)]
        words += len(chance)
        bad += sum(c < PROBABLY_WRONG for c in chance)
        look += sum(PROBABLY_WRONG <= c < CHECK for c in chance)
        bar.update(n, f"{path.name}: {kind or 'nothing read'}, {len(lines)} lines")
    bar.finish(f"{total:,} lines, {words:,} words: {bad:,} probably wrong, {look:,} worth a check")
    for name in failed:
        print(f"  no text found: {name}")
    print(f"Done in {duration(time.time() - t0)}. Open the .html files in {shown(out)} to proofread.")


if __name__ == "__main__":
    main()
