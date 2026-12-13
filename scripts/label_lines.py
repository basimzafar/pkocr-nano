"""Local web tool for cutting text lines out of page images and typing their transcriptions.

    python scripts/label_lines.py --split test          # the held-out test pages in data/real/splits.tsv
    python scripts/label_lines.py --pages data/real/newspapers/pages --out data/test --source newspaper

Then open http://localhost:8765 in a browser. With --split, the page shows how many lines are done
against a per-page target and estimates the typing time left from your own pace; the terminal
prints the same after every saved line. Output format and transcription rules:
data/test/README.md. Humans type every transcription; this tool does NOT run any OCR
(PRD section 0 and "Labelling real data").

Writes:
  <out>/lines/<page-stem>_lNN.png   crop of the ORIGINAL page pixels (no resizing or cleaning)
  <out>/labels.tsv                  image, script, source, text (the test-set format)
  <out>/boxes.jsonl                 one record per saved line: page path and box, for review/redo

Standard library http.server plus numpy and OpenCV only. Binds to 127.0.0.1.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import threading
import time
import unicodedata
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pkocr.codec import has_arabic  # noqa: E402
from pkocr.testset import COLUMNS, SCRIPTS, SOURCES  # noqa: E402

HEADER = "\t".join(COLUMNS)
SPLITS_FILE = ROOT / "data/real/splits.tsv"
SPLIT_OUT = {"test": ROOT / "data/test", "finetune": ROOT / "data/real/finetune_lines"}
QUOTA = {"book": 20, "newspaper": 30}   # lines to type per page, by source (--split mode)
BREAK_S = 600                           # a pause longer than this between two saved lines is a break
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
HTML_PATH = Path(__file__).with_name("label_lines.html")
TARGETS = {
    "total": 500,
    "script": {"urdu": 0.6, "english": 0.2, "mixed": 0.2},
    "source": {"book": 0.5, "newspaper": 0.5},
    "warn_lines_per_page": 8,
}


# --------------------------------------------------------------------------- text helpers

def has_latin(text: str) -> bool:
    return any(c.isalpha() and "LATIN" in unicodedata.name(c, "") for c in text)


def detect_script(text: str) -> str | None:
    """urdu / english / mixed from the letters in text; None if it has neither (e.g. only digits)."""
    ar, la = has_arabic(text), has_latin(text)
    if ar and la:
        return "mixed"
    if ar:
        return "urdu"
    if la:
        return "english"
    return None


_WS = re.compile(r" +")


def clean_text(text: str) -> str:
    """Strip and collapse runs of spaces. Rejects tabs and line breaks (they would break labels.tsv)."""
    if any(c in text for c in "\t\n\r\v\f\x85  "):
        raise ValueError("text must not contain tabs or line breaks")
    text = _WS.sub(" ", text.replace(" ", " ")).strip()
    if not text:
        raise ValueError("text is empty")
    return text


def sanitize_stem(name: str) -> str:
    """Page file name -> ASCII, lowercase, [a-z0-9_-] only."""
    stem = Path(name).stem
    stem = unicodedata.normalize("NFKD", stem).encode("ascii", "ignore").decode("ascii").lower()
    stem = re.sub(r"\s+", "_", stem)
    stem = re.sub(r"[^a-z0-9_-]+", "_", stem)
    stem = re.sub(r"_+", "_", stem).strip("_-")
    return stem or "page"


# --------------------------------------------------------------------------- line splitting

def _binarize(gray: np.ndarray) -> np.ndarray:
    """Ink mask (bool) of a grayscale crop: Otsu, with long ruling lines removed."""
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ink = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    ink = ink > 0
    h, w = ink.shape
    # Column rules and box borders: long vertical / horizontal runs of ink.
    if h >= 20:
        vk = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(15, int(h * 0.5))))
        vert = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, vk) > 0
        ink &= ~cv2.dilate(vert.astype(np.uint8), np.ones((1, 3), np.uint8)).astype(bool)
    if w >= 20:
        hk = cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, int(w * 0.6)), 1))
        hor = cv2.morphologyEx(ink.astype(np.uint8), cv2.MORPH_OPEN, hk) > 0
        ink &= ~cv2.dilate(hor.astype(np.uint8), np.ones((3, 1), np.uint8)).astype(bool)
    return ink


def _smooth(x: np.ndarray, k: int) -> np.ndarray:
    k = max(1, int(k))
    if k == 1:
        return x.astype(float)
    return np.convolve(x.astype(float), np.ones(k) / k, mode="same")


def _estimate_pitch(s: np.ndarray) -> float | None:
    """Line pitch (px) from the autocorrelation of the row profile; None if not periodic."""
    n = len(s)
    if n < 24:
        return None
    x = s - s.mean()
    if not x.any():
        return None
    ac = np.correlate(x, x, mode="full")[n - 1:]
    ac = ac / ac[0]
    best = None
    for lag in range(8, n // 2 + 1):
        if ac[lag] > 0.15 and ac[lag] >= ac[lag - 1] and lag + 1 < len(ac) and ac[lag] >= ac[lag + 1]:
            best = lag  # first local maximum
            break
    return float(best) if best else None


def split_lines(gray: np.ndarray, pad: int | None = None) -> list[tuple[int, int, int, int]]:
    """Split a text region into line boxes (x0, y0, x1, y1), coordinates relative to the region.

    Horizontal projection profile of the Otsu ink mask. Rows with almost no ink are gaps; bands
    much taller than the line pitch (Nastaliq lines that touch) are cut at profile valleys;
    tiny bands (stray dots, ascender tips) are merged into the nearest line. Each box is padded
    above and below so Nastaliq dots and tall letters are not cut.
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if h < 4 or w < 4:
        return []
    ink = _binarize(gray)
    prof = ink.sum(axis=1).astype(float)
    if prof.max() <= 0:
        return []
    s = _smooth(prof, max(1, h // 200) * 2 + 1)
    peak = np.percentile(s[s > 0], 90) if (s > 0).any() else 0
    thr = max(1.0, 0.04 * peak)
    on = s > thr

    bands: list[list[int]] = []
    y = 0
    while y < h:
        if on[y]:
            y0 = y
            while y < h and on[y]:
                y += 1
            bands.append([y0, y])
        else:
            y += 1
    if not bands:
        return []

    pitch = _estimate_pitch(s)
    heights = [b[1] - b[0] for b in bands]
    if pitch is None or pitch < 6:
        big = [hh for hh in heights if hh >= 0.3 * max(heights)]
        pitch = float(np.median(big)) * 1.15
    pitch = max(pitch, 6.0)

    # Split tall bands (touching lines) at valleys of a heavily smoothed profile.
    ss = _smooth(prof, max(3, int(pitch / 4)) | 1)
    split: list[list[int]] = []
    for y0, y1 in bands:
        n = int(round((y1 - y0) / pitch))
        if (y1 - y0) > 1.5 * pitch and n >= 2:
            cuts = []
            step = (y1 - y0) / n
            r = max(2, int(0.35 * pitch))
            for i in range(1, n):
                c = int(y0 + i * step)
                lo, hi = max(y0 + 1, c - r), min(y1 - 1, c + r)
                cuts.append(lo + int(np.argmin(ss[lo:hi + 1])) if hi > lo else c)
            edges = [y0, *cuts, y1]
            split.extend([edges[i], edges[i + 1]] for i in range(len(edges) - 1))
        else:
            split.append([y0, y1])
    bands = split

    # Merge small bands (dots below a line, ascender tips, specks) into the nearest neighbour.
    ink_of = lambda b: float(prof[b[0]:b[1]].sum())  # noqa: E731
    changed = True
    while changed and len(bands) > 1:
        changed = False
        med_ink = float(np.median([ink_of(b) for b in bands]))
        for i, b in enumerate(bands):
            small = (b[1] - b[0]) < 0.4 * pitch or ink_of(b) < 0.2 * med_ink
            if not small:
                continue
            gap_up = b[0] - bands[i - 1][1] if i > 0 else None
            gap_dn = bands[i + 1][0] - b[1] if i + 1 < len(bands) else None
            options = [(g, j) for g, j in ((gap_up, i - 1), (gap_dn, i + 1)) if g is not None]
            g, j = min(options)
            if g <= 0.6 * pitch:
                merged = [min(b[0], bands[j][0]), max(b[1], bands[j][1])]
                if merged[1] - merged[0] <= 1.6 * pitch:
                    lo, hi = sorted((i, j))
                    bands[lo:hi + 1] = [merged]
                    changed = True
                    break
            if ink_of(b) < 0.05 * med_ink:  # isolated speck: drop it
                del bands[i]
                changed = True
                break

    if pad is None:
        pad = max(3, int(round(0.15 * pitch)))
    boxes = []
    for i, (y0, y1) in enumerate(bands):
        cols = np.flatnonzero(ink[y0:y1].any(axis=0))
        if len(cols) == 0:
            continue
        top = y0 - pad
        bot = y1 + pad
        if i > 0 and bands[i - 1][1] < y0:  # a real gap above: don't reach into the line above
            top = max(top, bands[i - 1][1])
        if i + 1 < len(bands) and bands[i + 1][0] > y1:
            bot = min(bot, bands[i + 1][0])
        x0 = max(0, int(cols[0]) - pad)
        x1 = min(w, int(cols[-1]) + 1 + pad)
        boxes.append((x0, max(0, top), x1, min(h, bot)))
    return boxes


# --------------------------------------------------------------------------- split pages + progress

def read_splits(path: Path, split: str) -> list[tuple[Path, str]]:
    """(page path, source) of every page in one split of data/real/splits.tsv."""
    rows = [ln.split("\t") for ln in path.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
    out = [(path.parent / r[0], r[1]) for r in rows if len(r) >= 4 and r[3] == split]
    if not out:
        raise SystemExit(f"{path}: no pages in split {split!r}")
    missing = [str(p) for p, _ in out if not p.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} page(s) listed in {path} are missing, e.g. {missing[0]}")
    return out


def _fmt_dur(s: float) -> str:
    m = int(round(s / 60))
    return f"{m // 60}h {m % 60:02d}m" if m >= 60 else f"{m}m"


def typing_pace(times: list[float], break_s: float = BREAK_S) -> tuple[float, int]:
    """(active seconds, lines timed) from the save times of lines.

    Gaps up to break_s count as typing time; a longer gap is a break, and the line after it starts a
    new sitting (its own time is unknown, so it is not counted).
    """
    t = sorted(times)
    active, timed = 0.0, 0
    for a, b in zip(t, t[1:]):
        if b - a <= break_s:
            active += b - a
            timed += 1
    return active, timed


def progress(lines: list[dict], pages: list[dict], now: float | None = None) -> dict:
    """Lines done against the per-page quotas, pace and typing time left.

    lines: store lines (need "page" and "created" epoch seconds); pages: dicts with "path", "source", "quota".
    Lines above a page's quota count toward nothing: the target is spread over many pages.
    """
    now = time.time() if now is None else now
    per_page: dict[str, int] = {}
    for ln in lines:
        if ln.get("page"):
            per_page[ln["page"]] = per_page.get(ln["page"], 0) + 1
    by_source: dict[str, list[int]] = {}
    for pg in pages:
        d = by_source.setdefault(pg["source"], [0, 0])
        d[0] += min(per_page.get(pg["path"], 0), pg["quota"])
        d[1] += pg["quota"]
    done = sum(d[0] for d in by_source.values())
    target = sum(d[1] for d in by_source.values())
    times = [ln["created"] for ln in lines if ln.get("created")]
    active, timed = typing_pace(times)
    sec_per_line = active / timed if timed >= 5 else None
    today0 = time.mktime(time.localtime(now)[:3] + (0, 0, 0, 0, 0, -1))
    today = [t for t in times if t >= today0]
    today_active, _ = typing_pace(today)
    left = max(0, target - done)
    return {
        "done": done, "target": target, "pages_done": sum(1 for pg in pages if per_page.get(pg["path"], 0) >= pg["quota"]),
        "pages": len(pages), "by_source": {k: {"done": v[0], "target": v[1]} for k, v in by_source.items()},
        "sec_per_line": sec_per_line, "left_s": left * sec_per_line if sec_per_line else None,
        "active_s": active, "today_lines": len(today), "today_active_s": today_active,
    }


def progress_line(p: dict) -> str:
    parts = [f"{p['done']:,}/{p['target']:,} lines ({100 * p['done'] / max(1, p['target']):.1f}%)",
             "  ".join(f"{k} {v['done']}/{v['target']}" for k, v in sorted(p["by_source"].items())),
             f"pages finished {p['pages_done']}/{p['pages']}"]
    if p["sec_per_line"]:
        parts.append(f"{p['sec_per_line']:.0f} s/line")
        parts.append(f"typing left ~{_fmt_dur(p['left_s'])}")
    else:
        parts.append("typing left: estimating (after 5 lines)")
    parts.append(f"today {p['today_lines']} lines in {_fmt_dur(p['today_active_s'])}")
    return time.strftime("%H:%M") + "  " + "  |  ".join(parts)


# --------------------------------------------------------------------------- label store

def read_labels(path: Path) -> list[list[str]]:
    """Rows (without header) of labels.tsv; [] if missing."""
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8", newline="") as f:
        lines = f.read().split("\n")
    if lines and lines[0].rstrip("\r") != HEADER:
        raise ValueError(f"{path}: first line must be the header {HEADER!r}")
    for line in lines[1:]:
        line = line.rstrip("\r")
        if not line.strip():
            continue
        rows.append(line.split("\t"))
    return rows


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_labels(path: Path, rows: list[list[str]]) -> None:
    """Rewrite labels.tsv atomically (temp file + rename)."""
    for r in rows:
        if len(r) != 4 or any(("\t" in c or "\n" in c or "\r" in c) for c in r):
            raise ValueError(f"bad row {r!r}")
    _atomic_write(path, "".join(line + "\n" for line in [HEADER, *("\t".join(r) for r in rows)]))


def append_label(path: Path, row: list[str]) -> None:
    if len(row) != 4 or any(("\t" in c or "\n" in c or "\r" in c) for c in row):
        raise ValueError(f"bad row {row!r}")
    if not path.exists() or path.stat().st_size == 0:
        write_labels(path, [row])
        return
    read_labels(path)  # validates header
    with path.open("rb") as f:
        f.seek(-1, os.SEEK_END)
        needs_nl = f.read(1) != b"\n"
    with path.open("a", encoding="utf-8", newline="") as f:
        f.write(("\n" if needs_nl else "") + "\t".join(row) + "\n")


class Store:
    """labels.tsv + lines/ + boxes.jsonl under one output folder. All methods hold a lock."""

    def __init__(self, out: Path):
        self.out = Path(out)
        self.labels = self.out / "labels.tsv"
        self.boxes = self.out / "boxes.jsonl"
        self.lines_dir = self.out / "lines"
        self.lock = threading.RLock()
        self.lines_dir.mkdir(parents=True, exist_ok=True)
        if not self.labels.exists():
            write_labels(self.labels, [])

    # sidecar
    def read_boxes(self) -> list[dict]:
        if not self.boxes.exists():
            return []
        out = []
        for line in self.boxes.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def write_boxes(self, recs: list[dict]) -> None:
        _atomic_write(self.boxes, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))

    def unique_name(self, page_name: str) -> str:
        stem = sanitize_stem(page_name)
        used = {r[0] for r in read_labels(self.labels)} | {r["image"] for r in self.read_boxes()}
        pat = re.compile(re.escape(stem) + r"_l(\d+)\.png$")
        nums = [int(m.group(1)) for u in used if (m := pat.match(Path(u).name))]
        nums += [int(m.group(1)) for p in self.lines_dir.glob(stem + "_l*.png") if (m := pat.match(p.name))]
        n = max(nums, default=0) + 1
        while (self.lines_dir / f"{stem}_l{n:02d}.png").exists():
            n += 1
        return f"lines/{stem}_l{n:02d}.png"

    def save(self, page_path: Path, image: np.ndarray, box, text: str, script: str, source: str) -> dict:
        text = clean_text(text)
        if script not in SCRIPTS:
            raise ValueError(f"script must be one of {SCRIPTS}")
        if source not in SOURCES:
            raise ValueError(f"source must be one of {SOURCES}")
        box = clamp_box(box, image.shape)
        with self.lock:
            rel = self.unique_name(page_path.name)
            write_png(self.out / rel, crop(image, box))
            append_label(self.labels, [rel, script, source, text])
            rec = {"image": rel, "page": str(page_path), "box": list(box), "script": script,
                   "source": source, "saved": time.strftime("%Y-%m-%dT%H:%M:%S"), "created": round(time.time(), 1)}
            recs = self.read_boxes()
            recs.append(rec)
            self.write_boxes(recs)
        return {**rec, "text": text}

    def update(self, rel: str, text: str | None = None, script: str | None = None, source: str | None = None,
               box=None, image: np.ndarray | None = None) -> dict:
        with self.lock:
            rows = read_labels(self.labels)
            idx = [i for i, r in enumerate(rows) if r[0] == rel]
            if not idx:
                raise KeyError(f"{rel} not in labels.tsv")
            row = rows[idx[0]]
            if text is not None:
                row[3] = clean_text(text)
            if script is not None:
                if script not in SCRIPTS:
                    raise ValueError(f"script must be one of {SCRIPTS}")
                row[1] = script
            if source is not None:
                if source not in SOURCES:
                    raise ValueError(f"source must be one of {SOURCES}")
                row[2] = source
            recs = self.read_boxes()
            if box is not None and image is not None:
                box = clamp_box(box, image.shape)
                write_png(self.out / rel, crop(image, box))
            for r in recs:
                if r["image"] == rel:
                    r.update(script=row[1], source=row[2], saved=time.strftime("%Y-%m-%dT%H:%M:%S"))
                    if box is not None and image is not None:
                        r["box"] = list(box)
            write_labels(self.labels, rows)
            self.write_boxes(recs)
            return {"image": rel, "script": row[1], "source": row[2], "text": row[3]}

    def delete(self, rel: str) -> None:
        with self.lock:
            rows = read_labels(self.labels)
            if not any(r[0] == rel for r in rows):
                raise KeyError(f"{rel} not in labels.tsv")
            write_labels(self.labels, [r for r in rows if r[0] != rel])
            self.write_boxes([r for r in self.read_boxes() if r["image"] != rel])
            p = (self.out / rel).resolve()
            if p.parent == self.lines_dir.resolve() and p.exists():
                p.unlink()

    def lines(self) -> list[dict]:
        """Every labelled line, joined with its box record when there is one."""
        with self.lock:
            boxes = {r["image"]: r for r in self.read_boxes()}
            out = []
            for r in read_labels(self.labels):
                image, script, source, text = (r + ["", "", "", ""])[:4]
                b = boxes.get(image, {})
                out.append({"image": image, "script": script, "source": source, "text": text,
                            "page": b.get("page"), "box": b.get("box"), "created": b.get("created")})
            return out

    def stats(self) -> dict:
        lines = self.lines()
        by_script = {s: 0 for s in SCRIPTS}
        by_source = {s: 0 for s in SOURCES}
        for ln in lines:
            if ln["script"] in by_script:
                by_script[ln["script"]] += 1
            if ln["source"] in by_source:
                by_source[ln["source"]] += 1
        return {"total": len(lines), "script": by_script, "source": by_source, "targets": TARGETS}


# --------------------------------------------------------------------------- images

def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    return img


def clamp_box(box, shape) -> tuple[int, int, int, int]:
    h, w = shape[:2]
    x0, y0, x1, y1 = (int(round(float(v))) for v in box)
    x0, x1 = sorted((x0, x1))
    y0, y1 = sorted((y0, y1))
    x0, x1 = max(0, x0), min(w, x1)
    y0, y1 = max(0, y0), min(h, y1)
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("box is empty or outside the image")
    return x0, y0, x1, y1


def crop(image: np.ndarray, box) -> np.ndarray:
    x0, y0, x1, y1 = box
    return image[y0:y1, x0:x1]


def write_png(path: Path, img: np.ndarray) -> None:
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("PNG encoding failed")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".png.tmp")
    tmp.write_bytes(buf.tobytes())
    os.replace(tmp, path)


def find_pages(dirs: list[Path]) -> list[Path]:
    pages = []
    for d in dirs:
        d = Path(d).resolve()
        if not d.is_dir():
            raise SystemExit(f"--pages {d}: not a folder")
        pages += sorted(p.resolve() for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    return pages


# --------------------------------------------------------------------------- HTTP server

class App:
    def __init__(self, pages: list[Path], out: Path, source: str, page_sources: dict[Path, str] | None = None,
                 quota: dict[str, int] | None = None):
        self.pages = pages
        self.store = Store(out)
        self.source = source
        self.page_sources = page_sources or {}   # --split: each page's source from splits.tsv
        self.quota = quota or {}
        if self.page_sources:
            # A line from a page outside this split in the same folder would mix test and training pages.
            ours = {str(p) for p in pages}
            other = sorted({ln["page"] for ln in self.store.lines() if ln["page"] and ln["page"] not in ours})
            if other:
                raise SystemExit(f"{self.store.out} has lines from {len(other)} page(s) outside this split "
                                 f"(e.g. {other[0]}); use a different --out")
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()

    def page(self, pid) -> Path:
        try:
            i = int(pid)
        except (TypeError, ValueError):
            raise KeyError("bad page id") from None
        if not 0 <= i < len(self.pages):
            raise KeyError("no such page")
        return self.pages[i]

    def image(self, pid) -> np.ndarray:
        path = self.page(pid)
        i = int(pid)
        with self._cache_lock:
            if i in self._cache:
                self._cache.move_to_end(i)
                return self._cache[i]
        img = read_image(path)
        with self._cache_lock:
            self._cache[i] = img
            while len(self._cache) > 6:
                self._cache.popitem(last=False)
        return img

    def state(self) -> dict:
        lines = self.store.lines()
        per_page: dict[str, int] = {}
        for ln in lines:
            if ln["page"]:
                per_page[ln["page"]] = per_page.get(ln["page"], 0) + 1
        return {
            "pages": [{"id": i, "name": p.name, "dir": p.parent.name, "lines": per_page.get(str(p), 0),
                       "source": self.page_sources.get(p), "quota": self.quota.get(self.page_sources.get(p))}
                      for i, p in enumerate(self.pages)],
            "stats": self.store.stats(),
            "progress": self.progress(lines),
            "source": self.source,
            "out": str(self.store.out),
        }

    def progress(self, lines: list[dict] | None = None) -> dict | None:
        if not self.page_sources:
            return None
        pages = [{"path": str(p), "source": s, "quota": self.quota[s]} for p, s in self.page_sources.items()]
        return progress(self.store.lines() if lines is None else lines, pages)

    def report(self) -> dict | None:
        """Progress for a reply after a change; also printed to the terminal."""
        p = self.progress()
        if p:
            print(progress_line(p), flush=True)
        return p

    def page_lines(self, pid) -> list[dict]:
        path = str(self.page(pid))
        return [ln for ln in self.store.lines() if ln["page"] == path]


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "label_lines/1"

        def log_message(self, fmt, *args):  # quieter: only errors
            if args and str(args[1] if len(args) > 1 else "").startswith(("4", "5")):
                super().log_message(fmt, *args)

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=200):
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def _error(self, code, msg):
            self._json({"error": msg}, code)

        def _body(self) -> dict:
            n = int(self.headers.get("Content-Length") or 0)
            if n > 1_000_000:
                raise ValueError("request too large")
            data = json.loads(self.rfile.read(n) or b"{}")
            if not isinstance(data, dict):
                raise ValueError("expected a JSON object")
            return data

        def _host_ok(self) -> bool:
            # Refuse requests whose Host is not local (DNS-rebinding guard).
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
            return host in ("localhost", "127.0.0.1", "::1")

        def do_GET(self):
            if not self._host_ok():
                return self._error(403, "forbidden host")
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    return self._send(200, HTML_PATH.read_bytes(), "text/html; charset=utf-8")
                if u.path == "/api/state":
                    return self._json(app.state())
                if u.path == "/api/lines":
                    return self._json({"lines": app.page_lines(q.get("page"))})
                if u.path == "/api/image":
                    p = app.page(q.get("page"))  # index into the --pages list only: no client paths
                    ctype = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
                    return self._send(200, p.read_bytes(), ctype)
                if u.path == "/api/line_image":
                    rel = q.get("image", "")
                    p = (app.store.out / rel).resolve()
                    if p.parent != app.store.lines_dir.resolve() or p.suffix != ".png" or not p.exists():
                        return self._error(404, "not found")
                    return self._send(200, p.read_bytes(), "image/png")
                return self._error(404, "not found")
            except KeyError as e:
                return self._error(404, str(e))
            except (ValueError, OSError) as e:
                return self._error(400, str(e))

        def do_POST(self):
            if not self._host_ok():
                return self._error(403, "forbidden host")
            if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
                return self._error(415, "expected application/json")
            u = urlparse(self.path)
            try:
                b = self._body()
                if u.path == "/api/split":
                    img = app.image(b.get("page"))
                    x0, y0, x1, y1 = clamp_box(b["box"], img.shape)
                    rel = split_lines(img[y0:y1, x0:x1])
                    boxes = [[x0 + a, y0 + c, x0 + bb, y0 + d] for a, c, bb, d in rel]
                    return self._json({"boxes": boxes})
                if u.path == "/api/save":
                    page = app.page(b.get("page"))
                    rec = app.store.save(page, app.image(b.get("page")), b["box"], b.get("text", ""),
                                         b.get("script", ""), b.get("source") or app.source)
                    return self._json({"line": rec, "stats": app.store.stats(), "progress": app.report()})
                if u.path == "/api/update":
                    img = app.image(b["page"]) if b.get("box") is not None and b.get("page") is not None else None
                    rec = app.store.update(b["image"], text=b.get("text"), script=b.get("script"),
                                           source=b.get("source"), box=b.get("box") if img is not None else None,
                                           image=img)
                    return self._json({"line": rec, "stats": app.store.stats(), "progress": app.report()})
                if u.path == "/api/delete":
                    app.store.delete(b["image"])
                    return self._json({"ok": True, "stats": app.store.stats(), "progress": app.report()})
                return self._error(404, "not found")
            except KeyError as e:
                return self._error(404, f"missing or unknown: {e}")
            except (ValueError, TypeError, OSError) as e:
                return self._error(400, str(e))

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=sorted(SPLIT_OUT),
                    help="label the pages of this split in data/real/splits.tsv (instead of --pages)")
    ap.add_argument("--pages", type=Path, action="append",
                    help="folder of page images (jpg/jpeg/png); repeat for several folders")
    ap.add_argument("--out", type=Path, help="default: data/test, or data/real/finetune_lines for --split finetune")
    ap.add_argument("--source", choices=SOURCES, help="default source for saved lines (--pages mode)")
    ap.add_argument("--quota-book", type=int, default=QUOTA["book"], help="--split: lines to type per book page")
    ap.add_argument("--quota-newspaper", type=int, default=QUOTA["newspaper"],
                    help="--split: lines to type per newspaper page")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()

    if args.split:
        if args.pages:
            ap.error("give --split or --pages, not both")
        listed = read_splits(SPLITS_FILE, args.split)
        page_sources = {p.resolve(): s for p, s in listed}
        pages = list(page_sources)
        out = args.out or SPLIT_OUT[args.split]
        app = App(pages, out, args.source or listed[0][1], page_sources,
                  {"book": args.quota_book, "newspaper": args.quota_newspaper})
    else:
        if not args.pages or not args.source:
            ap.error("--pages and --source are required without --split")
        pages = find_pages(args.pages)
        if not pages:
            raise SystemExit("no jpg/jpeg/png images in --pages")
        app = App(pages, args.out or ROOT / "data/test", args.source)
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(app))
    print(f"{len(pages)} pages, writing to {app.store.out}")
    print(f"open http://localhost:{args.port}  (Ctrl+C to stop; everything is saved as you go)")
    app.report()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
