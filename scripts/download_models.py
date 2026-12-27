"""Download the trained model and the language helper from the project's GitHub release, and put them in place.

    python scripts/download_models.py               # model (34 MB) and language helper (183 MB download)
    python scripts/download_models.py --no-helper   # the model only

Works on Linux, Windows and macOS, with Python's standard library alone. Each file is checked against its
SHA-256 checksum. Files already in place and correct are not downloaded again. On Windows it also puts a
ready-made copy of the compiled language helper in place, so no C++ compiler is needed.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE = os.environ.get("PKOCR_RELEASE", "https://github.com/basimzafar/pkocr-nano/releases/download/v1.0/")
MODEL = ("crnn_v2_ft_hand6_001.pt", "72c738b119c1d901528773adce3c18ed33693ab282c62b78329b8721aea6664c",
         ROOT / "runs/crnn_v2_ft_hand6_001/best.pt")
HELPER = ("v1.bin.gz", "c5eceb9144c6e1bc313aa72e6fe5c2e593956988d6cd5788183fa9931f5c81f2",
          ROOT / "data/language/v1.bin", "ce3eb2fc36f6ede128dac3473dfba3f8f622faa2da57462ec7f9dd1af4acfce3")
WINDOWS_LIB = ("langhelp_fc7859b718a5.dll", "b86abe81c159432bbe1dbe4f205b92d70705b86bd9e8fd89796f47de3ea214e1")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clock(s: float) -> str:
    s = int(s)
    return f"{s // 3600}:{s // 60 % 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def download(name: str, digest: str, to: Path) -> None:
    """One release file into `to`, with live progress and time left; checked against its checksum."""
    to.parent.mkdir(parents=True, exist_ok=True)
    part = to.with_name(to.name + ".part")
    with urllib.request.urlopen(RELEASE + name, timeout=60) as r, open(part, "wb") as f:
        total, done, start, shown = int(r.headers.get("Content-Length") or 0), 0, time.time(), 0.0
        while block := r.read(1 << 20):
            f.write(block)
            done += len(block)
            now = time.time()
            if now - shown > 0.5 or done == total:
                shown, speed = now, done / max(now - start, 1e-6)
                left = f", {clock((total - done) / speed)} left" if total and speed else ""
                pct = f"{100 * done / total:5.1f}% " if total else ""
                print(f"\r  {name}: {pct}{done / 1e6:.0f}/{total / 1e6:.0f} MB, {speed / 1e6:.1f} MB/s{left}   ",
                      end="", flush=True)
    print()
    if sha256(part) != digest:
        part.unlink()
        raise SystemExit(f"{name}: the download is damaged (checksum differs). Run the script again.")
    part.replace(to)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-helper", action="store_true", help="download the model only")
    args = ap.parse_args()

    name, digest, path = MODEL
    if path.exists() and sha256(path) == digest:
        print(f"model: already in place ({path.relative_to(ROOT)})")
    else:
        print("model:")
        download(name, digest, path)
        print(f"  saved as {path.relative_to(ROOT)}")

    if args.no_helper:
        return
    name, digest, path, unpacked = HELPER
    if path.exists() and path.stat().st_size > 600e6 and sha256(path) == unpacked:
        print(f"language helper: already in place ({path.relative_to(ROOT)})")
    else:
        print("language helper:")
        packed = path.with_name(name)
        download(name, digest, packed)
        print("  unpacking...", flush=True)
        tmp = path.with_name(path.name + ".part")
        with gzip.open(packed, "rb") as src, open(tmp, "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 22)
        packed.unlink()
        if sha256(tmp) != unpacked:
            tmp.unlink()
            raise SystemExit("language helper: unpacking failed (checksum differs). Run the script again.")
        tmp.replace(path)
        print(f"  saved as {path.relative_to(ROOT)}")

    if sys.platform == "win32":
        name, digest = WINDOWS_LIB
        source = (ROOT / "src/pkocr/langhelp.cpp").read_bytes().replace(b"\r\n", b"\n")
        if f"langhelp_{hashlib.sha1(source).hexdigest()[:12]}.dll" != name:
            print("compiled helper for Windows: this code is newer than the ready-made copy; it will be compiled "
                  "on first use (needs Visual Studio Build Tools or MinGW).")
            return
        cache = Path(os.environ.get("PKOCR_CACHE", Path.home() / ".cache/pkocr"))
        lib = cache / name
        if lib.exists() and sha256(lib) == digest:
            print("compiled helper for Windows: already in place")
        else:
            print("compiled helper for Windows:")
            download(name, digest, lib)
    print("done.")


if __name__ == "__main__":
    main()
