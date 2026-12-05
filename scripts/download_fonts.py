"""Download the open-licensed fonts listed in configs/fonts.yaml into data/fonts/ and verify them.

    python scripts/download_fonts.py
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "fonts"


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    fonts = yaml.safe_load((ROOT / "configs" / "fonts.yaml").read_text(encoding="utf-8"))["fonts"]
    DEST.mkdir(parents=True, exist_ok=True)
    failed = False
    for f in fonts:
        path = DEST / f["file"]
        if path.exists() and sha256(path.read_bytes()) == f["sha256"]:
            print(f"ok        {f['file']}")
            continue
        if not f.get("url"):
            print(f"MISSING   {f['file']}: copy it into {DEST} by hand (no download URL)")
            failed = True
            continue
        req = urllib.request.Request(f["url"], headers={"User-Agent": "pkocr-font-download"})
        data = urllib.request.urlopen(req, timeout=60).read()
        if sha256(data) != f["sha256"]:
            print(f"MISMATCH  {f['file']}: the file at the URL changed. Check it, then update its sha256 in configs/fonts.yaml")
            failed = True
            continue
        path.write_bytes(data)
        print(f"download  {f['file']} ({len(data) / 1e6:.1f} MB)")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
