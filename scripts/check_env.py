"""Check that this machine is ready for PKoCR development.

    python scripts/check_env.py

Prints OK / WARN / FAIL for each item. FAIL means training will not work.
"""

import importlib
import platform
import shutil
import subprocess
import sys
from pathlib import Path

results: list[tuple[str, str, str]] = []


def report(status: str, item: str, detail: str = "") -> None:
    results.append((status, item, detail))


def check_python() -> None:
    v = sys.version_info
    status = "OK" if v >= (3, 10) else "FAIL"
    report(status, "Python >= 3.10", platform.python_version())


def check_packages() -> None:
    for mod, pip_name in [("numpy", "numpy"), ("PIL", "pillow"), ("cv2", "opencv-python-headless"),
                          ("bidi", "python-bidi"), ("yaml", "pyyaml"), ("tqdm", "tqdm")]:
        try:
            importlib.import_module(mod)
            report("OK", f"package {pip_name}")
        except ImportError:
            report("FAIL", f"package {pip_name}", "pip install -r requirements.txt")


def check_torch() -> None:
    try:
        import torch
    except ImportError:
        report("FAIL", "PyTorch", "not installed, see docs/SETUP.md")
        return
    report("OK", "PyTorch", torch.__version__)
    if not torch.cuda.is_available():
        report("FAIL", "CUDA GPU", "torch.cuda.is_available() is False (CPU-only build or driver issue)")
        return
    props = torch.cuda.get_device_properties(0)
    vram = props.total_memory / 1024**3
    report("OK" if vram >= 7.5 else "WARN", "CUDA GPU", f"{props.name}, {vram:.1f} GB VRAM")
    try:
        x = torch.randn(256, 256, device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            y = x @ x
        torch.cuda.synchronize()
        report("OK", "Mixed precision (AMP)", str(y.dtype))
    except Exception as e:  # noqa: BLE001
        report("FAIL", "Mixed precision (AMP)", repr(e))


def check_pango() -> None:
    try:
        import gi
        gi.require_version("Pango", "1.0")
        gi.require_version("PangoCairo", "1.0")
        from gi.repository import Pango  # noqa: F401
        report("OK", "Pango (synthetic rendering)", Pango.version_string())
    except Exception:  # noqa: BLE001
        report("FAIL", "Pango (synthetic rendering)", "install system packages + pycairo/PyGObject, see docs/SETUP.md")


def check_data() -> None:
    root = Path(__file__).resolve().parents[1] / "data"
    fonts = list((root / "fonts").glob("*.[ot]tf"))
    report("OK" if fonts else "WARN", "Fonts in data/fonts", f"{len(fonts)} files" if fonts else "run scripts/download_fonts.py")
    for name in ("ur.txt", "en.txt"):
        f = root / "corpus" / name
        report("OK" if f.exists() else "WARN", f"Corpus data/corpus/{name}",
               f"{f.stat().st_size / 1e6:.0f} MB" if f.exists() else "see data/corpus/README.md")


def check_tesseract() -> None:
    if not shutil.which("tesseract"):
        report("WARN", "Tesseract (benchmark only)", "not on PATH, see docs/SETUP.md")
        return
    out = subprocess.run(["tesseract", "--list-langs"], capture_output=True, text=True)
    langs = set((out.stdout + out.stderr).split())
    missing = {"urd", "eng"} - langs
    if missing:
        report("WARN", "Tesseract (benchmark only)", f"missing language data: {', '.join(sorted(missing))}")
    else:
        report("OK", "Tesseract (benchmark only)", "urd + eng installed")


def main() -> None:
    check_python()
    check_packages()
    check_torch()
    check_pango()
    check_data()
    check_tesseract()
    width = max(len(item) for _, item, _ in results)
    for status, item, detail in results:
        print(f"[{status:4}] {item:<{width}}  {detail}")
    sys.exit(1 if any(s == "FAIL" for s, _, _ in results) else 0)


if __name__ == "__main__":
    main()
