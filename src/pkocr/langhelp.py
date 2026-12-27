"""Language helper: which letters and words are likely in Urdu, counted from our own text collection, used
to choose between close readings (CTC beam search). No neural network and no outside model.

    lh = LanguageHelper("data/language/v1.bin", codec)
    visual = lh.decode([log_probs])     # log_probs: (frames, classes) numpy, natural log

The counting and the search are in langhelp.cpp, compiled on first use: g++ on Linux, clang++ on macOS, and on
Windows MinGW g++ or Microsoft's cl (or a ready-made copy from scripts/download_models.py).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np

SOURCE = Path(__file__).with_name("langhelp.cpp")
# Chosen on validation lines by scripts/tune_language_helper.py
WEIGHTS = {"letters": 0.15, "words": 0.3, "per_letter": 1.4, "per_word": 0.375}
# For handwritten pages: chosen on the handwriting validation lines alone (tune_language_helper.py --handwriting,
# 2026-12-24, crnn_v2_ft_hand6_001, with keep_stops). Test lines, against WEIGHTS: UHWR 6.05 -> 5.67% characters
# wrong, PUCIT-OHUL 9.72 -> 9.38%.
# It leaves out the space after a full stop, as the typed handwriting datasets often do: see read_pages.spaced.
HANDWRITING = {"letters": 0.375, "words": 0.15, "per_letter": 1.9, "per_word": -1.375}
TICK = ctypes.CFUNCTYPE(None, ctypes.c_int, ctypes.c_int)
_lib = None


def _vs_compiler() -> list[str] | None:
    """Microsoft's C++ compiler on Windows (Visual Studio or its free Build Tools), as a cmd prefix that sets it up."""
    programs = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
    vswhere = programs / "Microsoft Visual Studio/Installer/vswhere.exe"
    if not vswhere.exists():
        return None
    found = subprocess.run([str(vswhere), "-latest", "-products", "*", "-requires",
                            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64", "-property", "installationPath"],
                           capture_output=True, text=True).stdout.strip()
    vcvars = Path(found) / "VC/Auxiliary/Build/vcvars64.bat" if found else None
    return [str(vcvars)] if vcvars and vcvars.exists() else None


def _compile(out: Path) -> None:
    """Compile langhelp.cpp into `out` with whatever compiler this system has."""
    src = str(SOURCE)
    if sys.platform == "win32":
        if shutil.which("g++"):  # MinGW / MSYS2
            cmd = ["g++", "-O3", "-std=c++17", "-shared", "-static", src, "-o", str(out)]
        elif vs := _vs_compiler():
            objs = out.parent / f"obj_{os.getpid()}"
            objs.mkdir(exist_ok=True)
            cmd = f'call "{vs[0]}" >nul && cl /nologo /O2 /std:c++17 /EHsc /LD "{src}" /Fe:"{out}"'
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=objs)  # objects go in objs
            shutil.rmtree(objs, ignore_errors=True)
            for extra in (".lib", ".exp"):
                out.with_suffix(extra).unlink(missing_ok=True)
            if r.returncode:
                raise RuntimeError("compiling the language helper failed:\n" + r.stdout[-2000:])
            return
        else:
            raise RuntimeError(NO_COMPILER)
    elif sys.platform == "darwin":
        cmd = ["clang++", "-O3", "-std=c++17", "-shared", "-fPIC", src, "-o", str(out)]
    else:
        cmd = ["g++", "-O3", "-march=native", "-std=c++17", "-fopenmp", "-shared", "-fPIC", src, "-o", str(out)]
    if not shutil.which(cmd[0]):
        raise RuntimeError(NO_COMPILER)
    subprocess.run(cmd, check=True)


NO_COMPILER = ("The language helper needs to be compiled once, and no C++ compiler was found. "
               "Windows: run  python scripts/download_models.py  (it downloads a ready-made copy), or install the "
               "free Visual Studio Build Tools with 'Desktop development with C++'. "
               "macOS: run  xcode-select --install.  Linux: install g++ (Ubuntu: sudo apt install build-essential). "
               "Or read without the helper (--no-helper).")
SUFFIX = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")


def library_name() -> str:
    """File name of the compiled helper for this source and this system."""
    source = SOURCE.read_bytes().replace(b"\r\n", b"\n")  # the same name whatever line endings git gave the file
    return f"langhelp_{hashlib.sha1(source).hexdigest()[:12]}{SUFFIX}"


def cache_dir() -> Path:
    return Path(os.environ.get("PKOCR_CACHE", Path.home() / ".cache/pkocr"))


def library():
    global _lib
    if _lib is None:
        so = cache_dir() / library_name()
        if not so.exists():
            so.parent.mkdir(parents=True, exist_ok=True)
            tmp = so.with_name(f"{so.stem}_{os.getpid()}_tmp{SUFFIX}")
            _compile(tmp)
            tmp.replace(so)
        _lib = ctypes.CDLL(str(so))
        _lib.lh_open.restype = ctypes.c_void_p
        _lib.lh_text_score.restype = ctypes.c_float
        _lib.lh_word_count.restype = ctypes.c_uint32
    return _lib


def build(text: Path, out: Path, min_count=(1, 1, 1, 2, 2, 3, 3, 3), min_word=2, min_pair=2, on_step=None) -> None:
    """text: lines of class-index bytes in visual order, each " line " + 0 (see scripts/build_language_helper.py)."""
    tick = TICK(lambda a, b: on_step(a, b) if on_step else None)
    tmp = out.with_suffix(".tmp")
    code = library().lh_build(str(text).encode(), str(tmp).encode(), (ctypes.c_int * 8)(*min_count), min_word, min_pair, tick)
    if code:
        raise RuntimeError(f"building the language helper failed (code {code})")
    tmp.replace(out)


def keep_stops(reading: str, seen: str) -> str:
    """`reading` with each full stop or comma as the model itself saw it (`seen`: its reading without the helper).
    Our text collection has far more commas than full stops inside a line, so the helper turned full stops into
    commas (UHWR validation lines: 161 of 454, the model alone 6)."""
    if not any(c in reading for c in "۔،") or not any(c in seen for c in "۔،"):
        return reading
    out = list(reading)
    a, b = reading.replace("،", "۔"), seen.replace("،", "۔")
    for i, j, n in SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks():
        out[i: i + n] = seen[j: j + n]
    return "".join(out)


class LanguageHelper:
    def __init__(self, path: str | Path, codec, **weights):
        self.codec = codec
        self.weights = {**WEIGHTS, **weights}
        self.handle = ctypes.c_void_p(library().lh_open(str(path).encode(), codec.index[" "]))
        if not self.handle:
            raise ValueError(f"{path} is missing or is not a language helper file")

    def __del__(self):
        if getattr(self, "handle", None):
            library().lh_close(self.handle)

    def text_score(self, visual: str) -> float:
        b = bytes(self.codec.encode(visual))
        return library().lh_text_score(self.handle, b, len(b))

    def word_count(self, visual_word: str) -> int:
        b = bytes(self.codec.encode(visual_word))
        return library().lh_word_count(self.handle, b, len(b))

    def decode(self, log_probs: list[np.ndarray], beam: int = 24, cut: float = 1e-4, **weights) -> list[str]:
        """One visual-order string per (frames, classes) array."""
        return [best[0][0] for best in self.decode_several(log_probs, 1, beam, cut, **weights)]

    def decode_several(self, log_probs: list[np.ndarray], keep: int, beam: int = 24, cut: float = 1e-4,
                       **weights) -> list[list[tuple[str, float]]]:
        """The `keep` best (visual-order string, score) per array, best first."""
        if not log_probs:
            return []
        w = {**self.weights, **weights}
        flat = np.ascontiguousarray(np.concatenate(log_probs), dtype=np.float32)
        frames = np.array([len(x) for x in log_probs], dtype=np.int32)
        longest = int(frames.max()) + 1
        shape = (len(frames), keep)
        out, lengths, score = np.zeros((*shape, longest), np.uint8), np.zeros(shape, np.int32), np.zeros(shape, np.float32)
        ptr = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))  # noqa: E731
        f = ctypes.c_float
        library().lh_decode(self.handle, ptr(flat, f), ptr(frames, ctypes.c_int), len(frames), flat.shape[1], beam,
                            f(float(np.log(cut))), f(w["letters"]), f(w["words"]), f(w["per_letter"]), f(w["per_word"]),
                            os.cpu_count() or 4, keep, longest, ptr(out, ctypes.c_uint8), ptr(lengths, ctypes.c_int), ptr(score, f))
        seen = [self.codec.decode_greedy(x.argmax(-1)) for x in log_probs]
        return [[(keep_stops("".join(self.codec.chars[c - 1] for c in row[:n]), look), float(s))
                 for row, n, s in zip(*line) if n >= 0] for look, line in zip(seen, zip(out, lengths, score))]
