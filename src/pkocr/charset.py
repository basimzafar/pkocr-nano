"""The set of characters PKoCR can output (configs/charset.txt).

File format: one character per line as `U+XXXX<TAB>glyph<TAB>Unicode name`.
Lines starting with # are comments. The order of the file is the model's
class order, so append new characters at the end. Never reorder or remove
characters once a model has been trained with them.
"""

import unicodedata
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parents[2] / "configs" / "charset.txt"


def _rng(a: int, b: int) -> list[str]:
    return [chr(c) for c in range(a, b + 1)]


# Source of truth used by scripts/make_charset.py to (re)create configs/charset.txt.
URDU_LETTERS = list(
    "ءآأؤإئابپتٹثجچحخدڈذرڑزژسشصضطظعغفقکگلمنںوہۂۃھیےۓ"
)
URDU_DIACRITICS = (
    _rng(0x064B, 0x0652)            # fathatan ... sukun (zabar, zer, pesh, shadd, jazm...)
    + ["\u0654", "\u0656", "\u0658", "\u0670"]  # hamza above, subscript alef, noon ghunna mark, khari zabar
)
URDU_DIGITS = _rng(0x06F0, 0x06F9)  # ۰-۹
URDU_PUNCT = list("۔،؟؛٪")
LATIN = _rng(0x21, 0x7E)            # printable ASCII except space
EXTRA = list("«»‘’“”–—…•")
SPACE = [" "]
# Added 2027-01 for Arabic (appended: the classes above keep their numbers).
ARABIC = list("\u064a\u0629\u0647\u0643\u0649") + _rng(0x0660, 0x0669)  # ي ة ه ك ى, ٠-٩

ALL = SPACE + URDU_LETTERS + URDU_DIACRITICS + URDU_DIGITS + URDU_PUNCT + LATIN + EXTRA + ARABIC


def describe(ch: str) -> str:
    return f"U+{ord(ch):04X}\t{ch if ch.isprintable() and ch != ' ' else ''}\t{unicodedata.name(ch, '?')}"


def load_charset(path: Path = DEFAULT_PATH) -> list[str]:
    chars: list[str] = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        code = line.split("\t", 1)[0]
        if not code.startswith("U+"):
            raise ValueError(f"{path}:{n}: expected U+XXXX, got {code!r}")
        ch = chr(int(code[2:], 16))
        if ch in chars:
            raise ValueError(f"{path}:{n}: duplicate character {code}")
        chars.append(ch)
    return chars


def uncovered(text: str, charset: set[str]) -> set[str]:
    """Characters in text that the charset cannot represent."""
    return {c for c in text if c not in charset}
