"""Text normalisation applied to BOTH ground truth and predictions before scoring,
and to every training label.

Urdu text in the wild mixes Arabic and Urdu code points that look identical
(e.g. Arabic yeh U+064A vs Farsi/Urdu yeh U+06CC). Without normalising them,
a correct prediction can be scored as wrong. Keep these functions small and
documented: every change alters every metric, so note changes in docs/results.md.

Arabic lines (script "arabic", added 2027-01) keep their own letters: ي ة ه ك ى and the
Arabic-Indic digits are different characters in Arabic text, not look-alikes. For them
`normalize(text, "arabic")` only cleans (invisible marks, tatweel, presentation forms);
it does not change letters, so scores of Arabic lines are strict about the letters.

Code points are written as \\u escapes on purpose: several are invisible.
"""

from __future__ import annotations

import re
import unicodedata

_INVISIBLE = {
    "\u0640": None,      # TATWEEL (kashida, decorative stretching) -> removed
    "\u200B": None,      # ZERO WIDTH SPACE -> removed
    "\u200C": None,      # ZERO WIDTH NON-JOINER -> removed
    "\u200D": None,      # ZERO WIDTH JOINER -> removed
    "\u200E": None,      # LEFT-TO-RIGHT MARK -> removed
    "\u200F": None,      # RIGHT-TO-LEFT MARK -> removed
    "\u061C": None,      # ARABIC LETTER MARK -> removed
    "\uFEFF": None,      # BYTE ORDER MARK -> removed
}

# Arabic code points mapped to the Urdu form that looks the same.
_TO_URDU = {
    "\u064A": "\u06CC",  # ARABIC YEH -> FARSI YEH (Urdu choti ye)
    "\u0649": "\u06CC",  # ALEF MAKSURA -> FARSI YEH
    "\u0643": "\u06A9",  # ARABIC KAF -> KEHEH (Urdu kaf)
    "\u0647": "\u06C1",  # ARABIC HEH -> HEH GOAL (Urdu choti he)
    "\u0629": "\u06C3",  # TEH MARBUTA -> TEH MARBUTA GOAL (Urdu)
    "\u06C0": "\u06C2",  # HEH WITH YEH ABOVE (Persian) -> HEH GOAL WITH HAMZA ABOVE (Urdu)
    **{chr(0x0660 + i): chr(0x06F0 + i) for i in range(10)},  # Arabic-Indic digits -> Urdu digits
}
_URDU_FOLD = str.maketrans({**_TO_URDU, **_INVISIBLE})

# The other way: Urdu forms written in an Arabic line become the Arabic letter.
_TO_ARABIC = {
    "\u06CC": "\u064A",  # FARSI YEH -> ARABIC YEH
    "\u06A9": "\u0643",  # KEHEH -> ARABIC KAF
    "\u06C1": "\u0647",  # HEH GOAL -> ARABIC HEH
    "\u06BE": "\u0647",  # HEH DOACHASHMEE -> ARABIC HEH
    "\u06C3": "\u0629",  # TEH MARBUTA GOAL -> TEH MARBUTA
    **{chr(0x06F0 + i): chr(0x0660 + i) for i in range(10)},  # Urdu digits -> Arabic-Indic digits
}
_ARABIC_LETTERS = str.maketrans(_TO_ARABIC)
_URDU_LETTERS = str.maketrans(_TO_URDU)
_ARABIC_CLEAN = str.maketrans({**_INVISIBLE, "\u0671": "\u0627"})  # ALEF WASLA -> ALEF

# Letters that only one of the two languages writes (the reader decides a line's language by them).
URDU_ONLY = set("\u0679\u0688\u0691\u06BA\u06D2\u06D3\u06AF\u067E\u0686\u0698\u06BE\u06C1\u06C3\u06C2\u06CC\u06A9"
                ) | {chr(0x06F0 + i) for i in range(10)}   # ٹ ڈ ڑ ں ے ۓ گ پ چ ژ ھ ہ ۃ ۂ ی ک, Urdu digits
ARABIC_ONLY = set("\u064A\u0629\u0643\u0647\u0649") | {chr(0x0660 + i) for i in range(10)}  # ي ة ك ه ى, ٠-٩

_WS = re.compile(r"\s+")


def _presentation_forms(text: str) -> str:
    """Arabic presentation forms (old encodings) -> the normal letters."""
    if not any("\uFB50" <= c <= "\uFDFF" or "\uFE70" <= c <= "\uFEFF" for c in text):
        return text
    return "".join(unicodedata.normalize("NFKC", c) if "\uFB50" <= c <= "\uFDFF" or "\uFE70" <= c <= "\uFEFE" else c
                   for c in text)


def normalize(text: str, script: str | None = None) -> str:
    """NFC, drop invisible marks, collapse spaces. Urdu, English and mixed lines (the default) also fold Arabic
    look-alikes to Urdu forms; Arabic lines keep their letters."""
    text = unicodedata.normalize("NFC", text)
    if script == "arabic":
        text = _presentation_forms(text).translate(_ARABIC_CLEAN)
    else:
        text = text.translate(_URDU_FOLD)
    text = unicodedata.normalize("NFC", text)
    return _WS.sub(" ", text).strip()


def to_arabic_letters(text: str) -> str:
    """Urdu letter forms -> the Arabic letters (for a line known to be Arabic)."""
    return text.translate(_ARABIC_LETTERS)


def to_urdu_letters(text: str) -> str:
    """Arabic letter forms -> the Urdu letters (for a line known to be Urdu)."""
    return text.translate(_URDU_LETTERS)


def line_language(text: str) -> str | None:
    """"arabic" or "urdu" by the letters only one of them writes; None when the line doesn't tell."""
    a = sum(c in ARABIC_ONLY for c in text)
    u = sum(c in URDU_ONLY for c in text)
    return "arabic" if a > u else "urdu" if u > a else None


def settle_language(text: str, language: str | None = None) -> str:
    """Write a read line in one language's letters. `language`: "arabic" or "urdu" to force it, None to let the
    line's own letters decide (a line that doesn't tell keeps what the model wrote)."""
    language = language or line_language(text)
    if language == "arabic":
        return to_arabic_letters(text)
    if language == "urdu":
        return to_urdu_letters(text)
    return text
