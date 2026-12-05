"""Text normalisation applied to BOTH ground truth and predictions before scoring,
and to every synthetic training label.

Urdu text in the wild mixes Arabic and Urdu code points that look identical
(e.g. Arabic yeh U+064A vs Farsi/Urdu yeh U+06CC). Without normalising them,
a correct prediction can be scored as wrong. Keep this function small and
documented: every change alters every metric, so note changes in docs/results.md.

Code points are written as \\u escapes on purpose: several are invisible.
"""

import re
import unicodedata

# Arabic code points mapped to the Urdu form that looks the same.
_URDU_FOLD = str.maketrans({
    "\u064A": "\u06CC",  # ARABIC YEH -> FARSI YEH (Urdu choti ye)
    "\u0649": "\u06CC",  # ALEF MAKSURA -> FARSI YEH
    "\u0643": "\u06A9",  # ARABIC KAF -> KEHEH (Urdu kaf)
    "\u0647": "\u06C1",  # ARABIC HEH -> HEH GOAL (Urdu choti he)
    "\u0629": "\u06C3",  # TEH MARBUTA -> TEH MARBUTA GOAL (Urdu)
    "\u06C0": "\u06C2",  # HEH WITH YEH ABOVE (Persian) -> HEH GOAL WITH HAMZA ABOVE (Urdu)
    **{chr(0x0660 + i): chr(0x06F0 + i) for i in range(10)},  # Arabic-Indic digits -> Urdu digits
    "\u0640": None,      # TATWEEL (kashida, decorative stretching) -> removed
    "\u200B": None,      # ZERO WIDTH SPACE -> removed
    "\u200C": None,      # ZERO WIDTH NON-JOINER -> removed
    "\u200D": None,      # ZERO WIDTH JOINER -> removed
    "\u200E": None,      # LEFT-TO-RIGHT MARK -> removed
    "\u200F": None,      # RIGHT-TO-LEFT MARK -> removed
    "\u061C": None,      # ARABIC LETTER MARK -> removed
    "\uFEFF": None,      # BYTE ORDER MARK -> removed
})

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """NFC, fold Arabic look-alikes to Urdu forms, drop invisible marks, collapse spaces."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_URDU_FOLD)
    text = unicodedata.normalize("NFC", text)
    return _WS.sub(" ", text).strip()
