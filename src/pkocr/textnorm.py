"""Text normalisation applied to BOTH ground truth and predictions before scoring.

Urdu text in the wild mixes Arabic and Urdu code points that look identical
(e.g. Arabic yeh U+064A vs Farsi/Urdu yeh U+06CC). Without normalising them,
a correct prediction can be scored as wrong. Keep this function small and
documented: every change alters every metric, so note changes in docs/results.md.
"""

import re
import unicodedata

# Arabic code points mapped to the Urdu form that looks the same.
_URDU_FOLD = str.maketrans({
    "ي": "ی",  # ARABIC YEH -> FARSI YEH (Urdu choti ye)
    "ى": "ی",  # ALEF MAKSURA -> FARSI YEH
    "ك": "ک",  # ARABIC KAF -> KEHEH (Urdu kaf)
    "ه": "ہ",  # ARABIC HEH -> HEH GOAL (Urdu choti he)
    "ـ": None,      # TATWEEL (kashida, decorative stretching) -> removed
    "‌": None,      # ZERO WIDTH NON-JOINER -> removed
    "‍": None,      # ZERO WIDTH JOINER -> removed
    "‎": None,      # LEFT-TO-RIGHT MARK -> removed
    "‏": None,      # RIGHT-TO-LEFT MARK -> removed
})

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """NFC, fold Arabic look-alikes to Urdu forms, drop invisible marks, collapse spaces."""
    text = unicodedata.normalize("NFC", text)
    text = text.translate(_URDU_FOLD)
    text = unicodedata.normalize("NFC", text)
    return _WS.sub(" ", text).strip()
