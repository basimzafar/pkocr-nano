"""Characters <-> class indices for CTC. Class 0 is the CTC blank; charset[i] is class i + 1."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .bidi_order import to_logical
from .charset import DEFAULT_PATH, load_charset

ARABIC_RANGE = (0x0600, 0x06FF)


def has_arabic(text: str) -> bool:
    return any(ARABIC_RANGE[0] <= ord(c) <= ARABIC_RANGE[1] for c in text)


class Codec:
    def __init__(self, chars: list[str]):
        self.chars = list(chars)
        self.index = {c: i + 1 for i, c in enumerate(self.chars)}

    @classmethod
    def from_file(cls, path: Path = DEFAULT_PATH) -> "Codec":
        return cls(load_charset(path))

    @property
    def num_classes(self) -> int:
        return len(self.chars) + 1  # + blank

    def encode(self, text: str) -> list[int]:
        try:
            return [self.index[c] for c in text]
        except KeyError as e:
            raise ValueError(f"character {e.args[0]!r} (U+{ord(e.args[0]):04X}) is not in the charset") from None

    def decode_greedy(self, best: np.ndarray) -> str:
        """best: (T,) argmax class per time step -> visual-order string (repeats merged, blanks dropped)."""
        out, prev = [], 0
        for k in best.tolist():
            if k != prev and k != 0:
                out.append(self.chars[k - 1])
            prev = k
        return "".join(out)


def visual_to_text(visual: str) -> str:
    """Model output (left-to-right image order) -> reading order.

    The paragraph direction is right-to-left whenever the line contains Urdu/Arabic
    letters, which matches how training labels were made (urdu and mixed lines are RTL).
    """
    return to_logical(visual, rtl=has_arabic(visual))
