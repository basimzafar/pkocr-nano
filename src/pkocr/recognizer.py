"""Load a trained PKoCR checkpoint and read text-line images.

    from pkocr.recognizer import Recognizer
    rec = Recognizer("runs/crnn_v1_001/best.pt")
    print(rec.read("line.png"))

With the language helper (better readings; see pkocr.langhelp):

    rec = Recognizer("runs/crnn_v2_ft_hand6_001/best.pt", helper="data/language/v1.bin")
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from .codec import Codec, visual_to_text
from .data import STRIDE, load_image
from .textnorm import line_language, settle_language
from .training import build_model
from .wordmarks import HELPERS, READINGS, Word, signs, words_of


class Recognizer:
    def __init__(self, checkpoint: str | Path, device: str | None = None, helper: str | Path | None = None,
                 language: str | None = None):
        """`language`: "arabic" or "urdu" writes every Urdu/Arabic line in that language's letters; None (auto)
        lets each line's own letters decide (pkocr.textnorm.settle_language)."""
        self.language = language
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.codec = Codec(state["charset"])
        self.model = build_model(state["config"], self.codec)
        self.model.load_state_dict(state["model"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device).eval()
        self.helper = None
        if helper:
            from .langhelp import LanguageHelper
            self.helper = LanguageHelper(helper, self.codec)

    def read_images(self, images: list[np.ndarray]) -> list[str]:
        """images: ink maps from pkocr.data.load_image (48 px high)."""
        return [text for text, _ in self.read_with_confidence(images)]

    @torch.no_grad()
    def _look(self, images: list[np.ndarray]) -> list[tuple[np.ndarray, str, list[float]]]:
        """Per image: (log-probabilities per frame, the letters seen in visual order, how clearly each was seen)."""
        width = -(-max(im.shape[1] for im in images) // STRIDE) * STRIDE
        x = torch.zeros(len(images), 1, images[0].shape[0], width)
        for k, im in enumerate(images):
            x[k, 0, :, : im.shape[1]] = torch.from_numpy(im)
        lps = self.model(x.to(self.device)).float().log_softmax(-1).cpu().numpy()
        lengths = self.model.output_lengths(torch.tensor([im.shape[1] for im in images])).numpy()
        out = []
        for k, n in enumerate(lengths):
            lp = lps[:n, k]
            best, peak = lp.argmax(-1), np.exp(lp.max(-1))
            starts = np.flatnonzero(np.diff(best, prepend=0) != 0)  # one run of frames per letter
            peaks = [float(peak[s:e].max()) for s, e in zip(starts, [*starts[1:], n]) if best[s] != 0]
            out.append((lp, self.codec.decode_greedy(best), peaks))
        return out

    def read_with_confidence(self, images: list[np.ndarray], helper_weights: dict | None = None) -> list[tuple[str, float]]:
        """(text, confidence 0..1) per image. Confidence is how sure the model itself was of the letters it
        saw (mean peak probability), before the language helper. `helper_weights`: other weights for the helper
        than its own (langhelp.HANDWRITING for handwritten pages)."""
        looked = self._look(images)
        visual = (self.helper.decode([lp for lp, _, _ in looked], **(helper_weights or {})) if self.helper
                  else [seen for _, seen, _ in looked])
        return [(self.text_of(v), float(np.mean(p)) if p else 0.0) for v, (_, _, p) in zip(visual, looked)]

    def text_of(self, visual: str) -> str:
        """Model output (visual order) -> reading order, in one language's letters."""
        return settle_language(visual_to_text(visual), self.language)

    def read_words(self, images: list[np.ndarray], helper_weights: dict | None = None) -> list[tuple[str, float, list[Word]]]:
        """(text, confidence, words in reading order with their chance of being right). Needs the helper."""
        out = []
        for visual, rows, others, p in self.word_signs(images, helper_weights):
            lang = self.language or line_language(visual_to_text(visual))  # one choice for the line and its words
            words = [replace(w, text=settle_language(w.text, lang),
                             other=settle_language(w.other, lang) if w.other else None)
                     for w in words_of(visual, rows, others)]
            out.append((settle_language(visual_to_text(visual), lang), float(np.mean(p)) if p else 0.0, words))
        return out

    def word_signs(self, images: list[np.ndarray], helper_weights: dict | None = None
                   ) -> list[tuple[str, np.ndarray, list[str | None], list[float]]]:
        """(best reading in visual order, signs per word, the other reading per word, letter peaks) per image."""
        looked = self._look(images)
        lps = [lp for lp, _, _ in looked]
        rereads = zip(*(self.helper.decode(lps, **w) for w in HELPERS))
        best = self.helper.decode_several(lps, READINGS, **(helper_weights or {}))
        return [(readings[0][0], *signs(readings, again, seen, p, self.helper.word_count), p)
                for readings, again, (_, seen, p) in zip(best, rereads, looked)]

    def read(self, path: str | Path) -> str:
        return self.read_images([load_image(Path(path))])[0]
