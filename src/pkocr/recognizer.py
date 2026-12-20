"""Load a trained PKoCR checkpoint and read text-line images.

    from pkocr.recognizer import Recognizer
    rec = Recognizer("runs/crnn_v1_001/best.pt")
    print(rec.read("line.png"))

With the language helper (better readings; see pkocr.langhelp):

    rec = Recognizer("runs/crnn_v2_ft_hand4_001/best.pt", helper="data/language/v1.bin")
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .codec import Codec, visual_to_text
from .data import STRIDE, load_image
from .training import build_model


class Recognizer:
    def __init__(self, checkpoint: str | Path, device: str | None = None, helper: str | Path | None = None):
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
    def read_with_confidence(self, images: list[np.ndarray]) -> list[tuple[str, float]]:
        """(text, confidence 0..1) per image. Confidence is how sure the model itself was of the letters it
        saw (mean peak probability), before the language helper."""
        width = -(-max(im.shape[1] for im in images) // STRIDE) * STRIDE
        x = torch.zeros(len(images), 1, images[0].shape[0], width)
        for k, im in enumerate(images):
            x[k, 0, :, : im.shape[1]] = torch.from_numpy(im)
        logits = self.model(x.to(self.device))
        lengths = self.model.output_lengths(torch.tensor([im.shape[1] for im in images])).numpy()
        peak, best = (v.cpu().numpy() for v in logits.float().softmax(-1).max(-1))
        conf = []
        for k, n in enumerate(lengths):
            p, b = peak[:n, k], best[:n, k]
            starts = np.flatnonzero(np.diff(b, prepend=0) != 0)  # one run of frames per letter
            tops = [p[s:e].max() for s, e in zip(starts, [*starts[1:], n]) if b[s] != 0]
            conf.append(float(np.mean(tops)) if tops else 0.0)
        if self.helper:
            lp = logits.float().log_softmax(-1).cpu().numpy()
            visual = self.helper.decode([lp[: n, k] for k, n in enumerate(lengths)])
        else:
            visual = [self.codec.decode_greedy(best[: n, k]) for k, n in enumerate(lengths)]
        return [(visual_to_text(v), c) for v, c in zip(visual, conf)]

    def read(self, path: str | Path) -> str:
        return self.read_images([load_image(Path(path))])[0]
