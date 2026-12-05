"""Load a trained PKoCR checkpoint and read text-line images.

    from pkocr.recognizer import Recognizer
    rec = Recognizer("runs/crnn_v1_001/best.pt")
    print(rec.read("line.png"))
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .codec import Codec, visual_to_text
from .data import STRIDE, load_image
from .models.crnn import CRNN


class Recognizer:
    def __init__(self, checkpoint: str | Path, device: str | None = None):
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.codec = Codec(state["charset"])
        m = state["config"]["model"]
        self.model = CRNN(self.codec.num_classes, tuple(m["channels"]), m["lstm_hidden"], m["lstm_layers"], m["dropout"])
        self.model.load_state_dict(state["model"])
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model.to(self.device).eval()

    @torch.no_grad()
    def read_images(self, images: list[np.ndarray]) -> list[str]:
        """images: ink maps from pkocr.data.load_image (48 px high)."""
        width = -(-max(im.shape[1] for im in images) // STRIDE) * STRIDE
        x = torch.zeros(len(images), 1, images[0].shape[0], width)
        for k, im in enumerate(images):
            x[k, 0, :, : im.shape[1]] = torch.from_numpy(im)
        logits = self.model(x.to(self.device))
        best = logits.argmax(-1).cpu().numpy()
        lengths = CRNN.output_lengths(torch.tensor([im.shape[1] for im in images])).numpy()
        return [visual_to_text(self.codec.decode_greedy(best[: lengths[k], k])) for k in range(len(images))]

    def read(self, path: str | Path) -> str:
        return self.read_images([load_image(Path(path))])[0]
