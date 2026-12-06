"""CRNN: convolutional feature extractor + bidirectional LSTM + CTC output.

Our own implementation of the architecture from Shi, Bai & Yao (2015), "An End-to-End
Trainable Neural Network for Image-based Sequence Recognition". No pretrained weights:
every layer starts from the random initialisation in `_init`.

Input: (N, 1, 48, W) ink maps. Output: (T = W / width_stride, N, num_classes) logits.

width_stride is 4 (crnn_v1) or 2 (crnn_v2). Nastaliq packs many characters into a short
width: at stride 4 a Jameel Noori line gets only ~1.7 output steps per character, which
leaves CTC almost no room. Stride 2 doubles the number of steps.
"""

from __future__ import annotations

import torch
from torch import nn


def _conv(cin: int, cout: int) -> list[nn.Module]:
    return [nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]


class CRNN(nn.Module):
    def __init__(self, num_classes: int, channels: tuple[int, ...] = (64, 128, 256, 256, 512, 512),
                 lstm_hidden: int = 256, lstm_layers: int = 2, dropout: float = 0.2, height: int = 48,
                 width_stride: int = 4):
        super().__init__()
        if height != 48:
            raise ValueError("this CRNN is laid out for 48 px high lines")
        if width_stride not in (2, 4):
            raise ValueError("width_stride must be 2 or 4")
        self.width_stride = width_stride
        c1, c2, c3, c4, c5, c6 = channels
        self.cnn = nn.Sequential(
            *_conv(1, c1), nn.MaxPool2d(2, 2),                    # 24 x W/2
            *_conv(c1, c2), nn.MaxPool2d((2, 2) if width_stride == 4 else (2, 1)),  # 12 x W/stride
            *_conv(c2, c3), *_conv(c3, c4), nn.MaxPool2d((2, 1)),  # 6 x W/4
            *_conv(c4, c5), *_conv(c5, c6), nn.MaxPool2d((2, 1)),  # 3 x W/4
            nn.Conv2d(c6, c6, (3, 1), bias=False), nn.BatchNorm2d(c6), nn.ReLU(inplace=True),  # 1 x W/4
        )
        self.dropout = nn.Dropout(dropout)
        self.rnn = nn.LSTM(c6, lstm_hidden, num_layers=lstm_layers, bidirectional=True,
                           dropout=dropout if lstm_layers > 1 else 0.0)
        self.head = nn.Linear(2 * lstm_hidden, num_classes)
        self._init()

    def _init(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LSTM):
                for name, p in m.named_parameters():
                    if "weight" in name:
                        nn.init.orthogonal_(p)
                    else:
                        nn.init.zeros_(p)
                        hidden = p.shape[0] // 4
                        p.data[hidden: 2 * hidden] = 1.0  # forget-gate bias

    def output_lengths(self, widths: torch.Tensor) -> torch.Tensor:
        s = self.width_stride
        return torch.div(widths + s - 1, s, rounding_mode="floor")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.cnn(x).squeeze(2)          # (N, C, T)
        f = self.dropout(f.permute(2, 0, 1))  # (T, N, C)
        f, _ = self.rnn(f)
        return self.head(self.dropout(f))     # (T, N, classes)
