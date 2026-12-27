"""Reconfigurable ConvNet architecture supporting physical structured channel pruning."""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn

DEFAULT_CFG: List[int | str] = [48, 48, "M", 96, 96, "M", 160, 160, "M"]


class CompactVGGNet(nn.Module):
    """Modular Conv-BN-ReLU CNN whose conv widths can be physically shrunk layer by layer."""

    def __init__(
        self,
        widths: Sequence[int] | None = None,
        pool_after: Sequence[int] = (1, 3, 5),
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        if widths is None:
            widths = [w for w in DEFAULT_CFG if isinstance(w, int)]
        self.widths = list(widths)
        self.pool_after = tuple(pool_after)
        self.num_classes = num_classes

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        in_c = 3
        for w in self.widths:
            self.convs.append(nn.Conv2d(in_c, w, kernel_size=3, padding=1, bias=False))
            self.bns.append(nn.BatchNorm2d(w))
            in_c = w
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(in_c, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i, (conv, bn) in enumerate(zip(self.convs, self.bns)):
            x = self.relu(bn(conv(x)))
            if i in self.pool_after:
                x = self.pool(x)
        x = self.avgpool(x).flatten(1)
        return self.fc(x)


def estimate_convnet_macs(model: CompactVGGNet, input_size: int = 32) -> int:
    """Count exact Conv2d + Linear multiply-accumulate operations (MACs)."""
    h = w = input_size
    macs = 0
    for i, conv in enumerate(model.convs):
        kh, kw = conv.kernel_size
        macs += h * w * conv.out_channels * conv.in_channels * kh * kw
        if i in model.pool_after:
            h //= 2
            w //= 2
    macs += model.fc.in_features * model.fc.out_features
    return int(macs)


def count_params(model: nn.Module) -> int:
    """Total trainable parameter count."""
    return int(sum(p.numel() for p in model.parameters()))
