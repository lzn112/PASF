from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SimpleSleepCNN(nn.Module):
    """Compact sleep staging CNN with BatchNorm for Tent adaptation."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        channels: tuple[int, ...] = (32, 64, 128),
        kernel_sizes: tuple[int, ...] = (9, 7, 5),
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        if len(channels) != len(kernel_sizes):
            raise ValueError("channels and kernel_sizes must have the same length")

        blocks: list[nn.Module] = []
        prev = in_channels
        for out_channels, kernel_size in zip(channels, kernel_sizes):
            blocks.append(ConvBlock(prev, out_channels, kernel_size))
            prev = out_channels

        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(prev, prev),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(prev, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape (B, C, T), got {x.shape}")
        h = self.features(x)
        h = self.pool(h).squeeze(-1)
        return self.classifier(h)

