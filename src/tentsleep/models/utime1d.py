from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class UTimeConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, layers: int = 2) -> None:
        super().__init__()
        if layers < 1:
            raise ValueError("layers must be >= 1")

        padding = kernel_size // 2
        modules: list[nn.Module] = []
        current_in = in_channels
        for _ in range(layers):
            modules.extend(
                [
                    nn.Conv1d(current_in, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
                    nn.BatchNorm1d(out_channels),
                    nn.ReLU(inplace=True),
                ]
            )
            current_in = out_channels
        self.block = nn.Sequential(*modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UTimeDecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, kernel_size: int, layers: int = 2) -> None:
        super().__init__()
        self.up_project = nn.Sequential(
            nn.Conv1d(in_channels, skip_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(skip_channels),
            nn.ReLU(inplace=True),
        )
        self.fuse = UTimeConvBlock(
            in_channels=skip_channels * 2,
            out_channels=skip_channels,
            kernel_size=kernel_size,
            layers=layers,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-1], mode="nearest")
        x = self.up_project(x)
        x = torch.cat([x, skip], dim=1)
        return self.fuse(x)


class UTime1D(nn.Module):
    """U-Time-inspired 1D encoder-decoder classifier for epoch-level sleep staging."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        channels: tuple[int, ...] = (16, 32, 64, 128),
        kernel_sizes: tuple[int, ...] = (9, 9, 9, 9),
        dropout: float = 0.25,
        blocks_per_stage: int = 2,
    ) -> None:
        super().__init__()
        if len(channels) < 2:
            raise ValueError("UTime1D expects at least two channel stages.")
        if len(channels) != len(kernel_sizes):
            raise ValueError("channels and kernel_sizes must have the same length")

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        prev_channels = in_channels
        for out_channels, kernel_size in zip(channels[:-1], kernel_sizes[:-1]):
            self.encoders.append(
                UTimeConvBlock(
                    in_channels=prev_channels,
                    out_channels=out_channels,
                    kernel_size=kernel_size,
                    layers=blocks_per_stage,
                )
            )
            self.pools.append(nn.MaxPool1d(kernel_size=2, stride=2))
            prev_channels = out_channels

        self.bottleneck = UTimeConvBlock(
            in_channels=prev_channels,
            out_channels=channels[-1],
            kernel_size=kernel_sizes[-1],
            layers=blocks_per_stage,
        )

        decoder_specs = list(zip(reversed(channels[1:]), reversed(channels[:-1]), reversed(kernel_sizes[:-1])))
        self.decoders = nn.ModuleList(
            [
                UTimeDecoderBlock(
                    in_channels=decoder_in_channels,
                    skip_channels=skip_channels,
                    kernel_size=kernel_size,
                    layers=blocks_per_stage,
                )
                for decoder_in_channels, skip_channels, kernel_size in decoder_specs
            ]
        )

        self.head = nn.Sequential(
            nn.Conv1d(channels[0], channels[0], kernel_size=1, bias=False),
            nn.BatchNorm1d(channels[0]),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(channels[0], channels[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(channels[0], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"Expected input shape (B, C, T), got {x.shape}")

        skips: list[torch.Tensor] = []
        h = x
        for encoder, pool in zip(self.encoders, self.pools):
            h = encoder(h)
            skips.append(h)
            h = pool(h)

        h = self.bottleneck(h)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            h = decoder(h, skip)

        h = self.head(h)
        h = self.pool(h).squeeze(-1)
        return self.classifier(h)
