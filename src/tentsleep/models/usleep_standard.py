from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .psdnorm import PSDNorm


def _same_padding(kernel_size: int) -> int:
    return kernel_size // 2


class ConvBNAct1d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        activation: str,
        norm: nn.Module | None = None,
        norm_after_activation: bool = False,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=_same_padding(kernel_size),
            bias=False,
        )
        self.bn = norm if norm is not None else nn.BatchNorm1d(out_channels)
        self.activation = _build_activation(activation)
        self.norm_after_activation = bool(norm_after_activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        if self.norm_after_activation:
            return self.bn(self.activation(x))
        return self.activation(self.bn(x))


def _build_activation(name: str) -> nn.Module:
    key = str(name).lower()
    if key == "elu":
        return nn.ELU(inplace=True)
    if key == "relu":
        return nn.ReLU(inplace=True)
    if key == "gelu":
        return nn.GELU()
    if key == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")

def _pad_start_to_even_length(x: torch.Tensor) -> torch.Tensor:
    if x.shape[-1] % 2 == 0:
        return x
    return F.pad(x, (1, 0))


def _crop_to_match(x: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
    diff = x.shape[-1] - ref.shape[-1]
    if diff == 0:
        return x
    if diff < 0:
        pad = -diff
        left = pad // 2
        right = pad - left
        return F.pad(x, (left, right))
    start = diff // 2 + diff % 2
    end = start + ref.shape[-1]
    return x[..., start:end]


class USleepEncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        activation: str,
        norm: nn.Module | None = None,
        norm_after_activation: bool = False,
    ) -> None:
        super().__init__()
        self.conv = ConvBNAct1d(
            in_channels,
            out_channels,
            kernel_size,
            activation=activation,
            norm=norm,
            norm_after_activation=norm_after_activation,
        )
        self.pool = nn.MaxPool1d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        residual = self.conv(x)
        pooled = self.pool(_pad_start_to_even_length(residual))
        return pooled, residual


class USleepDecoderBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        kernel_size: int,
        *,
        activation: str,
    ) -> None:
        super().__init__()
        self.up_conv = ConvBNAct1d(
            in_channels,
            out_channels,
            2,
            activation=activation,
        )
        self.merge_conv = ConvBNAct1d(
            skip_channels + out_channels,
            out_channels,
            kernel_size,
            activation=activation,
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.up_conv(x)
        x = _crop_to_match(x, skip)
        x = torch.cat([skip, x], dim=1)
        return self.merge_conv(x)


class USleepStandard(nn.Module):
    """PyTorch translation of the standard dense U-Sleep sequence model."""

    def __init__(
        self,
        *,
        in_channels: int,
        num_classes: int,
        input_samples: int,
        n_periods: int,
        depth: int = 12,
        kernel_size: int = 9,
        init_filters: int = 5,
        complexity_factor: float = 2.0,
        transition_window: int = 1,
        activation: str = "elu",
        dense_classifier_activation: str = "tanh",
        norm: str = "batchnorm",
        psdnorm_filter_size: int = 5,
        psdnorm_num_layers: int = 3,
        psdnorm_momentum: float = 0.01,
        psdnorm_reg: float = 1e-5,
        psdnorm_bias_learnable: bool = False,
        psdnorm_target_learnable: bool = False,
        psdnorm_detrend: bool = False,
        psdnorm_whitening: bool = False,
    ) -> None:
        super().__init__()
        if n_periods < 1:
            raise ValueError("USleepStandard requires n_periods >= 1")
        if input_samples < 1:
            raise ValueError("input_samples must be >= 1")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.input_samples = int(input_samples)
        self.n_periods = int(n_periods)
        self.depth = int(depth)
        self.kernel_size = int(kernel_size)
        self.init_filters = int(init_filters)
        self.complexity_factor = float(complexity_factor)
        self.transition_window = int(transition_window)
        self.activation_name = activation
        self.norm_name = str(norm).lower()
        if self.norm_name not in {"batchnorm", "bn", "psdnorm", "psd"}:
            raise ValueError(f"Unsupported normalization type: {norm}")
        if self.norm_name in {"psdnorm", "psd"}:
            if psdnorm_num_layers < 1 or psdnorm_num_layers > self.depth:
                raise ValueError("psdnorm_num_layers must be between 1 and depth")

        cf = math.sqrt(self.complexity_factor)
        encoder_channels: list[int] = []
        filters = self.init_filters
        self.encoders = nn.ModuleList()
        prev_channels = self.in_channels
        for layer_idx in range(self.depth):
            out_channels = max(1, int(filters * cf))
            use_psdnorm = (
                self.norm_name in {"psdnorm", "psd"}
                and layer_idx < psdnorm_num_layers
            )
            norm_layer: nn.Module | None = None
            if use_psdnorm:
                norm_layer = PSDNorm(
                    filter_size=int(psdnorm_filter_size),
                    n_channels=out_channels,
                    momentum=float(psdnorm_momentum),
                    reg=float(psdnorm_reg),
                    bias_learnable=bool(psdnorm_bias_learnable),
                    target_learnable=bool(psdnorm_target_learnable),
                    detrend=bool(psdnorm_detrend),
                    whitening=bool(psdnorm_whitening),
                )
            self.encoders.append(
                USleepEncoderBlock(
                    prev_channels,
                    out_channels,
                    self.kernel_size,
                    activation=activation,
                    norm=norm_layer,
                    # The authors place PSDNorm after the non-linearity.
                    norm_after_activation=use_psdnorm,
                )
            )
            encoder_channels.append(out_channels)
            prev_channels = out_channels
            filters = max(1, int(filters * math.sqrt(2)))

        bottleneck_channels = max(1, int(filters * cf))
        self.bottom = ConvBNAct1d(
            prev_channels,
            bottleneck_channels,
            self.kernel_size,
            activation=activation,
        )

        self.decoders = nn.ModuleList()
        current_channels = bottleneck_channels
        decoder_filters = filters
        for skip_channels in reversed(encoder_channels):
            decoder_filters = max(1, int(math.ceil(decoder_filters / math.sqrt(2))))
            out_channels = max(1, int(decoder_filters * cf))
            self.decoders.append(
                USleepDecoderBlock(
                    in_channels=current_channels,
                    skip_channels=skip_channels,
                    out_channels=out_channels,
                    kernel_size=self.kernel_size,
                    activation=activation,
                )
            )
            current_channels = out_channels

        dense_channels = max(1, int(self.num_classes * cf))
        self.dense_classifier = nn.Sequential(
            nn.Conv1d(current_channels, dense_channels, kernel_size=1, bias=False),
            _build_activation(dense_classifier_activation),
        )
        self.sequence_conv_1 = nn.Conv1d(
            dense_channels,
            self.num_classes,
            kernel_size=self.transition_window,
            padding=_same_padding(self.transition_window),
            bias=True,
        )
        self.sequence_activation = _build_activation(activation)
        self.sequence_conv_2 = nn.Conv1d(
            self.num_classes,
            self.num_classes,
            kernel_size=self.transition_window,
            padding=_same_padding(self.transition_window),
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            x = x.unsqueeze(1)
        if x.ndim != 4:
            raise ValueError(f"Expected input shape (B, P, C, T) or (B, C, T), got {x.shape}")
        if x.shape[1] != self.n_periods:
            raise ValueError(f"Expected n_periods={self.n_periods}, got {x.shape[1]}")
        if x.shape[2] != self.in_channels:
            raise ValueError(f"Expected in_channels={self.in_channels}, got {x.shape[2]}")
        if x.shape[3] != self.input_samples:
            raise ValueError(f"Expected input_samples={self.input_samples}, got {x.shape[3]}")

        batch_size = x.shape[0]
        h = x.permute(0, 2, 1, 3).reshape(batch_size, self.in_channels, self.n_periods * self.input_samples)

        skips: list[torch.Tensor] = []
        for encoder in self.encoders:
            h, skip = encoder(h)
            skips.append(skip)

        h = self.bottom(h)

        for decoder, skip in zip(self.decoders, reversed(skips)):
            h = decoder(h, skip)

        h = self.dense_classifier(h)
        h = F.avg_pool1d(h, kernel_size=self.input_samples, stride=self.input_samples)
        h = self.sequence_activation(self.sequence_conv_1(h))
        logits = self.sequence_conv_2(h)
        return logits.transpose(1, 2).contiguous()
