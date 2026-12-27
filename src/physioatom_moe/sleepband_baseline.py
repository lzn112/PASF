from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class ConstantQFrontend(nn.Module):
    def __init__(
        self,
        *,
        num_filters: int = 30,
        filter_length: int = 101,
        sampling_rate: int = 100,
        minimum_frequency: float = 0.5,
        maximum_frequency: float = 50.0,
        initial_q: float = 6.0,
    ) -> None:
        super().__init__()
        frequencies = torch.linspace(
            math.log(minimum_frequency),
            math.log(maximum_frequency),
            num_filters,
        ).exp()
        self.frequency = nn.Parameter(frequencies)
        self.log_q = nn.Parameter(torch.log(torch.tensor(float(initial_q))))
        self.minimum_frequency = float(minimum_frequency)
        self.maximum_frequency = float(maximum_frequency)
        self.filter_length = int(filter_length)
        self.sampling_rate = int(sampling_rate)
        time = torch.arange(filter_length, dtype=torch.float32)
        time = (time - (filter_length - 1) / 2) / sampling_rate
        self.register_buffer("time", time)
        self.out_channels = int(num_filters)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        frequency = self.frequency.clamp(self.minimum_frequency, self.maximum_frequency)[:, None]
        sigma = self.log_q.exp() / (2.0 * math.pi * frequency)
        gaussian = torch.exp(-self.time[None].square() / (2.0 * sigma.square()))
        kernel = gaussian * torch.cos(2.0 * math.pi * frequency * self.time[None])
        kernel = kernel / kernel.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return F.conv1d(x, kernel[:, None], padding=self.filter_length // 2).abs()

    @torch.no_grad()
    def project_parameters_(self) -> None:
        """Keep learnable centre frequencies inside the differentiable region.

        The forward clamp remains as a numerical safety net, while the explicit
        post-step projection prevents optimizer updates from leaving parameters
        outside the interval where ``torch.clamp`` would give them zero gradient.
        """

        self.frequency.clamp_(self.minimum_frequency, self.maximum_frequency)


class SpectralIntegration1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, *, kernel_size: int, stride: int) -> None:
        super().__init__()
        self.filter = nn.Conv1d(
            in_channels,
            in_channels,
            kernel_size,
            stride=stride,
            padding=kernel_size // 2,
            groups=in_channels,
            bias=False,
        )
        self.mix = nn.Conv1d(in_channels, out_channels, 1, bias=False)
        hidden = max(out_channels // 4, 4)
        self.calibration = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(out_channels, hidden, 1),
            nn.ReLU(),
            nn.Conv1d(hidden, out_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.mix(self.filter(x))
        return x * self.calibration(x)


class OfficialSleepBand1EEG(nn.Module):
    """Single-EEG port of the official SleepBand student architecture."""

    model_name = "sleepband_official_1eeg"

    def __init__(
        self,
        *,
        num_classes: int = 5,
        input_samples: int = 3000,
        n_periods: int = 20,
        sampling_rate: int = 100,
        d_model: int = 512,
        num_filters: int = 30,
        frontend_kernel_size: int = 101,
        transformer_layers: int = 1,
        transformer_heads: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.input_samples = int(input_samples)
        self.n_periods = int(n_periods)
        self.frontend = ConstantQFrontend(
            num_filters=num_filters,
            filter_length=frontend_kernel_size,
            sampling_rate=sampling_rate,
        )
        channels = (64, 128, 256, d_model)
        blocks: list[nn.Module] = []
        current = num_filters
        for index, output in enumerate(channels):
            blocks.extend(
                [
                    SpectralIntegration1d(
                        current,
                        output,
                        kernel_size=49 if index == 0 else 9,
                        stride=6 if index == 0 else 1,
                    ),
                    nn.BatchNorm1d(output),
                    nn.GELU(),
                    nn.MaxPool1d(9, stride=2, padding=4),
                ]
            )
            if index == 0:
                blocks.append(nn.Dropout(dropout))
            current = output
        self.epoch_encoder = nn.Sequential(*blocks)
        self.epoch_pool = nn.AdaptiveAvgPool1d(1)
        self.position = nn.Parameter(torch.empty(1, n_periods, d_model).normal_(std=0.02))
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=transformer_heads,
            dim_feedforward=d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.sequence_encoder = nn.TransformerEncoder(layer, num_layers=transformer_layers)
        self.sequence_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.projection = nn.Linear(d_model, d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 4 or x.shape[2] != 1 or x.shape[-1] != self.input_samples:
            raise ValueError(f"Expected (B,P,1,{self.input_samples}), got {tuple(x.shape)}")
        if x.shape[1] != self.n_periods:
            raise ValueError(f"Expected {self.n_periods} periods, got {x.shape[1]}")
        batch, periods = x.shape[:2]
        if valid_mask is None:
            # SleepSequenceDataset pads incomplete final sequences with exact
            # zeros.  Inferring the mask keeps legacy inference/TTA call sites
            # safe, while training can pass the dataset mask explicitly.
            valid_mask = x.detach().abs().amax(dim=(2, 3)) > 0
        else:
            if valid_mask.shape != (batch, periods):
                raise ValueError(
                    f"Expected valid_mask shape {(batch, periods)}, got {tuple(valid_mask.shape)}"
                )
            valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)
        if not torch.all(valid_mask.any(dim=1)):
            raise ValueError("Each sequence must contain at least one valid epoch.")

        epochs = x.reshape(batch * periods, 1, self.input_samples)
        epochs = self.frontend(epochs)
        epochs = self.epoch_pool(self.epoch_encoder(epochs)).squeeze(-1)
        sequence = epochs.reshape(batch, periods, -1) + self.position
        sequence = self.sequence_norm(
            self.sequence_encoder(sequence, src_key_padding_mask=~valid_mask)
        )
        return self.classifier(self.projection(sequence))

    @torch.no_grad()
    def post_optimizer_step(self) -> None:
        self.frontend.project_parameters_()


__all__ = ["ConstantQFrontend", "OfficialSleepBand1EEG"]
