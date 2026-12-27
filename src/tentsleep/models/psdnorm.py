from __future__ import annotations

"""Power-spectral-density normalization for temporal feature maps.

This module is adapted from the authors' BSD-3-Clause reference implementation:
https://github.com/tgnassou/PSDNorm/blob/73b898a/temporal_norm/utils/_psdnorm.py

The implementation below keeps the paper's algorithm while making the running
barycenter initialization part of the state dict and avoiding global TorchDynamo
configuration changes during layer construction.
"""

import torch
from torch import nn
from torch.nn import functional as F


def welch_psd(
    signal: torch.Tensor,
    *,
    nperseg: int,
    noverlap: int | None = None,
    window: str | None = None,
    detrend: bool = False,
) -> torch.Tensor:
    """Estimate a one-sided PSD over the final axis with Welch averaging."""

    if signal.ndim < 1:
        raise ValueError("signal must have at least one dimension")
    if nperseg < 1:
        raise ValueError("nperseg must be >= 1")
    if signal.shape[-1] < nperseg:
        raise ValueError(
            f"signal length ({signal.shape[-1]}) must be >= nperseg ({nperseg})"
        )
    if noverlap is None:
        noverlap = nperseg // 2
    if not 0 <= noverlap < nperseg:
        raise ValueError("noverlap must satisfy 0 <= noverlap < nperseg")

    if window == "hamming":
        window_values = torch.hamming_window(
            nperseg,
            periodic=False,
            dtype=signal.dtype,
            device=signal.device,
        )
    elif window == "hann":
        window_values = torch.hann_window(
            nperseg,
            periodic=False,
            dtype=signal.dtype,
            device=signal.device,
        )
    elif window is None:
        window_values = torch.ones(nperseg, dtype=signal.dtype, device=signal.device)
    else:
        raise ValueError(f"Unsupported Welch window: {window}")

    step = nperseg - noverlap
    segments = signal.unfold(dimension=-1, size=nperseg, step=step)
    if detrend:
        segments = segments - segments.mean(dim=-1, keepdim=True)
    segments = segments * window_values

    spectrum = torch.view_as_real(torch.fft.rfft(segments, dim=-1))
    scaling = window_values.square().sum()
    # Avoid complex ``abs`` here: in some Windows CUDA builds that path is
    # JIT-compiled through NVRTC, while real-valued pointwise kernels are
    # available in the standard runtime. This also mirrors the reference code.
    periodogram = (spectrum[..., 0].square() + spectrum[..., 1].square()) / scaling
    if nperseg % 2:
        periodogram[..., 1:] *= 2
    elif nperseg > 1:
        periodogram[..., 1:-1] *= 2
    return periodogram.mean(dim=-2)


class PSDNorm(nn.Module):
    """Normalize temporal correlations by mapping PSDs to a running barycenter.

    Inputs and outputs have shape ``(batch, channels, time)``. During training,
    the running Bures-Wasserstein barycenter is updated from each batch. During
    evaluation it is fixed, so target examples are normalized without gradient
    updates or access to source data.
    """

    def __init__(
        self,
        filter_size: int,
        n_channels: int,
        *,
        momentum: float = 0.01,
        track_running_stats: bool = True,
        reg: float = 1e-5,
        bias_learnable: bool = False,
        target_learnable: bool = False,
        target_init: torch.Tensor | None = None,
        center: bool = True,
        detrend: bool = False,
        whitening: bool = False,
    ) -> None:
        super().__init__()
        if filter_size < 1 or filter_size % 2 == 0:
            raise ValueError("PSDNorm filter_size must be a positive odd integer")
        if n_channels < 1:
            raise ValueError("n_channels must be >= 1")
        if not 0.0 < momentum <= 1.0:
            raise ValueError("momentum must satisfy 0 < momentum <= 1")
        if reg <= 0.0:
            raise ValueError("reg must be > 0")
        if whitening and target_learnable:
            raise ValueError("whitening and target_learnable cannot both be enabled")

        self.filter_size = int(filter_size)
        self.n_channels = int(n_channels)
        self.momentum = float(momentum)
        self.track_running_stats = bool(track_running_stats)
        self.reg = float(reg)
        self.center = bool(center)
        self.detrend = bool(detrend)
        self.whitening = bool(whitening)

        n_freqs = self.filter_size // 2 + 1
        if bias_learnable:
            self.bias = nn.Parameter(torch.zeros(self.n_channels))
        else:
            self.register_parameter("bias", None)

        if target_learnable:
            initial = (
                torch.as_tensor(target_init).clone()
                if target_init is not None
                else torch.ones(self.n_channels, n_freqs)
            )
            self.target = nn.Parameter(initial.clamp_min(self.reg).log())
            self.register_buffer("barycenter", torch.empty(0), persistent=False)
            self.register_buffer("barycenter_initialized", torch.tensor(True))
        else:
            self.register_parameter("target", None)
            if target_init is not None:
                initial = torch.as_tensor(target_init).clone()
                initialized = True
            elif whitening:
                initial = torch.ones(self.n_channels, n_freqs)
                initialized = True
                self.track_running_stats = False
            else:
                initial = torch.ones(self.n_channels, n_freqs)
                initialized = False
            expected = (self.n_channels, n_freqs)
            if tuple(initial.shape) != expected:
                raise ValueError(
                    f"target_init must have shape {expected}, got {tuple(initial.shape)}"
                )
            self.register_buffer("barycenter", initial)
            self.register_buffer("barycenter_initialized", torch.tensor(initialized))

    def extra_repr(self) -> str:
        return (
            f"filter_size={self.filter_size}, n_channels={self.n_channels}, "
            f"momentum={self.momentum}, reg={self.reg}, "
            f"track_running_stats={self.track_running_stats}"
        )

    def promote_barycenter_to_target(self) -> nn.Parameter:
        """Expose the fixed source barycenter as a trainable log-PSD target.

        PSDNorm stores its running barycenter as a positive-valued buffer during
        ordinary training and inference.  Test-time entropy minimization needs a
        differentiable, positivity-preserving parameter instead.  This method
        initializes that parameter from the checkpoint barycenter without
        changing the barycenter buffer, which remains available as the source
        anchor and for drift diagnostics.
        """

        if self.target is not None:
            self.target.requires_grad_(True)
            return self.target
        if not bool(self.barycenter_initialized.item()):
            raise RuntimeError(
                "Cannot adapt an uninitialized PSDNorm barycenter. Load a trained "
                "checkpoint or run a training forward pass first."
            )
        log_target = self.barycenter.detach().clamp_min(self.reg).log().clone()
        self.target = nn.Parameter(log_target)
        return self.target

    @torch.no_grad()
    def _update_barycenter(self, batch_barycenter: torch.Tensor) -> None:
        if not bool(self.barycenter_initialized.item()):
            self.barycenter.copy_(batch_barycenter)
            self.barycenter_initialized.fill_(True)
            return
        old_root = self.barycenter.clamp_min(self.reg).sqrt()
        batch_root = batch_barycenter.clamp_min(self.reg).sqrt()
        updated = ((1.0 - self.momentum) * old_root + self.momentum * batch_root).square()
        self.barycenter.copy_(updated)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        squeeze_spatial = False
        if x.ndim == 4 and x.shape[2] == 1:
            x = x.squeeze(2)
            squeeze_spatial = True
        if x.ndim != 3:
            raise ValueError(f"PSDNorm expects (B, C, T), got {tuple(x.shape)}")
        if x.shape[1] != self.n_channels:
            raise ValueError(f"PSDNorm expected {self.n_channels} channels, got {x.shape[1]}")

        centered = x - x.mean(dim=-1, keepdim=True) if self.center else x
        psd = welch_psd(
            centered,
            nperseg=self.filter_size,
            window=None,
            detrend=self.detrend,
        ).add(self.reg)

        if self.training and self.track_running_stats and self.target is None:
            batch_barycenter = psd.sqrt().mean(dim=0).square()
            self._update_barycenter(batch_barycenter.detach())

        if self.target is not None:
            target = self.target.exp()
        else:
            if not bool(self.barycenter_initialized.item()):
                raise RuntimeError(
                    "PSDNorm running barycenter is uninitialized. Run at least one training "
                    "forward pass or load a trained checkpoint before evaluation."
                )
            target = self.barycenter

        frequency_filter = target.clamp_min(self.reg).sqrt() / psd.sqrt()
        impulse_filter = torch.fft.irfft(
            frequency_filter,
            n=self.filter_size,
            dim=-1,
        )
        impulse_filter = torch.fft.fftshift(impulse_filter, dim=-1).flip(dims=(-1,))

        batch, channels, time = centered.shape
        filters = impulse_filter.reshape(batch * channels, 1, self.filter_size)
        grouped_input = centered.reshape(1, batch * channels, time)
        output = F.conv1d(
            grouped_input,
            filters,
            padding="same",
            groups=batch * channels,
        ).reshape(batch, channels, time)
        if self.bias is not None:
            output = output + self.bias.view(1, -1, 1)
        if squeeze_spatial:
            output = output.unsqueeze(2)
        return output
