from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
from torch import nn
from torch.nn import functional as F


STAGE_NAMES = ("W", "N1", "N2", "N3", "REM")
BRANCH_NAMES = ("spectral", "morphology")
GROUP_NAMES = ("slow", "delta", "theta", "alpha", "sigma", "beta", "dog1", "dog2")


@dataclass(frozen=True)
class AtomSpec:
    atom_id: str
    branch: Literal["spectral", "morphology"]
    group: str
    order: int
    frequency_min_hz: float | None = None
    frequency_max_hz: float | None = None
    duration_anchor_sec: float | None = None
    derivative_order: int | None = None


ATOM_SPECS: tuple[AtomSpec, ...] = (
    AtomSpec("slow_1", "spectral", "slow", 0, 0.50, 0.75),
    AtomSpec("slow_2", "spectral", "slow", 1, 0.75, 1.00),
    AtomSpec("delta_1", "spectral", "delta", 0, 1.00, 2.00),
    AtomSpec("delta_2", "spectral", "delta", 1, 2.00, 3.00),
    AtomSpec("delta_3", "spectral", "delta", 2, 3.00, 4.00),
    AtomSpec("theta_1", "spectral", "theta", 0, 4.00, 5.33),
    AtomSpec("theta_2", "spectral", "theta", 1, 5.33, 6.67),
    AtomSpec("theta_3", "spectral", "theta", 2, 6.67, 8.00),
    AtomSpec("alpha_1", "spectral", "alpha", 0, 8.00, 9.33),
    AtomSpec("alpha_2", "spectral", "alpha", 1, 9.33, 10.67),
    AtomSpec("alpha_3", "spectral", "alpha", 2, 10.67, 12.00),
    AtomSpec("sigma_1", "spectral", "sigma", 0, 11.00, 12.25),
    AtomSpec("sigma_2", "spectral", "sigma", 1, 12.25, 13.50),
    AtomSpec("sigma_3", "spectral", "sigma", 2, 13.50, 14.75),
    AtomSpec("sigma_4", "spectral", "sigma", 3, 14.75, 16.00),
    AtomSpec("beta_1", "spectral", "beta", 0, 16.00, 20.67),
    AtomSpec("beta_2", "spectral", "beta", 1, 20.67, 25.33),
    AtomSpec("beta_3", "spectral", "beta", 2, 25.33, 30.00),
    AtomSpec("dog1_025", "morphology", "dog1", 0, duration_anchor_sec=0.25, derivative_order=1),
    AtomSpec("dog1_050", "morphology", "dog1", 1, duration_anchor_sec=0.50, derivative_order=1),
    AtomSpec("dog1_100", "morphology", "dog1", 2, duration_anchor_sec=1.00, derivative_order=1),
    AtomSpec("dog1_200", "morphology", "dog1", 3, duration_anchor_sec=2.00, derivative_order=1),
    AtomSpec("dog2_025", "morphology", "dog2", 0, duration_anchor_sec=0.25, derivative_order=2),
    AtomSpec("dog2_050", "morphology", "dog2", 1, duration_anchor_sec=0.50, derivative_order=2),
    AtomSpec("dog2_100", "morphology", "dog2", 2, duration_anchor_sec=1.00, derivative_order=2),
    AtomSpec("dog2_200", "morphology", "dog2", 3, duration_anchor_sec=2.00, derivative_order=2),
)


def _normalize_kernel(kernel: torch.Tensor, eps: float) -> torch.Tensor:
    kernel = kernel - kernel.mean(dim=-1, keepdim=True)
    return kernel / kernel.square().sum(dim=-1, keepdim=True).sqrt().clamp_min(eps)


def _fft_correlate_same(x: torch.Tensor, kernels: torch.Tensor) -> torch.Tensor:
    """Match ``conv1d(x, kernels, padding=K//2)`` using linear FFT correlation."""
    if x.ndim != 3 or kernels.ndim != 2:
        raise ValueError("Expected x=(N,1,T) and kernels=(M,K).")
    if x.shape[1] != 1:
        raise ValueError("PhysioAtomBank currently supports one EEG channel.")
    kernel_size = kernels.shape[-1]
    if kernel_size % 2 != 1:
        raise ValueError("Kernel size must be odd.")
    full_length = x.shape[-1] + kernel_size - 1
    n_fft = 1 << (full_length - 1).bit_length()
    x_fft = torch.fft.rfft(x[:, 0], n=n_fft)
    # conv1d computes cross-correlation; linear convolution therefore uses a flipped kernel.
    kernel_fft = torch.fft.rfft(kernels.flip(-1), n=n_fft)
    full = torch.fft.irfft(x_fft[:, None] * kernel_fft[None], n=n_fft)
    start = kernel_size // 2
    return full[..., start : start + x.shape[-1]]


class PhysioAtomBank(nn.Module):
    """Generate constrained oscillatory and derivative-of-Gaussian atom responses."""

    num_spectral_atoms = 18
    num_morphology_atoms = 8
    num_atoms = 26

    def __init__(
        self,
        *,
        sampling_rate: int = 100,
        kernel_size: int = 801,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if kernel_size < 3 or kernel_size % 2 != 1:
            raise ValueError("kernel_size must be an odd integer >= 3")
        self.sampling_rate = int(sampling_rate)
        self.kernel_size = int(kernel_size)
        self.eps = float(eps)

        spectral_specs = ATOM_SPECS[: self.num_spectral_atoms]
        self.register_buffer(
            "frequency_min_hz",
            torch.tensor([spec.frequency_min_hz for spec in spectral_specs], dtype=torch.float32),
        )
        self.register_buffer(
            "frequency_max_hz",
            torch.tensor([spec.frequency_max_hz for spec in spectral_specs], dtype=torch.float32),
        )
        duration_bounds = []
        for spec in spectral_specs:
            if spec.group in {"slow", "delta"}:
                duration_bounds.append((0.25, 1.50))
            elif spec.group in {"theta", "alpha"}:
                duration_bounds.append((0.10, 0.75))
            else:
                duration_bounds.append((0.05, 0.50))
        self.register_buffer(
            "spectral_duration_min_sec",
            torch.tensor([item[0] for item in duration_bounds], dtype=torch.float32),
        )
        self.register_buffer(
            "spectral_duration_max_sec",
            torch.tensor([item[1] for item in duration_bounds], dtype=torch.float32),
        )
        morph_specs = ATOM_SPECS[self.num_spectral_atoms :]
        self.register_buffer(
            "morphology_duration_anchor_sec",
            torch.tensor([spec.duration_anchor_sec for spec in morph_specs], dtype=torch.float32),
        )
        self.register_buffer(
            "morphology_derivative_order",
            torch.tensor([spec.derivative_order for spec in morph_specs], dtype=torch.long),
        )

        # sigmoid(0) initializes every constrained parameter at the center of its interval.
        self.raw_frequency = nn.Parameter(torch.zeros(self.num_spectral_atoms))
        self.raw_spectral_duration = nn.Parameter(torch.zeros(self.num_spectral_atoms))
        self.raw_morphology_duration = nn.Parameter(torch.zeros(self.num_morphology_atoms))

    def center_frequencies(self) -> torch.Tensor:
        ratio = torch.sigmoid(self.raw_frequency)
        return self.frequency_min_hz + ratio * (self.frequency_max_hz - self.frequency_min_hz)

    def spectral_durations(self) -> torch.Tensor:
        ratio = torch.sigmoid(self.raw_spectral_duration)
        return self.spectral_duration_min_sec + ratio * (
            self.spectral_duration_max_sec - self.spectral_duration_min_sec
        )

    def morphology_durations(self) -> torch.Tensor:
        ratio = torch.sigmoid(self.raw_morphology_duration)
        return self.morphology_duration_anchor_sec * (0.75 + 0.50 * ratio)

    def atom_durations(self) -> torch.Tensor:
        return torch.cat((self.spectral_durations(), self.morphology_durations()))

    def build_kernels(self, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        half = self.kernel_size // 2
        time = torch.arange(-half, half + 1, device=device, dtype=dtype) / self.sampling_rate

        frequency = self.center_frequencies().to(device=device, dtype=dtype)[:, None]
        sigma = self.spectral_durations().to(device=device, dtype=dtype)[:, None]
        time_grid = time[None]
        envelope = torch.exp(-0.5 * (time_grid / sigma.clamp_min(self.eps)).square())
        phase = 2.0 * math.pi * frequency * time_grid
        cosine = _normalize_kernel(envelope * torch.cos(phase), self.eps)
        sine = _normalize_kernel(envelope * torch.sin(phase), self.eps)

        morph_duration = self.morphology_durations().to(device=device, dtype=dtype)
        morph_sigma = (morph_duration / 6.0).clamp_min(1.0 / self.sampling_rate)[:, None]
        scaled = time_grid / morph_sigma
        gaussian = torch.exp(-0.5 * scaled.square())
        dog1 = -(scaled / morph_sigma) * gaussian
        dog2 = ((scaled.square() - 1.0) / morph_sigma.square()) * gaussian
        orders = self.morphology_derivative_order.to(device=device)
        morphology = torch.where(orders[:, None] == 1, dog1, dog2)
        morphology = _normalize_kernel(morphology, self.eps)
        return torch.cat((cosine, sine, morphology), dim=0)

    def responses(
        self,
        x: torch.Tensor,
        *,
        kernels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        spectral, morphology, _, _ = self.responses_with_amplitude(x, kernels=kernels)
        return spectral, morphology

    def responses_with_amplitude(
        self,
        x: torch.Tensor,
        *,
        kernels: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return shape-normalized responses and amplitude-preserving responses.

        The input loader already performs record-level normalization.  We remove
        only the per-epoch mean before filtering, then retain the resulting raw
        response as a measure of an epoch's amplitude relative to its recording.
        Dividing that same response by the epoch standard deviation yields the
        scale-invariant trace used by the morphology tokenizer.  Both views are
        computed from a single FFT convolution.
        """
        if x.ndim != 3 or x.shape[1] != 1:
            raise ValueError(f"Expected single-channel epochs shaped (N,1,T), got {tuple(x.shape)}")
        mean = x.mean(dim=-1, keepdim=True)
        std = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(self.eps)
        centered = x - mean
        if kernels is None:
            kernels = self.build_kernels(dtype=x.dtype, device=x.device)
        raw_filtered = _fft_correlate_same(centered, kernels)
        filtered = raw_filtered / std
        cosine = filtered[:, : self.num_spectral_atoms]
        sine = filtered[:, self.num_spectral_atoms : 2 * self.num_spectral_atoms]
        spectral = torch.sqrt(cosine.square() + sine.square() + self.eps)
        morphology = filtered[:, 2 * self.num_spectral_atoms :]

        raw_cosine = raw_filtered[:, : self.num_spectral_atoms]
        raw_sine = raw_filtered[:, self.num_spectral_atoms : 2 * self.num_spectral_atoms]
        raw_spectral = torch.sqrt(raw_cosine.square() + raw_sine.square() + self.eps)
        raw_morphology = raw_filtered[:, 2 * self.num_spectral_atoms :]
        return spectral, morphology, raw_spectral, raw_morphology

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.responses(x)


class SharedAtomTokenizer(nn.Module):
    """Convert every atom trace into a common-scale token with shared parameters."""

    def __init__(
        self,
        *,
        expert_dim: int = 64,
        pooled_bins: int = 120,
        use_absolute_amplitude: bool = False,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if expert_dim < 12:
            raise ValueError("expert_dim must be >= 12")
        self.expert_dim = int(expert_dim)
        self.pooled_bins = int(pooled_bins)
        self.use_absolute_amplitude = bool(use_absolute_amplitude)
        self.eps = float(eps)
        branch_dim = max(4, expert_dim // 4)
        self.branches = nn.ModuleList(
            [
                nn.Conv1d(6, branch_dim, kernel_size=size, padding=size // 2, bias=False)
                for size in (3, 7, 15)
            ]
        )
        self.project = nn.Conv1d(3 * branch_dim, expert_dim, kernel_size=1, bias=False)
        self.activation = nn.GELU()
        self.attention = nn.Conv1d(expert_dim, 1, kernel_size=1)
        self.amplitude_projection = nn.Sequential(
            nn.Linear(4, max(8, expert_dim // 4)),
            nn.GELU(),
            nn.Linear(max(8, expert_dim // 4), expert_dim, bias=False),
        )
        self.raw_amplitude_strength = nn.Parameter(torch.tensor(-1.3862944))
        self.norm = nn.LayerNorm(expert_dim)

    def _standardize(self, trace: torch.Tensor) -> torch.Tensor:
        mean = trace.mean(dim=-1, keepdim=True)
        std = trace.std(dim=-1, keepdim=True, unbiased=False).clamp_min(self.eps)
        return (trace - mean) / std

    def amplitude_features(
        self,
        raw_spectral: torch.Tensor,
        raw_morphology: torch.Tensor,
    ) -> torch.Tensor:
        """Four auditable, amplitude-preserving statistics per physiological atom."""
        primary = torch.cat((raw_spectral, raw_morphology), dim=1)
        absolute = primary.abs()
        log_rms = 0.5 * torch.log(primary.square().mean(dim=-1).clamp_min(self.eps))
        log_abs_mean = torch.log(absolute.mean(dim=-1).clamp_min(self.eps))
        log_abs_max = torch.log(absolute.amax(dim=-1).clamp_min(self.eps))
        response_range = primary.amax(dim=-1) - primary.amin(dim=-1)
        log_peak_to_peak = torch.log(response_range.clamp_min(self.eps))
        return torch.stack((log_rms, log_abs_mean, log_abs_max, log_peak_to_peak), dim=-1).clamp(-12.0, 12.0)

    def forward(
        self,
        spectral: torch.Tensor,
        morphology: torch.Tensor,
        *,
        amplitude_features: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if spectral.ndim != 3 or morphology.ndim != 3:
            raise ValueError("Expected spectral=(N,18,T) and morphology=(N,8,T).")
        spectral_primary = torch.log1p(spectral.clamp_min(0.0))
        morphology_primary = morphology
        primary = torch.cat((spectral_primary, morphology_primary), dim=1)
        standardized = self._standardize(primary)
        absolute = standardized.abs()

        avg = F.adaptive_avg_pool1d(standardized, self.pooled_bins)
        maximum = F.adaptive_max_pool1d(standardized, self.pooled_bins)
        minimum = -F.adaptive_max_pool1d(-standardized, self.pooled_bins)
        absolute_avg = F.adaptive_avg_pool1d(absolute, self.pooled_bins)
        absolute_max = F.adaptive_max_pool1d(absolute, self.pooled_bins)

        spectral_energy = torch.log(spectral.square().mean(dim=-1).clamp_min(self.eps))
        spectral_relative = spectral_energy - torch.logsumexp(spectral_energy, dim=1, keepdim=True)
        morphology_energy = torch.log(morphology.square().mean(dim=-1).clamp_min(self.eps))
        morphology_relative = morphology_energy - torch.logsumexp(morphology_energy, dim=1, keepdim=True)
        relative_energy = torch.cat((spectral_relative, morphology_relative), dim=1)
        relative_energy = relative_energy.unsqueeze(-1).expand(-1, -1, self.pooled_bins)

        features = torch.stack(
            (avg, maximum, minimum, absolute_avg, absolute_max, relative_energy),
            dim=2,
        )
        batch_size, num_atoms, num_features, bins = features.shape
        features = features.reshape(batch_size * num_atoms, num_features, bins)
        multiscale = torch.cat([self.activation(branch(features)) for branch in self.branches], dim=1)
        encoded = self.activation(self.project(multiscale))
        attention = torch.softmax(self.attention(encoded), dim=-1)
        token = (encoded * attention).sum(dim=-1)
        token = token.reshape(batch_size, num_atoms, self.expert_dim)
        if self.use_absolute_amplitude:
            if amplitude_features is None:
                raise ValueError("Amplitude features are required when use_absolute_amplitude=True.")
            if amplitude_features.shape != (batch_size, num_atoms, 4):
                raise ValueError(
                    "Expected amplitude_features=(N,num_atoms,4), got "
                    f"{tuple(amplitude_features.shape)}"
                )
            amplitude_strength = torch.sigmoid(self.raw_amplitude_strength)
            token = token + amplitude_strength * self.amplitude_projection(amplitude_features)
        token = self.norm(token)
        token = F.normalize(token, dim=-1, eps=self.eps)
        return token


__all__ = [
    "ATOM_SPECS",
    "BRANCH_NAMES",
    "GROUP_NAMES",
    "STAGE_NAMES",
    "AtomSpec",
    "PhysioAtomBank",
    "SharedAtomTokenizer",
    "_fft_correlate_same",
]
