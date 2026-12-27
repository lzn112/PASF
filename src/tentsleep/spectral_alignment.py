from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


def _linear_interp(
    values: torch.Tensor,
    source_x: torch.Tensor,
    target_x: torch.Tensor,
) -> torch.Tensor:
    """Vectorized linear interpolation along the last axis."""
    source_x = source_x.to(device=values.device, dtype=values.dtype)
    target_x = target_x.to(device=values.device, dtype=values.dtype).clamp(source_x[0], source_x[-1])
    right = torch.searchsorted(source_x, target_x).clamp(1, source_x.numel() - 1)
    left = right - 1
    x0, x1 = source_x[left], source_x[right]
    fraction = (target_x - x0) / (x1 - x0).clamp_min(torch.finfo(values.dtype).eps)
    return values[..., left] + (values[..., right] - values[..., left]) * fraction


@dataclass(frozen=True)
class AlignmentDiagnostics:
    actual_psd_window_epochs: int
    actual_psd_window_seconds: float
    anchor_weights: tuple[float, ...]
    spectral_distances: tuple[float, ...]
    alpha: float
    gain_min_config: float
    gain_max_config: float
    gain_min_actual: float
    gain_max_actual: float

    def to_trace(self) -> dict[str, Any]:
        result = asdict(self)
        result["anchor_weights"] = json.dumps(result["anchor_weights"])
        result["spectral_distances"] = json.dumps(result["spectral_distances"])
        return result


def load_spectral_anchor(path: str | Path) -> dict[str, Any]:
    """Load and validate a source-only spectral-anchor artifact."""
    resolved = Path(path).resolve()
    with np.load(resolved, allow_pickle=False) as payload:
        keys = set(payload.files)
        if "frequency_hz" not in keys:
            raise ValueError(f"Anchor artifact has no frequency_hz: {resolved}")
        if "anchors_psd" in keys:
            anchors_psd = np.asarray(payload["anchors_psd"], dtype=np.float64)
        elif "anchors_log_psd" in keys:
            anchors_psd = np.exp(np.asarray(payload["anchors_log_psd"], dtype=np.float64))
        else:
            raise ValueError(f"Anchor artifact has no anchors_psd/anchors_log_psd: {resolved}")
        result = {
            key: np.asarray(payload[key]).copy()
            for key in payload.files
        }
    frequencies = np.asarray(result["frequency_hz"], dtype=np.float64)
    if frequencies.ndim != 1 or len(frequencies) < 2 or np.any(np.diff(frequencies) <= 0):
        raise ValueError("frequency_hz must be a strictly increasing one-dimensional array.")
    if anchors_psd.ndim != 2 or anchors_psd.shape[1] != frequencies.size:
        raise ValueError("anchors_psd must have shape (n_anchors, n_frequencies).")
    if anchors_psd.shape[0] < 1 or not np.all(np.isfinite(anchors_psd)) or np.any(anchors_psd <= 0):
        raise ValueError("anchors_psd must contain finite positive values.")
    result["frequency_hz"] = frequencies
    result["anchors_psd"] = anchors_psd
    result["path"] = str(resolved)
    return result


class SpectralAnchorAligner:
    """Stateful, label-free input alignment against soft source PSD anchors.

    Target statistics are estimated only from ``x`` and an optional validity
    mask. The model, its checkpoint and its phase response are untouched.
    """

    def __init__(
        self,
        frequency_hz: np.ndarray | torch.Tensor,
        anchors_psd: np.ndarray | torch.Tensor,
        *,
        sampling_rate: float,
        alpha: float = 0.25,
        gain_min: float = 0.7,
        gain_max: float = 1.4,
        gain_smoothing_bins: int = 9,
        distance_temperature: float = 1.0,
        target_psd_mode: str = "history",
        history_window_epochs: int = 128,
        ema_decay: float = 0.95,
        welch_nperseg: int | None = None,
        welch_overlap: float = 0.5,
        eps: float = 1e-8,
    ) -> None:
        # Runtime alignment follows the float32 EEG/model path.  In addition to
        # being sufficient for PSD ratios, this avoids optional CUDA NVRTC
        # complex128 kernels on systems that only ship the PyTorch runtime DLLs.
        self.frequency_hz = torch.as_tensor(frequency_hz, dtype=torch.float32).flatten()
        self.anchors_psd = torch.as_tensor(anchors_psd, dtype=torch.float32)
        if self.frequency_hz.ndim != 1 or self.frequency_hz.numel() < 2:
            raise ValueError("frequency_hz must contain at least two bins.")
        if self.anchors_psd.ndim != 2 or self.anchors_psd.shape[1] != self.frequency_hz.numel():
            raise ValueError("anchors_psd must have shape (n_anchors, n_frequencies).")
        if torch.any(self.anchors_psd <= 0) or not torch.isfinite(self.anchors_psd).all():
            raise ValueError("anchors_psd must be finite and positive.")
        if alpha < 0 or not 0 < gain_min <= gain_max:
            raise ValueError("alpha and gain bounds are invalid.")
        if distance_temperature <= 0 or history_window_epochs < 1:
            raise ValueError("distance_temperature and history_window_epochs must be positive.")
        if target_psd_mode not in {"history", "ema"}:
            raise ValueError("target_psd_mode must be history or ema.")
        if not 0 <= ema_decay < 1 or not 0 <= welch_overlap < 1 or eps <= 0:
            raise ValueError("EMA, Welch overlap or eps setting is invalid.")
        self.sampling_rate = float(sampling_rate)
        self.alpha = float(alpha)
        self.gain_min = float(gain_min)
        self.gain_max = float(gain_max)
        self.gain_smoothing_bins = max(1, int(gain_smoothing_bins))
        self.distance_temperature = float(distance_temperature)
        self.target_psd_mode = target_psd_mode
        self.history_window_epochs = int(history_window_epochs)
        self.ema_decay = float(ema_decay)
        self.welch_nperseg = None if welch_nperseg is None else int(welch_nperseg)
        self.welch_overlap = float(welch_overlap)
        self.eps = float(eps)
        self._history: deque[torch.Tensor] = deque(maxlen=self.history_window_epochs)
        self._ema_psd: torch.Tensor | None = None
        self._ema_epochs = 0
        self.last_gain: torch.Tensor | None = None
        self.last_diagnostics: AlignmentDiagnostics | None = None

    @classmethod
    def from_npz(cls, path: str | Path, **kwargs: Any) -> "SpectralAnchorAligner":
        artifact = load_spectral_anchor(path)
        config: dict[str, Any] = {}
        if "config_json" in artifact:
            raw = np.asarray(artifact["config_json"]).item()
            config = json.loads(str(raw))
        if kwargs.get("welch_nperseg") is None and config.get("welch_nperseg") is not None:
            kwargs["welch_nperseg"] = int(config["welch_nperseg"])
        return cls(artifact["frequency_hz"], artifact["anchors_psd"], **kwargs)

    @property
    def state_size(self) -> int:
        return len(self._history) if self.target_psd_mode == "history" else self._ema_epochs

    def reset(self) -> None:
        self._history.clear()
        self._ema_psd = None
        self._ema_epochs = 0
        self.last_gain = None
        self.last_diagnostics = None

    def _epoch_psds(self, x: torch.Tensor, valid_mask: torch.Tensor | None) -> torch.Tensor:
        if x.ndim == 4:
            batch, periods, channels, samples = x.shape
            epochs = x.reshape(batch * periods, channels, samples)
            valid = (
                torch.ones(batch * periods, dtype=torch.bool, device=x.device)
                if valid_mask is None
                else valid_mask.to(device=x.device, dtype=torch.bool).reshape(-1)
            )
        elif x.ndim == 3:
            batch, channels, samples = x.shape
            epochs = x
            valid = (
                torch.ones(batch, dtype=torch.bool, device=x.device)
                if valid_mask is None
                else valid_mask.to(device=x.device, dtype=torch.bool).reshape(-1)
            )
        else:
            raise ValueError(f"Expected x shape (B,C,T) or (B,P,C,T), got {tuple(x.shape)}")
        epochs = epochs[valid]
        if epochs.numel() == 0:
            raise ValueError("Cannot estimate target PSD from an empty valid window.")
        nperseg = min(samples, self.welch_nperseg or samples)
        noverlap = int(round(nperseg * self.welch_overlap))
        hop = max(1, nperseg - noverlap)
        flat = epochs.reshape(-1, samples).to(dtype=torch.float32)
        window = torch.hann_window(nperseg, periodic=True, dtype=flat.dtype, device=flat.device)
        segments = flat.unfold(-1, nperseg, hop)
        segments = segments - segments.mean(dim=-1, keepdim=True)
        spectra = torch.fft.rfft(segments * window, n=nperseg, dim=-1)
        scale = self.sampling_rate * window.square().sum().clamp_min(self.eps)
        # Avoid generic complex elementwise kernels here: some Windows PyTorch
        # CUDA wheels rely on an optional NVRTC builtins DLL for ``complex.abs``.
        # Squared magnitude is exactly real**2 + imag**2 and uses ordinary
        # precompiled real-valued kernels.
        psd = (spectra.real.square() + spectra.imag.square()) / scale
        if nperseg > 1:
            if nperseg % 2 == 0:
                psd[..., 1:-1] *= 2.0
            else:
                psd[..., 1:] *= 2.0
        psd = psd.mean(dim=-2).reshape(epochs.shape[0], channels, -1).mean(dim=1)
        welch_frequency = torch.fft.rfftfreq(nperseg, d=1.0 / self.sampling_rate, device=psd.device)
        anchor_frequency = self.frequency_hz.to(device=psd.device, dtype=psd.dtype)
        if psd.shape[-1] != self.frequency_hz.numel() or not torch.allclose(
            welch_frequency.to(anchor_frequency), anchor_frequency
        ):
            psd = _linear_interp(psd, welch_frequency, anchor_frequency)
        return psd.clamp_min(self.eps)

    def _update_target_state(self, observations: torch.Tensor) -> torch.Tensor:
        observations = observations.detach().cpu()
        if self.target_psd_mode == "history":
            for observation in observations:
                self._history.append(observation.clone())
            return torch.stack(tuple(self._history)).mean(dim=0)
        batch_mean = observations.mean(dim=0)
        if self._ema_psd is None:
            self._ema_psd = batch_mean.clone()
        else:
            self._ema_psd.mul_(self.ema_decay).add_(batch_mean, alpha=1.0 - self.ema_decay)
        self._ema_epochs += int(observations.shape[0])
        return self._ema_psd

    def _smooth_gain(self, gain: torch.Tensor) -> torch.Tensor:
        width = min(self.gain_smoothing_bins, int(gain.numel()))
        if width <= 1:
            return gain
        if width % 2 == 0:
            width -= 1
        if width <= 1:
            return gain
        padded = F.pad(gain.view(1, 1, -1), (width // 2, width // 2), mode="replicate")
        return F.avg_pool1d(padded, kernel_size=width, stride=1).view(-1)

    def align(
        self,
        x: torch.Tensor,
        *,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, AlignmentDiagnostics]:
        """Align ``x`` without accepting or inspecting target labels."""
        observations = self._epoch_psds(x.detach(), valid_mask)
        target_psd = self._update_target_state(observations)
        anchors = self.anchors_psd
        log_target = target_psd.clamp_min(self.eps).log()
        distances = (anchors.clamp_min(self.eps).log() - log_target.unsqueeze(0)).square().mean(dim=1)
        weights = torch.softmax(-distances / self.distance_temperature, dim=0)
        anchor_psd = torch.sum(weights.unsqueeze(1) * anchors, dim=0)
        gain = (anchor_psd / (target_psd + self.eps)).pow(self.alpha / 2.0)
        gain = self._smooth_gain(gain).clamp(self.gain_min, self.gain_max)
        self.last_gain = gain.clone()

        if self.alpha == 0.0:
            aligned = x.clone()
        else:
            input_frequency = torch.fft.rfftfreq(
                x.shape[-1], d=1.0 / self.sampling_rate, device=x.device
            )
            input_gain = _linear_interp(
                gain.to(device=x.device, dtype=x.dtype),
                self.frequency_hz,
                input_frequency,
            )
            spectrum = torch.fft.rfft(x, dim=-1)
            corrected_spectrum = torch.complex(
                spectrum.real * input_gain,
                spectrum.imag * input_gain,
            )
            aligned = torch.fft.irfft(corrected_spectrum, n=x.shape[-1], dim=-1)

        window_epochs = min(self.state_size, self.history_window_epochs) if self.target_psd_mode == "history" else self.state_size
        diagnostics = AlignmentDiagnostics(
            actual_psd_window_epochs=int(window_epochs),
            actual_psd_window_seconds=float(window_epochs * x.shape[-1] / self.sampling_rate),
            anchor_weights=tuple(float(value) for value in weights.tolist()),
            spectral_distances=tuple(float(value) for value in distances.tolist()),
            alpha=self.alpha,
            gain_min_config=self.gain_min,
            gain_max_config=self.gain_max,
            gain_min_actual=float(gain.min().item()),
            gain_max_actual=float(gain.max().item()),
        )
        self.last_diagnostics = diagnostics
        return aligned, diagnostics


def probability_diagnostics(
    raw_logits: torch.Tensor,
    aligned_logits: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Label-free logging fields comparing raw and aligned predictions."""
    raw = raw_logits.softmax(dim=-1).detach()
    aligned = aligned_logits.softmax(dim=-1).detach()
    if valid_mask is not None:
        valid = valid_mask.to(device=raw.device, dtype=torch.bool)
        raw = raw[valid]
        aligned = aligned[valid]
    else:
        raw = raw.reshape(-1, raw.shape[-1])
        aligned = aligned.reshape(-1, aligned.shape[-1])
    raw_entropy = -(raw * raw.clamp_min(1e-12).log()).sum(dim=-1).mean()
    aligned_entropy = -(aligned * aligned.clamp_min(1e-12).log()).sum(dim=-1).mean()
    raw_distribution = raw.mean(dim=0)
    aligned_distribution = aligned.mean(dim=0)
    disagreement = (raw.argmax(dim=-1) != aligned.argmax(dim=-1)).float().mean()
    return {
        "prediction_entropy_before_alignment": float(raw_entropy.item()),
        "prediction_entropy_after_alignment": float(aligned_entropy.item()),
        "class_distribution_before_alignment": json.dumps([float(v) for v in raw_distribution.tolist()]),
        "class_distribution_after_alignment": json.dumps([float(v) for v in aligned_distribution.tolist()]),
        "prediction_disagreement_rate": float(disagreement.item()),
    }


def fuse_prediction_logits(
    raw_logits: torch.Tensor,
    aligned_logits: torch.Tensor,
    *,
    aligned_weight: float,
) -> torch.Tensor:
    """Fuse branches in probability space and return stable log-probabilities."""
    if not 0.0 <= aligned_weight <= 1.0:
        raise ValueError("aligned_weight must be in [0, 1].")
    if aligned_weight == 1.0:
        return aligned_logits
    if aligned_weight == 0.0:
        return raw_logits
    probs = (1.0 - aligned_weight) * raw_logits.softmax(dim=-1) + aligned_weight * aligned_logits.softmax(dim=-1)
    return probs.clamp_min(1e-12).log()
