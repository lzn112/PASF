from __future__ import annotations

"""Input-level Convolutional Monge Mapping Normalization (CMMN).

The implementation follows Gnassounou, Flamary, and Gramfort (NeurIPS 2023)
and the authors' reference implementation.  Epochs from one recording/domain
are concatenated before Welch PSD estimation and convolution, and source
domains receive equal mass in the Bures-Wasserstein barycenter.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from scipy import fft as scipy_fft
from scipy import signal as scipy_signal

from tentsleep.data.npz import PROJECT_ROOT, load_npz_with_retry, prepare_record_signal


@dataclass(frozen=True)
class CMMNSourceDomain:
    """One source domain represented by an ordered epoch array."""

    key: str
    signal: np.ndarray


@dataclass(frozen=True)
class CMMNArtifact:
    """Source-only state required to map new recordings with CMMN."""

    barycenter_psd: np.ndarray
    frequency_hz: np.ndarray
    filter_size: int
    sampling_rate: float
    reg: float
    source_domain_keys: tuple[str, ...]
    metadata: dict[str, Any]

    @property
    def n_channels(self) -> int:
        return int(self.barycenter_psd.shape[0])

    def validate(self) -> None:
        barycenter = np.asarray(self.barycenter_psd)
        frequency = np.asarray(self.frequency_hz)
        expected_freqs = int(self.filter_size) // 2 + 1
        if int(self.filter_size) < 2:
            raise ValueError("CMMN filter_size must be at least 2")
        if not np.isfinite(self.sampling_rate) or self.sampling_rate <= 0:
            raise ValueError("CMMN sampling_rate must be finite and positive")
        if not np.isfinite(self.reg) or self.reg <= 0:
            raise ValueError("CMMN reg must be finite and positive")
        if barycenter.ndim != 2 or barycenter.shape[1] != expected_freqs:
            raise ValueError(
                "barycenter_psd must have shape (channels, filter_size // 2 + 1)"
            )
        if frequency.shape != (expected_freqs,):
            raise ValueError("frequency_hz has the wrong shape")
        if not np.all(np.isfinite(barycenter)) or np.any(barycenter <= 0):
            raise ValueError("barycenter_psd must be finite and strictly positive")
        if not np.all(np.isfinite(frequency)) or np.any(np.diff(frequency) <= 0):
            raise ValueError("frequency_hz must be finite and strictly increasing")
        if not self.source_domain_keys:
            raise ValueError("CMMN artifact must contain at least one source domain")

    def save(self, path: str | Path) -> Path:
        self.validate()
        output = Path(path).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output,
            barycenter_psd=np.asarray(self.barycenter_psd, dtype=np.float64),
            frequency_hz=np.asarray(self.frequency_hz, dtype=np.float64),
            filter_size=np.asarray(int(self.filter_size), dtype=np.int64),
            sampling_rate=np.asarray(float(self.sampling_rate), dtype=np.float64),
            reg=np.asarray(float(self.reg), dtype=np.float64),
            source_domain_keys_json=np.asarray(
                json.dumps(list(self.source_domain_keys), ensure_ascii=False)
            ),
            metadata_json=np.asarray(json.dumps(self.metadata, ensure_ascii=False)),
        )
        return output

    @classmethod
    def load(cls, path: str | Path) -> "CMMNArtifact":
        resolved = Path(path).resolve()
        with np.load(resolved, allow_pickle=False) as payload:
            artifact = cls(
                barycenter_psd=np.asarray(payload["barycenter_psd"], dtype=np.float64),
                frequency_hz=np.asarray(payload["frequency_hz"], dtype=np.float64),
                filter_size=int(np.asarray(payload["filter_size"]).item()),
                sampling_rate=float(np.asarray(payload["sampling_rate"]).item()),
                reg=float(np.asarray(payload["reg"]).item()),
                source_domain_keys=tuple(
                    str(value)
                    for value in json.loads(
                        str(np.asarray(payload["source_domain_keys_json"]).item())
                    )
                ),
                metadata=json.loads(str(np.asarray(payload["metadata_json"]).item())),
            )
        artifact.validate()
        return artifact


def canonicalize_record_signal(
    signal: np.ndarray,
    *,
    n_channels: int,
    input_samples: int,
) -> np.ndarray:
    """Return the exact ``(epochs, channels, samples)`` view seen by the model."""

    values = np.asarray(signal, dtype=np.float32)
    if values.ndim == 2:
        values = values[:, None, :]
    if values.ndim != 3:
        raise ValueError(
            f"Expected record signal shape (E,T) or (E,C,T), got {values.shape}"
        )
    if n_channels < 1 or input_samples < 2:
        raise ValueError("n_channels and input_samples must be positive")
    values = values[:, : int(n_channels), : int(input_samples)]
    if values.shape[1] < int(n_channels):
        values = np.pad(values, ((0, 0), (0, int(n_channels) - values.shape[1]), (0, 0)))
    if values.shape[2] < int(input_samples):
        values = np.pad(values, ((0, 0), (0, 0), (0, int(input_samples) - values.shape[2])))
    return values.astype(np.float32, copy=False)


def concatenate_record_epochs(signal: np.ndarray) -> np.ndarray:
    """Concatenate ordered epochs to ``(channels, continuous_time)``."""

    values = np.asarray(signal)
    if values.ndim == 2:
        values = values[:, None, :]
    if values.ndim != 3 or values.shape[0] < 1:
        raise ValueError("CMMN requires a non-empty (epochs, channels, samples) array")
    return np.transpose(values, (1, 0, 2)).reshape(values.shape[1], -1)


def estimate_cmmn_psd(
    signal: np.ndarray,
    *,
    filter_size: int,
    sampling_rate: float,
    reg: float = 1e-12,
) -> np.ndarray:
    """Estimate a domain PSD exactly as in the official CMMN implementation."""

    continuous = concatenate_record_epochs(signal).astype(np.float64, copy=False)
    if filter_size < 2 or continuous.shape[-1] < filter_size:
        raise ValueError(
            f"CMMN filter_size={filter_size} exceeds available continuous samples="
            f"{continuous.shape[-1]}"
        )
    _, psd = scipy_signal.welch(
        continuous,
        fs=float(sampling_rate),
        nperseg=int(filter_size),
        axis=-1,
    )
    return np.maximum(np.asarray(psd, dtype=np.float64), float(reg))


def wasserstein_psd_barycenter(
    psds: np.ndarray,
    *,
    weights: np.ndarray | None = None,
    reg: float = 1e-12,
) -> np.ndarray:
    """Closed-form Bures-Wasserstein barycenter for stationary Gaussian PSDs."""

    values = np.asarray(psds, dtype=np.float64)
    if values.ndim != 3 or values.shape[0] < 1:
        raise ValueError("psds must have shape (domains, channels, frequencies)")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("psds must be finite and non-negative")
    if weights is None:
        domain_weights = np.full(values.shape[0], 1.0 / values.shape[0], dtype=np.float64)
    else:
        domain_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        if domain_weights.shape != (values.shape[0],):
            raise ValueError("weights must contain one value per domain")
        if not np.all(np.isfinite(domain_weights)) or np.any(domain_weights < 0):
            raise ValueError("weights must be finite and non-negative")
        total = float(domain_weights.sum())
        if total <= 0:
            raise ValueError("weights must have positive total mass")
        domain_weights = domain_weights / total
    root_mean = np.sum(
        domain_weights[:, None, None] * np.sqrt(np.maximum(values, float(reg))),
        axis=0,
    )
    return np.maximum(np.square(root_mean), float(reg))


def fit_cmmn_artifact(
    domains: Iterable[CMMNSourceDomain],
    *,
    filter_size: int = 128,
    sampling_rate: float = 100.0,
    reg: float = 1e-12,
    metadata: dict[str, Any] | None = None,
) -> CMMNArtifact:
    """Fit an equal-domain source barycenter."""

    source_domains = list(domains)
    if not source_domains:
        raise ValueError("At least one source domain is required to fit CMMN")
    psds = np.stack(
        [
            estimate_cmmn_psd(
                item.signal,
                filter_size=filter_size,
                sampling_rate=sampling_rate,
                reg=reg,
            )
            for item in source_domains
        ],
        axis=0,
    )
    barycenter = wasserstein_psd_barycenter(psds, reg=reg)
    artifact = CMMNArtifact(
        barycenter_psd=barycenter,
        frequency_hz=np.fft.rfftfreq(int(filter_size), d=1.0 / float(sampling_rate)),
        filter_size=int(filter_size),
        sampling_rate=float(sampling_rate),
        reg=float(reg),
        source_domain_keys=tuple(str(item.key) for item in source_domains),
        metadata={
            "algorithm": "convolutional_monge_mapping_normalization",
            "paper": "Gnassounou et al., NeurIPS 2023",
            "source_weighting": "equal_domain",
            "domain_unit": "recording",
            "official_implementation_compatible": True,
            **(metadata or {}),
        },
    )
    artifact.validate()
    return artifact


def _resolve_manifest_record_path(manifest_path: Path, raw_path: str | Path) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate.resolve()
    candidates = [
        (manifest_path.parent / candidate).resolve(),
        (PROJECT_ROOT / candidate).resolve(),
    ]
    return next((item for item in candidates if item.exists()), candidates[0])


def fit_cmmn_artifact_from_manifests(
    manifest_paths: Iterable[str | Path],
    *,
    signal_key: str,
    n_channels: int,
    input_samples: int,
    signal_scales: dict[str, float] | None,
    normalize_mode: str,
    filter_size: int = 128,
    sampling_rate: float = 100.0,
    reg: float = 1e-12,
    progress: Callable[[int, int, str], None] | None = None,
) -> CMMNArtifact:
    """Fit CMMN from source-train manifests while retaining only small PSDs.

    Labels are never loaded. Each manifest row/recording has equal mass in the
    source barycenter, matching the paper's equal-domain estimator.
    """

    resolved_manifests = [Path(path).resolve() for path in manifest_paths]
    rows: list[tuple[Path, Any]] = []
    for manifest_path in resolved_manifests:
        frame = pd.read_csv(manifest_path)
        if "path" not in frame.columns:
            raise ValueError(f"Manifest {manifest_path} is missing required column 'path'")
        rows.extend((manifest_path, row) for row in frame.itertuples(index=False))
    if not rows:
        raise ValueError("Source-train manifests contain no CMMN domains")

    psds: list[np.ndarray] = []
    keys: list[str] = []
    seen_keys: dict[str, int] = {}
    for index, (manifest_path, row) in enumerate(rows, start=1):
        record_path = _resolve_manifest_record_path(manifest_path, getattr(row, "path"))
        domain = str(getattr(row, "domain", getattr(row, "dataset", "unknown")))
        subject_id = str(getattr(row, "subject_id", "unknown"))
        recording_id = str(
            getattr(row, "recording_id", getattr(row, "subject_id", record_path.stem))
        )
        base_key = f"{domain}/{subject_id}/{recording_id}"
        occurrence = seen_keys.get(base_key, 0)
        seen_keys[base_key] = occurrence + 1
        key = base_key if occurrence == 0 else f"{base_key}#{occurrence + 1}"
        with load_npz_with_retry(record_path, allow_pickle=False) as payload:
            raw_signal = payload[signal_key]
        prepared = prepare_record_signal(
            raw_signal,
            domain=domain,
            signal_scales=signal_scales,
            normalize_mode=normalize_mode,
        )
        canonical = canonicalize_record_signal(
            prepared,
            n_channels=n_channels,
            input_samples=input_samples,
        )
        psds.append(
            estimate_cmmn_psd(
                canonical,
                filter_size=filter_size,
                sampling_rate=sampling_rate,
                reg=reg,
            )
        )
        keys.append(key)
        if progress is not None:
            progress(index, len(rows), key)

    barycenter = wasserstein_psd_barycenter(np.stack(psds, axis=0), reg=reg)
    artifact = CMMNArtifact(
        barycenter_psd=barycenter,
        frequency_hz=np.fft.rfftfreq(int(filter_size), d=1.0 / float(sampling_rate)),
        filter_size=int(filter_size),
        sampling_rate=float(sampling_rate),
        reg=float(reg),
        source_domain_keys=tuple(keys),
        metadata={
            "algorithm": "convolutional_monge_mapping_normalization",
            "paper": "Gnassounou et al., NeurIPS 2023",
            "source_weighting": "equal_domain",
            "domain_unit": "recording",
            "official_implementation_compatible": True,
            "source_train_manifests": [str(path) for path in resolved_manifests],
            "n_source_domains": len(keys),
            "n_channels": int(n_channels),
            "input_samples": int(input_samples),
            "signal_key": str(signal_key),
            "signal_scales": dict(signal_scales or {}),
            "normalize_mode": str(normalize_mode),
        },
    )
    artifact.validate()
    return artifact


def compute_cmmn_filter(
    signal: np.ndarray,
    artifact: CMMNArtifact,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return time-domain filters, frequency gains, and the input domain PSD."""

    artifact.validate()
    psd = estimate_cmmn_psd(
        signal,
        filter_size=artifact.filter_size,
        sampling_rate=artifact.sampling_rate,
        reg=artifact.reg,
    )
    if psd.shape != artifact.barycenter_psd.shape:
        raise ValueError(
            f"Signal PSD shape {psd.shape} does not match artifact "
            f"{artifact.barycenter_psd.shape}"
        )
    gain = np.sqrt(np.maximum(artifact.barycenter_psd, artifact.reg)) / np.sqrt(
        np.maximum(psd, artifact.reg)
    )
    impulse = scipy_fft.irfft(gain, n=artifact.filter_size, axis=-1)
    impulse = np.fft.fftshift(impulse, axes=-1)
    return impulse, gain, psd


def apply_cmmn(signal: np.ndarray, artifact: CMMNArtifact) -> np.ndarray:
    """Map one complete recording/domain to the source PSD barycenter."""

    original = np.asarray(signal)
    squeeze_channel = original.ndim == 2
    values = original[:, None, :] if squeeze_channel else original
    if values.ndim != 3:
        raise ValueError("signal must have shape (epochs, samples) or (epochs, channels, samples)")
    continuous = concatenate_record_epochs(values).astype(np.float64, copy=False)
    impulse, _gain, _psd = compute_cmmn_filter(values, artifact)
    corrected_continuous = np.stack(
        [
            np.convolve(continuous[channel], impulse[channel], mode="same")
            for channel in range(continuous.shape[0])
        ],
        axis=0,
    )
    epochs, channels, samples = values.shape
    corrected = corrected_continuous.reshape(channels, epochs, samples).transpose(1, 0, 2)
    corrected = corrected.astype(np.float32, copy=False)
    return corrected[:, 0] if squeeze_channel else corrected


class CMMNRecordTransform:
    """Dataset transform that applies a fixed source CMMN artifact per recording."""

    def __init__(self, artifact: CMMNArtifact, *, n_channels: int, input_samples: int) -> None:
        artifact.validate()
        if artifact.n_channels != int(n_channels):
            raise ValueError(
                f"CMMN artifact has {artifact.n_channels} channels, expected {n_channels}"
            )
        self.artifact = artifact
        self.n_channels = int(n_channels)
        self.input_samples = int(input_samples)

    def __call__(
        self,
        signal: np.ndarray,
        *,
        domain: str,
        subject_id: str,
        recording_id: str,
    ) -> np.ndarray:
        del domain, subject_id, recording_id
        canonical = canonicalize_record_signal(
            signal,
            n_channels=self.n_channels,
            input_samples=self.input_samples,
        )
        return apply_cmmn(canonical, self.artifact)
