from __future__ import annotations

"""Utilities for controlled, ground-truth spectral acquisition corruption.

The public convention in this module is power dB.  If ``response_db`` is the
requested log-PSD shift, the corresponding Fourier-amplitude multiplier is
``10 ** (response_db / 20)``.
"""

import hashlib
from typing import Any

import numpy as np


CORRUPTION_FAMILIES: tuple[str, ...] = (
    "spectral_tilt",
    "low_frequency_boost",
    "high_frequency_attenuation",
    "random_smooth_spline",
)


def _normalize_max_abs(values: np.ndarray) -> np.ndarray:
    curve = np.asarray(values, dtype=np.float64).reshape(-1)
    if curve.size < 4 or not np.all(np.isfinite(curve)):
        raise ValueError("corruption curve must contain at least four finite values")
    scale = float(np.max(np.abs(curve)))
    if scale <= np.finfo(np.float64).eps:
        raise ValueError("corruption curve has zero amplitude")
    return curve / scale


def stable_seed(seed: int, *parts: object) -> int:
    payload = "|".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], byteorder="little")


def corruption_response_db(
    frequency_hz: np.ndarray,
    family: str,
    amplitude_db: float,
    *,
    seed: int = 42,
    smooth_basis: np.ndarray | None = None,
) -> np.ndarray:
    """Construct a smooth response with ``max(abs(response)) == amplitude_db``.

    The three canonical responses are deterministic.  The random-spline
    response is deterministic for a given seed and uses the supplied PASF
    spline basis, so it remains inside the estimator's modeled smooth family.
    """

    frequency = np.asarray(frequency_hz, dtype=np.float64).reshape(-1)
    if frequency.size < 4 or np.any(np.diff(frequency) <= 0):
        raise ValueError("frequency_hz must be a strictly increasing vector")
    if not np.isfinite(amplitude_db) or amplitude_db <= 0.0:
        raise ValueError("amplitude_db must be finite and positive")
    name = str(family).strip().lower()
    if name not in CORRUPTION_FAMILIES:
        raise ValueError(f"unknown corruption family: {family}")

    unit_frequency = (frequency - frequency[0]) / (frequency[-1] - frequency[0])
    if name == "spectral_tilt":
        base = 2.0 * unit_frequency - 1.0
    elif name == "low_frequency_boost":
        # Smooth low shelf: approximately +A below 4 Hz and 0 dB above 12 Hz.
        base = 1.0 / (1.0 + np.exp((frequency - 5.0) / 1.5))
    elif name == "high_frequency_attenuation":
        # Smooth high shelf: approximately 0 dB below 10 Hz and -A above 25 Hz.
        base = -1.0 / (1.0 + np.exp(-(frequency - 18.0) / 3.0))
    else:
        if smooth_basis is None:
            raise ValueError("random_smooth_spline requires smooth_basis")
        basis = np.asarray(smooth_basis, dtype=np.float64)
        if basis.ndim != 2 or basis.shape[0] != frequency.size:
            raise ValueError("smooth_basis has the wrong shape")
        rng = np.random.default_rng(int(seed))
        coefficients = rng.normal(size=basis.shape[1])
        # Remove the constant component so the random profile tests shape, not
        # only a global gain.  Canonical shelves retain their natural offsets.
        base = basis @ coefficients
        base = base - float(np.mean(base))

    return float(amplitude_db) * _normalize_max_abs(base)


def apply_power_response(
    signal: np.ndarray,
    *,
    sampling_rate: float,
    frequency_hz: np.ndarray,
    response_db: np.ndarray,
) -> np.ndarray:
    """Apply a log-power response while preserving phase.

    This uses the same FFT convention as PASF's inverse correction.  Values
    outside the modeled frequency band inherit the nearest smooth boundary.
    """

    values = np.asarray(signal, dtype=np.float32)
    squeeze_channel = values.ndim == 2
    if squeeze_channel:
        values = values[:, None, :]
    if values.ndim != 3 or values.shape[0] < 1:
        raise ValueError("signal must have shape (epochs,samples) or (epochs,channels,samples)")
    if not np.isfinite(sampling_rate) or sampling_rate <= 0.0:
        raise ValueError("sampling_rate must be finite and positive")
    source_frequency = np.asarray(frequency_hz, dtype=np.float64).reshape(-1)
    curve_db = np.asarray(response_db, dtype=np.float64).reshape(-1)
    if source_frequency.shape != curve_db.shape:
        raise ValueError("frequency_hz and response_db must have identical shapes")
    if np.any(np.diff(source_frequency) <= 0) or not np.all(np.isfinite(curve_db)):
        raise ValueError("invalid corruption frequency response")

    fft_frequency = np.fft.rfftfreq(values.shape[-1], d=1.0 / float(sampling_rate))
    interpolated_db = np.interp(fft_frequency, source_frequency, curve_db)
    amplitude_gain = np.power(10.0, interpolated_db / 20.0)
    spectrum = np.fft.rfft(values.astype(np.float64), axis=-1)
    corrupted = np.fft.irfft(
        spectrum * amplitude_gain.reshape(1, 1, -1),
        n=values.shape[-1],
        axis=-1,
    ).astype(np.float32)
    return corrupted[:, 0] if squeeze_channel else corrupted


def cosine_similarity(first: np.ndarray, second: np.ndarray) -> float:
    x = np.asarray(first, dtype=np.float64).reshape(-1)
    y = np.asarray(second, dtype=np.float64).reshape(-1)
    denominator = float(np.linalg.norm(x) * np.linalg.norm(y))
    if denominator <= np.finfo(np.float64).eps:
        return float("nan")
    return float(np.dot(x, y) / denominator)


def recovery_metrics(estimate_db: np.ndarray, truth_db: np.ndarray) -> dict[str, float]:
    """Return complementary shape and amplitude recovery metrics."""

    estimate = np.asarray(estimate_db, dtype=np.float64).reshape(-1)
    truth = np.asarray(truth_db, dtype=np.float64).reshape(-1)
    if estimate.shape != truth.shape or estimate.size < 2:
        raise ValueError("estimate_db and truth_db must have the same non-trivial shape")
    if not np.all(np.isfinite(estimate)) or not np.all(np.isfinite(truth)):
        raise ValueError("recovery inputs must be finite")
    error = estimate - truth
    centered_estimate = estimate - float(np.mean(estimate))
    centered_truth = truth - float(np.mean(truth))
    truth_energy = float(np.sum(np.square(truth)))
    centered_energy = float(np.sum(np.square(centered_truth)))
    slope = (
        float(np.dot(estimate, truth) / truth_energy)
        if truth_energy > np.finfo(np.float64).eps
        else float("nan")
    )
    centered_slope = (
        float(np.dot(centered_estimate, centered_truth) / centered_energy)
        if centered_energy > np.finfo(np.float64).eps
        else float("nan")
    )
    return {
        "rmse_db": float(np.sqrt(np.mean(np.square(error)))),
        "mae_db": float(np.mean(np.abs(error))),
        "truth_rms_db": float(np.sqrt(np.mean(np.square(truth)))),
        "estimate_rms_db": float(np.sqrt(np.mean(np.square(estimate)))),
        "normalized_rmse": float(
            np.sqrt(np.mean(np.square(error)))
            / max(np.sqrt(np.mean(np.square(truth))), np.finfo(np.float64).eps)
        ),
        "cosine": cosine_similarity(estimate, truth),
        "centered_cosine": cosine_similarity(centered_estimate, centered_truth),
        "slope": slope,
        "centered_slope": centered_slope,
        "r2_centered": (
            float(1.0 - np.sum(np.square(error)) / centered_energy)
            if centered_energy > np.finfo(np.float64).eps
            else float("nan")
        ),
        "mean_error_db": float(np.mean(error)),
        "max_abs_error_db": float(np.max(np.abs(error))),
    }


def serializable_metrics(metrics: dict[str, Any]) -> dict[str, float | None]:
    """Replace non-finite values before JSON serialization."""

    result: dict[str, float | None] = {}
    for key, value in metrics.items():
        numeric = float(value)
        result[key] = numeric if np.isfinite(numeric) else None
    return result
