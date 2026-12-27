from __future__ import annotations

import numpy as np

from tentsleep.controlled_corruption import (
    CORRUPTION_FAMILIES,
    apply_power_response,
    corruption_response_db,
    recovery_metrics,
)
from tentsleep.stage_conditioned_spectral import build_bspline_basis, compute_log_psd


def test_corruption_profiles_are_deterministic_and_normalized() -> None:
    frequency = np.linspace(0.5, 40.0, 203)
    basis = build_bspline_basis(frequency, num_basis=10)
    for family in CORRUPTION_FAMILIES:
        first = corruption_response_db(
            frequency, family, 3.0, seed=19, smooth_basis=basis
        )
        second = corruption_response_db(
            frequency, family, 3.0, seed=19, smooth_basis=basis
        )
        np.testing.assert_array_equal(first, second)
        np.testing.assert_allclose(np.max(np.abs(first)), 3.0, atol=1e-12)


def test_frequency_response_produces_requested_welch_shift() -> None:
    rng = np.random.default_rng(7)
    signal = rng.normal(size=(24, 1, 3000)).astype(np.float32)
    frequency = np.linspace(0.390625, 39.84375, 203)
    basis = build_bspline_basis(frequency, num_basis=10)
    response = corruption_response_db(
        frequency, "random_smooth_spline", 3.0, seed=11, smooth_basis=basis
    )
    corrupted = apply_power_response(
        signal,
        sampling_rate=100.0,
        frequency_hz=frequency,
        response_db=response,
    )
    _, clean_psd = compute_log_psd(
        signal, sampling_rate=100.0, nperseg=512, frequency_hz=frequency
    )
    _, corrupted_psd = compute_log_psd(
        corrupted, sampling_rate=100.0, nperseg=512, frequency_hz=frequency
    )
    realized = np.median(corrupted_psd - clean_psd, axis=0) * 10.0 / np.log(10.0)
    # Welch leakage and finite epoch boundaries make the response approximate,
    # but the controlled filter should preserve its shape and amplitude closely.
    metrics = recovery_metrics(realized, response)
    assert metrics["cosine"] > 0.99
    assert metrics["rmse_db"] < 0.12


def test_perfect_recovery_metrics() -> None:
    truth = np.asarray([-2.0, -0.5, 0.7, 3.0])
    metrics = recovery_metrics(truth.copy(), truth)
    assert metrics["rmse_db"] == 0.0
    assert metrics["mae_db"] == 0.0
    np.testing.assert_allclose(metrics["cosine"], 1.0)
    np.testing.assert_allclose(metrics["centered_cosine"], 1.0)
    np.testing.assert_allclose(metrics["slope"], 1.0)
    np.testing.assert_allclose(metrics["r2_centered"], 1.0)
