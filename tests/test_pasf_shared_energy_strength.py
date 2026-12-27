from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from scripts.materialize_pasf_shared_energy_curves import _load_source_predictions
from scripts.run_pasf_shared_energy_strength_downstream import (
    shared_energy_strength,
    weighted_frequency_median,
)


def test_weighted_frequency_median_matches_unweighted_median_for_equal_weights() -> None:
    values = np.asarray(
        [
            [1.0, 9.0],
            [2.0, 7.0],
            [3.0, 5.0],
        ]
    )
    result = weighted_frequency_median(values, np.ones(3))
    np.testing.assert_allclose(result, np.asarray([2.0, 7.0]))


def test_weighted_frequency_median_respects_large_weight() -> None:
    values = np.asarray(
        [
            [0.0, 0.0],
            [10.0, 10.0],
            [20.0, 20.0],
        ]
    )
    result = weighted_frequency_median(values, np.asarray([0.1, 10.0, 0.1]))
    np.testing.assert_allclose(result, np.asarray([10.0, 10.0]))


def test_shared_energy_strength_is_high_for_shared_residual() -> None:
    base = np.linspace(-0.5, 0.5, 11)
    residuals = np.stack([base + 0.01 * stage for stage in range(5)])
    strength, e_shared, e_stage, shared, deviations = shared_energy_strength(residuals)
    assert strength > 0.99
    assert e_shared > e_stage
    np.testing.assert_allclose(shared, residuals.mean(axis=0))
    np.testing.assert_allclose(deviations.mean(axis=0), np.zeros(base.size), atol=1e-12)


def test_shared_energy_strength_is_low_for_pure_stage_heterogeneity() -> None:
    contrast = np.linspace(-1.0, 1.0, 9)
    coefficients = np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0])
    residuals = coefficients[:, None] * contrast[None, :]
    strength, e_shared, e_stage, _shared, _deviations = shared_energy_strength(
        residuals
    )
    assert strength < 1e-12
    assert e_shared < e_stage


@pytest.mark.parametrize(
    "weights",
    (
        np.asarray([0.0, 0.0]),
        np.asarray([1.0, -0.1]),
        np.asarray([1.0, np.nan]),
    ),
)
def test_weighted_frequency_median_rejects_invalid_weights(weights: np.ndarray) -> None:
    with pytest.raises(ValueError):
        weighted_frequency_median(np.ones((2, 3)), weights)


def test_load_source_predictions_builds_record_aligned_cache(tmp_path) -> None:
    path = tmp_path / "predictions.csv"
    rows = []
    for subject_id, recording_id, count in (("s1", "r1", 2), ("s2", "r2", 3)):
        for epoch_idx in range(count):
            probabilities = np.asarray([0.6, 0.1, 0.1, 0.1, 0.1])
            rows.append(
                {
                    "subject_id": subject_id,
                    "recording_id": recording_id,
                    "epoch_idx": epoch_idx,
                    "y_true": epoch_idx % 5,
                    "y_pred": 0,
                    **{
                        column: probabilities[index]
                        for index, column in enumerate(
                            ("prob_W", "prob_N1", "prob_N2", "prob_N3", "prob_REM")
                        )
                    },
                }
            )
    pd.DataFrame(rows).to_csv(path, index=False)

    cache = _load_source_predictions(path)

    assert cache["subject_ids"].tolist() == ["s1", "s2"]
    assert cache["recording_ids"].tolist() == ["r1", "r2"]
    assert cache["record_offsets"].tolist() == [0, 2, 5]
    assert cache["probabilities"].shape == (5, 5)
    assert cache["labels"].tolist() == [0, 1, 0, 1, 2]
