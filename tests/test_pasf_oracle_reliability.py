import numpy as np
import pandas as pd
import pytest

from scripts.run_pasf_oracle_state import oracle_weights
from scripts.run_pasf_shared_energy_strength_downstream import estimate_shared_energy_curve
from scripts.analyze_pasf_oracle_reliability import (
    SEEDS, gamma_bin, collapse_seeds, interval, validate_oracle_matrix,
)


def test_oracle_recovers_known_shared_shift_without_changing_estimator():
    labels = np.repeat(np.arange(5), 3)
    templates = np.arange(5)[:, None] * np.array([1., -2., 3.])[None, :]
    shift = np.array([.2, -.4, .8])
    spectra = templates[labels] + shift
    weights = oracle_weights(labels)
    result = estimate_shared_energy_curve(spectra, weights, templates, np.eye(3), max_correction_db=12)
    np.testing.assert_allclose(result["curve"], shift, atol=1e-14)
    assert result["strength"] == pytest.approx(1.)


def test_missing_stage_is_undefined_not_imputed():
    assert oracle_weights(np.array([0, 1, 2, 3])) is None
    with pytest.raises(ValueError):
        oracle_weights(np.array([0, 1, 2, 3, -1]))
    with pytest.raises(ValueError):
        oracle_weights(np.array([0., 1., 2., 3., 4.]))


def test_gamma_boundaries_are_exhaustive_nonoverlapping():
    np.testing.assert_array_equal(gamma_bin([0, .1999, .2, .4, .6, .8, 1]), [0, 0, 1, 2, 3, 4, 4])
    for invalid in ([-.01], [1.01], [np.nan]):
        with pytest.raises(ValueError):
            gamma_bin(invalid)


def test_training_seeds_are_not_independent_recordings():
    differences = [-.1, -.1, -.1, -.1, 1.]
    frame = pd.DataFrame([dict(backbone="b", target="t", subject_id="s", recording_id="r",
        seed=seed, gamma=.5, delta_f1=d, f1_source=.4, f1_predicted=.4+d,
        seed_negative=float(d < 0)) for seed, d in zip(SEEDS, differences)])
    result = collapse_seeds(frame)
    assert len(result) == 1
    assert result.negative.iloc[0] == 0
    assert result.seed_negative.iloc[0] == .8
    assert result.delta_f1.iloc[0] == pytest.approx(.12)
    with pytest.raises(ValueError, match="Five complete seeds"):
        collapse_seeds(frame.iloc[:-1])


def test_bootstrap_preserves_pairing_and_domain_weighting():
    frame = pd.DataFrame({"target": ["a"] * 9 + ["b"], "gap": [1.] * 9 + [-1.]})
    micro = interval(frame, ["gap"], samples=100, label="test")
    macro = interval(frame, ["gap"], samples=100, label="test", macro=True)
    assert micro["gap_mean"] == pytest.approx(.8)
    assert macro["gap_mean"] == pytest.approx(0.)
    empty = interval(frame.iloc[:0], ["gap"], samples=100, label="empty")
    assert np.isnan(empty["gap_mean"])


def test_partial_oracle_run_cannot_be_reported_as_full():
    frame = pd.DataFrame([dict(backbone="usleep", seed=42, target="hmc")])
    with pytest.raises(ValueError, match="incomplete"):
        validate_oracle_matrix(frame, [])
