from __future__ import annotations

import numpy as np

from tentsleep.mechanism_analysis import (
    apply_smooth_affine_projection,
    apply_smooth_projection,
    curve_metrics,
    different_row_indices,
    exact_composition_counts,
    equal_stage_residual_samples,
    leave_one_out_median,
    maximum_exact_context_size,
    oracle_stage_equal_residual,
    sample_coupled_base_n3_heavy,
    smooth_affine_projection,
    smooth_projection_matrix,
    split_half_pair_distances,
    split_half_stage_residual_curves,
    stage_residual_decomposition,
    stage_matched_marginal_residual,
)
from tentsleep.stage_conditioned_spectral import build_bspline_basis, project_smooth_curve


def test_stage_residual_decomposition_recovers_known_stage_curves() -> None:
    templates = np.arange(35, dtype=np.float64).reshape(5, 7)
    common = np.linspace(-0.3, 0.4, 7)
    deviations = np.stack(
        [
            np.linspace(-0.2, 0.1, 7),
            np.linspace(0.1, -0.15, 7),
            np.full(7, 0.05),
            np.linspace(0.15, -0.05, 7),
            np.zeros(7),
        ]
    )
    deviations -= deviations.mean(axis=0, keepdims=True)
    counts = np.asarray([6, 7, 8, 9, 10])
    labels = np.concatenate(
        [np.full(count, stage, dtype=np.int64) for stage, count in enumerate(counts)]
    )
    spectra = templates[labels] + common + deviations[labels]

    result = stage_residual_decomposition(spectra, labels, templates)

    np.testing.assert_allclose(result.stage_medians, common + deviations)
    np.testing.assert_allclose(result.stage_equal_mean, common)
    np.testing.assert_allclose(result.deviations, deviations, atol=1e-12)
    np.testing.assert_allclose(result.deviations.sum(axis=0), 0.0, atol=1e-12)
    np.testing.assert_array_equal(result.stage_counts, counts)


def test_stage_residual_decomposition_rejects_invalid_input() -> None:
    templates = np.zeros((5, 4), dtype=np.float64)
    labels = np.repeat(np.arange(5), 2)
    spectra = np.zeros((labels.size, 4), dtype=np.float64)
    with np.testing.assert_raises_regex(ValueError, "stage 4 has no epochs"):
        stage_residual_decomposition(spectra[labels != 4], labels[labels != 4], templates)
    invalid_labels = labels.copy()
    invalid_labels[0] = 5
    with np.testing.assert_raises_regex(ValueError, "invalid stage"):
        stage_residual_decomposition(spectra, invalid_labels, templates)
    nonfinite = spectra.copy()
    nonfinite[0, 0] = np.nan
    with np.testing.assert_raises_regex(ValueError, "finite"):
        stage_residual_decomposition(nonfinite, labels, templates)
    with np.testing.assert_raises_regex(ValueError, "incompatible"):
        stage_residual_decomposition(spectra[:, :-1], labels, templates)


def test_split_half_stage_residual_curves_are_disjoint_and_reproducible() -> None:
    labels = np.repeat(np.arange(5), 24)
    epoch_code = np.arange(labels.size, dtype=np.float64)
    spectra = np.stack([epoch_code, -epoch_code], axis=1)
    templates = np.zeros((5, 2), dtype=np.float64)

    first = split_half_stage_residual_curves(
        spectra,
        labels,
        templates,
        half_size=10,
        resamples=50,
        rng=np.random.default_rng(42),
    )
    second = split_half_stage_residual_curves(
        spectra,
        labels.copy(),
        templates,
        half_size=10,
        resamples=50,
        rng=np.random.default_rng(42),
    )

    assert first.half_a.shape == (50, 5, 2)
    assert first.half_b.shape == (50, 5, 2)
    assert first.indices_a.shape == (50, 5, 10)
    assert first.indices_b.shape == (50, 5, 10)
    for replicate in range(50):
        for stage in range(5):
            assert set(first.indices_a[replicate, stage]).isdisjoint(
                first.indices_b[replicate, stage]
            )
            assert np.all(labels[first.indices_a[replicate, stage]] == stage)
            assert np.all(labels[first.indices_b[replicate, stage]] == stage)
    np.testing.assert_array_equal(first.indices_a, second.indices_a)
    np.testing.assert_array_equal(first.indices_b, second.indices_b)
    np.testing.assert_allclose(first.half_a, second.half_a)
    np.testing.assert_allclose(first.half_b, second.half_b)


def test_split_half_stage_residual_curves_requires_twice_half_size() -> None:
    labels = np.repeat(np.arange(5), 19)
    spectra = np.zeros((labels.size, 3), dtype=np.float64)
    templates = np.zeros((5, 3), dtype=np.float64)
    with np.testing.assert_raises_regex(ValueError, "fewer than required 20"):
        split_half_stage_residual_curves(
            spectra,
            labels,
            templates,
            half_size=10,
            resamples=1,
            rng=np.random.default_rng(1),
        )


def test_split_half_pair_distances_detect_injected_stage_deviation() -> None:
    labels = np.repeat(np.arange(5), 20)
    templates = np.zeros((5, 9), dtype=np.float64)
    common = np.linspace(-0.2, 0.3, 9)
    null_spectra = np.broadcast_to(common, (labels.size, common.size)).copy()
    alternative = np.stack(
        [common + 0.2 * stage * np.linspace(-1.0, 1.0, 9) for stage in range(5)]
    )
    alternative_spectra = alternative[labels]

    null_halves = split_half_stage_residual_curves(
        null_spectra,
        labels,
        templates,
        half_size=10,
        resamples=3,
        rng=np.random.default_rng(5),
    )
    alternative_halves = split_half_stage_residual_curves(
        alternative_spectra,
        labels,
        templates,
        half_size=10,
        resamples=3,
        rng=np.random.default_rng(5),
    )
    null = split_half_pair_distances(null_halves.half_a, null_halves.half_b)
    injected = split_half_pair_distances(
        alternative_halves.half_a, alternative_halves.half_b
    )

    np.testing.assert_allclose(null["between_rms_db"], 0.0, atol=1e-12)
    np.testing.assert_allclose(null["split_rms_db"], 0.0, atol=1e-12)
    assert np.all(injected["between_rms_db"] > 0.0)
    np.testing.assert_allclose(injected["split_rms_db"], 0.0, atol=1e-12)
    assert np.all(injected["excess_rms_db"] > 0.0)
    assert injected["stage_a"].shape == (10,)
    assert injected["stage_b"].shape == (10,)


def test_equal_stage_residual_samples_recovers_common_curve() -> None:
    rng = np.random.default_rng(7)
    templates = rng.normal(size=(5, 13))
    nuisance = np.linspace(-0.4, 0.6, 13)
    labels = np.repeat(np.arange(5), 8)
    spectra = templates[labels] + nuisance
    residuals = equal_stage_residual_samples(
        spectra,
        labels,
        templates,
        samples_per_stage=5,
        resamples=4,
        rng=rng,
    )
    np.testing.assert_allclose(
        residuals, np.broadcast_to(nuisance, residuals.shape)
    )


def test_oracle_stage_equal_residual_is_invariant_to_stage_composition() -> None:
    templates = np.stack(
        [np.asarray([10.0 * stage, stage - 2.0]) for stage in range(5)]
    )
    nuisance = np.asarray([0.7, -0.25])
    base_counts = np.asarray([2, 1, 10, 4, 3])
    heavy_counts = np.asarray([2, 1, 6, 8, 3])
    for counts in (base_counts, heavy_counts):
        labels = np.concatenate(
            [np.full(count, stage, dtype=np.int64) for stage, count in enumerate(counts)]
        )
        spectra = templates[labels] + nuisance
        np.testing.assert_allclose(
            oracle_stage_equal_residual(spectra, labels, templates), nuisance
        )


def test_oracle_stage_equal_residual_rejects_missing_stage() -> None:
    templates = np.zeros((5, 3), dtype=np.float64)
    labels = np.repeat(np.arange(4), 2)
    spectra = np.zeros((labels.size, 3), dtype=np.float64)
    with np.testing.assert_raises_regex(ValueError, "stage 4 has no epochs"):
        oracle_stage_equal_residual(spectra, labels, templates)


def test_template_only_stage_matched_marginal_is_composition_invariant() -> None:
    templates = np.stack(
        [np.asarray([2.0 * stage, -0.5 * stage]) for stage in range(5)]
    )
    nuisance = np.asarray([0.4, -0.3])
    for counts in (
        np.asarray([2, 1, 10, 4, 3]),
        np.asarray([2, 1, 6, 8, 3]),
    ):
        labels = np.concatenate(
            [np.full(count, stage, dtype=np.int64) for stage, count in enumerate(counts)]
        )
        spectra = templates[labels] + nuisance
        np.testing.assert_allclose(
            stage_matched_marginal_residual(spectra, labels, templates), nuisance
        )


def test_balance_only_uses_equal_stage_weight_with_common_anchor() -> None:
    stage_means = np.arange(5, dtype=np.float64)[:, None]
    labels = np.concatenate(
        [np.full(count, stage, dtype=np.int64) for stage, count in enumerate([2, 1, 10, 4, 3])]
    )
    spectra = np.repeat(stage_means[labels], 3, axis=1)
    common_anchor = np.zeros((5, 3), dtype=np.float64)
    expected = np.full(3, 2.0)
    np.testing.assert_allclose(
        oracle_stage_equal_residual(spectra, labels, common_anchor), expected
    )


def test_exact_compositions_and_maximum_context_size() -> None:
    base = np.asarray([0.10, 0.05, 0.50, 0.20, 0.15])
    heavy = np.asarray([0.10, 0.05, 0.30, 0.40, 0.15])
    np.testing.assert_array_equal(
        exact_composition_counts(200, base), [20, 10, 100, 40, 30]
    )
    np.testing.assert_array_equal(
        exact_composition_counts(200, heavy), [20, 10, 60, 80, 30]
    )
    assert maximum_exact_context_size(
        np.asarray([18, 7, 90, 70, 24]),
        (base, heavy),
        maximum=200,
        minimum=100,
        quantum=20,
    ) == 140


def test_coupled_sampler_has_exact_counts_nesting_and_shared_epochs() -> None:
    base = np.asarray([0.10, 0.05, 0.50, 0.20, 0.15])
    heavy = np.asarray([0.10, 0.05, 0.30, 0.40, 0.15])
    labels = np.repeat(np.arange(5), 120)
    sample = sample_coupled_base_n3_heavy(
        labels,
        context_size=200,
        base_proportions=base,
        heavy_proportions=heavy,
        rng=np.random.default_rng(23),
    )
    for indices, proportions in [
        (sample.base_a, base),
        (sample.base_b, base),
        (sample.n3_heavy, heavy),
    ]:
        assert np.unique(indices).size == 200
        np.testing.assert_array_equal(
            [(labels[indices] == stage).sum() for stage in range(5)],
            exact_composition_counts(200, proportions),
        )
    for stage in (0, 1, 4):
        base_stage = set(sample.base_a[labels[sample.base_a] == stage])
        heavy_stage = set(sample.n3_heavy[labels[sample.n3_heavy] == stage])
        assert base_stage == heavy_stage
    base_n2 = set(sample.base_a[labels[sample.base_a] == 2])
    heavy_n2 = set(sample.n3_heavy[labels[sample.n3_heavy] == 2])
    base_n3 = set(sample.base_a[labels[sample.base_a] == 3])
    heavy_n3 = set(sample.n3_heavy[labels[sample.n3_heavy] == 3])
    assert heavy_n2 < base_n2
    assert base_n3 < heavy_n3


def test_leave_one_out_median_matches_naive_for_even_and_odd_rows() -> None:
    rng = np.random.default_rng(11)
    for n_rows in (4, 5, 8, 9):
        values = rng.normal(size=(n_rows, 3, 7))
        expected = np.stack(
            [np.median(np.delete(values, index, axis=0), axis=0) for index in range(n_rows)]
        )
        np.testing.assert_allclose(leave_one_out_median(values), expected)


def test_projection_matrix_matches_single_curve_projection() -> None:
    frequency = np.linspace(0.5, 40.0, 41)
    basis = build_bspline_basis(frequency, num_basis=8)
    curve = np.sin(frequency / 9.0) + 0.1 * frequency
    projection = smooth_projection_matrix(basis, ridge=1e-3, smoothness=1.0)
    expected, _ = project_smooth_curve(curve, basis, ridge=1e-3, smoothness=1.0)
    np.testing.assert_allclose(apply_smooth_projection(curve, projection), expected)


def test_affine_projection_matches_source_prior_projection() -> None:
    frequency = np.linspace(0.5, 40.0, 41)
    basis = build_bspline_basis(frequency, num_basis=8)
    curve = np.cos(frequency / 7.0) - 0.03 * frequency
    prior_mean = np.linspace(-0.2, 0.3, basis.shape[1])
    prior_std = np.linspace(0.5, 1.2, basis.shape[1])
    projection, offset = smooth_affine_projection(
        basis,
        ridge=1e-3,
        smoothness=1.0,
        coefficient_prior_mean=prior_mean,
        coefficient_prior_std=prior_std,
        coefficient_prior_weight=1.0,
    )
    expected, _ = project_smooth_curve(
        curve,
        basis,
        ridge=1e-3,
        smoothness=1.0,
        coefficient_prior_mean=prior_mean,
        coefficient_prior_std=prior_std,
        coefficient_prior_weight=1.0,
    )
    np.testing.assert_allclose(
        apply_smooth_affine_projection(curve, projection, offset), expected
    )


def test_different_row_indices_never_selects_self() -> None:
    rng = np.random.default_rng(19)
    selected = different_row_indices(100, rng)
    assert np.all(selected != np.arange(100))
    assert np.all((selected >= 0) & (selected < 100))


def test_curve_metrics_identical_curves_are_perfect() -> None:
    axis = np.linspace(-1.0, 1.0, 21)
    curve = np.stack([axis**2 + axis, np.sin(2.0 * axis) + 3.0])
    metrics = curve_metrics(curve, curve)
    np.testing.assert_allclose(metrics.pearson, 1.0)
    np.testing.assert_allclose(metrics.cosine, 1.0)
    np.testing.assert_allclose(metrics.derivative_pearson, 1.0)
    np.testing.assert_allclose(metrics.rmse_db, 0.0)
    np.testing.assert_allclose(metrics.r2_centered, 1.0)
    np.testing.assert_allclose(metrics.mse_gain_vs_zero, 1.0)
