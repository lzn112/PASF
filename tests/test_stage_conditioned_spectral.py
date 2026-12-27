from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from tentsleep.stage_conditioned_spectral import (
    SourceSpectralRecord,
    StageConditionedSpectralArtifact,
    apply_log_psd_correction,
    build_bspline_basis,
    centered_euclidean_template_weights,
    cosine_template_weights,
    discriminability_weighted_template_weights,
    fit_stage_conditioned_artifact,
    hard_balanced_probability_residual,
    infer_recording_nuisance,
    infer_persistent_smooth_nuisance,
    log_power_to_db,
    source_mixture_stage_templates,
    stage_balanced_physiological_anchor,
)


def make_templates(frequency: np.ndarray) -> np.ndarray:
    base = -2.0 * np.log(frequency + 0.8)
    peaks = (
        0.7 * np.exp(-0.5 * ((frequency - 10.0) / 2.0) ** 2),
        0.5 * np.exp(-0.5 * ((frequency - 6.0) / 2.0) ** 2),
        0.9 * np.exp(-0.5 * ((frequency - 13.0) / 1.2) ** 2),
        1.5 * np.exp(-0.5 * ((frequency - 2.0) / 1.0) ** 2),
        0.4 * np.exp(-0.5 * ((frequency - 7.0) / 3.0) ** 2),
    )
    return np.stack([base + peak for peak in peaks])


def make_artifact() -> StageConditionedSpectralArtifact:
    frequency = np.linspace(0.5, 40.0, 160)
    templates = make_templates(frequency)
    basis = build_bspline_basis(frequency, num_basis=9)
    return StageConditionedSpectralArtifact(
        frequency_hz=frequency,
        stage_log_psd=templates,
        stage_counts=np.full(5, 100, dtype=np.int64),
        smooth_basis=basis,
        source_nuisance_coefficients=np.zeros((8, basis.shape[1])),
        coefficient_mean=np.zeros(basis.shape[1]),
        coefficient_std=np.ones(basis.shape[1]),
        metadata={"algorithm": "unit_test"},
    )


class StageConditionedSpectralTest(unittest.TestCase):
    def test_hard_template_probability_global_median_recovers_shared_nuisance(self) -> None:
        artifact = make_artifact()
        nuisance = 0.15 * np.sin(artifact.frequency_hz / 6.0)
        labels = np.repeat(np.arange(5), [7, 11, 41, 19, 13])
        spectra = artifact.stage_log_psd[labels] + nuisance
        probabilities = np.eye(5)[labels]
        estimate = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="hard_template_probability",
            coefficient_prior_weight=0.0,
            ridge=0.0,
            smoothness=0.0,
            max_correction_db=12.0,
        )
        np.testing.assert_allclose(estimate.residual_median, nuisance, atol=1e-12)
        self.assertEqual(
            estimate.inference_mode,
            "hard_pseudostage_template_global_median",
        )

    def test_hard_balanced_probability_residual_is_stage_equal(self) -> None:
        artifact = make_artifact()
        nuisance = 0.2 * np.sin(artifact.frequency_hz / 7.0)
        labels = np.repeat(np.arange(5), [5, 10, 40, 20, 15])
        spectra = artifact.stage_log_psd[labels] + nuisance
        probabilities = np.eye(5)[labels]
        residual, counts = hard_balanced_probability_residual(
            spectra, probabilities, artifact.stage_log_psd
        )
        self.assertIsNotNone(residual)
        np.testing.assert_array_equal(counts, [5, 10, 40, 20, 15])
        np.testing.assert_allclose(residual, nuisance, atol=1e-12, rtol=1e-12)

    def test_hard_balanced_probability_missing_stage_falls_back_to_zero_curve(self) -> None:
        artifact = make_artifact()
        labels = np.repeat(np.arange(4), 8)
        spectra = artifact.stage_log_psd[labels] + 0.3
        probabilities = np.eye(5)[labels]
        estimate = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="hard_balanced_probability",
            coefficient_prior_weight=0.0,
        )
        self.assertEqual(estimate.fallback_reason, "missing_hard_pseudostage")
        np.testing.assert_allclose(estimate.curve_log_power, 0.0, atol=1e-12)

    def test_discriminability_weights_remove_offset_and_use_frequency_metric(self) -> None:
        artifact = make_artifact()
        spectra = np.vstack(
            [artifact.stage_log_psd[3], artifact.stage_log_psd[3] + 5.0]
        )
        uniform = np.ones(artifact.frequency_hz.size)
        delta_emphasis = np.where(artifact.frequency_hz < 4.0, 10.0, 0.1)
        weights_uniform = discriminability_weighted_template_weights(
            spectra,
            artifact.stage_log_psd,
            uniform,
            temperature=0.05,
        )
        weights_delta = discriminability_weighted_template_weights(
            spectra,
            artifact.stage_log_psd,
            delta_emphasis,
            temperature=0.05,
        )

        np.testing.assert_allclose(
            weights_uniform[0], weights_uniform[1], atol=1e-12, rtol=1e-12
        )
        self.assertEqual(int(weights_uniform[0].argmax()), 3)
        self.assertEqual(int(weights_delta[0].argmax()), 3)
        self.assertGreater(weights_delta[0, 3], weights_uniform[0, 3])

    def test_centered_euclidean_weights_remove_offset_but_retain_shape_amplitude(self) -> None:
        artifact = make_artifact()
        spectra = np.vstack(
            [
                artifact.stage_log_psd[2],
                artifact.stage_log_psd[2] + 7.0,
                artifact.stage_log_psd[3],
            ]
        )
        weights = centered_euclidean_template_weights(
            spectra,
            artifact.stage_log_psd,
            temperature=0.05,
        )

        np.testing.assert_allclose(weights[0], weights[1], atol=1e-12, rtol=1e-12)
        self.assertEqual(int(weights[0].argmax()), 2)
        self.assertEqual(int(weights[2].argmax()), 3)
        self.assertGreater(weights[0, 2], weights[0, 3])

    def test_cosine_template_weights_are_finite_normalized_and_temperature_controlled(self) -> None:
        artifact = make_artifact()
        spectra = np.vstack(
            [
                artifact.stage_log_psd[0],
                artifact.stage_log_psd[2],
                np.full_like(artifact.frequency_hz, 3.0),
                artifact.stage_log_psd[4].copy(),
            ]
        )
        spectra[3, 3] = np.nan
        spectra[3, 7] = np.inf
        cold = cosine_template_weights(
            spectra, artifact.stage_log_psd, temperature=0.05
        )
        warm = cosine_template_weights(
            spectra, artifact.stage_log_psd, temperature=0.5
        )

        self.assertTrue(np.all(np.isfinite(cold)))
        np.testing.assert_allclose(cold.sum(axis=1), 1.0, atol=1e-12)
        np.testing.assert_allclose(cold[2], np.full(5, 0.2), atol=1e-12)
        self.assertEqual(int(cold[0].argmax()), 0)
        self.assertEqual(int(cold[1].argmax()), 2)
        cold_entropy = -np.sum(cold * np.log(np.maximum(cold, 1e-12)), axis=1).mean()
        warm_entropy = -np.sum(warm * np.log(np.maximum(warm, 1e-12)), axis=1).mean()
        self.assertLess(cold_entropy, warm_entropy)

    def test_cosine_nuisance_does_not_depend_on_model_probabilities(self) -> None:
        artifact = make_artifact()
        spectra = np.vstack([artifact.stage_log_psd[index] for index in range(5)] * 4)
        probabilities_a = np.eye(5, dtype=np.float64)[np.tile(np.arange(5), 4)]
        probabilities_b = np.roll(probabilities_a, shift=1, axis=1)
        estimate_none = infer_recording_nuisance(
            spectra,
            None,
            artifact,
            physiology_weight="cosine",
            cosine_temperature=0.1,
            max_correction_db=20.0,
        )
        estimate_a = infer_recording_nuisance(
            spectra,
            probabilities_a,
            artifact,
            physiology_weight="cosine",
            cosine_temperature=0.1,
            max_correction_db=20.0,
        )
        estimate_b = infer_recording_nuisance(
            spectra,
            probabilities_b,
            artifact,
            physiology_weight="cosine",
            cosine_temperature=0.1,
            max_correction_db=20.0,
        )
        np.testing.assert_allclose(estimate_none.curve_log_power, estimate_a.curve_log_power)
        np.testing.assert_allclose(estimate_none.curve_log_power, estimate_b.curve_log_power)

    def test_stage_balanced_anchor_is_exact_equal_class_average(self) -> None:
        artifact = make_artifact()
        expected = np.sum(artifact.stage_log_psd, axis=0) / artifact.num_classes
        np.testing.assert_allclose(
            stage_balanced_physiological_anchor(artifact.stage_log_psd),
            expected,
            atol=1e-12,
        )

    def test_uniform_mode_is_the_label_free_default(self) -> None:
        artifact = make_artifact()
        labels = np.tile(np.arange(5), 4)
        probabilities = np.eye(5, dtype=np.float64)[labels]
        spectra = artifact.stage_log_psd[labels]
        implicit_none = infer_recording_nuisance(spectra, None, artifact)
        implicit_predictions = infer_recording_nuisance(spectra, probabilities, artifact)
        explicit = infer_recording_nuisance(
            spectra, None, artifact, physiology_weight="uniform"
        )
        np.testing.assert_array_equal(implicit_none.curve_log_power, explicit.curve_log_power)
        np.testing.assert_array_equal(implicit_predictions.curve_log_power, explicit.curve_log_power)
        self.assertEqual(implicit_none.inference_mode, "stage_balanced_anchor")

    def test_compact_primary_entry_point_matches_explicit_uniform_path(self) -> None:
        artifact = make_artifact()
        anchor = stage_balanced_physiological_anchor(artifact.stage_log_psd)
        nuisance = 0.15 * np.cos(artifact.frequency_hz / 8.0)
        spectra = np.tile(anchor + nuisance, (24, 1))
        compact = infer_persistent_smooth_nuisance(
            spectra,
            artifact,
            smoothness=0.1,
            max_correction_db=12.0,
        )
        explicit = infer_recording_nuisance(
            spectra,
            None,
            artifact,
            smoothness=0.1,
            max_correction_db=12.0,
            physiology_weight="uniform",
            coefficient_prior_weight=0.0,
        )
        np.testing.assert_allclose(compact.curve_log_power, explicit.curve_log_power)
        np.testing.assert_allclose(compact.residual_median, nuisance, atol=1e-12)

    def test_uniform_mode_uses_exact_equal_template_weights(self) -> None:
        artifact = make_artifact()
        labels = np.tile(np.arange(5), 4)
        spectra = artifact.stage_log_psd[labels]
        probabilities_a = np.eye(5, dtype=np.float64)[labels]
        probabilities_b = np.roll(probabilities_a, shift=1, axis=1)
        equal_probabilities = np.full_like(probabilities_a, 0.2)

        uniform_none = infer_recording_nuisance(
            spectra, None, artifact, physiology_weight="uniform"
        )
        uniform_a = infer_recording_nuisance(
            spectra, probabilities_a, artifact, physiology_weight="uniform"
        )
        uniform_b = infer_recording_nuisance(
            spectra, probabilities_b, artifact, physiology_weight="uniform"
        )
        explicit_equal = infer_recording_nuisance(
            spectra,
            equal_probabilities,
            artifact,
            physiology_weight="probability",
        )

        np.testing.assert_allclose(uniform_none.curve_log_power, explicit_equal.curve_log_power)
        np.testing.assert_allclose(uniform_a.curve_log_power, explicit_equal.curve_log_power)
        np.testing.assert_allclose(uniform_b.curve_log_power, explicit_equal.curve_log_power)

    def test_infers_known_smooth_nuisance(self) -> None:
        artifact = make_artifact()
        rng = np.random.default_rng(7)
        labels = np.tile(np.arange(5), 40)
        probabilities = np.eye(5)[labels]
        coefficients = np.asarray([0.25, 0.18, 0.05, -0.12, -0.2, -0.1, 0.02, 0.12, 0.2])
        true_curve = artifact.smooth_basis @ coefficients
        spectra = artifact.stage_log_psd[labels] + true_curve
        spectra += rng.normal(0.0, 0.02, size=spectra.shape)

        estimate = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            smoothness=0.01,
            max_correction_db=20.0,
        )

        error_db = np.asarray(log_power_to_db(estimate.curve_log_power - true_curve))
        self.assertLess(float(np.sqrt(np.mean(error_db**2))), 0.08)
        self.assertGreater(float(np.corrcoef(estimate.curve_log_power, true_curve)[0, 1]), 0.99)

    def test_stage_prevalence_is_not_mistaken_for_device_shift(self) -> None:
        artifact = make_artifact()
        # A target night containing only N3 has a very different marginal PSD
        # from a balanced source night, but no acquisition nuisance here.
        probabilities = np.zeros((120, 5), dtype=np.float64)
        probabilities[:, 3] = 1.0
        spectra = np.repeat(artifact.stage_log_psd[[3]], len(probabilities), axis=0)

        estimate = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            max_correction_db=20.0,
        )

        self.assertLess(estimate.max_abs_db, 1e-8)

    def test_source_coefficient_prior_shrinks_out_of_support_curve(self) -> None:
        artifact = make_artifact()
        labels = np.tile(np.arange(5), 20)
        probabilities = np.eye(5)[labels]
        outlier_coefficients = np.full(artifact.smooth_basis.shape[1], 4.0)
        spectra = (
            artifact.stage_log_psd[labels]
            + artifact.smooth_basis @ outlier_coefficients
        )

        unconstrained = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            smoothness=0.01,
            max_correction_db=40.0,
            coefficient_prior_weight=0.0,
        )
        regularized = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            smoothness=0.01,
            max_correction_db=40.0,
            coefficient_prior_weight=5.0,
        )

        self.assertLess(regularized.rms_db, unconstrained.rms_db)
        self.assertLess(regularized.coefficient_z_norm, unconstrained.coefficient_z_norm)

    def test_stage_equal_common_rejects_prevalent_stage_specific_shift(self) -> None:
        artifact = make_artifact()
        counts = np.asarray([20, 15, 100, 15, 20], dtype=np.int64)
        labels = np.concatenate(
            [np.full(int(count), stage, dtype=np.int64) for stage, count in enumerate(counts)]
        )
        probabilities = np.eye(5, dtype=np.float64)[labels]
        common_coefficients = np.asarray(
            [0.12, 0.1, 0.06, 0.0, -0.04, -0.02, 0.02, 0.06, 0.08]
        )
        common_curve = artifact.smooth_basis @ common_coefficients
        n2_specific = 0.55 * np.exp(
            -0.5 * ((artifact.frequency_hz - 12.0) / 2.5) ** 2
        )
        spectra = artifact.stage_log_psd[labels] + common_curve
        spectra[labels == 2] += n2_specific

        legacy = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            smoothness=0.01,
            max_correction_db=30.0,
        )
        stage_equal = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            smoothness=0.01,
            max_correction_db=30.0,
            stage_equal=True,
            min_stage_effective_size=10.0,
            min_stage_weight_mass=3.0,
        )

        legacy_error = float(np.sqrt(np.mean((legacy.curve_log_power - common_curve) ** 2)))
        stage_equal_error = float(
            np.sqrt(np.mean((stage_equal.curve_log_power - common_curve) ** 2))
        )
        self.assertLess(stage_equal_error, 0.25 * legacy_error)
        self.assertEqual(stage_equal.valid_stage_count, 5)
        self.assertIsNone(stage_equal.fallback_reason)

    def test_frequency_stage_consistency_suppresses_disputed_common_residual(self) -> None:
        artifact = make_artifact()
        labels = np.tile(np.arange(5), 30)
        probabilities = np.eye(5, dtype=np.float64)[labels]
        spectra = artifact.stage_log_psd[labels].copy()
        agreed = artifact.frequency_hz < 2.0
        disputed = (artifact.frequency_hz >= 10.0) & (artifact.frequency_hz <= 14.0)
        spectra[:, agreed] += 0.25
        stage_offsets = np.asarray([0.6, 0.4, 0.2, -0.1, -0.2])
        for stage, offset in enumerate(stage_offsets):
            spectra[np.ix_(labels == stage, disputed)] += offset

        ungated = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            smoothness=0.01,
            max_correction_db=30.0,
            stage_equal=True,
            stage_consistency_weight=0.0,
        )
        gated = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            smoothness=0.01,
            max_correction_db=30.0,
            stage_equal=True,
            stage_consistency_weight=1.0,
            stage_consistency_floor=0.0,
        )

        self.assertTrue(
            np.allclose(gated.residual_median[agreed], ungated.residual_median[agreed])
        )
        self.assertLess(
            float(np.mean(np.abs(gated.residual_median[disputed]))),
            0.4 * float(np.mean(np.abs(ungated.residual_median[disputed]))),
        )
        self.assertLess(gated.stage_consistency_min, 0.3)
        self.assertGreater(gated.stage_consistency_mean, gated.stage_consistency_min)

    def test_stage_consistency_fit_weight_keeps_residual_amplitude(self) -> None:
        artifact = make_artifact()
        labels = np.tile(np.arange(5), 30)
        probabilities = np.eye(5, dtype=np.float64)[labels]
        spectra = artifact.stage_log_psd[labels].copy()
        agreed = artifact.frequency_hz < 2.0
        disputed = (artifact.frequency_hz >= 10.0) & (artifact.frequency_hz <= 14.0)
        spectra[:, agreed] += 0.25
        stage_offsets = np.asarray([0.6, 0.4, 0.2, -0.1, -0.2])
        for stage, offset in enumerate(stage_offsets):
            spectra[np.ix_(labels == stage, disputed)] += offset

        ungated = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            smoothness=0.01,
            max_correction_db=30.0,
            stage_equal=True,
            stage_consistency_weight=0.0,
        )
        amplitude_gated = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            smoothness=0.01,
            max_correction_db=30.0,
            stage_equal=True,
            stage_consistency_weight=1.0,
            stage_consistency_floor=0.0,
            stage_consistency_mode="amplitude",
        )
        fit_weight_gated = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            smoothness=0.01,
            max_correction_db=30.0,
            stage_equal=True,
            stage_consistency_weight=1.0,
            stage_consistency_floor=0.0,
            stage_consistency_mode="fit_weight",
        )

        np.testing.assert_allclose(
            fit_weight_gated.residual_median,
            ungated.residual_median,
            atol=1e-12,
        )
        self.assertLess(
            float(np.mean(np.abs(amplitude_gated.residual_median[disputed]))),
            0.4 * float(np.mean(np.abs(ungated.residual_median[disputed]))),
        )
        self.assertGreater(
            float(np.mean(np.abs(fit_weight_gated.residual_median[disputed]))),
            2.0 * float(np.mean(np.abs(amplitude_gated.residual_median[disputed]))),
        )
        self.assertEqual(fit_weight_gated.stage_consistency_mode, "fit_weight")

    def test_physiology_protection_suppresses_discriminative_frequencies(self) -> None:
        artifact = make_artifact()
        labels = np.tile(np.arange(5), 30)
        probabilities = np.eye(5, dtype=np.float64)[labels]
        nuisance = np.full(artifact.frequency_hz.size, 0.35, dtype=np.float64)
        spectra = artifact.stage_log_psd[labels] + nuisance

        unprotected = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            smoothness=0.01,
            max_correction_db=30.0,
            stage_equal=True,
            physiology_protection_weight=0.0,
        )
        protected = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            smoothness=0.01,
            max_correction_db=30.0,
            stage_equal=True,
            physiology_protection_weight=2.0,
            physiology_protection_floor=0.2,
            physiology_zero_weight=1.0,
        )

        discriminativity = np.var(artifact.stage_log_psd, axis=0)
        high = discriminativity >= np.quantile(discriminativity, 0.8)
        low = discriminativity <= np.quantile(discriminativity, 0.2)
        high_ratio = float(
            np.mean(np.abs(protected.curve_log_power[high]))
            / np.mean(np.abs(unprotected.curve_log_power[high]))
        )
        low_ratio = float(
            np.mean(np.abs(protected.curve_log_power[low]))
            / np.mean(np.abs(unprotected.curve_log_power[low]))
        )
        self.assertLess(high_ratio, low_ratio)
        self.assertLess(protected.physiology_protection_min, 0.5)

    def test_stage_support_fallback_stays_uncorrected_despite_source_prior(self) -> None:
        artifact = make_artifact()
        spectra = np.tile(artifact.stage_log_psd[2], (8, 1))
        probabilities = np.zeros((8, artifact.num_classes), dtype=np.float64)
        probabilities[:, 2] = 1.0

        estimate = infer_recording_nuisance(
            spectra,
            probabilities,
            artifact,
            physiology_weight="probability",
            stage_equal=True,
            min_stage_effective_size=2.0,
            min_stage_weight_mass=1.0,
            min_valid_stages=3,
            coefficient_prior_weight=10.0,
            physiology_protection_weight=1.0,
            max_correction_db=12.0,
        )

        self.assertEqual(estimate.fallback_reason, "too_few_valid_stages")
        np.testing.assert_allclose(estimate.curve_log_power, 0.0, atol=1e-12)

    def test_frequency_correction_inverts_a_synthetic_style(self) -> None:
        rng = np.random.default_rng(11)
        signal = rng.normal(0.0, 1.0, size=(6, 1, 512)).astype(np.float32)
        frequency = np.linspace(0.0, 50.0, 151)
        nuisance = 0.35 * np.cos(np.pi * frequency / frequency[-1]) - 0.08

        styled = apply_log_psd_correction(
            signal,
            sampling_rate=100.0,
            frequency_hz=frequency,
            nuisance_log_power=-nuisance,
        )
        recovered = apply_log_psd_correction(
            styled,
            sampling_rate=100.0,
            frequency_hz=frequency,
            nuisance_log_power=nuisance,
        )

        np.testing.assert_allclose(recovered, signal, rtol=2e-5, atol=2e-5)

    def test_source_factorization_and_artifact_roundtrip(self) -> None:
        rng = np.random.default_rng(19)
        frequency = np.linspace(0.5, 40.0, 120)
        templates = make_templates(frequency)
        basis = build_bspline_basis(frequency, num_basis=8)
        records: list[SourceSpectralRecord] = []
        styles = (
            np.asarray([0.25, 0.15, 0.05, -0.05, -0.12, -0.08, 0.02, 0.12]),
            np.asarray([-0.2, -0.12, -0.04, 0.04, 0.1, 0.08, 0.0, -0.1]),
            np.asarray([0.1, 0.04, -0.03, -0.08, -0.04, 0.02, 0.08, 0.12]),
            np.asarray([-0.15, -0.07, 0.02, 0.09, 0.06, -0.02, -0.07, -0.1]),
        )
        labels = np.tile(np.arange(5), 20)
        for index, style in enumerate(styles):
            spectra = templates[labels] + basis @ style
            spectra += rng.normal(0.0, 0.01, size=spectra.shape)
            records.append(
                SourceSpectralRecord(
                    recording_id=f"r{index}",
                    domain=f"d{index % 2}",
                    log_psd=spectra,
                    labels=labels,
                )
            )

        artifact = fit_stage_conditioned_artifact(
            records,
            frequency_hz=frequency,
            num_basis=8,
            decomposition_iterations=3,
            smoothness=0.01,
        )
        self.assertEqual(artifact.stage_log_psd.shape, templates.shape)
        self.assertEqual(artifact.domain_names, ("d0", "d1"))
        self.assertEqual(artifact.domain_stage_log_psd.shape, (2, 5, frequency.size))
        self.assertEqual(artifact.domain_stage_counts.shape, (2, 5))
        self.assertEqual(artifact.source_nuisance_coefficients.shape, (4, 8))
        # The source styles were constructed with a near-zero mean, so the
        # recovered physiological templates should remain close to truth.
        self.assertLess(float(np.sqrt(np.mean((artifact.stage_log_psd - templates) ** 2))), 0.08)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "artifact.npz"
            artifact.save(path)
            restored = StageConditionedSpectralArtifact.load(path)
        np.testing.assert_allclose(restored.stage_log_psd, artifact.stage_log_psd, rtol=1e-6)
        np.testing.assert_allclose(
            restored.domain_stage_log_psd,
            artifact.domain_stage_log_psd,
            rtol=1e-6,
        )
        np.testing.assert_allclose(restored.smooth_basis, artifact.smooth_basis, rtol=1e-6)
        self.assertEqual(restored.domain_names, artifact.domain_names)
        self.assertEqual(restored.metadata["algorithm"], "stage_conditioned_night_spectral_nuisance_v1")

    def test_source_mixture_templates_prefer_similar_source_domain(self) -> None:
        frequency = np.linspace(0.5, 40.0, 160)
        templates = make_templates(frequency)
        basis = build_bspline_basis(frequency, num_basis=9)
        domain_templates = np.stack(
            [
                templates,
                templates + 0.8 * np.exp(-0.5 * ((frequency - 18.0) / 3.0) ** 2),
            ],
            axis=0,
        )
        artifact = StageConditionedSpectralArtifact(
            frequency_hz=frequency,
            stage_log_psd=templates,
            stage_counts=np.full(5, 100, dtype=np.int64),
            smooth_basis=basis,
            source_nuisance_coefficients=np.zeros((4, basis.shape[1])),
            coefficient_mean=np.zeros(basis.shape[1]),
            coefficient_std=np.ones(basis.shape[1]),
            metadata={"algorithm": "unit_test"},
            domain_names=("plain", "bump"),
            domain_stage_log_psd=domain_templates,
            domain_stage_counts=np.full((2, 5), 50, dtype=np.int64),
        )
        target = np.repeat(domain_templates[1, [2]], 20, axis=0)
        mixed, weights = source_mixture_stage_templates(
            target,
            artifact,
            temperature=0.1,
        )

        self.assertGreater(float(weights[1]), float(weights[0]))
        np.testing.assert_allclose(weights.sum(), 1.0, atol=1e-12)
        self.assertLess(
            float(np.mean((mixed - domain_templates[1]) ** 2)),
            float(np.mean((mixed - domain_templates[0]) ** 2)),
        )


if __name__ == "__main__":
    unittest.main()
