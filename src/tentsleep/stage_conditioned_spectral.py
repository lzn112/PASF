"""Recording-level persistent smooth spectral nuisance inference.

The primary PASF path uses the equal-class average of five source physiological
stage spectra as a fixed, stage-balanced anchor.  It subtracts that anchor from
every target epoch, robustly aggregates the residual over the recording, and
restricts the persistent component to a low-dimensional smooth basis.  This
path does not estimate target stages or update classifier parameters.  The
older probability/cosine-weighted variants remain available as explicit
experimental extensions.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.interpolate import BSpline
from scipy.signal import welch


STAGE_NAMES = ("W", "N1", "N2", "N3", "REM")


@dataclass(frozen=True)
class SourceSpectralRecord:
    """Sampled labeled log-PSD epochs from one source recording."""

    recording_id: str
    domain: str
    log_psd: np.ndarray
    labels: np.ndarray


@dataclass(frozen=True)
class NuisanceEstimate:
    """One inferred recording-level acquisition curve."""

    curve_log_power: np.ndarray
    coefficients: np.ndarray
    residual_median: np.ndarray
    clipped_fraction: float
    rms_db: float
    max_abs_db: float
    coefficient_z_norm: float | None = None
    inference_mode: str = "stage_balanced_anchor"
    valid_stage_count: int | None = None
    stage_effective_size_min: float | None = None
    stage_effective_size_mean: float | None = None
    stage_weight_mass_min: float | None = None
    stage_consistency_mode: str = "amplitude"
    stage_consistency_mean: float | None = None
    stage_consistency_min: float | None = None
    physiology_protection_mean: float | None = None
    physiology_protection_min: float | None = None
    physiology_weight_mode: str = "uniform"
    physiology_weight_entropy_mean: float | None = None
    physiology_template_mode: str = "global"
    source_mixture_entropy: float | None = None
    source_mixture_max_weight: float | None = None
    source_mixture_domains: tuple[str, ...] | None = None
    source_mixture_weights: tuple[float, ...] | None = None
    fallback_reason: str | None = None


@dataclass(frozen=True)
class StageConditionedSpectralArtifact:
    """Source-only statistics required by target nuisance inference."""

    frequency_hz: np.ndarray
    stage_log_psd: np.ndarray
    stage_counts: np.ndarray
    smooth_basis: np.ndarray
    source_nuisance_coefficients: np.ndarray
    coefficient_mean: np.ndarray
    coefficient_std: np.ndarray
    metadata: dict[str, Any]
    domain_names: tuple[str, ...] = ()
    domain_stage_log_psd: np.ndarray | None = None
    domain_stage_counts: np.ndarray | None = None

    @property
    def num_classes(self) -> int:
        return int(self.stage_log_psd.shape[0])

    def save(self, path: str | Path) -> Path:
        output = Path(path).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        payload: dict[str, np.ndarray] = {
            "frequency_hz": np.asarray(self.frequency_hz, dtype=np.float32),
            "stage_log_psd": np.asarray(self.stage_log_psd, dtype=np.float32),
            "stage_counts": np.asarray(self.stage_counts, dtype=np.int64),
            "smooth_basis": np.asarray(self.smooth_basis, dtype=np.float32),
            "source_nuisance_coefficients": np.asarray(
                self.source_nuisance_coefficients, dtype=np.float32
            ),
            "coefficient_mean": np.asarray(self.coefficient_mean, dtype=np.float32),
            "coefficient_std": np.asarray(self.coefficient_std, dtype=np.float32),
            "metadata_json": np.asarray(json.dumps(self.metadata, ensure_ascii=False)),
        }
        if self.domain_stage_log_psd is not None and self.domain_names:
            payload["domain_names_json"] = np.asarray(
                json.dumps(list(self.domain_names), ensure_ascii=False)
            )
            payload["domain_stage_log_psd"] = np.asarray(
                self.domain_stage_log_psd, dtype=np.float32
            )
            if self.domain_stage_counts is not None:
                payload["domain_stage_counts"] = np.asarray(
                    self.domain_stage_counts, dtype=np.int64
                )
        np.savez_compressed(output, **payload)
        return output

    @classmethod
    def load(cls, path: str | Path) -> "StageConditionedSpectralArtifact":
        resolved = Path(path).resolve()
        with np.load(resolved, allow_pickle=False) as payload:
            required = {
                "frequency_hz",
                "stage_log_psd",
                "stage_counts",
                "smooth_basis",
                "source_nuisance_coefficients",
                "coefficient_mean",
                "coefficient_std",
                "metadata_json",
            }
            missing = required - set(payload.files)
            if missing:
                raise ValueError(f"Spectral artifact is missing fields: {sorted(missing)}")
            metadata = json.loads(str(np.asarray(payload["metadata_json"]).item()))
            domain_names: tuple[str, ...] = ()
            domain_stage_log_psd = None
            domain_stage_counts = None
            if "domain_names_json" in payload.files and "domain_stage_log_psd" in payload.files:
                domain_names = tuple(
                    str(item)
                    for item in json.loads(str(np.asarray(payload["domain_names_json"]).item()))
                )
                domain_stage_log_psd = np.asarray(
                    payload["domain_stage_log_psd"], dtype=np.float64
                )
                if "domain_stage_counts" in payload.files:
                    domain_stage_counts = np.asarray(
                        payload["domain_stage_counts"], dtype=np.int64
                    )
            artifact = cls(
                frequency_hz=np.asarray(payload["frequency_hz"], dtype=np.float64),
                stage_log_psd=np.asarray(payload["stage_log_psd"], dtype=np.float64),
                stage_counts=np.asarray(payload["stage_counts"], dtype=np.int64),
                smooth_basis=np.asarray(payload["smooth_basis"], dtype=np.float64),
                source_nuisance_coefficients=np.asarray(
                    payload["source_nuisance_coefficients"], dtype=np.float64
                ),
                coefficient_mean=np.asarray(payload["coefficient_mean"], dtype=np.float64),
                coefficient_std=np.asarray(payload["coefficient_std"], dtype=np.float64),
                metadata=metadata,
                domain_names=domain_names,
                domain_stage_log_psd=domain_stage_log_psd,
                domain_stage_counts=domain_stage_counts,
            )
        artifact.validate()
        return artifact

    def validate(self) -> None:
        frequency = np.asarray(self.frequency_hz)
        if frequency.ndim != 1 or frequency.size < 4 or np.any(np.diff(frequency) <= 0):
            raise ValueError("frequency_hz must be a strictly increasing vector")
        if self.stage_log_psd.ndim != 2 or self.stage_log_psd.shape[1] != frequency.size:
            raise ValueError("stage_log_psd must have shape (classes, frequencies)")
        if self.smooth_basis.ndim != 2 or self.smooth_basis.shape[0] != frequency.size:
            raise ValueError("smooth_basis must have shape (frequencies, coefficients)")
        if self.stage_counts.shape != (self.stage_log_psd.shape[0],):
            raise ValueError("stage_counts does not match the number of stage templates")
        n_coefficients = self.smooth_basis.shape[1]
        if self.coefficient_mean.shape != (n_coefficients,):
            raise ValueError("coefficient_mean has the wrong shape")
        if self.coefficient_std.shape != (n_coefficients,):
            raise ValueError("coefficient_std has the wrong shape")
        if self.source_nuisance_coefficients.ndim != 2 or (
            self.source_nuisance_coefficients.shape[1] != n_coefficients
        ):
            raise ValueError("source_nuisance_coefficients has the wrong shape")
        arrays = (
            frequency,
            self.stage_log_psd,
            self.smooth_basis,
            self.source_nuisance_coefficients,
            self.coefficient_mean,
            self.coefficient_std,
        )
        if not all(np.all(np.isfinite(array)) for array in arrays):
            raise ValueError("Spectral artifact contains non-finite values")
        if self.domain_stage_log_psd is not None:
            expected_shape = (
                len(self.domain_names),
                self.stage_log_psd.shape[0],
                frequency.size,
            )
            if self.domain_stage_log_psd.shape != expected_shape:
                raise ValueError(
                    "domain_stage_log_psd must have shape "
                    "(domains, classes, frequencies)"
                )
            if not np.all(np.isfinite(self.domain_stage_log_psd)):
                raise ValueError("domain_stage_log_psd contains non-finite values")
            if self.domain_stage_counts is not None and self.domain_stage_counts.shape != expected_shape[:2]:
                raise ValueError("domain_stage_counts must have shape (domains, classes)")


def db_to_log_power(value_db: float | np.ndarray) -> float | np.ndarray:
    """Convert a power ratio in decibels to a natural-log power ratio."""

    return np.asarray(value_db) * np.log(10.0) / 10.0


def log_power_to_db(value: float | np.ndarray) -> float | np.ndarray:
    """Convert a natural-log power ratio to decibels."""

    return np.asarray(value) * 10.0 / np.log(10.0)


def compute_log_psd(
    signal: np.ndarray,
    *,
    sampling_rate: float,
    nperseg: int = 512,
    overlap: float = 0.5,
    frequency_min: float = 0.3,
    frequency_max: float = 40.0,
    frequency_hz: np.ndarray | None = None,
    eps: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one channel-averaged Welch log-PSD vector per epoch.

    ``signal`` may have shape ``(epochs, samples)`` or
    ``(epochs, channels, samples)``.  When ``frequency_hz`` is supplied, the
    log spectra are interpolated to that exact artifact grid.
    """

    values = np.asarray(signal, dtype=np.float32)
    if values.ndim == 2:
        values = values[:, None, :]
    if values.ndim != 3:
        raise ValueError(f"Expected signal shape (E,T) or (E,C,T), got {values.shape}")
    if values.shape[0] < 1 or values.shape[-1] < 4:
        raise ValueError("Cannot compute a PSD from an empty or too-short signal")
    if sampling_rate <= 0 or not 0 <= overlap < 1 or eps <= 0:
        raise ValueError("Invalid sampling rate, overlap, or epsilon")

    segment = min(int(nperseg), int(values.shape[-1]))
    noverlap = min(segment - 1, int(round(segment * overlap)))
    frequency, psd = welch(
        values,
        fs=float(sampling_rate),
        window="hann",
        nperseg=segment,
        noverlap=noverlap,
        detrend="constant",
        scaling="density",
        axis=-1,
    )
    log_psd = np.log(np.maximum(psd.mean(axis=1), eps))

    if frequency_hz is None:
        mask = (frequency >= float(frequency_min)) & (frequency <= float(frequency_max))
        if int(mask.sum()) < 4:
            raise ValueError("Requested frequency range contains fewer than four Welch bins")
        return frequency[mask].astype(np.float64), log_psd[:, mask].astype(np.float64)

    target_frequency = np.asarray(frequency_hz, dtype=np.float64)
    if target_frequency.ndim != 1 or np.any(np.diff(target_frequency) <= 0):
        raise ValueError("frequency_hz must be a strictly increasing vector")
    if target_frequency[0] < frequency[0] or target_frequency[-1] > frequency[-1]:
        raise ValueError("frequency_hz lies outside the available Welch range")
    interpolated = np.stack(
        [np.interp(target_frequency, frequency, row) for row in log_psd], axis=0
    )
    return target_frequency, interpolated.astype(np.float64)


def build_bspline_basis(
    frequency_hz: np.ndarray,
    *,
    num_basis: int = 10,
    degree: int = 3,
) -> np.ndarray:
    """Build an open-uniform B-spline basis over the artifact frequencies."""

    frequency = np.asarray(frequency_hz, dtype=np.float64)
    if frequency.ndim != 1 or frequency.size < 4 or np.any(np.diff(frequency) <= 0):
        raise ValueError("frequency_hz must be strictly increasing")
    if degree < 1 or num_basis <= degree:
        raise ValueError("num_basis must be greater than the spline degree")
    internal_count = num_basis - degree - 1
    internal = (
        np.linspace(frequency[0], frequency[-1], internal_count + 2)[1:-1]
        if internal_count > 0
        else np.empty(0, dtype=np.float64)
    )
    knots = np.concatenate(
        [
            np.repeat(frequency[0], degree + 1),
            internal,
            np.repeat(frequency[-1], degree + 1),
        ]
    )
    basis = np.empty((frequency.size, num_basis), dtype=np.float64)
    eye = np.eye(num_basis, dtype=np.float64)
    for index in range(num_basis):
        basis[:, index] = BSpline(knots, eye[index], degree, extrapolate=False)(frequency)
    if not np.all(np.isfinite(basis)):
        raise RuntimeError("B-spline construction produced non-finite values")
    return basis


def project_smooth_curve(
    curve: np.ndarray,
    basis: np.ndarray,
    *,
    ridge: float = 1e-3,
    smoothness: float = 1.0,
    coefficient_prior_mean: np.ndarray | None = None,
    coefficient_prior_std: np.ndarray | None = None,
    coefficient_prior_weight: float = 0.0,
    frequency_fit_weight: np.ndarray | None = None,
    uncertain_zero_weight: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Project a frequency curve onto a regularized low-dimensional basis."""

    values = np.asarray(curve, dtype=np.float64).reshape(-1)
    design = np.asarray(basis, dtype=np.float64)
    if design.ndim != 2 or design.shape[0] != values.size:
        raise ValueError("basis and curve frequency dimensions do not match")
    if (
        ridge < 0
        or smoothness < 0
        or coefficient_prior_weight < 0
        or uncertain_zero_weight < 0
    ):
        raise ValueError("curve regularization weights must be non-negative")
    n_coefficients = design.shape[1]
    penalty = ridge * np.eye(n_coefficients, dtype=np.float64)
    if frequency_fit_weight is None:
        fit_weight = np.ones(values.size, dtype=np.float64)
    else:
        fit_weight = np.asarray(frequency_fit_weight, dtype=np.float64).reshape(-1)
        if fit_weight.shape != values.shape:
            raise ValueError("frequency_fit_weight has the wrong shape")
        if not np.all(np.isfinite(fit_weight)) or np.any(
            (fit_weight < 0.0) | (fit_weight > 1.0)
        ):
            raise ValueError("frequency_fit_weight must be finite and lie in [0, 1]")
    data_precision = design.T @ (fit_weight[:, None] * design)
    if uncertain_zero_weight > 0.0:
        data_precision += float(uncertain_zero_weight) * (
            design.T @ ((1.0 - fit_weight)[:, None] * design)
        )
    right_hand_side = design.T @ (fit_weight * values)
    if n_coefficients >= 3 and smoothness > 0:
        second_difference = np.diff(np.eye(n_coefficients), n=2, axis=0)
        penalty += smoothness * (second_difference.T @ second_difference)
    identity_basis = (
        design.shape[0] == design.shape[1]
        and smoothness == 0.0
        and np.allclose(design, np.eye(n_coefficients, dtype=np.float64), atol=0.0, rtol=0.0)
    )
    if coefficient_prior_weight > 0.0:
        if coefficient_prior_mean is None or coefficient_prior_std is None:
            raise ValueError(
                "coefficient_prior_mean and coefficient_prior_std are required "
                "when coefficient_prior_weight is positive"
            )
        prior_mean = np.asarray(coefficient_prior_mean, dtype=np.float64).reshape(-1)
        prior_std = np.asarray(coefficient_prior_std, dtype=np.float64).reshape(-1)
        if prior_mean.shape != (n_coefficients,) or prior_std.shape != (n_coefficients,):
            raise ValueError("coefficient prior arrays have the wrong shape")
        if not np.all(np.isfinite(prior_mean)) or not np.all(np.isfinite(prior_std)):
            raise ValueError("coefficient prior arrays must be finite")
        if np.any(prior_std <= 0.0):
            raise ValueError("coefficient_prior_std must be strictly positive")
        prior_precision = float(coefficient_prior_weight) / np.square(prior_std)
        penalty += np.diag(prior_precision)
        right_hand_side += prior_precision * prior_mean
    if identity_basis:
        # A true no-smoothing artifact uses one coefficient per frequency bin.
        # In that case data_precision + penalty is diagonal, so solving a
        # dense F x F system for every recording is exactly equivalent to the
        # element-wise closed form below but several orders of magnitude slower.
        diagonal = fit_weight + float(uncertain_zero_weight) * (1.0 - fit_weight)
        diagonal += float(ridge)
        if coefficient_prior_weight > 0.0:
            diagonal += prior_precision
        coefficients = right_hand_side / np.maximum(
            diagonal, np.finfo(np.float64).tiny
        )
        return coefficients.copy(), coefficients
    coefficients = np.linalg.solve(data_precision + penalty, right_hand_side)
    return design @ coefficients, coefficients


def _weighted_frequency_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Return a weighted median over epochs independently at each frequency."""

    spectra = np.asarray(values, dtype=np.float64)
    epoch_weights = np.asarray(weights, dtype=np.float64).reshape(-1)
    if spectra.ndim != 2 or spectra.shape[0] != epoch_weights.size:
        raise ValueError("weighted median inputs have incompatible shapes")
    if not np.all(np.isfinite(spectra)) or not np.all(np.isfinite(epoch_weights)):
        raise ValueError("weighted median inputs must be finite")
    if np.any(epoch_weights < 0.0) or float(epoch_weights.sum()) <= 0.0:
        raise ValueError("weighted median requires positive non-negative weights")
    order = np.argsort(spectra, axis=0)
    ordered_values = np.take_along_axis(spectra, order, axis=0)
    ordered_weights = np.take_along_axis(
        np.broadcast_to(epoch_weights[:, None], spectra.shape), order, axis=0
    )
    cumulative = np.cumsum(ordered_weights, axis=0)
    threshold = 0.5 * cumulative[-1]
    median_indices = np.argmax(cumulative >= threshold[None, :], axis=0)
    return ordered_values[median_indices, np.arange(spectra.shape[1])]


def _stage_equal_common_residual(
    spectra: np.ndarray,
    probabilities: np.ndarray,
    stage_templates: np.ndarray,
    *,
    probability_power: float,
    entropy_reliability_weight: float,
    min_effective_size: float,
    min_weight_mass: float,
    min_valid_stages: int,
    required_stage_index: int | None,
    consistency_weight: float,
    consistency_floor: float,
    consistency_mode: str,
) -> tuple[
    np.ndarray | None,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    str | None,
]:
    """Estimate one residual per stage and take an equal-stage robust center."""

    if probability_power <= 0.0 or entropy_reliability_weight < 0.0:
        raise ValueError("stage probability/reliability weights are invalid")
    if min_effective_size <= 0.0 or min_weight_mass < 0.0:
        raise ValueError("stage support thresholds are invalid")
    if consistency_weight < 0.0 or not 0.0 <= consistency_floor <= 1.0:
        raise ValueError("stage consistency parameters are invalid")
    if consistency_mode not in {"amplitude", "fit_weight"}:
        raise ValueError("stage consistency mode must be 'amplitude' or 'fit_weight'")
    num_classes = int(probabilities.shape[1])
    if not 1 <= min_valid_stages <= num_classes:
        raise ValueError("min_valid_stages is outside the available stage range")
    if required_stage_index is not None and not 0 <= required_stage_index < num_classes:
        raise ValueError("required_stage_index is outside the available stage range")
    tiny = np.finfo(np.float64).tiny
    normalized_entropy = -np.sum(
        probabilities * np.log(np.maximum(probabilities, tiny)), axis=1
    ) / np.log(float(num_classes))
    reliability = np.exp(-float(entropy_reliability_weight) * normalized_entropy)
    stage_weights = np.power(probabilities, float(probability_power)) * reliability[:, None]
    weight_mass = stage_weights.sum(axis=0)
    effective_size = np.square(weight_mass) / (
        np.square(stage_weights).sum(axis=0) + tiny
    )
    valid = (effective_size >= float(min_effective_size)) & (
        weight_mass >= float(min_weight_mass)
    )
    if required_stage_index is not None and not bool(valid[required_stage_index]):
        return None, effective_size, weight_mass, valid, None, "required_stage_invalid"
    if int(valid.sum()) < int(min_valid_stages):
        return None, effective_size, weight_mass, valid, None, "too_few_valid_stages"
    stage_residuals = []
    for stage in np.flatnonzero(valid):
        residual = spectra - stage_templates[int(stage)]
        stage_residuals.append(
            _weighted_frequency_median(residual, stage_weights[:, int(stage)])
        )
    stacked = np.stack(stage_residuals, axis=0)
    common = np.median(stacked, axis=0)
    if consistency_weight == 0.0:
        consistency = np.ones_like(common)
    else:
        dispersion = np.median(np.abs(stacked - common[None, :]), axis=0)
        ratio = dispersion / (np.abs(common) + 1e-6)
        consistency = np.exp(-float(consistency_weight) * np.minimum(ratio, 80.0))
        consistency = np.maximum(consistency, float(consistency_floor))
    if consistency_mode == "amplitude":
        common = common * consistency
    return common, effective_size, weight_mass, valid, consistency, None


def stage_discriminativity_protection(
    stage_templates: np.ndarray,
    *,
    weight: float,
    floor: float,
    normalization_quantile: float = 0.9,
) -> np.ndarray:
    """Return a soft correction weight that protects stage-discriminative frequencies."""

    templates = np.asarray(stage_templates, dtype=np.float64)
    if templates.ndim != 2:
        raise ValueError("stage_templates must have shape (classes, frequencies)")
    if weight < 0.0 or not 0.0 <= floor <= 1.0:
        raise ValueError("physiology protection parameters are invalid")
    if not 0.0 < normalization_quantile <= 1.0:
        raise ValueError("normalization_quantile must lie in (0, 1]")
    if weight == 0.0:
        return np.ones(templates.shape[1], dtype=np.float64)
    discriminativity = np.var(templates, axis=0, ddof=0)
    scale = float(np.quantile(discriminativity, normalization_quantile))
    if not np.isfinite(scale) or scale <= np.finfo(np.float64).eps:
        return np.ones(templates.shape[1], dtype=np.float64)
    normalized = discriminativity / scale
    protection = 1.0 / (1.0 + float(weight) * normalized)
    return np.maximum(protection, float(floor))


def _normalize_probabilities(probabilities: np.ndarray, num_classes: int) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != num_classes:
        raise ValueError(f"probabilities must have shape (epochs, {num_classes})")
    if not np.all(np.isfinite(values)) or np.any(values < 0):
        raise ValueError("probabilities must be finite and non-negative")
    denominator = values.sum(axis=1, keepdims=True)
    if np.any(denominator <= 0):
        raise ValueError("each probability row must have positive mass")
    return values / denominator


def stage_balanced_physiological_anchor(
    stage_templates: np.ndarray,
) -> np.ndarray:
    """Return the equal-class source physiological reference.

    Averaging the stage templates with exactly equal mass prevents source
    sleep-stage prevalence from defining the PASF reference.  This is the
    target-label-free anchor used by the primary nuisance estimator.
    """

    templates = np.asarray(stage_templates, dtype=np.float64)
    if templates.ndim != 2 or templates.shape[0] < 1 or templates.shape[1] < 1:
        raise ValueError("stage_templates must have shape (classes, frequencies)")
    if not np.all(np.isfinite(templates)):
        raise ValueError("stage_templates must be finite")
    return np.mean(templates, axis=0)


def hard_balanced_probability_residual(
    log_psd: np.ndarray,
    probabilities: np.ndarray,
    stage_templates: np.ndarray,
    *,
    require_all_stages: bool = True,
) -> tuple[np.ndarray | None, np.ndarray]:
    """Return a five-stage-equal residual using frozen-model hard labels.

    The estimator is

    ``mean_c median_{argmax p_t = c}(L_t) - mean_c(mu_c)``.

    It uses predictions only to balance target aggregation; it does not select
    a stage-matched template.  With ``require_all_stages=True`` an unsupported
    pseudo-stage yields ``None`` so a caller can conservatively apply no
    correction instead of changing the prescribed 1/5 weights.
    """

    spectra = np.asarray(log_psd, dtype=np.float64)
    templates = np.asarray(stage_templates, dtype=np.float64)
    if spectra.ndim != 2 or templates.ndim != 2:
        raise ValueError("log_psd and stage_templates must both be two-dimensional")
    if spectra.shape[1] != templates.shape[1]:
        raise ValueError("log_psd and stage_templates have different frequency dimensions")
    probs = _normalize_probabilities(probabilities, templates.shape[0])
    if probs.shape[0] != spectra.shape[0]:
        raise ValueError("log_psd and probabilities contain different epoch counts")
    hard_labels = np.argmax(probs, axis=1)
    counts = np.bincount(hard_labels, minlength=templates.shape[0]).astype(np.int64)
    if require_all_stages and np.any(counts == 0):
        return None, counts
    anchor = stage_balanced_physiological_anchor(templates)
    medians = np.broadcast_to(anchor, templates.shape).copy()
    for stage in range(templates.shape[0]):
        if counts[stage] > 0:
            medians[stage] = np.median(spectra[hard_labels == stage], axis=0)
    return np.mean(medians, axis=0) - anchor, counts


def cosine_template_weights(
    log_psd: np.ndarray,
    stage_templates: np.ndarray,
    *,
    temperature: float = 0.1,
    epsilon: float = 1e-8,
) -> np.ndarray:
    """Compute raw-log-PSD-only soft stage weights from centered cosine similarity."""

    spectra = np.asarray(log_psd, dtype=np.float64)
    templates = np.asarray(stage_templates, dtype=np.float64)
    if spectra.ndim != 2 or templates.ndim != 2:
        raise ValueError("log_psd and stage_templates must both be two-dimensional")
    if spectra.shape[1] != templates.shape[1]:
        raise ValueError("log_psd and stage_templates have different frequency dimensions")
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("cosine temperature must be finite and positive")
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("cosine epsilon must be finite and positive")

    def finite_standardize(values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        count = finite.sum(axis=1, keepdims=True)
        safe_count = np.maximum(count, 1)
        row_mean = np.where(
            count > 0,
            np.where(finite, values, 0.0).sum(axis=1, keepdims=True) / safe_count,
            0.0,
        )
        repaired = np.where(finite, values, row_mean)
        centered = repaired - repaired.mean(axis=1, keepdims=True)
        row_std = centered.std(axis=1, keepdims=True, ddof=0)
        return centered / np.maximum(row_std, float(epsilon))

    epoch_z = finite_standardize(spectra)
    template_z = finite_standardize(templates)
    numerator = epoch_z @ template_z.T
    epoch_norm = np.linalg.norm(epoch_z, axis=1, keepdims=True)
    template_norm = np.linalg.norm(template_z, axis=1, keepdims=True).T
    denominator = epoch_norm * template_norm
    similarity = numerator / np.maximum(denominator, float(epsilon))
    similarity = np.clip(np.nan_to_num(similarity, nan=0.0, posinf=1.0, neginf=-1.0), -1.0, 1.0)
    logits = similarity / float(temperature)
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    normalizer = weights.sum(axis=1, keepdims=True)
    invalid = (~np.isfinite(normalizer[:, 0])) | (normalizer[:, 0] <= 0.0)
    weights = weights / np.maximum(normalizer, float(epsilon))
    if np.any(invalid):
        weights[invalid] = 1.0 / float(templates.shape[0])
    weights = np.nan_to_num(
        weights,
        nan=1.0 / float(templates.shape[0]),
        posinf=1.0 / float(templates.shape[0]),
        neginf=1.0 / float(templates.shape[0]),
    )
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), float(epsilon))
    return weights


def centered_euclidean_template_weights(
    log_psd: np.ndarray,
    stage_templates: np.ndarray,
    *,
    temperature: float = 0.05,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Compute soft stage weights from mean-centered spectral MSE.

    Only the frequency-wise mean of each epoch/template is removed.  Unlike
    standardized cosine similarity, this deliberately retains the amplitude of
    stage-specific spectral contrasts after removing the overall log-power
    offset.  The distance is ``mean_f((L_centered - mu_centered) ** 2)`` and the
    returned weights are ``softmax(-distance / temperature)``.
    """

    spectra = np.asarray(log_psd, dtype=np.float64)
    templates = np.asarray(stage_templates, dtype=np.float64)
    if spectra.ndim != 2 or templates.ndim != 2:
        raise ValueError("log_psd and stage_templates must both be two-dimensional")
    if spectra.shape[1] != templates.shape[1]:
        raise ValueError("log_psd and stage_templates have different frequency dimensions")
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("centered Euclidean temperature must be finite and positive")
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")

    def finite_center(values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        count = finite.sum(axis=1, keepdims=True)
        safe_count = np.maximum(count, 1)
        row_mean = np.where(
            count > 0,
            np.where(finite, values, 0.0).sum(axis=1, keepdims=True) / safe_count,
            0.0,
        )
        repaired = np.where(finite, values, row_mean)
        return repaired - repaired.mean(axis=1, keepdims=True)

    epoch_centered = finite_center(spectra)
    template_centered = finite_center(templates)
    distance = np.mean(
        np.square(epoch_centered[:, None, :] - template_centered[None, :, :]),
        axis=2,
    )
    logits = -distance / float(temperature)
    logits -= np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    normalizer = weights.sum(axis=1, keepdims=True)
    invalid = (~np.isfinite(normalizer[:, 0])) | (normalizer[:, 0] <= 0.0)
    weights = weights / np.maximum(normalizer, float(epsilon))
    if np.any(invalid):
        weights[invalid] = 1.0 / float(templates.shape[0])
    weights = np.nan_to_num(
        weights,
        nan=1.0 / float(templates.shape[0]),
        posinf=1.0 / float(templates.shape[0]),
        neginf=1.0 / float(templates.shape[0]),
    )
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), float(epsilon))
    return weights


def discriminability_weighted_template_weights(
    log_psd: np.ndarray,
    stage_templates: np.ndarray,
    frequency_weights: np.ndarray,
    *,
    temperature: float = 0.05,
    epsilon: float = 1e-12,
) -> np.ndarray:
    """Compute soft stage weights from source-learned spectral discriminability.

    Epochs and templates are mean-centered over frequency, preserving the
    amplitude of stage-specific spectral contrasts while removing overall
    log-power offset. ``frequency_weights`` must be non-negative and is
    normalized to sum to one, so the distance remains a weighted mean squared
    error with a temperature scale comparable to the unweighted estimator.
    """

    spectra = np.asarray(log_psd, dtype=np.float64)
    templates = np.asarray(stage_templates, dtype=np.float64)
    weights_f = np.asarray(frequency_weights, dtype=np.float64).reshape(-1)
    if spectra.ndim != 2 or templates.ndim != 2:
        raise ValueError("log_psd and stage_templates must both be two-dimensional")
    if spectra.shape[1] != templates.shape[1]:
        raise ValueError("log_psd and stage_templates have different frequency dimensions")
    if weights_f.shape != (spectra.shape[1],):
        raise ValueError("frequency_weights has the wrong frequency dimension")
    if not np.all(np.isfinite(weights_f)) or np.any(weights_f < 0.0):
        raise ValueError("frequency_weights must be finite and non-negative")
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("discriminability temperature must be finite and positive")
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    weight_sum = float(weights_f.sum())
    if weight_sum <= 0.0:
        raise ValueError("frequency_weights must contain positive mass")
    weights_f = weights_f / weight_sum

    def finite_center(values: np.ndarray) -> np.ndarray:
        finite = np.isfinite(values)
        count = finite.sum(axis=1, keepdims=True)
        safe_count = np.maximum(count, 1)
        row_mean = np.where(
            count > 0,
            np.where(finite, values, 0.0).sum(axis=1, keepdims=True) / safe_count,
            0.0,
        )
        repaired = np.where(finite, values, row_mean)
        return repaired - repaired.mean(axis=1, keepdims=True)

    epoch_centered = finite_center(spectra)
    template_centered = finite_center(templates)
    distance = np.sum(
        np.square(epoch_centered[:, None, :] - template_centered[None, :, :])
        * weights_f[None, None, :],
        axis=2,
    )
    logits = -distance / float(temperature)
    logits -= np.max(logits, axis=1, keepdims=True)
    stage_weights = np.exp(logits)
    normalizer = stage_weights.sum(axis=1, keepdims=True)
    invalid = (~np.isfinite(normalizer[:, 0])) | (normalizer[:, 0] <= 0.0)
    stage_weights = stage_weights / np.maximum(normalizer, float(epsilon))
    if np.any(invalid):
        stage_weights[invalid] = 1.0 / float(templates.shape[0])
    stage_weights = np.nan_to_num(
        stage_weights,
        nan=1.0 / float(templates.shape[0]),
        posinf=1.0 / float(templates.shape[0]),
        neginf=1.0 / float(templates.shape[0]),
    )
    stage_weights /= np.maximum(
        stage_weights.sum(axis=1, keepdims=True),
        float(epsilon),
    )
    return stage_weights


def _finite_frequency_standardize(values: np.ndarray, epsilon: float = 1e-8) -> np.ndarray:
    """Standardize rows over frequency with NaN/Inf and zero-variance protection."""

    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("values must be two-dimensional")
    finite = np.isfinite(array)
    count = finite.sum(axis=1, keepdims=True)
    safe_count = np.maximum(count, 1)
    row_mean = np.where(
        count > 0,
        np.where(finite, array, 0.0).sum(axis=1, keepdims=True) / safe_count,
        0.0,
    )
    repaired = np.where(finite, array, row_mean)
    centered = repaired - repaired.mean(axis=1, keepdims=True)
    row_std = centered.std(axis=1, keepdims=True, ddof=0)
    return centered / np.maximum(row_std, float(epsilon))


def source_mixture_stage_templates(
    log_psd: np.ndarray,
    artifact: StageConditionedSpectralArtifact,
    *,
    temperature: float = 0.5,
    epsilon: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray]:
    """Mix source-domain stage templates using target-recording spectral cosine similarity.

    The target recording is represented by its epoch-median log-PSD, while each
    source domain is represented by its stage-equal average template.  Similarity
    is computed after frequency-wise standardization, so global power gain has
    little influence on the source-domain weights.
    """

    artifact.validate()
    spectra = np.asarray(log_psd, dtype=np.float64)
    if spectra.ndim != 2 or spectra.shape[1] != artifact.frequency_hz.size:
        raise ValueError("log_psd has the wrong shape for this artifact")
    if artifact.domain_stage_log_psd is None or len(artifact.domain_names) == 0:
        raise ValueError(
            "source_mixture template mode requires an artifact rebuilt with "
            "domain_stage_log_psd"
        )
    if not np.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("source mixture temperature must be finite and positive")
    if not np.isfinite(epsilon) or epsilon <= 0.0:
        raise ValueError("epsilon must be finite and positive")

    target_profile = np.nanmedian(
        np.nan_to_num(spectra, nan=np.nan, posinf=np.nan, neginf=np.nan),
        axis=0,
    )
    if not np.all(np.isfinite(target_profile)):
        target_profile = np.nan_to_num(target_profile, nan=0.0, posinf=0.0, neginf=0.0)
    domain_templates = np.asarray(artifact.domain_stage_log_psd, dtype=np.float64)
    domain_profiles = domain_templates.mean(axis=1)
    target_z = _finite_frequency_standardize(target_profile[None, :], epsilon=epsilon)
    domain_z = _finite_frequency_standardize(domain_profiles, epsilon=epsilon)
    numerator = target_z @ domain_z.T
    denominator = (
        np.linalg.norm(target_z, axis=1, keepdims=True)
        * np.linalg.norm(domain_z, axis=1, keepdims=True).T
    )
    similarity = numerator.reshape(-1) / np.maximum(denominator.reshape(-1), float(epsilon))
    similarity = np.clip(
        np.nan_to_num(similarity, nan=0.0, posinf=1.0, neginf=-1.0),
        -1.0,
        1.0,
    )
    logits = similarity / float(temperature)
    logits -= float(np.max(logits))
    weights = np.exp(logits)
    normalizer = float(weights.sum())
    if not np.isfinite(normalizer) or normalizer <= 0.0:
        weights = np.full(domain_templates.shape[0], 1.0 / domain_templates.shape[0])
    else:
        weights = weights / normalizer
    weights = np.nan_to_num(
        weights,
        nan=1.0 / float(domain_templates.shape[0]),
        posinf=1.0 / float(domain_templates.shape[0]),
        neginf=1.0 / float(domain_templates.shape[0]),
    )
    weights /= np.maximum(weights.sum(), float(epsilon))
    mixed = np.tensordot(weights, domain_templates, axes=(0, 0))
    return np.asarray(mixed, dtype=np.float64), np.asarray(weights, dtype=np.float64)


def infer_recording_nuisance(
    log_psd: np.ndarray,
    probabilities: np.ndarray | None,
    artifact: StageConditionedSpectralArtifact,
    *,
    ridge: float = 1e-3,
    smoothness: float = 1.0,
    max_correction_db: float = 6.0,
    coefficient_prior_weight: float = 0.0,
    stage_equal: bool = False,
    stage_probability_power: float = 2.0,
    entropy_reliability_weight: float = 2.0,
    min_stage_effective_size: float = 10.0,
    min_stage_weight_mass: float = 3.0,
    min_valid_stages: int = 3,
    required_stage_index: int | None = 2,
    stage_consistency_weight: float = 0.0,
    stage_consistency_floor: float = 0.0,
    stage_consistency_mode: str = "amplitude",
    physiology_protection_weight: float = 0.0,
    physiology_protection_floor: float = 0.25,
    physiology_zero_weight: float = 1.0,
    physiology_weight: str = "uniform",
    cosine_temperature: float = 0.1,
    centered_euclidean_temperature: float = 0.05,
    stage_discriminability_weights: np.ndarray | None = None,
    discriminability_temperature: float = 0.05,
    template_mode: str = "global",
    source_mixture_temperature: float = 0.5,
) -> NuisanceEstimate:
    """Infer the persistent smooth residual shared by one recording.

    The default ``uniform`` mode is nuisance-centric: it uses one fixed,
    stage-balanced source anchor and never consumes target predictions.
    Probability, cosine, feature-cosine, stage-equal, source-mixture, and
    coefficient-prior options are retained for controlled extension studies.
    """

    artifact.validate()
    spectra = np.asarray(log_psd, dtype=np.float64)
    if spectra.ndim != 2 or spectra.shape[1] != artifact.frequency_hz.size:
        raise ValueError("log_psd has the wrong shape for this artifact")
    weight_mode = str(physiology_weight).strip().lower()
    template_mode_normalized = str(template_mode).strip().lower()
    consistency_mode = str(stage_consistency_mode).strip().lower()
    if consistency_mode not in {"amplitude", "fit_weight"}:
        raise ValueError("stage_consistency_mode must be 'amplitude' or 'fit_weight'")
    if template_mode_normalized in {"global_expected_template", "global"}:
        stage_templates = artifact.stage_log_psd
        source_mixture_weights = None
    elif template_mode_normalized in {"source_mixture", "source-mixture", "mixture"}:
        stage_templates, source_mixture_weights = source_mixture_stage_templates(
            spectra,
            artifact,
            temperature=source_mixture_temperature,
        )
    else:
        raise ValueError("template_mode must be 'global' or 'source_mixture'")
    if weight_mode == "probability":
        if probabilities is None:
            raise ValueError("probabilities are required in probability physiology mode")
        probs = _normalize_probabilities(probabilities, artifact.num_classes)
    elif weight_mode in {
        "hard_balanced_probability",
        "hard-balanced-probability",
        "hard_balanced",
        "hard-balanced",
    }:
        if probabilities is None:
            raise ValueError("probabilities are required in hard-balanced physiology mode")
        normalized = _normalize_probabilities(probabilities, artifact.num_classes)
        hard = np.argmax(normalized, axis=1)
        probs = np.eye(artifact.num_classes, dtype=np.float64)[hard]
    elif weight_mode in {
        "hard_template_probability",
        "hard-template-probability",
        "hard_template_marginal",
        "hard-template-marginal",
    }:
        if probabilities is None:
            raise ValueError("probabilities are required in hard-template physiology mode")
        normalized = _normalize_probabilities(probabilities, artifact.num_classes)
        hard = np.argmax(normalized, axis=1)
        probs = np.eye(artifact.num_classes, dtype=np.float64)[hard]
    elif weight_mode == "cosine":
        probs = cosine_template_weights(
            spectra,
            stage_templates,
            temperature=cosine_temperature,
        )
    elif weight_mode in {"centered_euclidean", "centered-euclidean"}:
        probs = centered_euclidean_template_weights(
            spectra,
            stage_templates,
            temperature=centered_euclidean_temperature,
        )
    elif weight_mode in {
        "discriminability_weighted",
        "discriminability-weighted",
    }:
        if stage_discriminability_weights is None:
            raise ValueError(
                "stage_discriminability_weights are required in "
                "discriminability_weighted physiology mode"
            )
        probs = discriminability_weighted_template_weights(
            spectra,
            stage_templates,
            stage_discriminability_weights,
            temperature=discriminability_temperature,
        )
    elif weight_mode in {"feature_cosine", "feature-cosine"}:
        if probabilities is None:
            raise ValueError("precomputed feature-cosine weights are required in feature_cosine physiology mode")
        probs = _normalize_probabilities(probabilities, artifact.num_classes)
    elif weight_mode in {"uniform", "stage_balanced", "stage-balanced"}:
        probs = np.full(
            (spectra.shape[0], artifact.num_classes),
            1.0 / float(artifact.num_classes),
            dtype=np.float64,
        )
    elif weight_mode in {"none", "no_template", "no-template"}:
        # Deliberately remove the source physiological template while retaining
        # the same record-level estimator and correction machinery.  With all
        # templates set to zero, the residual is exactly the record median
        # log-PSD.  Uniform placeholder weights keep the array contract intact
        # but do not contribute to the expected spectrum.
        stage_templates = np.zeros_like(stage_templates)
        probs = np.full(
            (spectra.shape[0], artifact.num_classes),
            1.0 / float(artifact.num_classes),
            dtype=np.float64,
        )
    else:
        raise ValueError(
            "physiology_weight must be 'probability', 'cosine', "
            "'centered_euclidean', 'discriminability_weighted', "
            "'feature_cosine', 'uniform', "
            "'stage_balanced', 'hard_balanced_probability', "
            "'hard_template_probability', or 'none'"
        )
    if probs.shape[0] != spectra.shape[0]:
        raise ValueError("log_psd and probabilities contain different epoch counts")
    effective_size = None
    weight_mass = None
    valid_stages = None
    stage_consistency = None
    fallback_reason = None
    use_coefficient_prior = True
    hard_balanced_mode = weight_mode in {
        "hard_balanced_probability",
        "hard-balanced-probability",
        "hard_balanced",
        "hard-balanced",
    }
    if hard_balanced_mode:
        residual_median, hard_counts = hard_balanced_probability_residual(
            spectra,
            probs,
            stage_templates,
            require_all_stages=True,
        )
        valid_stages = hard_counts > 0
        effective_size = hard_counts.astype(np.float64)
        weight_mass = hard_counts.astype(np.float64)
        if residual_median is None:
            residual_median = np.zeros(spectra.shape[1], dtype=np.float64)
            fallback_reason = "missing_hard_pseudostage"
            use_coefficient_prior = False
    elif stage_equal:
        (
            residual_median,
            effective_size,
            weight_mass,
            valid_stages,
            stage_consistency,
            fallback_reason,
        ) = (
            _stage_equal_common_residual(
                spectra,
                probs,
                stage_templates,
                probability_power=stage_probability_power,
                entropy_reliability_weight=entropy_reliability_weight,
                min_effective_size=min_stage_effective_size,
                min_weight_mass=min_stage_weight_mass,
                min_valid_stages=min_valid_stages,
                required_stage_index=required_stage_index,
                consistency_weight=stage_consistency_weight,
                consistency_floor=stage_consistency_floor,
                consistency_mode=consistency_mode,
            )
        )
        if residual_median is None:
            residual_median = np.zeros(spectra.shape[1], dtype=np.float64)
            # Insufficient stage support means "do not correct".  In particular,
            # do not let a non-zero source prior manufacture a nuisance curve.
            use_coefficient_prior = False
    else:
        if weight_mode in {"uniform", "stage_balanced", "stage-balanced"}:
            # Make the primary formulation explicit instead of expressing the
            # same fixed anchor as a per-epoch matrix multiplication.
            anchor = stage_balanced_physiological_anchor(stage_templates)
            expected_stage_spectrum = np.broadcast_to(anchor, spectra.shape)
        else:
            expected_stage_spectrum = probs @ stage_templates
        residual = spectra - expected_stage_spectrum
        residual_median = np.median(residual, axis=0)
    physiology_protection = stage_discriminativity_protection(
        stage_templates,
        weight=physiology_protection_weight,
        floor=physiology_protection_floor,
    )
    frequency_fit_weight = physiology_protection
    if (
        stage_equal
        and consistency_mode == "fit_weight"
        and stage_consistency is not None
        and stage_consistency_weight > 0.0
    ):
        frequency_fit_weight = physiology_protection * stage_consistency
    projected, coefficients = project_smooth_curve(
        residual_median,
        artifact.smooth_basis,
        ridge=ridge,
        smoothness=smoothness,
        coefficient_prior_mean=artifact.coefficient_mean,
        coefficient_prior_std=artifact.coefficient_std,
        coefficient_prior_weight=(coefficient_prior_weight if use_coefficient_prior else 0.0),
        frequency_fit_weight=frequency_fit_weight,
        uncertain_zero_weight=physiology_zero_weight,
    )
    limit = float(db_to_log_power(max_correction_db))
    clipped = np.clip(projected, -limit, limit)
    clipped_fraction = float(np.mean(np.abs(projected) > limit))
    curve_db = np.asarray(log_power_to_db(clipped), dtype=np.float64)

    z_norm: float | None = None
    if artifact.coefficient_mean.size == coefficients.size:
        scale = np.maximum(artifact.coefficient_std, 1e-4)
        z_norm = float(np.sqrt(np.mean(((coefficients - artifact.coefficient_mean) / scale) ** 2)))
    return NuisanceEstimate(
        curve_log_power=clipped,
        coefficients=coefficients,
        residual_median=residual_median,
        clipped_fraction=clipped_fraction,
        rms_db=float(np.sqrt(np.mean(curve_db**2))),
        max_abs_db=float(np.max(np.abs(curve_db))),
        coefficient_z_norm=z_norm,
        inference_mode=(
            "record_median_no_template"
            if weight_mode in {"none", "no_template", "no-template"}
            else (
                (
                    "stage_equal_common"
                    if stage_equal
                    else (
                        "stage_balanced_anchor"
                        if weight_mode in {"uniform", "stage_balanced", "stage-balanced"}
                        else (
                            "hard_pseudostage_equal"
                            if hard_balanced_mode
                            else (
                                "hard_pseudostage_template_global_median"
                                if weight_mode
                                in {
                                    "hard_template_probability",
                                    "hard-template-probability",
                                    "hard_template_marginal",
                                    "hard-template-marginal",
                                }
                                else "epoch_weighted_template_extension"
                            )
                        )
                    )
                )
                if template_mode_normalized in {"global_expected_template", "global"}
                else ("stage_equal_source_mixture" if stage_equal else "source_mixture_template")
            )
        ),
        valid_stage_count=(None if valid_stages is None else int(valid_stages.sum())),
        stage_effective_size_min=(
            None
            if effective_size is None or valid_stages is None or not np.any(valid_stages)
            else float(np.min(effective_size[valid_stages]))
        ),
        stage_effective_size_mean=(
            None
            if effective_size is None or valid_stages is None or not np.any(valid_stages)
            else float(np.mean(effective_size[valid_stages]))
        ),
        stage_weight_mass_min=(
            None
            if weight_mass is None or valid_stages is None or not np.any(valid_stages)
            else float(np.min(weight_mass[valid_stages]))
        ),
        stage_consistency_mode=consistency_mode,
        stage_consistency_mean=(
            None if stage_consistency is None else float(np.mean(stage_consistency))
        ),
        stage_consistency_min=(
            None if stage_consistency is None else float(np.min(stage_consistency))
        ),
        physiology_protection_mean=float(np.mean(physiology_protection)),
        physiology_protection_min=float(np.min(physiology_protection)),
        physiology_weight_mode=weight_mode,
        physiology_weight_entropy_mean=float(
            np.mean(-np.sum(probs * np.log(np.maximum(probs, np.finfo(np.float64).tiny)), axis=1))
        ),
        physiology_template_mode=(
            "none"
            if weight_mode in {"none", "no_template", "no-template"}
            else template_mode_normalized
        ),
        source_mixture_entropy=(
            None
            if source_mixture_weights is None
            else float(
                -np.sum(
                    source_mixture_weights
                    * np.log(np.maximum(source_mixture_weights, np.finfo(np.float64).tiny))
                )
            )
        ),
        source_mixture_max_weight=(
            None if source_mixture_weights is None else float(np.max(source_mixture_weights))
        ),
        source_mixture_domains=(
            None
            if source_mixture_weights is None
            else tuple(str(name) for name in artifact.domain_names)
        ),
        source_mixture_weights=(
            None
            if source_mixture_weights is None
            else tuple(float(value) for value in source_mixture_weights)
        ),
        fallback_reason=fallback_reason,
    )


def infer_persistent_smooth_nuisance(
    log_psd: np.ndarray,
    artifact: StageConditionedSpectralArtifact,
    *,
    ridge: float = 1e-3,
    smoothness: float = 1.0,
    max_correction_db: float = 6.0,
) -> NuisanceEstimate:
    """Run the compact primary PASF estimator.

    This convenience entry point exposes only the three active main-method
    choices: the fixed stage-balanced reference (defined by ``artifact``),
    smooth persistent nuisance estimation, and a safety clip.  It fixes the
    source coefficient prior to zero and has no target-prediction input.
    Use :func:`infer_recording_nuisance` explicitly for appendix extensions.
    """

    return infer_recording_nuisance(
        log_psd,
        None,
        artifact,
        ridge=ridge,
        smoothness=smoothness,
        max_correction_db=max_correction_db,
        coefficient_prior_weight=0.0,
        stage_equal=False,
        physiology_protection_weight=0.0,
        physiology_weight="uniform",
        template_mode="global",
    )


def apply_log_psd_correction(
    signal: np.ndarray,
    *,
    sampling_rate: float,
    frequency_hz: np.ndarray,
    nuisance_log_power: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """Invert a log-power nuisance curve while preserving the signal phase."""

    values = np.asarray(signal, dtype=np.float32)
    squeeze_channel = values.ndim == 2
    if squeeze_channel:
        values = values[:, None, :]
    if values.ndim != 3:
        raise ValueError(f"Expected signal shape (E,T) or (E,C,T), got {values.shape}")
    if not 0 <= strength <= 1:
        raise ValueError("strength must be in [0, 1]")
    source_frequency = np.asarray(frequency_hz, dtype=np.float64)
    curve = np.asarray(nuisance_log_power, dtype=np.float64).reshape(-1)
    if curve.shape != source_frequency.shape:
        raise ValueError("nuisance_log_power and frequency_hz must have the same shape")
    input_frequency = np.fft.rfftfreq(values.shape[-1], d=1.0 / float(sampling_rate))
    # Outside the modeled 0.3--40 Hz band, use the nearest boundary value.  A
    # smooth boundary avoids a discontinuity in the correction response.
    interpolated = np.interp(input_frequency, source_frequency, curve)
    amplitude_gain = np.exp(-0.5 * float(strength) * interpolated)
    spectrum = np.fft.rfft(values.astype(np.float64), axis=-1)
    corrected = np.fft.irfft(
        spectrum * amplitude_gain.reshape(1, 1, -1),
        n=values.shape[-1],
        axis=-1,
    ).astype(np.float32)
    return corrected[:, 0] if squeeze_channel else corrected


def fit_stage_conditioned_artifact(
    records: Iterable[SourceSpectralRecord],
    *,
    frequency_hz: np.ndarray,
    num_classes: int = 5,
    num_basis: int = 10,
    decomposition_iterations: int = 3,
    ridge: float = 1e-3,
    smoothness: float = 1.0,
    max_source_nuisance_db: float = 8.0,
    metadata: dict[str, Any] | None = None,
) -> StageConditionedSpectralArtifact:
    """Fit source stage templates while factoring out recording-level style."""

    source_records = list(records)
    if not source_records:
        raise ValueError("At least one source spectral record is required")
    frequency = np.asarray(frequency_hz, dtype=np.float64)
    basis = build_bspline_basis(frequency, num_basis=num_basis)
    prepared: list[SourceSpectralRecord] = []
    for record in source_records:
        spectra = np.asarray(record.log_psd, dtype=np.float64)
        labels = np.asarray(record.labels, dtype=np.int64).reshape(-1)
        if spectra.ndim != 2 or spectra.shape != (labels.size, frequency.size):
            raise ValueError(f"Source record {record.recording_id} has inconsistent shapes")
        valid = (labels >= 0) & (labels < num_classes) & np.all(np.isfinite(spectra), axis=1)
        if np.any(valid):
            prepared.append(
                SourceSpectralRecord(
                    recording_id=str(record.recording_id),
                    domain=str(record.domain),
                    log_psd=spectra[valid],
                    labels=labels[valid],
                )
            )
    if not prepared:
        raise ValueError("No valid source spectra remain after validation")

    stage_counts = np.zeros(num_classes, dtype=np.int64)
    templates = np.empty((num_classes, frequency.size), dtype=np.float64)
    global_template = np.mean(np.concatenate([record.log_psd for record in prepared]), axis=0)
    for stage in range(num_classes):
        pieces = [record.log_psd[record.labels == stage] for record in prepared]
        pieces = [piece for piece in pieces if piece.size]
        if not pieces:
            templates[stage] = global_template
            continue
        joined = np.concatenate(pieces, axis=0)
        stage_counts[stage] = int(joined.shape[0])
        templates[stage] = np.mean(joined, axis=0)

    limit = float(db_to_log_power(max_source_nuisance_db))
    iterations = max(0, int(decomposition_iterations))
    nuisance_curves = np.zeros((len(prepared), frequency.size), dtype=np.float64)
    nuisance_coefficients = np.zeros((len(prepared), num_basis), dtype=np.float64)
    for _ in range(iterations):
        raw_curves: list[np.ndarray] = []
        raw_coefficients: list[np.ndarray] = []
        for record in prepared:
            expected = templates[record.labels]
            residual_location = np.median(record.log_psd - expected, axis=0)
            curve, coefficients = project_smooth_curve(
                residual_location,
                basis,
                ridge=ridge,
                smoothness=smoothness,
            )
            raw_curves.append(np.clip(curve, -limit, limit))
            raw_coefficients.append(coefficients)
        raw_curve_array = np.stack(raw_curves)
        raw_coefficient_array = np.stack(raw_coefficients)
        # Fix the additive identifiability ambiguity by making the average
        # source recording nuisance zero.  The offset is absorbed by the stage
        # templates on the next update.
        nuisance_curves = raw_curve_array - raw_curve_array.mean(axis=0, keepdims=True)
        nuisance_coefficients = (
            raw_coefficient_array - raw_coefficient_array.mean(axis=0, keepdims=True)
        )
        for stage in range(num_classes):
            corrected_pieces = [
                record.log_psd[record.labels == stage] - nuisance_curves[index]
                for index, record in enumerate(prepared)
                if np.any(record.labels == stage)
            ]
            if corrected_pieces:
                templates[stage] = np.mean(np.concatenate(corrected_pieces, axis=0), axis=0)

    # Re-estimate final source nuisance coefficients against the final stage
    # templates for support diagnostics at target time.
    final_curves: list[np.ndarray] = []
    final_coefficients: list[np.ndarray] = []
    for record in prepared:
        residual_location = np.median(record.log_psd - templates[record.labels], axis=0)
        curve, coefficients = project_smooth_curve(
            residual_location,
            basis,
            ridge=ridge,
            smoothness=smoothness,
        )
        final_curves.append(np.clip(curve, -limit, limit))
        final_coefficients.append(coefficients)
    final_curve_array = np.stack(final_curves)
    final_coefficient_array = np.stack(final_coefficients)
    nuisance_curves = final_curve_array - final_curve_array.mean(axis=0, keepdims=True)
    nuisance_coefficients = (
        final_coefficient_array - final_coefficient_array.mean(axis=0, keepdims=True)
    )
    coefficient_mean = nuisance_coefficients.mean(axis=0)
    coefficient_std = nuisance_coefficients.std(axis=0, ddof=0)
    positive_std = coefficient_std[coefficient_std > 1e-6]
    fallback_scale = float(np.median(positive_std)) if positive_std.size else 1.0
    coefficient_std = np.maximum(coefficient_std, max(1e-4, 0.05 * fallback_scale))

    domain_names = tuple(sorted({record.domain for record in prepared}))
    domain_stage_templates = np.empty(
        (len(domain_names), num_classes, frequency.size),
        dtype=np.float64,
    )
    domain_stage_counts = np.zeros((len(domain_names), num_classes), dtype=np.int64)
    for domain_idx, domain in enumerate(domain_names):
        for stage in range(num_classes):
            pieces = [
                record.log_psd[record.labels == stage] - nuisance_curves[index]
                for index, record in enumerate(prepared)
                if record.domain == domain and np.any(record.labels == stage)
            ]
            if pieces:
                joined = np.concatenate(pieces, axis=0)
                domain_stage_counts[domain_idx, stage] = int(joined.shape[0])
                domain_stage_templates[domain_idx, stage] = np.mean(joined, axis=0)
            else:
                # Keep the source-mixture tensor complete and finite.  A missing
                # stage in one source domain falls back to the global source
                # physiological stage template rather than inventing a curve.
                domain_stage_templates[domain_idx, stage] = templates[stage]

    payload = {
        "algorithm": "stage_conditioned_night_spectral_nuisance_v1",
        "stage_names": list(STAGE_NAMES[:num_classes]),
        "num_source_records": len(prepared),
        "source_domains": sorted({record.domain for record in prepared}),
        "num_basis": int(num_basis),
        "decomposition_iterations": int(iterations),
        "ridge": float(ridge),
        "smoothness": float(smoothness),
        "max_source_nuisance_db": float(max_source_nuisance_db),
        "mean_source_nuisance_rms_db": float(
            np.mean(np.sqrt(np.mean(np.asarray(log_power_to_db(nuisance_curves)) ** 2, axis=1)))
        ),
        **(metadata or {}),
    }
    artifact = StageConditionedSpectralArtifact(
        frequency_hz=frequency,
        stage_log_psd=templates,
        stage_counts=stage_counts,
        smooth_basis=basis,
        source_nuisance_coefficients=nuisance_coefficients,
        coefficient_mean=coefficient_mean,
        coefficient_std=coefficient_std,
        metadata=payload,
        domain_names=domain_names,
        domain_stage_log_psd=domain_stage_templates,
        domain_stage_counts=domain_stage_counts,
    )
    artifact.validate()
    return artifact


def nuisance_to_dict(estimate: NuisanceEstimate) -> dict[str, Any]:
    """Return JSON-safe scalar diagnostics for one estimate."""

    payload = asdict(estimate)
    payload.pop("curve_log_power")
    payload.pop("coefficients")
    payload.pop("residual_median")
    return payload
