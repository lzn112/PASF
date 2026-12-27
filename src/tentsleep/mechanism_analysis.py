from __future__ import annotations

"""Statistical helpers for PASF recording-nuisance mechanism experiments."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CurveMetrics:
    pearson: np.ndarray
    cosine: np.ndarray
    derivative_pearson: np.ndarray
    rmse_db: np.ndarray
    r2_centered: np.ndarray
    mse_gain_vs_zero: np.ndarray


@dataclass(frozen=True)
class CoupledCompositionSample:
    """One coupled BaseA/BaseB/N3-heavy context draw."""

    base_a: np.ndarray
    base_b: np.ndarray
    n3_heavy: np.ndarray


@dataclass(frozen=True)
class StageResidualDecomposition:
    """Full-recording stage residual medians and their stage-equal center."""

    stage_medians: np.ndarray
    stage_equal_mean: np.ndarray
    deviations: np.ndarray
    stage_counts: np.ndarray


@dataclass(frozen=True)
class SplitHalfResidualCurves:
    """Disjoint within-stage residual medians for repeated split halves."""

    half_a: np.ndarray
    half_b: np.ndarray
    indices_a: np.ndarray
    indices_b: np.ndarray


def stage_residual_decomposition(
    log_psd: np.ndarray,
    labels: np.ndarray,
    stage_templates: np.ndarray,
) -> StageResidualDecomposition:
    """Decompose stage-matched residuals into shared and stage-specific curves."""

    spectra = np.asarray(log_psd, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    templates = np.asarray(stage_templates, dtype=np.float64)
    if spectra.ndim != 2 or target.shape[0] != spectra.shape[0]:
        raise ValueError("log_psd and labels have incompatible shapes")
    if templates.ndim != 2 or templates.shape[1] != spectra.shape[1]:
        raise ValueError("stage_templates and log_psd have incompatible shapes")
    if not np.all(np.isfinite(spectra)) or not np.all(np.isfinite(templates)):
        raise ValueError("log_psd and stage_templates must be finite")
    if np.any((target < 0) | (target >= templates.shape[0])):
        raise ValueError("labels contain an invalid stage index")

    counts = np.bincount(target, minlength=templates.shape[0]).astype(np.int64)
    medians = np.empty_like(templates)
    for stage in range(templates.shape[0]):
        if counts[stage] == 0:
            raise ValueError(f"stage {stage} has no epochs")
        medians[stage] = np.median(
            spectra[target == stage] - templates[stage][None, :], axis=0
        )
    center = medians.mean(axis=0)
    return StageResidualDecomposition(
        stage_medians=medians,
        stage_equal_mean=center,
        deviations=medians - center[None, :],
        stage_counts=counts,
    )


def split_half_stage_residual_curves(
    log_psd: np.ndarray,
    labels: np.ndarray,
    stage_templates: np.ndarray,
    *,
    half_size: int,
    resamples: int,
    rng: np.random.Generator,
) -> SplitHalfResidualCurves:
    """Sample disjoint equal-size halves and compute stage-matched medians."""

    spectra = np.asarray(log_psd, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    templates = np.asarray(stage_templates, dtype=np.float64)
    if spectra.ndim != 2 or target.shape[0] != spectra.shape[0]:
        raise ValueError("log_psd and labels have incompatible shapes")
    if templates.ndim != 2 or templates.shape[1] != spectra.shape[1]:
        raise ValueError("stage_templates and log_psd have incompatible shapes")
    if not np.all(np.isfinite(spectra)) or not np.all(np.isfinite(templates)):
        raise ValueError("log_psd and stage_templates must be finite")
    if np.any((target < 0) | (target >= templates.shape[0])):
        raise ValueError("labels contain an invalid stage index")
    if half_size < 1 or resamples < 1:
        raise ValueError("half_size and resamples must be positive")

    required = 2 * int(half_size)
    shape = (int(resamples), templates.shape[0], spectra.shape[1])
    index_shape = (int(resamples), templates.shape[0], int(half_size))
    half_a = np.empty(shape, dtype=np.float64)
    half_b = np.empty(shape, dtype=np.float64)
    indices_a = np.empty(index_shape, dtype=np.int64)
    indices_b = np.empty(index_shape, dtype=np.int64)
    for stage in range(templates.shape[0]):
        candidates = np.flatnonzero(target == stage)
        if candidates.size < required:
            raise ValueError(
                f"stage {stage} has {candidates.size} epochs, fewer than required {required}"
            )
        for replicate in range(int(resamples)):
            selected = rng.choice(candidates, size=required, replace=False)
            selected_a = selected[:half_size]
            selected_b = selected[half_size:]
            indices_a[replicate, stage] = selected_a
            indices_b[replicate, stage] = selected_b
            half_a[replicate, stage] = np.median(
                spectra[selected_a] - templates[stage][None, :], axis=0
            )
            half_b[replicate, stage] = np.median(
                spectra[selected_b] - templates[stage][None, :], axis=0
            )
    return SplitHalfResidualCurves(
        half_a=half_a,
        half_b=half_b,
        indices_a=indices_a,
        indices_b=indices_b,
    )


def split_half_pair_distances(
    half_a: np.ndarray,
    half_b: np.ndarray,
    *,
    log_power_to_db_scale: float = 10.0 / np.log(10.0),
) -> dict[str, np.ndarray]:
    """Return matched-scale between-stage and same-stage split-half RMS."""

    first = np.asarray(half_a, dtype=np.float64)
    second = np.asarray(half_b, dtype=np.float64)
    if first.shape != second.shape or first.ndim != 3:
        raise ValueError("half_a and half_b must share shape (resamples, stages, frequencies)")
    if first.shape[1] < 2 or first.shape[2] < 1:
        raise ValueError("split-half curves need at least two stages and one frequency")
    if not np.all(np.isfinite(first)) or not np.all(np.isfinite(second)):
        raise ValueError("split-half curves must be finite")

    pairs = np.asarray(
        [
            (stage_a, stage_b)
            for stage_a in range(first.shape[1])
            for stage_b in range(stage_a + 1, first.shape[1])
        ],
        dtype=np.int64,
    )
    scale = float(log_power_to_db_scale)

    def rms_db(values: np.ndarray) -> np.ndarray:
        return np.sqrt(np.mean(np.square(values * scale), axis=-1))

    between = np.empty((first.shape[0], pairs.shape[0]), dtype=np.float64)
    split = np.empty_like(between)
    for pair_index, (stage_a, stage_b) in enumerate(pairs):
        between[:, pair_index] = 0.5 * (
            rms_db(first[:, stage_a] - first[:, stage_b])
            + rms_db(second[:, stage_a] - second[:, stage_b])
        )
        split[:, pair_index] = 0.5 * (
            rms_db(first[:, stage_a] - second[:, stage_a])
            + rms_db(first[:, stage_b] - second[:, stage_b])
        )
    return {
        "stage_a": pairs[:, 0],
        "stage_b": pairs[:, 1],
        "between_rms_db": between,
        "split_rms_db": split,
        "excess_rms_db": between - split,
        "ratio": between / (split + np.finfo(np.float64).eps),
    }


def oracle_stage_equal_residual(
    log_psd: np.ndarray,
    labels: np.ndarray,
    stage_templates: np.ndarray,
) -> np.ndarray:
    """Estimate a true-label, exactly stage-equal recording residual.

    For every stage, this computes the frequency-wise median residual from
    that stage's matching source template. The returned curve is the
    arithmetic mean of the stage residual curves, so every represented stage
    receives exactly the same weight regardless of its epoch count. Smoothing
    is deliberately left to the caller so this helper can be tested without
    coupling it to a particular projection basis.
    """

    spectra = np.asarray(log_psd, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    templates = np.asarray(stage_templates, dtype=np.float64)
    if spectra.ndim != 2 or target.shape[0] != spectra.shape[0]:
        raise ValueError("log_psd and labels have incompatible shapes")
    if templates.ndim != 2 or templates.shape[1] != spectra.shape[1]:
        raise ValueError("stage_templates and log_psd have incompatible shapes")
    stage_residuals = []
    for stage in range(templates.shape[0]):
        selected = spectra[target == stage]
        if selected.shape[0] == 0:
            raise ValueError(f"stage {stage} has no epochs")
        stage_residuals.append(
            np.median(selected - templates[stage][None, :], axis=0)
        )
    return np.mean(np.stack(stage_residuals, axis=0), axis=0)


def stage_matched_marginal_residual(
    log_psd: np.ndarray,
    labels: np.ndarray,
    stage_templates: np.ndarray,
) -> np.ndarray:
    """Estimate an epoch-weighted median after true stage-template matching.

    Unlike :func:`oracle_stage_equal_residual`, this preserves global epoch
    aggregation. It therefore isolates the effect of using a matched template
    without also balancing stage contributions.
    """

    spectra = np.asarray(log_psd, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    templates = np.asarray(stage_templates, dtype=np.float64)
    if spectra.ndim != 2 or target.shape[0] != spectra.shape[0]:
        raise ValueError("log_psd and labels have incompatible shapes")
    if templates.ndim != 2 or templates.shape[1] != spectra.shape[1]:
        raise ValueError("stage_templates and log_psd have incompatible shapes")
    if np.any((target < 0) | (target >= templates.shape[0])):
        raise ValueError("labels contain an invalid stage index")
    return np.median(spectra - templates[target], axis=0)


def equal_stage_residual_samples(
    log_psd: np.ndarray,
    labels: np.ndarray,
    stage_templates: np.ndarray,
    *,
    samples_per_stage: int,
    resamples: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bootstrap equally sized true-stage residual medians.

    Returns an array with shape ``(resamples, stages, frequencies)``. Sampling
    is without replacement within each replicate; recordings lacking the
    requested number of epochs in any stage are rejected.
    """

    spectra = np.asarray(log_psd, dtype=np.float64)
    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    templates = np.asarray(stage_templates, dtype=np.float64)
    if spectra.ndim != 2 or target.shape[0] != spectra.shape[0]:
        raise ValueError("log_psd and labels have incompatible shapes")
    if templates.ndim != 2 or templates.shape[1] != spectra.shape[1]:
        raise ValueError("stage_templates and log_psd have incompatible shapes")
    if samples_per_stage < 1 or resamples < 1:
        raise ValueError("samples_per_stage and resamples must be positive")

    result = np.empty(
        (resamples, templates.shape[0], templates.shape[1]), dtype=np.float64
    )
    for stage in range(templates.shape[0]):
        candidates = np.flatnonzero(target == stage)
        if candidates.size < samples_per_stage:
            raise ValueError(
                f"stage {stage} has {candidates.size} epochs, fewer than "
                f"samples_per_stage={samples_per_stage}"
            )
        for replicate in range(resamples):
            selected = rng.choice(candidates, size=samples_per_stage, replace=False)
            result[replicate, stage] = (
                np.median(spectra[selected], axis=0) - templates[stage]
            )
    return result


def exact_composition_counts(
    context_size: int,
    proportions: np.ndarray,
) -> np.ndarray:
    """Convert an exactly representable composition to integer stage counts."""

    weights = np.asarray(proportions, dtype=np.float64).reshape(-1)
    if context_size < 1 or weights.size < 1:
        raise ValueError("context_size and proportions must be non-empty and positive")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("proportions must be finite and non-negative")
    if not np.isclose(weights.sum(), 1.0, rtol=0.0, atol=1e-10):
        raise ValueError("proportions must sum to one")
    expected = weights * int(context_size)
    counts = np.rint(expected).astype(np.int64)
    if not np.allclose(expected, counts, rtol=0.0, atol=1e-10):
        raise ValueError("context_size does not represent the composition exactly")
    if int(counts.sum()) != int(context_size):
        raise RuntimeError("rounded composition counts do not sum to context_size")
    return counts


def maximum_exact_context_size(
    stage_counts: np.ndarray,
    compositions: tuple[np.ndarray, ...],
    *,
    maximum: int = 200,
    minimum: int = 100,
    quantum: int = 20,
) -> int:
    """Return the largest exact, without-replacement context size available."""

    available = np.asarray(stage_counts, dtype=np.int64).reshape(-1)
    if available.size < 1 or np.any(available < 0):
        raise ValueError("stage_counts must be non-negative")
    if maximum < minimum or minimum < 1 or quantum < 1:
        raise ValueError("invalid context-size limits")
    weights = [np.asarray(value, dtype=np.float64).reshape(-1) for value in compositions]
    if not weights or any(value.shape != available.shape for value in weights):
        raise ValueError("all compositions must match stage_counts")
    for size in range(maximum - (maximum % quantum), minimum - 1, -quantum):
        try:
            required = [exact_composition_counts(size, value) for value in weights]
        except ValueError:
            continue
        if all(np.all(counts <= available) for counts in required):
            return int(size)
    return 0


def sample_coupled_base_n3_heavy(
    labels: np.ndarray,
    *,
    context_size: int,
    base_proportions: np.ndarray,
    heavy_proportions: np.ndarray,
    shared_stages: tuple[int, ...] = (0, 1, 4),
    rng: np.random.Generator,
) -> CoupledCompositionSample:
    """Draw exact coupled contexts without replacement within each context.

    Stages with unchanged proportions share identical epochs between BaseA and
    N3-heavy. For a stage whose heavy count is smaller, the heavy selection is
    nested inside BaseA; for a stage whose heavy count is larger, BaseA is
    nested inside N3-heavy. BaseB is an independent draw with Base composition.
    """

    target = np.asarray(labels, dtype=np.int64).reshape(-1)
    base_counts = exact_composition_counts(context_size, base_proportions)
    heavy_counts = exact_composition_counts(context_size, heavy_proportions)
    if base_counts.shape != heavy_counts.shape:
        raise ValueError("base and heavy compositions must have the same stages")

    base_parts: list[np.ndarray] = []
    heavy_parts: list[np.ndarray] = []
    base_b_parts: list[np.ndarray] = []
    shared = set(int(stage) for stage in shared_stages)
    for stage in range(base_counts.size):
        candidates = np.flatnonzero(target == stage)
        required = int(max(base_counts[stage], heavy_counts[stage]))
        if candidates.size < required:
            raise ValueError(
                f"stage {stage} has {candidates.size} epochs but requires {required}"
            )
        if stage in shared:
            if base_counts[stage] != heavy_counts[stage]:
                raise ValueError("shared stages must have identical composition counts")
            selected = rng.choice(candidates, size=int(base_counts[stage]), replace=False)
            base_selected = selected
            heavy_selected = selected.copy()
        elif base_counts[stage] >= heavy_counts[stage]:
            base_selected = rng.choice(
                candidates, size=int(base_counts[stage]), replace=False
            )
            heavy_selected = rng.choice(
                base_selected, size=int(heavy_counts[stage]), replace=False
            )
        else:
            heavy_selected = rng.choice(
                candidates, size=int(heavy_counts[stage]), replace=False
            )
            base_selected = rng.choice(
                heavy_selected, size=int(base_counts[stage]), replace=False
            )
        base_b_selected = rng.choice(
            candidates, size=int(base_counts[stage]), replace=False
        )
        base_parts.append(np.asarray(base_selected, dtype=np.int64))
        heavy_parts.append(np.asarray(heavy_selected, dtype=np.int64))
        base_b_parts.append(np.asarray(base_b_selected, dtype=np.int64))

    base_a = np.concatenate(base_parts)
    base_b = np.concatenate(base_b_parts)
    n3_heavy = np.concatenate(heavy_parts)
    if not (base_a.size == base_b.size == n3_heavy.size == context_size):
        raise RuntimeError("coupled sampler returned an invalid context size")
    if any(np.unique(values).size != context_size for values in (base_a, base_b, n3_heavy)):
        raise RuntimeError("coupled sampler duplicated an epoch within one context")
    return CoupledCompositionSample(base_a=base_a, base_b=base_b, n3_heavy=n3_heavy)


def leave_one_out_median(values: np.ndarray) -> np.ndarray:
    """Compute exact leave-one-row-out medians without an O(N^2) loop.

    The first axis is the record axis; every remaining dimension is treated as
    an independent feature. The output has the same shape as the input.
    """

    array = np.asarray(values, dtype=np.float64)
    if array.ndim < 2 or array.shape[0] < 2:
        raise ValueError("values must contain at least two rows")
    if not np.all(np.isfinite(array)):
        raise ValueError("values must be finite")

    n_records = array.shape[0]
    flat = array.reshape(n_records, -1)
    order = np.argsort(flat, axis=0, kind="mergesort")
    ranks = np.empty_like(order)
    columns = np.arange(flat.shape[1])[None, :]
    ranks[order, columns] = np.arange(n_records)[:, None]
    sorted_values = np.take_along_axis(flat, order, axis=0)

    if n_records % 2 == 0:
        half = n_records // 2
        lower = sorted_values[half - 1]
        upper = sorted_values[half]
        result = np.where(ranks <= half - 1, upper[None, :], lower[None, :])
    else:
        half = n_records // 2
        below = 0.5 * (sorted_values[half] + sorted_values[half + 1])
        at = 0.5 * (sorted_values[half - 1] + sorted_values[half + 1])
        above = 0.5 * (sorted_values[half - 1] + sorted_values[half])
        result = np.where(
            ranks < half,
            below[None, :],
            np.where(ranks == half, at[None, :], above[None, :]),
        )
    return result.reshape(array.shape)


def smooth_projection_matrix(
    basis: np.ndarray,
    *,
    ridge: float = 1e-3,
    smoothness: float = 1.0,
) -> np.ndarray:
    """Return the linear operator matching ``project_smooth_curve`` defaults."""

    design = np.asarray(basis, dtype=np.float64)
    if design.ndim != 2 or design.shape[0] < 1 or design.shape[1] < 1:
        raise ValueError("basis must have shape (frequencies, coefficients)")
    if ridge < 0.0 or smoothness < 0.0:
        raise ValueError("ridge and smoothness must be non-negative")
    n_coefficients = design.shape[1]
    penalty = float(ridge) * np.eye(n_coefficients, dtype=np.float64)
    if n_coefficients >= 3 and smoothness > 0.0:
        difference = np.diff(np.eye(n_coefficients), n=2, axis=0)
        penalty += float(smoothness) * (difference.T @ difference)
    coefficients = np.linalg.solve(design.T @ design + penalty, design.T)
    return design @ coefficients


def smooth_affine_projection(
    basis: np.ndarray,
    *,
    ridge: float = 1e-3,
    smoothness: float = 1.0,
    coefficient_prior_mean: np.ndarray,
    coefficient_prior_std: np.ndarray,
    coefficient_prior_weight: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return linear and offset terms for source-prior smooth projection."""

    design = np.asarray(basis, dtype=np.float64)
    prior_mean = np.asarray(coefficient_prior_mean, dtype=np.float64).reshape(-1)
    prior_std = np.asarray(coefficient_prior_std, dtype=np.float64).reshape(-1)
    if design.ndim != 2 or design.shape[1] != prior_mean.size:
        raise ValueError("basis and coefficient_prior_mean are incompatible")
    if prior_std.shape != prior_mean.shape or np.any(prior_std <= 0.0):
        raise ValueError("coefficient_prior_std must be positive and match the mean")
    if ridge < 0.0 or smoothness < 0.0 or coefficient_prior_weight < 0.0:
        raise ValueError("projection weights must be non-negative")
    n_coefficients = design.shape[1]
    penalty = float(ridge) * np.eye(n_coefficients, dtype=np.float64)
    if n_coefficients >= 3 and smoothness > 0.0:
        difference = np.diff(np.eye(n_coefficients), n=2, axis=0)
        penalty += float(smoothness) * (difference.T @ difference)
    prior_precision = float(coefficient_prior_weight) / np.square(prior_std)
    system = design.T @ design + penalty + np.diag(prior_precision)
    inverse = np.linalg.inv(system)
    projection = design @ inverse @ design.T
    offset = design @ inverse @ (prior_precision * prior_mean)
    return projection, offset


def apply_smooth_projection(curves: np.ndarray, projection: np.ndarray) -> np.ndarray:
    values = np.asarray(curves, dtype=np.float64)
    operator = np.asarray(projection, dtype=np.float64)
    if operator.ndim != 2 or operator.shape[0] != operator.shape[1]:
        raise ValueError("projection must be a square matrix")
    if values.shape[-1] != operator.shape[0]:
        raise ValueError("curves and projection have incompatible frequency dimensions")
    return values @ operator.T


def apply_smooth_affine_projection(
    curves: np.ndarray,
    projection: np.ndarray,
    offset: np.ndarray,
) -> np.ndarray:
    projected = apply_smooth_projection(curves, projection)
    bias = np.asarray(offset, dtype=np.float64).reshape(-1)
    if bias.shape[0] != projected.shape[-1]:
        raise ValueError("offset has the wrong frequency dimension")
    return projected + bias


def different_row_indices(n_rows: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one uniformly random non-self row for every input row."""

    if n_rows < 2:
        raise ValueError("at least two rows are required")
    draws = rng.integers(0, n_rows - 1, size=n_rows, endpoint=False)
    rows = np.arange(n_rows)
    return draws + (draws >= rows)


def _row_pearson(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    x_centered = x - x.mean(axis=-1, keepdims=True)
    y_centered = y - y.mean(axis=-1, keepdims=True)
    numerator = np.sum(x_centered * y_centered, axis=-1)
    denominator = np.linalg.norm(x_centered, axis=-1) * np.linalg.norm(
        y_centered, axis=-1
    )
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > np.finfo(np.float64).eps,
    )


def curve_metrics(
    estimate: np.ndarray,
    target: np.ndarray,
    *,
    log_power_to_db_scale: float = 10.0 / np.log(10.0),
) -> CurveMetrics:
    """Compute row-wise shape and amplitude metrics along the last axis."""

    predicted = np.asarray(estimate, dtype=np.float64)
    observed = np.asarray(target, dtype=np.float64)
    if predicted.shape != observed.shape or predicted.ndim < 2:
        raise ValueError("estimate and target must share shape (..., frequencies)")
    original_shape = predicted.shape[:-1]
    x = predicted.reshape(-1, predicted.shape[-1])
    y = observed.reshape(-1, observed.shape[-1])
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(y)):
        raise ValueError("estimate and target must be finite")

    pearson = _row_pearson(x, y)
    denominator = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    cosine = np.divide(
        np.sum(x * y, axis=-1),
        denominator,
        out=np.full(x.shape[0], np.nan, dtype=np.float64),
        where=denominator > np.finfo(np.float64).eps,
    )
    derivative_pearson = _row_pearson(np.diff(x, axis=-1), np.diff(y, axis=-1))
    error_db = (x - y) * float(log_power_to_db_scale)
    rmse_db = np.sqrt(np.mean(np.square(error_db), axis=-1))
    centered_total = np.sum(np.square(y - y.mean(axis=-1, keepdims=True)), axis=-1)
    squared_error = np.sum(np.square(x - y), axis=-1)
    r2_centered = np.divide(
        squared_error,
        centered_total,
        out=np.full(x.shape[0], np.nan, dtype=np.float64),
        where=centered_total > np.finfo(np.float64).eps,
    )
    r2_centered = 1.0 - r2_centered
    zero_error = np.mean(np.square(y), axis=-1)
    model_error = np.mean(np.square(x - y), axis=-1)
    mse_gain_vs_zero = 1.0 - np.divide(
        model_error,
        zero_error,
        out=np.full(x.shape[0], np.nan, dtype=np.float64),
        where=zero_error > np.finfo(np.float64).eps,
    )
    return CurveMetrics(
        pearson=pearson.reshape(original_shape),
        cosine=cosine.reshape(original_shape),
        derivative_pearson=derivative_pearson.reshape(original_shape),
        rmse_db=rmse_db.reshape(original_shape),
        r2_centered=r2_centered.reshape(original_shape),
        mse_gain_vs_zero=mse_gain_vs_zero.reshape(original_shape),
    )
