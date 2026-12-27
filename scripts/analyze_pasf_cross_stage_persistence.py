from __future__ import annotations

"""Run PASF experiment 1: cross-stage persistence and leave-one-stage-out.

True target sleep-stage labels are opened only for this offline mechanism
analysis. They are never passed to PASF adaptation or to a model.
"""

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tentsleep.mechanism_analysis import (  # noqa: E402
    apply_smooth_affine_projection,
    apply_smooth_projection,
    curve_metrics,
    different_row_indices,
    leave_one_out_median,
    smooth_affine_projection,
    smooth_projection_matrix,
)
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    StageConditionedSpectralArtifact,
    compute_log_psd,
    log_power_to_db,
)


@dataclass(frozen=True)
class TargetSpec:
    key: str
    label: str
    manifest: str
    artifact_subdir: str
    signal_scale: float = 1.0


TARGET_SPECS: tuple[TargetSpec, ...] = (
    TargetSpec(
        key="hmc",
        label="HMC",
        manifest="data/manifests/hmc_c4_like_all.csv",
        artifact_subdir="hmc",
    ),
    TargetSpec(
        key="isruc",
        label="ISRUC",
        manifest="data/manifests/isruc_c4_like_all.csv",
        artifact_subdir="isruc",
    ),
    TargetSpec(
        key="shhs_ahi_lt5",
        label="SHHS AHI<5",
        manifest="data/manifests/shhs_ahi_lt5_c4_like_all.csv",
        artifact_subdir="shhs_ahi_lt5",
    ),
    TargetSpec(
        key="sleepedf",
        label="Sleep-EDF",
        manifest="data/manifests/sleepedf_all.csv",
        artifact_subdir="sleepedf",
        signal_scale=10000.0,
    ),
)

PAIR_INDICES: tuple[tuple[int, int], ...] = tuple(
    (first, second)
    for first in range(len(STAGE_NAMES))
    for second in range(first + 1, len(STAGE_NAMES))
)
METRIC_NAMES = (
    "pearson",
    "cosine",
    "derivative_pearson",
    "rmse_db",
    "r2_centered",
    "mse_gain_vs_zero",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("runs/lodo4_full_pasf_cosine_tau05_20260808"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=tuple(spec.key for spec in TARGET_SPECS),
        default=None,
        help="Repeat to run a subset. The default runs all four targets.",
    )
    parser.add_argument("--samples-per-stage", type=int, default=20)
    parser.add_argument("--min-epochs-per-stage", type=int, default=20)
    parser.add_argument("--resamples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--permutation-samples", type=int, default=20000)
    parser.add_argument(
        "--max-records-per-dataset",
        type=int,
        default=0,
        help="Positive values are intended only for smoke tests.",
    )
    parser.add_argument("--no-cache", action="store_true")
    return parser


def resolve_project_path(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def stable_rng(seed: int, *parts: object) -> np.random.Generator:
    payload = "|".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], byteorder="little"))


def cache_signature(args: argparse.Namespace, artifact: StageConditionedSpectralArtifact) -> str:
    payload = {
        "samples_per_stage": args.samples_per_stage,
        "min_epochs_per_stage": args.min_epochs_per_stage,
        "resamples": args.resamples,
        "seed": args.seed,
        "frequency_hz": np.asarray(artifact.frequency_hz).round(8).tolist(),
        "stage_templates_sha256": hashlib.sha256(
            np.asarray(artifact.stage_log_psd, dtype=np.float64).tobytes()
        ).hexdigest(),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _record_cache_path(cache_dir: Path, record_index: int, recording_id: str) -> Path:
    safe_id = "".join(character if character.isalnum() else "_" for character in recording_id)
    return cache_dir / f"{record_index:04d}_{safe_id[:80]}.npz"


def load_record_stage_residuals(
    row: Any,
    *,
    record_index: int,
    spec: TargetSpec,
    artifact: StageConditionedSpectralArtifact,
    args: argparse.Namespace,
    cache_dir: Path,
) -> tuple[np.ndarray | None, np.ndarray, str | None]:
    raw_path = Path(str(row.path))
    record_path = raw_path if raw_path.is_absolute() else resolve_project_path(raw_path)
    recording_id = str(row.recording_id)
    cache_path = _record_cache_path(cache_dir, record_index, recording_id)
    if cache_path.exists() and not args.no_cache:
        with np.load(cache_path, allow_pickle=False) as cached:
            residuals = np.asarray(cached["residuals"], dtype=np.float64)
            counts = np.asarray(cached["stage_counts"], dtype=np.int64)
        expected = (args.resamples, len(STAGE_NAMES), artifact.frequency_hz.size)
        if residuals.shape == expected:
            return residuals, counts, None

    with np.load(record_path, allow_pickle=False) as payload:
        labels = np.asarray(payload["y"], dtype=np.int64).reshape(-1)
        counts = np.asarray([(labels == stage).sum() for stage in range(len(STAGE_NAMES))])
        if np.any(counts < args.min_epochs_per_stage):
            return None, counts, "insufficient_stage_epochs"
        if np.any(counts < args.samples_per_stage):
            return None, counts, "insufficient_sampling_epochs"

        rng = stable_rng(args.seed, spec.key, recording_id, "stage_sampling")
        selections = np.empty(
            (args.resamples, len(STAGE_NAMES), args.samples_per_stage), dtype=np.int64
        )
        for stage in range(len(STAGE_NAMES)):
            candidates = np.flatnonzero(labels == stage)
            for replicate in range(args.resamples):
                selections[replicate, stage] = rng.choice(
                    candidates, size=args.samples_per_stage, replace=False
                )
        selected_epochs = np.unique(selections)
        signal = np.asarray(payload["x"][selected_epochs], dtype=np.float32)

    signal = signal[:, :1, :3000]
    if spec.signal_scale != 1.0:
        signal = signal * np.float32(spec.signal_scale)
    _, spectra = compute_log_psd(
        signal,
        sampling_rate=float(artifact.metadata.get("sampling_rate", 100.0)),
        nperseg=int(artifact.metadata.get("welch_nperseg", 512)),
        frequency_hz=artifact.frequency_hz,
    )
    lookup = np.full(labels.size, -1, dtype=np.int64)
    lookup[selected_epochs] = np.arange(selected_epochs.size)
    residuals = np.empty(
        (args.resamples, len(STAGE_NAMES), artifact.frequency_hz.size), dtype=np.float64
    )
    for replicate in range(args.resamples):
        for stage in range(len(STAGE_NAMES)):
            selected_spectra = spectra[lookup[selections[replicate, stage]]]
            residuals[replicate, stage] = (
                np.median(selected_spectra, axis=0) - artifact.stage_log_psd[stage]
            )

    if not args.no_cache:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache_path,
            residuals=residuals.astype(np.float32),
            stage_counts=counts,
        )
    return residuals, counts, None


def _metric_dict(first: np.ndarray, second: np.ndarray) -> dict[str, np.ndarray]:
    metrics = curve_metrics(first, second)
    return {name: np.asarray(getattr(metrics, name)) for name in METRIC_NAMES}


def cross_stage_rows(
    q: np.ndarray,
    metadata: pd.DataFrame,
    *,
    dataset_key: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_records, n_resamples, _, _ = q.shape
    replicate_parts: list[pd.DataFrame] = []
    for first, second in PAIR_INDICES:
        pair = f"{STAGE_NAMES[first]}-{STAGE_NAMES[second]}"
        for replicate in range(n_resamples):
            within = _metric_dict(q[:, replicate, first], q[:, replicate, second])
            rng_ab = stable_rng(seed, dataset_key, pair, replicate, "between_ab")
            rng_ba = stable_rng(seed, dataset_key, pair, replicate, "between_ba")
            other_ab = different_row_indices(n_records, rng_ab)
            other_ba = different_row_indices(n_records, rng_ba)
            between_ab = _metric_dict(
                q[:, replicate, first], q[other_ab, replicate, second]
            )
            between_ba = _metric_dict(
                q[:, replicate, second], q[other_ba, replicate, first]
            )
            frame = metadata[["dataset", "dataset_label", "subject_id", "recording_id"]].copy()
            frame["stage_a"] = STAGE_NAMES[first]
            frame["stage_b"] = STAGE_NAMES[second]
            frame["stage_pair"] = pair
            frame["resample"] = replicate
            for name in ("pearson", "cosine", "derivative_pearson"):
                frame[f"within_{name}"] = within[name]
                frame[f"between_{name}"] = 0.5 * (
                    between_ab[name] + between_ba[name]
                )
                frame[f"delta_{name}"] = (
                    frame[f"within_{name}"] - frame[f"between_{name}"]
                )
            replicate_parts.append(frame)
    replicate_frame = pd.concat(replicate_parts, ignore_index=True)
    value_columns = [
        f"{prefix}_{metric}"
        for metric in ("pearson", "cosine", "derivative_pearson")
        for prefix in ("within", "between", "delta")
    ]
    aggregate = (
        replicate_frame.groupby(
            [
                "dataset",
                "dataset_label",
                "subject_id",
                "recording_id",
                "stage_a",
                "stage_b",
                "stage_pair",
            ],
            as_index=False,
        )[value_columns]
        .median()
    )
    return replicate_frame, aggregate


def _metric_frames(
    estimate: np.ndarray,
    target: np.ndarray,
    *,
    metadata: pd.DataFrame,
    replicate: int,
    variant: str,
    method: str,
) -> pd.DataFrame:
    metrics = _metric_dict(estimate, target)
    parts: list[pd.DataFrame] = []
    for stage, stage_name in enumerate(STAGE_NAMES):
        frame = metadata[["dataset", "dataset_label", "subject_id", "recording_id"]].copy()
        frame["resample"] = replicate
        frame["variant"] = variant
        frame["method"] = method
        frame["held_out_stage"] = stage_name
        for name in METRIC_NAMES:
            frame[name] = metrics[name][:, stage]
        parts.append(frame)
    return pd.concat(parts, ignore_index=True)


def loso_rows(
    q: np.ndarray,
    metadata: pd.DataFrame,
    projection: np.ndarray,
    prior_projection: np.ndarray,
    prior_offset: np.ndarray,
    *,
    dataset_key: str,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    n_records, n_resamples, n_stages, n_frequency = q.shape
    replicate_parts: list[pd.DataFrame] = []
    zero = np.zeros((n_records, n_stages, n_frequency), dtype=np.float64)
    for replicate in range(n_resamples):
        values = q[:, replicate]
        population = np.stack(
            [leave_one_out_median(values[:, stage]) for stage in range(n_stages)], axis=1
        )
        target_variants = {
            "raw": values,
            "dataset_stage_residualized": values - population,
        }
        for variant, target in target_variants.items():
            same_record = np.empty_like(target)
            same_record_source_prior = np.empty_like(target)
            for held_out in range(n_stages):
                retained = [stage for stage in range(n_stages) if stage != held_out]
                retained_mean = np.mean(target[:, retained], axis=1)
                same_record[:, held_out] = apply_smooth_projection(retained_mean, projection)
                same_record_source_prior[:, held_out] = apply_smooth_affine_projection(
                    retained_mean, prior_projection, prior_offset
                )
            prior_limit = 12.0 * np.log(10.0) / 10.0
            same_record_source_prior = np.clip(
                same_record_source_prior, -prior_limit, prior_limit
            )
            full_five = apply_smooth_projection(
                np.mean(target, axis=1), projection
            )
            full_five = np.repeat(full_five[:, None, :], n_stages, axis=1)
            population_estimate = (
                apply_smooth_projection(population, projection)
                if variant == "raw"
                else zero
            )
            random_record = np.empty_like(same_record)
            for held_out in range(n_stages):
                rng = stable_rng(
                    seed,
                    dataset_key,
                    variant,
                    replicate,
                    STAGE_NAMES[held_out],
                    "random_record",
                )
                other = different_row_indices(n_records, rng)
                random_record[:, held_out] = same_record[other, held_out]
            estimates = {
                "same_record_loso": same_record,
                "same_record_loso_source_prior_lambda1": same_record_source_prior,
                "full_five_stage_oracle": full_five,
                "loo_dataset_stage_population": population_estimate,
                "random_record_loso": random_record,
                "zero": zero,
            }
            for method, estimate in estimates.items():
                replicate_parts.append(
                    _metric_frames(
                        estimate,
                        target,
                        metadata=metadata,
                        replicate=replicate,
                        variant=variant,
                        method=method,
                    )
                )
    replicate_frame = pd.concat(replicate_parts, ignore_index=True)
    aggregate = (
        replicate_frame.groupby(
            [
                "dataset",
                "dataset_label",
                "subject_id",
                "recording_id",
                "variant",
                "method",
                "held_out_stage",
            ],
            as_index=False,
        )[list(METRIC_NAMES)]
        .median()
    )
    return replicate_frame, aggregate


def _bootstrap_mean(
    arrays: dict[str, np.ndarray],
    *,
    samples: int,
    rng: np.random.Generator,
    macro_dataset_weight: bool,
) -> tuple[float, float]:
    if samples < 1:
        return np.nan, np.nan
    keys = sorted(arrays)
    dataset_draws = []
    dataset_sizes = []
    for key in keys:
        values = np.asarray(arrays[key], dtype=np.float64)
        indices = rng.integers(0, values.size, size=(samples, values.size))
        dataset_draws.append(np.mean(values[indices], axis=1))
        dataset_sizes.append(values.size)
    stacked = np.stack(dataset_draws, axis=1)
    if macro_dataset_weight:
        draws = np.mean(stacked, axis=1)
    else:
        draws = np.average(stacked, axis=1, weights=dataset_sizes)
    return tuple(float(value) for value in np.quantile(draws, [0.025, 0.975]))


def _paired_permutation_p(
    arrays: dict[str, np.ndarray],
    *,
    samples: int,
    rng: np.random.Generator,
    macro_dataset_weight: bool,
) -> float:
    keys = sorted(arrays)
    means = [float(np.mean(arrays[key])) for key in keys]
    sizes = [arrays[key].size for key in keys]
    observed = float(np.mean(means)) if macro_dataset_weight else float(np.average(means, weights=sizes))
    exceed = 0
    completed = 0
    chunk_size = min(1000, samples)
    while completed < samples:
        current = min(chunk_size, samples - completed)
        permuted_means = []
        for key in keys:
            values = arrays[key]
            signs = rng.choice(
                np.asarray([-1.0, 1.0]), size=(current, values.size)
            )
            permuted_means.append(np.mean(signs * values[None, :], axis=1))
        stacked = np.stack(permuted_means, axis=1)
        statistic = (
            np.mean(stacked, axis=1)
            if macro_dataset_weight
            else np.average(stacked, axis=1, weights=sizes)
        )
        exceed += int(np.sum(statistic >= observed))
        completed += current
    return float((exceed + 1) / (samples + 1))


def summarize_cross_stage(
    pair_frame: pd.DataFrame,
    *,
    bootstrap_samples: int,
    permutation_samples: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    record_frame = (
        pair_frame.groupby(
            ["dataset", "dataset_label", "subject_id", "recording_id"], as_index=False
        )[
            [
                "within_pearson",
                "between_pearson",
                "delta_pearson",
                "within_cosine",
                "between_cosine",
                "delta_cosine",
                "within_derivative_pearson",
                "between_derivative_pearson",
                "delta_derivative_pearson",
            ]
        ]
        .median()
    )

    summary_rows: list[dict[str, Any]] = []
    groups: list[tuple[str, dict[str, np.ndarray], bool]] = []
    for dataset, group in record_frame.groupby("dataset", sort=False):
        groups.append((str(dataset), {str(dataset): group["delta_pearson"].to_numpy()}, True))
    all_arrays = {
        str(dataset): group["delta_pearson"].to_numpy()
        for dataset, group in record_frame.groupby("dataset", sort=False)
    }
    groups.extend(
        [
            ("pooled_macro_dataset", all_arrays, True),
            ("pooled_micro_record", all_arrays, False),
        ]
    )
    for scope, arrays, macro in groups:
        if len(arrays) == 1:
            group = record_frame.loc[record_frame["dataset"].eq(next(iter(arrays)))]
            within = float(group["within_pearson"].mean())
            between = float(group["between_pearson"].mean())
        else:
            within_by_dataset = record_frame.groupby("dataset")["within_pearson"].mean()
            between_by_dataset = record_frame.groupby("dataset")["between_pearson"].mean()
            if macro:
                within = float(within_by_dataset.mean())
                between = float(between_by_dataset.mean())
            else:
                within = float(record_frame["within_pearson"].mean())
                between = float(record_frame["between_pearson"].mean())
        delta_values = np.concatenate(list(arrays.values()))
        ci_low, ci_high = _bootstrap_mean(
            arrays,
            samples=bootstrap_samples,
            rng=stable_rng(seed, scope, "bootstrap"),
            macro_dataset_weight=macro,
        )
        p_value = _paired_permutation_p(
            arrays,
            samples=permutation_samples,
            rng=stable_rng(seed, scope, "permutation"),
            macro_dataset_weight=macro,
        )
        effect_mean = (
            float(np.mean([np.mean(values) for values in arrays.values()]))
            if macro
            else float(np.mean(delta_values))
        )
        summary_rows.append(
            {
                "scope": scope,
                "n_recordings": int(delta_values.size),
                "within_pearson_mean": within,
                "between_pearson_mean": between,
                "delta_pearson_mean": effect_mean,
                "delta_pearson_median": float(np.median(delta_values)),
                "delta_pearson_ci95_low": ci_low,
                "delta_pearson_ci95_high": ci_high,
                "one_sided_paired_permutation_p": p_value,
            }
        )

    pair_rows: list[dict[str, Any]] = []
    for pair, pair_group in pair_frame.groupby("stage_pair", sort=False):
        arrays = {
            str(dataset): group["delta_pearson"].to_numpy()
            for dataset, group in pair_group.groupby("dataset", sort=False)
        }
        ci_low, ci_high = _bootstrap_mean(
            arrays,
            samples=bootstrap_samples,
            rng=stable_rng(seed, pair, "pair_bootstrap"),
            macro_dataset_weight=True,
        )
        p_value = _paired_permutation_p(
            arrays,
            samples=permutation_samples,
            rng=stable_rng(seed, pair, "pair_permutation"),
            macro_dataset_weight=True,
        )
        pair_rows.append(
            {
                "stage_pair": pair,
                "n_recordings": int(sum(values.size for values in arrays.values())),
                "delta_pearson_mean_macro_dataset": float(
                    np.mean([np.mean(values) for values in arrays.values()])
                ),
                "delta_pearson_ci95_low": ci_low,
                "delta_pearson_ci95_high": ci_high,
                "one_sided_paired_permutation_p": p_value,
            }
        )
    pair_summary = pd.DataFrame(pair_rows)
    order = np.argsort(pair_summary["one_sided_paired_permutation_p"].to_numpy())
    adjusted = np.empty(len(pair_summary), dtype=np.float64)
    running = 0.0
    for rank, row_index in enumerate(order):
        candidate = min(
            1.0,
            (len(pair_summary) - rank)
            * float(pair_summary.iloc[row_index]["one_sided_paired_permutation_p"]),
        )
        running = max(running, candidate)
        adjusted[row_index] = running
    pair_summary["holm_adjusted_p"] = adjusted
    return record_frame, pd.DataFrame(summary_rows), pair_summary


def summarize_loso(
    loso_frame: pd.DataFrame,
    *,
    bootstrap_samples: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (variant, method, metric), group in loso_frame.melt(
        id_vars=[
            "dataset",
            "dataset_label",
            "subject_id",
            "recording_id",
            "variant",
            "method",
            "held_out_stage",
        ],
        value_vars=list(METRIC_NAMES),
        var_name="metric",
        value_name="value",
    ).groupby(["variant", "method", "metric"], sort=False):
        record_values = (
            group.groupby(["dataset", "subject_id", "recording_id"], as_index=False)["value"]
            .mean()
            .dropna(subset=["value"])
        )
        arrays = {
            str(dataset): dataset_group["value"].to_numpy()
            for dataset, dataset_group in record_values.groupby("dataset", sort=False)
        }
        if not arrays:
            continue
        for scope, selected_arrays, macro in [
            *[
                (dataset, {dataset: values}, True)
                for dataset, values in arrays.items()
            ],
            ("pooled_macro_dataset", arrays, True),
            ("pooled_micro_record", arrays, False),
        ]:
            values = np.concatenate(list(selected_arrays.values()))
            mean = (
                float(np.mean([np.mean(item) for item in selected_arrays.values()]))
                if macro
                else float(np.mean(values))
            )
            ci_low, ci_high = _bootstrap_mean(
                selected_arrays,
                samples=bootstrap_samples,
                rng=stable_rng(seed, variant, method, metric, scope, "loso_bootstrap"),
                macro_dataset_weight=macro,
            )
            rows.append(
                {
                    "scope": scope,
                    "variant": variant,
                    "method": method,
                    "metric": metric,
                    "n_recordings": int(values.size),
                    "mean": mean,
                    "median": float(np.median(values)),
                    "ci95_low": ci_low,
                    "ci95_high": ci_high,
                }
            )
    return pd.DataFrame(rows)


def summarize_loso_contrasts(
    loso_frame: pd.DataFrame,
    *,
    bootstrap_samples: int,
    permutation_samples: int,
    seed: int,
) -> pd.DataFrame:
    """Summarize paired recording-level improvement over LOSO baselines."""

    contrasts = (
        ("random_record_loso", "same_record_loso"),
        ("loo_dataset_stage_population", "same_record_loso"),
        ("zero", "same_record_loso"),
        ("same_record_loso_source_prior_lambda1", "same_record_loso"),
    )
    metric_directions = {
        "pearson": 1.0,
        "cosine": 1.0,
        "derivative_pearson": 1.0,
        "rmse_db": -1.0,
        "r2_centered": 1.0,
        "mse_gain_vs_zero": 1.0,
    }
    rows: list[dict[str, Any]] = []
    index_columns = [
        "dataset",
        "subject_id",
        "recording_id",
        "variant",
        "held_out_stage",
    ]
    for variant in loso_frame["variant"].unique():
        variant_frame = loso_frame.loc[loso_frame["variant"].eq(variant)]
        for baseline, method in contrasts:
            for metric, direction in metric_directions.items():
                wide = variant_frame.pivot(
                    index=index_columns, columns="method", values=metric
                ).reset_index()
                if baseline not in wide or method not in wide:
                    continue
                wide["improvement"] = direction * (wide[method] - wide[baseline])
                wide = wide.dropna(subset=["improvement"])
                for stage_scope, group in [
                    *[
                        (stage, wide.loc[wide["held_out_stage"].eq(stage)])
                        for stage in STAGE_NAMES
                    ],
                    (
                        "ALL_STAGE_MEAN",
                        wide.groupby(
                            ["dataset", "subject_id", "recording_id"], as_index=False
                        )["improvement"].mean(),
                    ),
                ]:
                    arrays = {
                        str(dataset): dataset_group["improvement"].to_numpy()
                        for dataset, dataset_group in group.groupby("dataset", sort=False)
                    }
                    if not arrays:
                        continue
                    ci_low, ci_high = _bootstrap_mean(
                        arrays,
                        samples=bootstrap_samples,
                        rng=stable_rng(
                            seed, variant, baseline, method, metric, stage_scope, "contrast_bootstrap"
                        ),
                        macro_dataset_weight=True,
                    )
                    p_value = _paired_permutation_p(
                        arrays,
                        samples=permutation_samples,
                        rng=stable_rng(
                            seed, variant, baseline, method, metric, stage_scope, "contrast_permutation"
                        ),
                        macro_dataset_weight=True,
                    )
                    values = np.concatenate(list(arrays.values()))
                    rows.append(
                        {
                            "variant": variant,
                            "baseline": baseline,
                            "method": method,
                            "metric": metric,
                            "stage_scope": stage_scope,
                            "n_recordings": int(values.size),
                            "positive_means_method_better": True,
                            "improvement_mean_macro_dataset": float(
                                np.mean([np.mean(item) for item in arrays.values()])
                            ),
                            "improvement_median_records": float(np.median(values)),
                            "ci95_low": ci_low,
                            "ci95_high": ci_high,
                            "one_sided_paired_permutation_p": p_value,
                        }
                    )
    return pd.DataFrame(rows)


def write_curve_table(
    q: np.ndarray,
    metadata: pd.DataFrame,
    frequency_hz: np.ndarray,
) -> pd.DataFrame:
    median_q_db = np.asarray(log_power_to_db(np.median(q, axis=1)), dtype=np.float64)
    rows: list[pd.DataFrame] = []
    for record_index, record in metadata.reset_index(drop=True).iterrows():
        for stage, stage_name in enumerate(STAGE_NAMES):
            rows.append(
                pd.DataFrame(
                    {
                        "dataset": record["dataset"],
                        "dataset_label": record["dataset_label"],
                        "subject_id": record["subject_id"],
                        "recording_id": record["recording_id"],
                        "stage": stage_name,
                        "frequency_hz": frequency_hz,
                        "q_db": median_q_db[record_index, stage],
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def plot_cross_stage(record_frame: pd.DataFrame, output_dir: Path) -> None:
    dataset_order = [spec.key for spec in TARGET_SPECS if spec.key in set(record_frame["dataset"])]
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), constrained_layout=True)
    positions = np.arange(len(dataset_order), dtype=np.float64)
    width = 0.34
    rng = stable_rng(42, "plot_jitter")
    for index, dataset in enumerate(dataset_order):
        group = record_frame.loc[record_frame["dataset"].eq(dataset)]
        for offset, column, color, label in [
            (-width / 2, "within_pearson", "#1f77b4", "Same recording"),
            (width / 2, "between_pearson", "#b8b8b8", "Different recording"),
        ]:
            values = group[column].to_numpy()
            axes[0].boxplot(
                values,
                positions=[positions[index] + offset],
                widths=width * 0.8,
                patch_artist=True,
                showfliers=False,
                boxprops={"facecolor": color, "alpha": 0.75, "edgecolor": "black"},
                medianprops={"color": "black"},
            )
            sample = values if values.size <= 120 else rng.choice(values, 120, replace=False)
            axes[0].scatter(
                np.full(sample.size, positions[index] + offset)
                + rng.normal(0.0, 0.025, sample.size),
                sample,
                s=7,
                alpha=0.25,
                color=color,
                linewidths=0,
            )
    axes[0].set_xticks(positions)
    axes[0].set_xticklabels(
        [record_frame.loc[record_frame["dataset"].eq(key), "dataset_label"].iloc[0] for key in dataset_order],
        rotation=15,
        ha="right",
    )
    axes[0].set_ylabel("Pearson correlation")
    axes[0].set_title("Cross-stage residual similarity")
    axes[0].axhline(0.0, color="#666666", linewidth=0.8)
    axes[0].plot([], [], color="#1f77b4", linewidth=7, label="Same recording")
    axes[0].plot([], [], color="#b8b8b8", linewidth=7, label="Different recording")
    axes[0].legend(frameon=False, loc="lower right")

    delta_by_dataset = [
        record_frame.loc[record_frame["dataset"].eq(dataset), "delta_pearson"].to_numpy()
        for dataset in dataset_order
    ]
    axes[1].violinplot(delta_by_dataset, positions=positions, showmedians=True, widths=0.75)
    axes[1].axhline(0.0, color="#9b1c1c", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(positions)
    axes[1].set_xticklabels(
        [record_frame.loc[record_frame["dataset"].eq(key), "dataset_label"].iloc[0] for key in dataset_order],
        rotation=15,
        ha="right",
    )
    axes[1].set_ylabel(r"Within $-$ matched-between correlation")
    axes[1].set_title("Recording-specific persistence effect")
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"figure_cross_stage_persistence.{suffix}", dpi=300)
    plt.close(figure)


def plot_loso(loso_summary: pd.DataFrame, output_dir: Path) -> None:
    methods = [
        "same_record_loso",
        "same_record_loso_source_prior_lambda1",
        "random_record_loso",
        "loo_dataset_stage_population",
        "zero",
        "full_five_stage_oracle",
    ]
    labels = ["Same-record LOSO", "LOSO + source prior", "Random record", "Dataset-stage", "Zero", "Five-stage oracle"]
    colors = ["#1f77b4", "#6a51a3", "#b8b8b8", "#d8a03b", "#444444", "#2b8c5a"]
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), constrained_layout=True)
    for axis, variant, title in zip(
        axes,
        ("raw", "dataset_stage_residualized"),
        ("Raw held-out residual", "Dataset-stage residualized"),
    ):
        subset = loso_summary.loc[
            loso_summary["scope"].eq("pooled_macro_dataset")
            & loso_summary["variant"].eq(variant)
            & loso_summary["metric"].eq("rmse_db")
        ].set_index("method")
        x = np.arange(len(methods))
        means = np.asarray([subset.loc[method, "mean"] for method in methods])
        lower = np.asarray([subset.loc[method, "ci95_low"] for method in methods])
        upper = np.asarray([subset.loc[method, "ci95_high"] for method in methods])
        axis.bar(x, means, color=colors, width=0.72)
        axis.errorbar(x, means, yerr=np.vstack([means - lower, upper - means]), fmt="none", color="black", capsize=3)
        axis.set_xticks(x)
        axis.set_xticklabels(labels, rotation=25, ha="right")
        axis.set_ylabel("Held-out-stage RMSE (dB)")
        axis.set_title(title)
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"figure_loso_generalization.{suffix}", dpi=300)
    plt.close(figure)


def plot_residual_examples(
    curve_frame: pd.DataFrame,
    record_frame: pd.DataFrame,
    output_dir: Path,
) -> None:
    datasets = [spec.key for spec in TARGET_SPECS if spec.key in set(record_frame["dataset"])]
    figure, axes = plt.subplots(len(datasets), 2, figsize=(12.0, 3.0 * len(datasets)), squeeze=False, constrained_layout=True)
    stage_colors = dict(zip(STAGE_NAMES, ["#444444", "#e69f00", "#56b4e9", "#0072b2", "#cc79a7"]))
    for row_index, dataset in enumerate(datasets):
        records = record_frame.loc[record_frame["dataset"].eq(dataset)].sort_values("delta_pearson")
        median_position = len(records) // 2
        representative = records.iloc[median_position]
        same = curve_frame.loc[
            curve_frame["dataset"].eq(dataset)
            & curve_frame["recording_id"].eq(representative["recording_id"])
        ]
        for stage in STAGE_NAMES:
            stage_curve = same.loc[same["stage"].eq(stage)]
            axes[row_index, 0].plot(
                stage_curve["frequency_hz"], stage_curve["q_db"], label=stage, color=stage_colors[stage], linewidth=1.3
            )
        label = str(representative["dataset_label"])
        axes[row_index, 0].set_title(f"{label}: same recording ({representative['recording_id']})")
        axes[row_index, 0].set_ylabel("Residual log-PSD (dB)")
        axes[row_index, 0].axhline(0.0, color="#999999", linewidth=0.6)
        if row_index == 0:
            axes[row_index, 0].legend(ncol=5, frameon=False, fontsize=8)

        quantiles = np.linspace(0.1, 0.9, 5)
        selected_positions = np.unique(
            np.clip(np.rint(quantiles * (len(records) - 1)).astype(int), 0, len(records) - 1)
        )
        for position in selected_positions:
            selected = records.iloc[int(position)]
            curves = curve_frame.loc[
                curve_frame["dataset"].eq(dataset)
                & curve_frame["recording_id"].eq(selected["recording_id"])
            ]
            pivot = curves.pivot(index="frequency_hz", columns="stage", values="q_db")
            axes[row_index, 1].plot(
                pivot.index,
                np.mean(pivot[list(STAGE_NAMES)].to_numpy(), axis=1),
                linewidth=1.2,
                label=str(selected["recording_id"]),
            )
        axes[row_index, 1].set_title(f"{label}: different recordings")
        axes[row_index, 1].axhline(0.0, color="#999999", linewidth=0.6)
        if row_index == 0:
            axes[row_index, 1].legend(frameon=False, fontsize=7, ncol=2)
        for column in range(2):
            axes[row_index, column].set_xlim(0.3, 40.0)
            if row_index == len(datasets) - 1:
                axes[row_index, column].set_xlabel("Frequency (Hz)")
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"figure_residual_examples.{suffix}", dpi=300)
    plt.close(figure)


def main() -> None:
    args = build_parser().parse_args()
    if args.samples_per_stage < 1 or args.min_epochs_per_stage < args.samples_per_stage:
        raise ValueError("min-epochs-per-stage must be >= samples-per-stage >= 1")
    if args.resamples < 1 or args.bootstrap_samples < 1 or args.permutation_samples < 1:
        raise ValueError("resampling and inference sample counts must be positive")

    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = resolve_project_path(args.artifact_root)
    selected_keys = set(args.dataset or [spec.key for spec in TARGET_SPECS])
    selected_specs = [spec for spec in TARGET_SPECS if spec.key in selected_keys]

    all_cross_replicates: list[pd.DataFrame] = []
    all_cross_pairs: list[pd.DataFrame] = []
    all_loso_replicates: list[pd.DataFrame] = []
    all_loso_aggregate: list[pd.DataFrame] = []
    all_curve_frames: list[pd.DataFrame] = []
    eligibility_rows: list[dict[str, Any]] = []
    artifact_provenance: dict[str, Any] = {}

    for spec in selected_specs:
        artifact_path = artifact_root / spec.artifact_subdir / "stage_spectral_artifact.npz"
        artifact = StageConditionedSpectralArtifact.load(artifact_path)
        manifest_path = resolve_project_path(spec.manifest)
        manifest = pd.read_csv(
            manifest_path,
            dtype={"subject_id": str, "recording_id": str, "path": str},
        )
        signature = cache_signature(args, artifact)
        cache_dir = output_dir / "cache" / signature / spec.key
        residual_parts: list[np.ndarray] = []
        metadata_rows: list[dict[str, str]] = []
        eligible_seen = 0
        for record_index, row in enumerate(
            tqdm(manifest.itertuples(index=False), total=len(manifest), desc=f"PSD {spec.key}")
        ):
            residuals, counts, exclusion = load_record_stage_residuals(
                row,
                record_index=record_index,
                spec=spec,
                artifact=artifact,
                args=args,
                cache_dir=cache_dir,
            )
            if residuals is not None:
                eligible_seen += 1
                if args.max_records_per_dataset > 0 and eligible_seen > args.max_records_per_dataset:
                    exclusion = "smoke_test_record_limit"
                    residuals = None
            eligibility = {
                "dataset": spec.key,
                "dataset_label": spec.label,
                "subject_id": str(row.subject_id),
                "recording_id": str(row.recording_id),
                "included": residuals is not None,
                "exclusion_reason": exclusion,
            }
            eligibility.update(
                {f"n_{STAGE_NAMES[stage]}": int(counts[stage]) for stage in range(len(STAGE_NAMES))}
            )
            eligibility_rows.append(eligibility)
            if residuals is None:
                continue
            residual_parts.append(residuals.astype(np.float32))
            metadata_rows.append(
                {
                    "dataset": spec.key,
                    "dataset_label": spec.label,
                    "subject_id": str(row.subject_id),
                    "recording_id": str(row.recording_id),
                }
            )
        if len(residual_parts) < 2:
            raise RuntimeError(f"{spec.key} has fewer than two eligible recordings")
        q = np.stack(residual_parts).astype(np.float64)
        metadata = pd.DataFrame(metadata_rows)
        projection = smooth_projection_matrix(
            artifact.smooth_basis, ridge=args.ridge, smoothness=args.smoothness
        )
        prior_projection, prior_offset = smooth_affine_projection(
            artifact.smooth_basis,
            ridge=args.ridge,
            smoothness=args.smoothness,
            coefficient_prior_mean=artifact.coefficient_mean,
            coefficient_prior_std=artifact.coefficient_std,
            coefficient_prior_weight=1.0,
        )
        cross_replicates, cross_pairs = cross_stage_rows(
            q, metadata, dataset_key=spec.key, seed=args.seed
        )
        loso_replicates, loso_aggregate = loso_rows(
            q,
            metadata,
            projection,
            prior_projection,
            prior_offset,
            dataset_key=spec.key,
            seed=args.seed,
        )
        all_cross_replicates.append(cross_replicates)
        all_cross_pairs.append(cross_pairs)
        all_loso_replicates.append(loso_replicates)
        all_loso_aggregate.append(loso_aggregate)
        all_curve_frames.append(write_curve_table(q, metadata, artifact.frequency_hz))
        artifact_provenance[spec.key] = {
            "artifact": str(artifact_path.resolve()),
            "manifest": str(manifest_path.resolve()),
            "artifact_metadata": artifact.metadata,
            "artifact_stage_counts": artifact.stage_counts.tolist(),
            "eligible_recordings": len(residual_parts),
            "signal_scale": spec.signal_scale,
        }
        print(
            json.dumps(
                {
                    "dataset": spec.key,
                    "eligible_recordings": len(residual_parts),
                    "total_manifest_recordings": len(manifest),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    eligibility_frame = pd.DataFrame(eligibility_rows)
    cross_replicates = pd.concat(all_cross_replicates, ignore_index=True)
    cross_pairs = pd.concat(all_cross_pairs, ignore_index=True)
    loso_replicates = pd.concat(all_loso_replicates, ignore_index=True)
    loso_aggregate = pd.concat(all_loso_aggregate, ignore_index=True)
    curve_frame = pd.concat(all_curve_frames, ignore_index=True)
    record_frame, cross_summary, pair_summary = summarize_cross_stage(
        cross_pairs,
        bootstrap_samples=args.bootstrap_samples,
        permutation_samples=args.permutation_samples,
        seed=args.seed,
    )
    loso_summary = summarize_loso(
        loso_aggregate,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    loso_contrasts = summarize_loso_contrasts(
        loso_aggregate,
        bootstrap_samples=args.bootstrap_samples,
        permutation_samples=args.permutation_samples,
        seed=args.seed,
    )

    eligibility_frame.to_csv(output_dir / "eligibility_by_recording.csv", index=False)
    cross_replicates.to_csv(
        output_dir / "cross_stage_metrics_by_resample.csv.gz", index=False, compression="gzip"
    )
    cross_pairs.to_csv(output_dir / "cross_stage_metrics_by_recording_pair.csv", index=False)
    record_frame.to_csv(output_dir / "cross_stage_metrics_by_recording.csv", index=False)
    cross_summary.to_csv(output_dir / "cross_stage_summary.csv", index=False)
    pair_summary.to_csv(output_dir / "cross_stage_pair_summary.csv", index=False)
    loso_replicates.to_csv(
        output_dir / "loso_metrics_by_resample.csv.gz", index=False, compression="gzip"
    )
    loso_aggregate.to_csv(output_dir / "loso_metrics_by_recording_stage.csv", index=False)
    loso_summary.to_csv(output_dir / "loso_summary.csv", index=False)
    loso_contrasts.to_csv(output_dir / "loso_paired_contrasts.csv", index=False)
    curve_frame.to_csv(
        output_dir / "stage_residual_curves.csv.gz", index=False, compression="gzip"
    )

    protocol = {
        "experiment": "PASF experiment 1: recording nuisance persistence across sleep stages",
        "target_labels_used_for_adaptation": False,
        "target_labels_used_for_offline_mechanism_analysis": True,
        "primary_estimand": (
            "mean recording-level median over 10 stage pairs of "
            "within-record Pearson minus same-dataset matched-between-record Pearson"
        ),
        "baselines": {
            "cross_stage": ["same_record", "same_dataset_different_record_matched_by_stage_pair"],
            "loso": [
                "zero",
                "random_record_loso",
                "leave_one_record_out_dataset_stage_population",
                "full_five_stage_oracle",
                "same_record_loso_source_prior_lambda1",
            ],
        },
        "weights": {
            "epochs_per_stage_per_resample": args.samples_per_stage,
            "epoch_sampling": "uniform_without_replacement_within_true_stage",
            "stages_in_loso_estimator": "equal 1/4 weight",
            "stage_pairs_per_recording": "equal 1/10 weight",
            "recordings_within_dataset": "equal weight",
            "datasets_in_primary_pooled_result": f"equal 1/{len(selected_specs)} weight",
            "secondary_pooled_result": "record-count-weighted micro average",
        },
        "statistics": {
            "recording_is_independent_unit": True,
            "resamples": args.resamples,
            "bootstrap_samples": args.bootstrap_samples,
            "permutation_samples": args.permutation_samples,
            "cross_stage_test": "one-sided paired sign-flip randomization",
            "pairwise_multiple_testing": "Holm correction over 10 stage pairs",
        },
        "loso_projection": {
            "num_basis": 10,
            "ridge": args.ridge,
            "smoothness": args.smoothness,
            "primary_coefficient_prior_weight": 0.0,
            "sensitivity_coefficient_prior_weight": 1.0,
            "sensitivity_max_abs_db": 12.0,
        },
        "configuration": {
            key: value
            for key, value in vars(args).items()
            if key not in {"output_dir", "artifact_root"}
        },
        "artifact_root": str(artifact_root),
        "output_dir": str(output_dir),
        "artifacts": artifact_provenance,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_cross_stage(record_frame, output_dir)
    plot_loso(loso_summary, output_dir)
    plot_residual_examples(curve_frame, record_frame, output_dir)

    print("\nCross-stage primary summary")
    print(cross_summary.to_string(index=False))
    print("\nLOSO pooled macro summary")
    print(
        loso_summary.loc[
            loso_summary["scope"].eq("pooled_macro_dataset")
            & loso_summary["metric"].isin(["pearson", "rmse_db", "mse_gain_vs_zero"])
        ].to_string(index=False)
    )
    print(json.dumps({"output_dir": str(output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
