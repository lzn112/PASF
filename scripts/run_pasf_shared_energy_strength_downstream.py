from __future__ import annotations

"""Run PASF with shared-energy adaptive strength on the controlled 2x2.

For every registered recording/condition from the locked 2x2 audit, frozen
source-model soft pseudo-stage probabilities define five stage-conditioned
residual curves:

    q_c(f) = weighted_median_t(L_t(f) - mu_c(f); weight=p_t(c)).

The correction curve is the smoothed stage-equal shared residual q_bar.  The
recording-level strength is then

    s = E_shared / (E_shared + E_stage + eps),

where E_shared = ||q_bar||_2^2 and E_stage is the mean squared deviation of
stage residuals around q_bar.  No target labels are used by the selector; labels
remain only for the controlled context construction and downstream evaluation.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SRC_DIR, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from audit_pasf_adaptive_selector_2x2 import (  # noqa: E402
    CONDITIONS,
    context_probabilities,
)
from run_pasf_controlled_corruption import (  # noqa: E402
    TARGET_SPECS as CHECKPOINT_SPECS,
    resolve_path,
)
from run_pasf_physiology_only_shift import (  # noqa: E402
    TARGET_SPECS,
    load_frozen_probability_cache,
)
from run_stage_conditioned_spectral_pilot import (  # noqa: E402
    clear_record_cache,
    normalized_record_signal,
    predict_record_probabilities,
)
from tentsleep.controlled_corruption import (  # noqa: E402
    apply_power_response,
    corruption_response_db,
    stable_seed,
)
from tentsleep.mechanism_analysis import (  # noqa: E402
    apply_smooth_affine_projection,
    apply_smooth_projection,
    smooth_projection_matrix,
)
from tentsleep.metrics import compute_metrics  # noqa: E402
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    StageConditionedSpectralArtifact,
    compute_log_psd,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


CONDITION_LABELS = {
    "base": "Base",
    "physiology_only": "Physiology-only",
    "acquisition_only": "Acquisition-only",
    "mixed": "Mixed",
}
ACQUISITION_CONDITIONS = frozenset(("acquisition_only", "mixed"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--audit-dir",
        type=Path,
        default=Path("runs/pasf_adaptive_selector_2x2_audit_20260814"),
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("runs/lodo4_full_pasf_cosine_tau05_20260808"),
    )
    parser.add_argument(
        "--probability-cache-root",
        type=Path,
        default=Path("runs/lodo4_full_seed42_pasf_ablation_20260811/probability"),
    )
    parser.add_argument("--dataset", action="append", choices=tuple(x.key for x in TARGET_SPECS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--family", default="random_smooth_spline")
    parser.add_argument("--amplitude-db", type=float, default=3.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--permutation-samples", type=int, default=10000)
    parser.add_argument("--max-records-per-dataset", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    return parser


def scalar_text(value: np.ndarray) -> str:
    return str(np.asarray(value).item())


def output_cache_path(root: Path, dataset: str, source_cache_path: Path) -> Path:
    return root / "cache" / dataset / source_cache_path.name


def load_audit_payload(cache_path: Path) -> dict[str, Any]:
    with np.load(cache_path, allow_pickle=False) as cached:
        payload = {key: np.asarray(cached[key]) for key in cached.files}
    required = {
        "dataset",
        "subject_id",
        "recording_id",
        "context_size",
        "condition_labels",
        "condition_selected_indices",
    }
    missing = required.difference(payload)
    if missing:
        raise RuntimeError(f"incomplete audit cache {cache_path}: missing {sorted(missing)}")
    context_size = int(np.asarray(payload["context_size"]).item())
    if payload["condition_labels"].shape != (len(CONDITIONS), context_size):
        raise ValueError(f"{cache_path}: unexpected condition_labels shape")
    if payload["condition_selected_indices"].shape != (len(CONDITIONS), context_size):
        raise ValueError(f"{cache_path}: unexpected condition_selected_indices shape")
    return payload


def weighted_frequency_median(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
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


def shared_energy_strength(
    stage_residuals: np.ndarray, *, epsilon: float | None = None
) -> tuple[float, float, float, np.ndarray, np.ndarray]:
    curves = np.asarray(stage_residuals, dtype=np.float64)
    if curves.ndim != 2:
        raise ValueError("stage residuals must have shape (stages, frequencies)")
    if not np.all(np.isfinite(curves)):
        raise ValueError("stage residuals must be finite")
    shared = curves.mean(axis=0)
    deviations = curves - shared[None, :]
    e_shared = float(np.mean(np.square(shared)))
    e_stage = float(np.mean(np.square(deviations)))
    eps = np.finfo(np.float64).eps if epsilon is None else float(epsilon)
    strength = e_shared / (e_shared + e_stage + eps)
    return float(np.clip(strength, 0.0, 1.0)), e_shared, e_stage, shared, deviations


def estimate_shared_energy_curve(
    spectra: np.ndarray,
    probabilities: np.ndarray,
    stage_templates: np.ndarray,
    projection: np.ndarray,
    *,
    projection_offset: np.ndarray | None = None,
    max_correction_db: float,
) -> dict[str, Any]:
    probs = np.asarray(probabilities, dtype=np.float64)
    probs = np.clip(np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    normalizer = probs.sum(axis=1, keepdims=True)
    if np.any(normalizer <= 0.0):
        raise ValueError("pseudo-stage probabilities contain zero-mass rows")
    probs = probs / normalizer
    templates = np.asarray(stage_templates, dtype=np.float64)
    raw_stage = np.empty_like(templates)
    for stage in range(templates.shape[0]):
        raw_stage[stage] = weighted_frequency_median(
            np.asarray(spectra, dtype=np.float64) - templates[stage][None, :],
            probs[:, stage],
        )
    if projection_offset is None:
        smooth_stage = apply_smooth_projection(raw_stage, projection)
    else:
        smooth_stage = apply_smooth_affine_projection(raw_stage, projection, projection_offset)
    strength, e_shared, e_stage, smooth_shared, smooth_deviations = shared_energy_strength(
        smooth_stage
    )
    raw_shared = raw_stage.mean(axis=0)
    if projection_offset is None:
        smooth_raw_shared = apply_smooth_projection(raw_shared[None, :], projection)[0]
    else:
        smooth_raw_shared = apply_smooth_affine_projection(
            raw_shared[None, :], projection, projection_offset
        )[0]
    if not np.allclose(smooth_shared, smooth_raw_shared, atol=1e-8, rtol=1e-8):
        raise RuntimeError("smooth projection should be linear for the shared curve")
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    clipped_curve = np.clip(smooth_shared, -limit, limit)
    clipped_fraction = float(np.mean(np.abs(smooth_shared) > limit))
    return {
        "curve": clipped_curve,
        "raw_shared": raw_shared,
        "smooth_stage_residuals": smooth_stage,
        "smooth_stage_deviations": smooth_deviations,
        "strength": strength,
        "e_shared": e_shared,
        "e_stage": e_stage,
        "stage_to_shared_ratio": e_stage / (e_shared + np.finfo(np.float64).eps),
        "clipped_fraction": clipped_fraction,
        "pseudo_stage_mass": probs.sum(axis=0),
    }


def cache_complete(cache_path: Path) -> bool:
    if not cache_path.exists():
        return False
    try:
        with np.load(cache_path, allow_pickle=False) as payload:
            required = {
                "condition_labels",
                "condition_strengths",
                "condition_curves",
                "condition_probabilities",
                "e_shared",
                "e_stage",
            }
            return required.issubset(payload.files)
    except (OSError, ValueError):
        return False


def compute_record(
    *,
    model: torch.nn.Module,
    dataset: Any,
    record_index: int,
    artifact: StageConditionedSpectralArtifact,
    projection: np.ndarray,
    clean_probabilities: np.ndarray,
    payload: dict[str, Any],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    signal, _ = normalized_record_signal(dataset, record_index, load_labels=False)
    record = dataset.records[record_index]
    sampling_rate = float(artifact.metadata.get("sampling_rate", 100.0))
    design = corruption_response_db(
        artifact.frequency_hz,
        args.family,
        args.amplitude_db,
        seed=stable_seed(args.seed, record.recording_id, args.family),
        smooth_basis=artifact.smooth_basis,
    )
    corrupted_signal = apply_power_response(
        signal,
        sampling_rate=sampling_rate,
        frequency_hz=artifact.frequency_hz,
        response_db=design,
    )
    corrupted_probabilities = predict_record_probabilities(
        model,
        corrupted_signal,
        device,
        n_periods=int(dataset.n_periods),
        sequence_stride=int(dataset.sequence_stride),
        batch_size=int(args.batch_size),
        num_classes=len(STAGE_NAMES),
    )
    selected_indices = np.asarray(payload["condition_selected_indices"], dtype=np.int64)
    condition_labels = np.asarray(payload["condition_labels"], dtype=np.int8)
    context_size = int(np.asarray(payload["context_size"]).item())
    condition_curves = np.empty(
        (len(CONDITIONS), artifact.frequency_hz.size), dtype=np.float64
    )
    condition_probabilities = np.empty(
        (len(CONDITIONS), context_size, len(STAGE_NAMES)), dtype=np.float32
    )
    strengths = np.empty(len(CONDITIONS), dtype=np.float64)
    e_shared = np.empty(len(CONDITIONS), dtype=np.float64)
    e_stage = np.empty(len(CONDITIONS), dtype=np.float64)
    stage_ratio = np.empty(len(CONDITIONS), dtype=np.float64)
    clipped_fraction = np.empty(len(CONDITIONS), dtype=np.float64)
    pseudo_stage_mass = np.empty((len(CONDITIONS), len(STAGE_NAMES)), dtype=np.float64)

    for condition_index, condition in enumerate(CONDITIONS):
        chronological = np.sort(selected_indices[condition_index])
        scoring_signal = corrupted_signal if condition in ACQUISITION_CONDITIONS else signal
        raw_probs = (
            corrupted_probabilities if condition in ACQUISITION_CONDITIONS else clean_probabilities
        )
        _, spectra = compute_log_psd(
            scoring_signal[chronological],
            sampling_rate=sampling_rate,
            nperseg=int(artifact.metadata.get("welch_nperseg", 512)),
            frequency_hz=artifact.frequency_hz,
        )
        estimate = estimate_shared_energy_curve(
            spectra,
            raw_probs[chronological],
            artifact.stage_log_psd,
            projection,
            max_correction_db=args.max_correction_db,
        )
        curve = np.asarray(estimate["curve"], dtype=np.float64)
        strength = float(estimate["strength"])
        probabilities = context_probabilities(
            model=model,
            signal=scoring_signal,
            selected_indices=chronological,
            curve=curve,
            strength=strength,
            sampling_rate=sampling_rate,
            frequency_hz=artifact.frequency_hz,
            device=device,
            dataset=dataset,
            batch_size=args.batch_size,
            raw_probabilities=raw_probs,
        )
        condition_curves[condition_index] = curve
        condition_probabilities[condition_index] = probabilities
        strengths[condition_index] = strength
        e_shared[condition_index] = float(estimate["e_shared"])
        e_stage[condition_index] = float(estimate["e_stage"])
        stage_ratio[condition_index] = float(estimate["stage_to_shared_ratio"])
        clipped_fraction[condition_index] = float(estimate["clipped_fraction"])
        pseudo_stage_mass[condition_index] = np.asarray(
            estimate["pseudo_stage_mass"], dtype=np.float64
        )

    return {
        "dataset": np.asarray(scalar_text(payload["dataset"])),
        "subject_id": np.asarray(scalar_text(payload["subject_id"])),
        "recording_id": np.asarray(scalar_text(payload["recording_id"])),
        "context_size": np.asarray(context_size, dtype=np.int32),
        "condition_labels": condition_labels,
        "condition_selected_indices": selected_indices,
        "condition_strengths": strengths,
        "condition_curves": condition_curves,
        "condition_probabilities": condition_probabilities,
        "e_shared": e_shared,
        "e_stage": e_stage,
        "stage_to_shared_ratio": stage_ratio,
        "clipped_fraction": clipped_fraction,
        "pseudo_stage_mass": pseudo_stage_mass,
    }


def record_rows(cache_path: Path) -> list[dict[str, Any]]:
    with np.load(cache_path, allow_pickle=False) as payload:
        dataset = scalar_text(payload["dataset"])
        subject_id = scalar_text(payload["subject_id"])
        recording_id = scalar_text(payload["recording_id"])
        context_size = int(np.asarray(payload["context_size"]).item())
        labels = np.asarray(payload["condition_labels"], dtype=np.int64)
        probabilities = np.asarray(payload["condition_probabilities"], dtype=np.float64)
        strengths = np.asarray(payload["condition_strengths"], dtype=np.float64)
        e_shared = np.asarray(payload["e_shared"], dtype=np.float64)
        e_stage = np.asarray(payload["e_stage"], dtype=np.float64)
        stage_ratio = np.asarray(payload["stage_to_shared_ratio"], dtype=np.float64)
        clipped_fraction = np.asarray(payload["clipped_fraction"], dtype=np.float64)
        pseudo_stage_mass = np.asarray(payload["pseudo_stage_mass"], dtype=np.float64)
    rows: list[dict[str, Any]] = []
    for condition_index, condition in enumerate(CONDITIONS):
        predictions = probabilities[condition_index].argmax(axis=1)
        metrics = compute_metrics(
            labels[condition_index], predictions, num_classes=len(STAGE_NAMES)
        )
        row: dict[str, Any] = {
            "dataset": dataset,
            "subject_id": subject_id,
            "recording_id": recording_id,
            "condition": condition,
            "policy": "shared_energy",
            "applied_strength": float(strengths[condition_index]),
            "e_shared": float(e_shared[condition_index]),
            "e_stage": float(e_stage[condition_index]),
            "stage_to_shared_ratio": float(stage_ratio[condition_index]),
            "clipped_fraction": float(clipped_fraction[condition_index]),
            "context_size": context_size,
            "n_epochs": int(labels.shape[1]),
            "accuracy": metrics.accuracy,
            "balanced_accuracy": metrics.balanced_accuracy,
            "macro_f1": metrics.macro_f1,
            "cohen_kappa": metrics.cohen_kappa,
        }
        total_mass = float(np.sum(pseudo_stage_mass[condition_index]))
        for stage_index, stage_name in enumerate(STAGE_NAMES):
            row[f"pseudo_mass_{stage_name}"] = float(
                pseudo_stage_mass[condition_index, stage_index]
            )
            row[f"pseudo_frac_{stage_name}"] = float(
                pseudo_stage_mass[condition_index, stage_index] / max(total_mass, 1e-12)
            )
        row.update({f"f1_{stage}": value for stage, value in metrics.per_stage_f1.items()})
        rows.append(row)
    return rows


def domain_macro(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_columns = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "cohen_kappa",
        *[f"f1_{stage}" for stage in STAGE_NAMES],
        "applied_strength",
        "e_shared",
        "e_stage",
        "stage_to_shared_ratio",
        "clipped_fraction",
    ]
    by_domain = (
        frame.groupby(["dataset", "condition", "policy"], sort=False)[metric_columns]
        .mean()
        .reset_index()
    )
    counts = (
        frame.groupby(["dataset", "condition", "policy"], sort=False)
        .size()
        .rename("recordings")
        .reset_index()
    )
    by_domain = by_domain.merge(
        counts, on=["dataset", "condition", "policy"], validate="one_to_one"
    )
    summary = (
        by_domain.groupby(["condition", "policy"], sort=False)[metric_columns]
        .mean()
        .reset_index()
    )
    return by_domain, summary


def strength_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition, part in frame.groupby("condition", sort=False):
        domain_parts = [x["applied_strength"].to_numpy(float) for _, x in part.groupby("dataset")]
        pooled = part["applied_strength"].to_numpy(float)
        rows.append(
            {
                "condition": condition,
                "recordings": int(len(part)),
                "mean_strength_domain_macro": float(np.mean([x.mean() for x in domain_parts])),
                "median_strength_pooled": float(np.median(pooled)),
                "q05_strength_pooled": float(np.quantile(pooled, 0.05)),
                "q25_strength_pooled": float(np.quantile(pooled, 0.25)),
                "q75_strength_pooled": float(np.quantile(pooled, 0.75)),
                "q95_strength_pooled": float(np.quantile(pooled, 0.95)),
                "fraction_below_0p25_domain_macro": float(
                    np.mean([np.mean(x < 0.25) for x in domain_parts])
                ),
                "fraction_above_0p75_domain_macro": float(
                    np.mean([np.mean(x > 0.75) for x in domain_parts])
                ),
            }
        )
    return pd.DataFrame(rows)


def paired_contrasts(
    shared: pd.DataFrame,
    fixed: pd.DataFrame,
    *,
    soft: pd.DataFrame | None,
    samples: int,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    keys = ["dataset", "subject_id", "recording_id", "condition"]
    references = fixed.loc[
        fixed["policy"].isin(("s0", "s0p5", "adaptive")), keys + ["policy", "macro_f1"]
    ]
    pivot = references.pivot(index=keys, columns="policy", values="macro_f1").reset_index()
    if soft is not None and not soft.empty:
        soft_primary = soft.loc[
            np.isclose(soft["temperature"], 0.5), keys + ["macro_f1"]
        ].rename(columns={"macro_f1": "soft_tau_0p5"})
        if not soft_primary.empty:
            pivot = pivot.merge(soft_primary, on=keys, how="left", validate="one_to_one")
    merged = shared[keys + ["macro_f1"]].rename(columns={"macro_f1": "shared"}).merge(
        pivot, on=keys, how="inner", validate="one_to_one"
    )
    if len(merged) != len(shared):
        raise RuntimeError("shared/fixed downstream pairing is incomplete")
    reference_columns = [x for x in ("s0", "s0p5", "adaptive", "soft_tau_0p5") if x in merged.columns]
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        condition_frame = merged.loc[merged["condition"].eq(condition)].copy()
        for reference in reference_columns:
            condition_frame["delta"] = condition_frame["shared"] - condition_frame[reference]
            condition_frame = condition_frame[np.isfinite(condition_frame["delta"])]
            parts = [x["delta"].to_numpy(float) for _, x in condition_frame.groupby("dataset")]
            estimate = float(np.mean([x.mean() for x in parts]))
            rng = np.random.default_rng(stable_seed(seed, "shared_boot", condition, reference))
            bootstrap = np.empty(samples, dtype=np.float64)
            for index in range(samples):
                bootstrap[index] = np.mean(
                    [np.mean(rng.choice(x, size=len(x), replace=True)) for x in parts]
                )
            low, high = (float(x) for x in np.quantile(bootstrap, (0.025, 0.975)))
            rng = np.random.default_rng(stable_seed(seed, "shared_perm", condition, reference))
            null = np.empty(permutations, dtype=np.float64)
            for index in range(permutations):
                null[index] = np.mean(
                    [np.mean(x * rng.choice((-1.0, 1.0), size=len(x))) for x in parts]
                )
            p_value = float((1 + np.sum(np.abs(null) >= abs(estimate))) / (permutations + 1))
            pooled = condition_frame["delta"].to_numpy(float)
            rows.append(
                {
                    "condition": condition,
                    "contrast": f"shared_minus_{reference}",
                    "macro_f1_difference": estimate,
                    "ci_low": low,
                    "ci_high": high,
                    "paired_permutation_p_two_sided": p_value,
                    "shared_better_count": int(np.sum(pooled > 0)),
                    "tied_count": int(np.sum(np.isclose(pooled, 0.0))),
                    "shared_worse_count": int(np.sum(pooled < 0)),
                }
            )
    return pd.DataFrame(rows)


def regret_audit(shared: pd.DataFrame, fixed: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    keys = ["dataset", "subject_id", "recording_id", "condition"]
    fixed_pivot = fixed.pivot(index=keys, columns="policy", values="macro_f1").reset_index()
    fixed_pivot["oracle_grid_f1"] = fixed_pivot[["s0", "s0p5", "s1"]].max(axis=1)
    merged = shared[keys + ["macro_f1"]].merge(
        fixed_pivot[keys + ["oracle_grid_f1", "s0"]],
        on=keys,
        how="inner",
        validate="one_to_one",
    )
    merged["positive_grid_oracle_regret"] = (
        merged["oracle_grid_f1"] - merged["macro_f1"]
    ).clip(lower=0.0)
    merged["delta_vs_s0"] = merged["macro_f1"] - merged["s0"]
    rows: list[dict[str, Any]] = []
    for (dataset, condition), part in merged.groupby(["dataset", "condition"], sort=False):
        regret = part["positive_grid_oracle_regret"].to_numpy(float)
        delta = part["delta_vs_s0"].to_numpy(float)
        rows.append(
            {
                "dataset": dataset,
                "condition": condition,
                "policy": "shared_energy",
                "recordings": int(len(part)),
                "macro_f1": float(part["macro_f1"].mean()),
                "mean_positive_grid_oracle_regret": float(regret.mean()),
                "p90_positive_grid_oracle_regret": float(np.quantile(regret, 0.90)),
                "p95_positive_grid_oracle_regret": float(np.quantile(regret, 0.95)),
                "regret_gt_5pt_fraction": float(np.mean(regret > 0.05)),
                "regret_gt_10pt_fraction": float(np.mean(regret > 0.10)),
                "mean_delta_vs_s0": float(delta.mean()),
                "negative_transfer_vs_s0_fraction": float(np.mean(delta < 0.0)),
                "exceeds_discrete_grid_oracle_fraction": float(
                    np.mean((part["oracle_grid_f1"] - part["macro_f1"]).to_numpy(float) < 0.0)
                ),
            }
        )
    by_domain = pd.DataFrame(rows)
    metric_columns = [
        "macro_f1",
        "mean_positive_grid_oracle_regret",
        "p90_positive_grid_oracle_regret",
        "p95_positive_grid_oracle_regret",
        "regret_gt_5pt_fraction",
        "regret_gt_10pt_fraction",
        "mean_delta_vs_s0",
        "negative_transfer_vs_s0_fraction",
        "exceeds_discrete_grid_oracle_fraction",
    ]
    summary = (
        by_domain.groupby(["condition", "policy"], sort=False)[metric_columns]
        .mean()
        .reset_index()
    )
    return by_domain, summary


def add_bootstrap_intervals(
    summary: pd.DataFrame, frame: pd.DataFrame, *, samples: int, seed: int
) -> pd.DataFrame:
    output = summary.copy()
    lows: list[float] = []
    highs: list[float] = []
    for row in output.itertuples(index=False):
        selected = frame.loc[frame["condition"].eq(row.condition)]
        parts = [x["macro_f1"].to_numpy(float) for _, x in selected.groupby("dataset")]
        rng = np.random.default_rng(stable_seed(seed, "shared_ci", row.condition))
        draws = np.empty(samples, dtype=np.float64)
        for index in range(samples):
            draws[index] = np.mean(
                [np.mean(rng.choice(x, size=len(x), replace=True)) for x in parts]
            )
        low, high = (float(x) for x in np.quantile(draws, (0.025, 0.975)))
        lows.append(low)
        highs.append(high)
    output["macro_f1_ci_low"] = lows
    output["macro_f1_ci_high"] = highs
    return output


def write_report(
    output_dir: Path,
    summary: pd.DataFrame,
    strengths: pd.DataFrame,
    contrasts: pd.DataFrame,
    regret_summary: pd.DataFrame,
    fixed_summary: pd.DataFrame,
    recording_count: int,
) -> None:
    indexed_summary = summary.set_index("condition")
    fixed = fixed_summary.pivot(index="condition", columns="policy", values="macro_f1")
    indexed_strength = strengths.set_index("condition")
    lines = [
        "# PASF shared-energy adaptive strength: controlled 2x2 downstream",
        "",
        "## Protocol",
        "",
        "- q_c(f): frozen source-model soft pseudo-stage weighted median of L_t(f) - mu_c(f).",
        "- q_bar(f): stage-equal mean over the five smoothed q_c(f) curves.",
        "- Strength: E_shared / (E_shared + E_stage + eps).",
        "- Correction is fixed before the frozen classifier forward pass.",
        "- Contexts, checkpoints, PSD pipeline, source artifacts, and 3 dB random smooth spline corruption match the locked 2x2 audit.",
        "- Statistical unit: recording; summary uses equal four-domain macro averaging.",
        f"- Eligible recordings: {recording_count}.",
        "",
        "## Main table",
        "",
        "| Condition | Fixed s=0.5 F1 | Hard adaptive F1 | Shared-energy F1 | Mean strength | P05-P95 strength |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for condition in CONDITIONS:
        row = indexed_summary.loc[condition]
        strength = indexed_strength.loc[condition]
        lines.append(
            f"| {CONDITION_LABELS[condition]} | {100*fixed.loc[condition, 's0p5']:.2f} | "
            f"{100*fixed.loc[condition, 'adaptive']:.2f} | "
            f"{100*row.macro_f1:.2f} [{100*row.macro_f1_ci_low:.2f}, {100*row.macro_f1_ci_high:.2f}] | "
            f"{strength.mean_strength_domain_macro:.3f} | "
            f"{strength.q05_strength_pooled:.3f}-{strength.q95_strength_pooled:.3f} |"
        )
    lines.extend(
        [
            "",
            "## Paired contrasts",
            "",
            "| Condition | Contrast | Delta F1 (95% CI) | p | Better / tied / worse |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for row in contrasts.itertuples(index=False):
        lines.append(
            f"| {CONDITION_LABELS[row.condition]} | {row.contrast} | "
            f"{100*row.macro_f1_difference:+.2f} "
            f"[{100*row.ci_low:+.2f}, {100*row.ci_high:+.2f}] | "
            f"{row.paired_permutation_p_two_sided:.4f} | "
            f"{row.shared_better_count} / {row.tied_count} / {row.shared_worse_count} |"
        )
    lines.extend(
        [
            "",
            "## Regret audit",
            "",
            "The diagnostic oracle is the best of the already evaluated fixed grid s=0/0.5/1.",
            "",
            "| Condition | Mean regret | P95 regret | Regret >5 pt | NT vs s=0 | Mean delta vs s=0 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in regret_summary.itertuples(index=False):
        lines.append(
            f"| {CONDITION_LABELS[row.condition]} | "
            f"{100*row.mean_positive_grid_oracle_regret:.2f} | "
            f"{100*row.p95_positive_grid_oracle_regret:.2f} | "
            f"{row.regret_gt_5pt_fraction:.1%} | "
            f"{row.negative_transfer_vs_s0_fraction:.1%} | "
            f"{100*row.mean_delta_vs_s0:+.2f} |"
        )
    lines.extend(
        [
            "",
            "## Strength distribution",
            "",
            "| Condition | Mean | Median | Q25-Q75 | <0.25 | >0.75 |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in strengths.itertuples(index=False):
        lines.append(
            f"| {CONDITION_LABELS[row.condition]} | "
            f"{row.mean_strength_domain_macro:.3f} | {row.median_strength_pooled:.3f} | "
            f"{row.q25_strength_pooled:.3f}-{row.q75_strength_pooled:.3f} | "
            f"{row.fraction_below_0p25_domain_macro:.1%} | "
            f"{row.fraction_above_0p75_domain_macro:.1%} |"
        )
    (output_dir / "shared_energy_strength_downstream_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    args = build_parser().parse_args()
    audit_dir = resolve_path(args.audit_dir)
    output_dir = resolve_path(
        args.output_dir or (audit_dir / "downstream" / "shared_energy_strength")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = resolve_path(args.artifact_root)
    probability_root = resolve_path(args.probability_cache_root)
    device = pick_device(args.device)
    selected_datasets = set(args.dataset or [spec.key for spec in TARGET_SPECS])
    checkpoint_by_key = {spec.key: spec for spec in CHECKPOINT_SPECS}
    for spec in [x for x in TARGET_SPECS if x.key in selected_datasets]:
        source_cache_paths = sorted((audit_dir / "cache" / spec.key).glob("*.npz"))
        if not source_cache_paths:
            raise RuntimeError(f"no audit caches found for {spec.key}")
        if args.max_records_per_dataset > 0:
            source_cache_paths = source_cache_paths[: args.max_records_per_dataset]
        checkpoint_spec = checkpoint_by_key[spec.key]
        artifact = StageConditionedSpectralArtifact.load(
            artifact_root / spec.artifact_subdir / "stage_spectral_artifact.npz"
        )
        clean_probability_map, _ = load_frozen_probability_cache(
            probability_root / spec.artifact_subdir / "grid" / "strength_grid_candidates.npz"
        )
        model, checkpoint_payload = restore_lodo_model(
            resolve_path(checkpoint_spec.checkpoint), device
        )
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        dataset = build_checkpoint_dataset(
            checkpoint_payload, resolve_path(checkpoint_spec.manifest), split="test"
        )
        projection = smooth_projection_matrix(
            artifact.smooth_basis, ridge=args.ridge, smoothness=args.smoothness
        )
        for source_cache_path in tqdm(
            source_cache_paths, desc=f"shared-energy {spec.key}"
        ):
            record_index = int(source_cache_path.name.split("_", 1)[0])
            if record_index >= len(dataset.records):
                raise IndexError(f"{source_cache_path}: record index is outside dataset")
            payload = load_audit_payload(source_cache_path)
            record = dataset.records[record_index]
            if scalar_text(payload["recording_id"]) != str(record.recording_id):
                raise RuntimeError(f"cache/dataset recording mismatch at {source_cache_path}")
            target_cache_path = output_cache_path(output_dir, spec.key, source_cache_path)
            if args.no_cache or not cache_complete(target_cache_path):
                clean_probabilities = clean_probability_map.get(str(record.recording_id))
                if clean_probabilities is None:
                    raise RuntimeError(
                        f"missing clean frozen probabilities: {spec.key}/{record.recording_id}"
                    )
                result = compute_record(
                    model=model,
                    dataset=dataset,
                    record_index=record_index,
                    artifact=artifact,
                    projection=projection,
                    clean_probabilities=clean_probabilities,
                    payload=payload,
                    args=args,
                    device=device,
                )
                target_cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(target_cache_path, **result)
            clear_record_cache(dataset, record_index)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    cache_paths = sorted((output_dir / "cache").glob("*/*.npz"))
    rows: list[dict[str, Any]] = []
    for cache_path in cache_paths:
        rows.extend(record_rows(cache_path))
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError("shared-energy inference produced no downstream rows")
    by_domain, summary = domain_macro(frame)
    summary = add_bootstrap_intervals(
        summary, frame, samples=args.bootstrap_samples, seed=args.seed
    )
    strengths = strength_distribution(frame)
    fixed_path = audit_dir / "downstream" / "downstream_by_recording.csv"
    fixed_summary_path = audit_dir / "downstream" / "downstream_summary.csv"
    fixed = pd.read_csv(fixed_path)
    fixed_summary = pd.read_csv(fixed_summary_path)
    soft_path = audit_dir / "downstream" / "soft_strength" / "soft_downstream_by_recording.csv"
    soft = pd.read_csv(soft_path) if soft_path.exists() else None
    contrasts = paired_contrasts(
        frame,
        fixed,
        soft=soft,
        samples=args.bootstrap_samples,
        permutations=args.permutation_samples,
        seed=args.seed,
    )
    regret_by_domain, regret_summary = regret_audit(frame, fixed)
    frame.to_csv(output_dir / "shared_energy_downstream_by_recording.csv", index=False)
    by_domain.to_csv(output_dir / "shared_energy_downstream_by_domain.csv", index=False)
    summary.to_csv(output_dir / "shared_energy_downstream_summary.csv", index=False)
    strengths.to_csv(output_dir / "shared_energy_strength_distribution.csv", index=False)
    contrasts.to_csv(output_dir / "shared_energy_paired_contrasts.csv", index=False)
    regret_by_domain.to_csv(output_dir / "shared_energy_regret_by_domain.csv", index=False)
    regret_summary.to_csv(output_dir / "shared_energy_regret_summary.csv", index=False)
    protocol = {
        "experiment": "pasf_shared_energy_strength_controlled_2x2_downstream",
        "audit_dir": str(audit_dir),
        "estimator": "soft_pseudostage_stage_conditioned_residual_shared_curve",
        "strength_rule": "E_shared / (E_shared + E_stage + eps)",
        "stage_residual_aggregation": "probability_weighted_frequency_median",
        "stage_residuals_smoothed_before_energy": True,
        "source_prior": False,
        "selector_uses_target_labels": False,
        "target_labels_used_for_composition_sampling_and_evaluation": True,
        "classifier": "frozen source model",
        "full_recording_temporal_inference_then_context_mask": True,
        "conditions": list(CONDITIONS),
        "acquisition_family": args.family,
        "amplitude_db": float(args.amplitude_db),
        "seed": int(args.seed),
        "statistical_unit": "recording",
        "domain_weighting": "equal_four_domain_macro",
        "recordings": int(frame[["dataset", "recording_id"]].drop_duplicates().shape[0]),
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(
        output_dir,
        summary,
        strengths,
        contrasts,
        regret_summary,
        fixed_summary,
        recording_count=protocol["recordings"],
    )
    print(json.dumps(protocol, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
