from __future__ import annotations

"""Audit the locked PASF adaptive-strength selector on the controlled 2x2.

The four cells are Base/clean, N3-heavy/clean, Base/acquisition, and
N3-heavy/acquisition.  The registered 50 coupled composition draws are reused.
For each recording, one joint medoid draw is selected from the four Formal PASF
curve families.  This preserves a recording-level statistical unit while
avoiding pseudo-replication and an otherwise prohibitive 50x classifier cost.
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

from run_pasf_controlled_corruption import (  # noqa: E402
    TARGET_SPECS as CHECKPOINT_SPECS,
    resolve_path,
)
from run_pasf_mixed_shift_2x2 import (  # noqa: E402
    estimate_all_cells,
)
from run_pasf_physiology_only_shift import (  # noqa: E402
    BASE_PROPORTIONS,
    N3_HEAVY_PROPORTIONS,
    TARGET_SPECS,
    load_frozen_probability_cache,
    stable_rng,
)
from run_stage_conditioned_spectral_pilot import (  # noqa: E402
    clear_record_cache,
    normalized_record_signal,
    predict_record_probabilities,
)
from tentsleep.cmmn import CMMNArtifact  # noqa: E402
from tentsleep.controlled_corruption import (  # noqa: E402
    apply_power_response,
    corruption_response_db,
    stable_seed,
)
from tentsleep.mechanism_analysis import (  # noqa: E402
    maximum_exact_context_size,
    sample_coupled_base_n3_heavy,
    smooth_projection_matrix,
)
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    StageConditionedSpectralArtifact,
    apply_log_psd_correction,
    compute_log_psd,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


CONDITIONS = (
    "base",
    "physiology_only",
    "acquisition_only",
    "mixed",
)
STRENGTHS = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
COMPONENTS = ("H", "D_spec", "T", "JS", "A")
WEIGHTS = {
    "H": 1.0,
    "D_spec": 0.5,
    "T": 0.125,
    "JS": 0.125,
    "A": -0.25,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("runs/lodo4_full_pasf_cosine_tau05_20260808"),
    )
    parser.add_argument(
        "--cmmn-artifact-root",
        type=Path,
        default=Path("runs/lodo4_cmmn_true_standard_ep50_pat5_20260810"),
    )
    parser.add_argument(
        "--probability-cache-root",
        type=Path,
        default=Path("runs/lodo4_full_seed42_pasf_ablation_20260811/probability"),
    )
    parser.add_argument("--dataset", action="append", choices=tuple(x.key for x in TARGET_SPECS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resamples", type=int, default=50)
    parser.add_argument("--minimum-context-size", type=int, default=100)
    parser.add_argument("--maximum-context-size", type=int, default=200)
    parser.add_argument("--context-quantum", type=int, default=20)
    parser.add_argument("--family", default="random_smooth_spline")
    parser.add_argument("--amplitude-db", type=float, default=3.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--max-records-per-dataset", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    return parser


def record_cache_path(root: Path, dataset: str, index: int, recording_id: str) -> Path:
    safe = "".join(char if char.isalnum() else "_" for char in recording_id)[:80]
    return root / "cache" / dataset / f"{index:04d}_{safe}.npz"


def entropy_mean(probabilities: np.ndarray) -> float:
    probs = np.asarray(probabilities, dtype=np.float64)
    return float(np.mean(-np.sum(probs * np.log(np.maximum(probs, 1e-12)), axis=1)))


def transition_rate(probabilities: np.ndarray) -> float:
    predicted = np.asarray(probabilities).argmax(axis=1)
    if predicted.size <= 1:
        return 0.0
    return float(np.mean(predicted[1:] != predicted[:-1]))


def temporal_js(probabilities: np.ndarray) -> float:
    probs = np.asarray(probabilities, dtype=np.float64)
    if probs.shape[0] <= 1:
        return 0.0
    first = probs[:-1]
    second = probs[1:]
    middle = 0.5 * (first + second)
    values = 0.5 * np.sum(
        first * (np.log(np.maximum(first, 1e-12)) - np.log(np.maximum(middle, 1e-12))),
        axis=1,
    )
    values += 0.5 * np.sum(
        second * (np.log(np.maximum(second, 1e-12)) - np.log(np.maximum(middle, 1e-12))),
        axis=1,
    )
    return float(np.mean(values))


def rowwise_minmax(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 2:
        raise ValueError("selector component grid must be two-dimensional")
    row_min = np.min(array, axis=1, keepdims=True)
    row_max = np.max(array, axis=1, keepdims=True)
    span = row_max - row_min
    output = np.zeros_like(array)
    valid = span[:, 0] > 1e-12
    output[valid] = (array[valid] - row_min[valid]) / span[valid]
    return output


def selector_score(raw_components: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized components, weighted contributions, and total score.

    Input shape is (conditions, strengths, components) in COMPONENTS order.
    Normalization is performed across strengths within each condition.
    """

    raw = np.asarray(raw_components, dtype=np.float64)
    if raw.shape != (len(CONDITIONS), len(STRENGTHS), len(COMPONENTS)):
        raise ValueError(f"unexpected component shape: {raw.shape}")
    normalized = np.empty_like(raw)
    for component_index in range(len(COMPONENTS)):
        normalized[:, :, component_index] = rowwise_minmax(raw[:, :, component_index])
    weights = np.asarray([WEIGHTS[name] for name in COMPONENTS], dtype=np.float64)
    contributions = normalized * weights[None, None, :]
    return normalized, contributions, np.sum(contributions, axis=2)


def rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(np.asarray(values, dtype=np.float64)))))


def joint_medoid(curves: dict[str, np.ndarray]) -> int:
    keys = ("base_a_clean", "heavy_clean", "base_a_corrupt", "heavy_corrupt")
    medians = {key: np.median(np.asarray(curves[key]), axis=0) for key in keys}
    distance = np.zeros(np.asarray(curves[keys[0]]).shape[0], dtype=np.float64)
    for key in keys:
        delta = np.asarray(curves[key], dtype=np.float64) - medians[key][None, :]
        distance += np.sqrt(np.mean(np.square(delta), axis=1))
    return int(np.argmin(distance))


def context_probabilities(
    *,
    model: torch.nn.Module,
    signal: np.ndarray,
    selected_indices: np.ndarray,
    curve: np.ndarray,
    strength: float,
    sampling_rate: float,
    frequency_hz: np.ndarray,
    device: torch.device,
    dataset: Any,
    batch_size: int,
    raw_probabilities: np.ndarray | None,
) -> np.ndarray:
    chronological = np.sort(np.asarray(selected_indices, dtype=np.int64))
    if float(strength) == 0.0 and raw_probabilities is not None:
        return np.asarray(raw_probabilities[chronological], dtype=np.float32)
    # Preserve the source model's true temporal input.  The sampled epochs are
    # a scoring mask, not a new pseudo-recording: compressing non-contiguous
    # epochs would change U-Sleep's neighbours and confound strength with
    # sequence construction.
    scoring_signal = np.asarray(signal, dtype=np.float32)
    if float(strength) != 0.0:
        scoring_signal = apply_log_psd_correction(
            scoring_signal,
            sampling_rate=sampling_rate,
            frequency_hz=frequency_hz,
            nuisance_log_power=np.asarray(curve, dtype=np.float64),
            strength=float(strength),
        )
    full_probabilities = predict_record_probabilities(
        model,
        scoring_signal,
        device,
        n_periods=int(dataset.n_periods),
        sequence_stride=int(dataset.sequence_stride),
        batch_size=int(batch_size),
        num_classes=len(STAGE_NAMES),
    )
    return np.asarray(full_probabilities[chronological], dtype=np.float32)


def compute_record(
    *,
    model: torch.nn.Module,
    dataset: Any,
    record_index: int,
    spec: Any,
    artifact: StageConditionedSpectralArtifact,
    cmmn_artifact: CMMNArtifact,
    projection: np.ndarray,
    clean_probabilities: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any] | None:
    signal, labels = normalized_record_signal(dataset, record_index, load_labels=True)
    assert labels is not None
    stage_counts = np.bincount(labels, minlength=len(STAGE_NAMES))
    context_size = maximum_exact_context_size(
        stage_counts,
        (BASE_PROPORTIONS, N3_HEAVY_PROPORTIONS),
        maximum=args.maximum_context_size,
        minimum=args.minimum_context_size,
        quantum=args.context_quantum,
    )
    if context_size < args.minimum_context_size:
        return None
    record = dataset.records[record_index]
    rng = stable_rng(args.seed, spec.key, str(record.recording_id), "coupled_contexts")
    draws = [
        sample_coupled_base_n3_heavy(
            labels,
            context_size=context_size,
            base_proportions=BASE_PROPORTIONS,
            heavy_proportions=N3_HEAVY_PROPORTIONS,
            rng=rng,
        )
        for _ in range(args.resamples)
    ]
    selections = {
        "base_a": [draw.base_a for draw in draws],
        "base_b": [draw.base_b for draw in draws],
        "n3_heavy": [draw.n3_heavy for draw in draws],
    }
    all_indices = np.unique(
        np.concatenate([np.concatenate([draw.base_a, draw.base_b, draw.n3_heavy]) for draw in draws])
    )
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
    selected_signal = signal[all_indices]
    selected_corrupted_signal = corrupted_signal[all_indices]
    _, clean_spectra = compute_log_psd(
        selected_signal,
        sampling_rate=sampling_rate,
        nperseg=int(artifact.metadata.get("welch_nperseg", 512)),
        frequency_hz=artifact.frequency_hz,
    )
    _, corrupted_spectra = compute_log_psd(
        selected_corrupted_signal,
        sampling_rate=sampling_rate,
        nperseg=int(artifact.metadata.get("welch_nperseg", 512)),
        frequency_hz=artifact.frequency_hz,
    )
    lookup = np.full(labels.size, -1, dtype=np.int64)
    lookup[all_indices] = np.arange(all_indices.size)
    dummy_hard = np.zeros(all_indices.size, dtype=np.int64)
    curves, retained = estimate_all_cells(
        "formal",
        clean_spectra=clean_spectra,
        corrupted_spectra=corrupted_spectra,
        signal=selected_signal,
        corrupted_signal=selected_corrupted_signal,
        lookup=lookup,
        selections=selections,
        artifact=artifact,
        cmmn_artifact=cmmn_artifact,
        projection=projection,
        clean_hard=dummy_hard,
        corrupted_hard=dummy_hard,
        args=args,
    )
    if not curves or not np.all(retained):
        raise RuntimeError("Formal estimator unexpectedly dropped a registered resample")
    medoid = joint_medoid(curves)
    common_anchor = np.mean(artifact.stage_log_psd, axis=0)
    cell_specs = {
        "base": (False, draws[medoid].base_a, "base_a_clean"),
        "physiology_only": (False, draws[medoid].n3_heavy, "heavy_clean"),
        "acquisition_only": (True, draws[medoid].base_a, "base_a_corrupt"),
        "mixed": (True, draws[medoid].n3_heavy, "heavy_corrupt"),
    }
    raw_components = np.empty((len(CONDITIONS), len(STRENGTHS), len(COMPONENTS)), dtype=np.float64)
    candidate_probabilities = np.empty(
        (len(CONDITIONS), len(STRENGTHS), context_size, len(STAGE_NAMES)),
        dtype=np.float32,
    )
    condition_labels = np.empty((len(CONDITIONS), context_size), dtype=np.int8)
    condition_selected_indices = np.empty(
        (len(CONDITIONS), context_size), dtype=np.int64
    )
    condition_curve_array = np.empty(
        (len(CONDITIONS), artifact.frequency_hz.size), dtype=np.float64
    )
    condition_curves: dict[str, np.ndarray] = {}
    condition_residuals: dict[str, np.ndarray] = {}
    for condition_index, condition in enumerate(CONDITIONS):
        use_corrupt, selected, curve_key = cell_specs[condition]
        chronological = np.sort(np.asarray(selected, dtype=np.int64))
        condition_labels[condition_index] = labels[chronological].astype(np.int8)
        condition_selected_indices[condition_index] = chronological
        curve = np.asarray(curves[curve_key][medoid], dtype=np.float64)
        condition_curve_array[condition_index] = curve
        condition_curves[condition] = curve
        spectra = corrupted_spectra if use_corrupt else clean_spectra
        residual = np.median(spectra[lookup[selected]], axis=0) - common_anchor
        condition_residuals[condition] = residual
        scoring_signal = corrupted_signal if use_corrupt else signal
        # Clean s=0 reuses the locked full-night source probability cache. All
        # other candidates are likewise inferred on the full chronological
        # night and only then restricted to the registered scoring context.
        raw_probability_source = None if use_corrupt else clean_probabilities
        for strength_index, strength in enumerate(STRENGTHS):
            probabilities = context_probabilities(
                model=model,
                signal=scoring_signal,
                selected_indices=selected,
                curve=curve,
                strength=float(strength),
                sampling_rate=sampling_rate,
                frequency_hz=artifact.frequency_hz,
                device=device,
                dataset=dataset,
                batch_size=args.batch_size,
                raw_probabilities=raw_probability_source,
            )
            candidate_probabilities[condition_index, strength_index] = probabilities
            component_values = {
                "H": entropy_mean(probabilities),
                "D_spec": rms(residual - float(strength) * curve),
                "T": transition_rate(probabilities),
                "JS": temporal_js(probabilities),
                "A": rms(float(strength) * curve),
            }
            raw_components[condition_index, strength_index] = [
                component_values[name] for name in COMPONENTS
            ]
    normalized, contributions, scores = selector_score(raw_components)
    selected_indices = np.argmin(scores, axis=1)
    return {
        "dataset": np.asarray(str(spec.key)),
        "subject_id": np.asarray(str(record.subject_id)),
        "recording_id": np.asarray(str(record.recording_id)),
        "context_size": int(context_size),
        "medoid_replicate": int(medoid),
        "raw_components": raw_components,
        "normalized_components": normalized,
        "weighted_contributions": contributions,
        "scores": scores,
        "selected_strengths": STRENGTHS[selected_indices],
        "candidate_probabilities": candidate_probabilities,
        "condition_labels": condition_labels,
        "condition_selected_indices": condition_selected_indices,
        "condition_curves": condition_curve_array,
    }


def payload_rows(
    payload: dict[str, Any], *, dataset: str, subject_id: str, recording_id: str
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected = np.asarray(payload["selected_strengths"], dtype=np.float64)
    for condition_index, condition in enumerate(CONDITIONS):
        for strength_index, strength in enumerate(STRENGTHS):
            row: dict[str, Any] = {
                "dataset": dataset,
                "subject_id": subject_id,
                "recording_id": recording_id,
                "condition": condition,
                "strength": float(strength),
                "selected": bool(np.isclose(selected[condition_index], strength)),
                "selected_strength": float(selected[condition_index]),
                "score": float(payload["scores"][condition_index, strength_index]),
                "context_size": int(payload["context_size"]),
                "medoid_replicate": int(payload["medoid_replicate"]),
            }
            for component_index, component in enumerate(COMPONENTS):
                row[f"{component}_raw"] = float(
                    payload["raw_components"][condition_index, strength_index, component_index]
                )
                row[f"{component}_normalized"] = float(
                    payload["normalized_components"][condition_index, strength_index, component_index]
                )
                row[f"{component}_contribution"] = float(
                    payload["weighted_contributions"][condition_index, strength_index, component_index]
                )
            rows.append(row)
    return rows


def bootstrap_domain_macro(
    frame: pd.DataFrame, condition: str, column: str, samples: int, seed: int
) -> tuple[float, float]:
    selected = frame.loc[frame["condition"].eq(condition) & frame["selected"]]
    parts = [part[column].to_numpy(float) for _, part in selected.groupby("dataset", sort=False)]
    rng = np.random.default_rng(seed)
    draws = np.empty(samples, dtype=np.float64)
    for sample in range(samples):
        draws[sample] = np.mean(
            [np.mean(rng.choice(values, len(values), replace=True)) for values in parts]
        )
    return tuple(float(value) for value in np.quantile(draws, (0.025, 0.975)))


def summarize_strengths(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    selected = frame.loc[frame["selected"]].copy()
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        part = selected.loc[selected["condition"].eq(condition)]
        domain_props = []
        for _, domain in part.groupby("dataset", sort=False):
            domain_props.append(
                [float(np.mean(np.isclose(domain["selected_strength"], strength))) for strength in STRENGTHS]
            )
        proportions = np.mean(np.asarray(domain_props), axis=0)
        low, high = bootstrap_domain_macro(
            frame,
            condition,
            "selected_strength",
            args.bootstrap_samples,
            stable_seed(args.seed, "adaptive_2x2", condition),
        )
        counts = [int(np.sum(np.isclose(part["selected_strength"], strength))) for strength in STRENGTHS]
        rows.append(
            {
                "condition": condition,
                "recordings": int(len(part)),
                "s0_count": counts[0],
                "s0_domain_macro_fraction": proportions[0],
                "s0p5_count": counts[1],
                "s0p5_domain_macro_fraction": proportions[1],
                "s1_count": counts[2],
                "s1_domain_macro_fraction": proportions[2],
                "mean_strength_domain_macro": float(
                    part.groupby("dataset")["selected_strength"].mean().mean()
                ),
                "mean_strength_ci_low": low,
                "mean_strength_ci_high": high,
            }
        )
    return pd.DataFrame(rows)


def summarize_components(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        part = frame.loc[frame["condition"].eq(condition)]
        for strength in STRENGTHS:
            candidate = part.loc[np.isclose(part["strength"], strength)]
            row: dict[str, Any] = {"condition": condition, "strength": float(strength)}
            for component in COMPONENTS:
                for suffix in ("raw", "normalized", "contribution"):
                    column = f"{component}_{suffix}"
                    row[column] = float(candidate.groupby("dataset")[column].mean().mean())
            row["score"] = float(candidate.groupby("dataset")["score"].mean().mean())
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_strengths_by_domain(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame.loc[frame["selected"]].copy()
    rows: list[dict[str, Any]] = []
    for (dataset, condition), part in selected.groupby(["dataset", "condition"], sort=False):
        rows.append(
            {
                "dataset": dataset,
                "condition": condition,
                "recordings": int(len(part)),
                "s0_count": int(np.sum(np.isclose(part["selected_strength"], 0.0))),
                "s0p5_count": int(np.sum(np.isclose(part["selected_strength"], 0.5))),
                "s1_count": int(np.sum(np.isclose(part["selected_strength"], 1.0))),
                "mean_strength": float(part["selected_strength"].mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_condition_contrasts(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    selected = frame.loc[frame["selected"]].copy()
    pivot = selected.pivot(
        index=["dataset", "recording_id"],
        columns="condition",
        values="selected_strength",
    ).reset_index()
    contrasts = (
        ("physiology_minus_base", "physiology_only", "base"),
        ("acquisition_minus_base", "acquisition_only", "base"),
        ("mixed_minus_physiology", "mixed", "physiology_only"),
        ("mixed_minus_acquisition", "mixed", "acquisition_only"),
    )
    rows: list[dict[str, Any]] = []
    for name, first, second in contrasts:
        values = pivot[["dataset", "recording_id", first, second]].copy()
        values["delta"] = values[first] - values[second]
        domain_parts = [part["delta"].to_numpy(float) for _, part in values.groupby("dataset")]
        estimate = float(values.groupby("dataset")["delta"].mean().mean())
        rng = np.random.default_rng(stable_seed(args.seed, "selector_contrast", name))
        draws = np.empty(args.bootstrap_samples, dtype=np.float64)
        for sample in range(args.bootstrap_samples):
            draws[sample] = np.mean(
                [np.mean(rng.choice(part, len(part), replace=True)) for part in domain_parts]
            )
        low, high = (float(value) for value in np.quantile(draws, (0.025, 0.975)))
        rows.append(
            {
                "contrast": name,
                "recordings": int(len(values)),
                "mean_paired_strength_change_domain_macro": estimate,
                "ci_low": low,
                "ci_high": high,
                "increased_count": int(np.sum(values["delta"] > 0)),
                "unchanged_count": int(np.sum(np.isclose(values["delta"], 0.0))),
                "decreased_count": int(np.sum(values["delta"] < 0)),
            }
        )
    return pd.DataFrame(rows)


def summarize_preferences(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for condition in CONDITIONS:
        part = frame.loc[frame["condition"].eq(condition)]
        zero = part.loc[np.isclose(part["strength"], 0.0)].set_index(
            ["dataset", "recording_id"]
        )
        one = part.loc[np.isclose(part["strength"], 1.0)].set_index(
            ["dataset", "recording_id"]
        )
        for component in COMPONENTS:
            column = f"{component}_contribution"
            delta = (one[column] - zero[column]).rename("delta").reset_index()
            rows.append(
                {
                    "condition": condition,
                    "component": component,
                    "s1_minus_s0_contribution_domain_macro": float(
                        delta.groupby("dataset")["delta"].mean().mean()
                    ),
                    "interpretation": "negative_favors_s1_positive_favors_s0",
                }
            )
    return pd.DataFrame(rows)


def write_report(
    output_dir: Path,
    strength_summary: pd.DataFrame,
    preferences: pd.DataFrame,
    contrasts: pd.DataFrame,
    args: argparse.Namespace,
) -> None:
    labels = {
        "base": "Base",
        "physiology_only": "Physiology-only",
        "acquisition_only": "Acquisition-only",
        "mixed": "Mixed",
    }
    lines = [
        "# PASF adaptive-strength selector: controlled 2x2 audit",
        "",
        "## Locked protocol",
        "",
        "- Formal stage-balanced PASF nuisance estimator; no source prior.",
        "- Candidate strengths: `0, 0.5, 1`; one fixed correction per candidate.",
        "- Selector score: `H + 0.5 Dspec + 0.125 T + 0.125 JS - 0.25 A` after within-recording min-max normalization.",
        f"- Controlled acquisition: {args.amplitude_db:g} dB random smooth spline; seed {args.seed}.",
        f"- Registered coupled sampling: {args.resamples} draws, context 100-200 epochs. One joint four-cell medoid draw is scored per recording.",
        "- Temporal components use original chronological epoch order, not stage-concatenation order.",
        "- Statistical unit is recording; the four domains receive equal macro weight.",
        "",
        "## Selected strength distribution",
        "",
        "Fractions below are four-domain macro proportions; counts are pooled recordings.",
        "",
        "| Condition | s=0 | s=0.5 | s=1 | Mean strength (95% CI) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in strength_summary.itertuples(index=False):
        lines.append(
            f"| {labels[row.condition]} | {row.s0_domain_macro_fraction:.1%} ({row.s0_count}) | "
            f"{row.s0p5_domain_macro_fraction:.1%} ({row.s0p5_count}) | "
            f"{row.s1_domain_macro_fraction:.1%} ({row.s1_count}) | "
            f"{row.mean_strength_domain_macro:.3f} "
            f"[{row.mean_strength_ci_low:.3f}, {row.mean_strength_ci_high:.3f}] |"
        )
    lines.extend(
        [
            "",
            "## Paired condition changes",
            "",
            "| Contrast | Mean paired strength change (95% CI) | Increased | Unchanged | Decreased |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for row in contrasts.itertuples(index=False):
        lines.append(
            f"| {row.contrast} | {row.mean_paired_strength_change_domain_macro:+.3f} "
            f"[{row.ci_low:+.3f}, {row.ci_high:+.3f}] | {row.increased_count} | "
            f"{row.unchanged_count} | {row.decreased_count} |"
        )
    lines.extend(
        [
            "",
            "## Component preference: s=1 minus s=0",
            "",
            "Negative values push the locked selector toward full correction; positive values push toward raw input.",
            "",
            "| Condition | H | Dspec | T | JS | A |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    indexed = preferences.pivot(
        index="condition", columns="component", values="s1_minus_s0_contribution_domain_macro"
    )
    for condition in CONDITIONS:
        row = indexed.loc[condition]
        lines.append(
            f"| {labels[condition]} | {row['H']:+.3f} | {row['D_spec']:+.3f} | "
            f"{row['T']:+.3f} | {row['JS']:+.3f} | {row['A']:+.3f} |"
        )
    lines.extend(
        [
            "",
            "`Dspec` is not independent evidence for the presence of acquisition shift: because the nuisance curve is fitted from the same residual, it is structurally favorable to larger strength. This audit quantifies rather than hides that behavior.",
            "",
        ]
    )
    (output_dir / "adaptive_selector_2x2_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    args = build_parser().parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = resolve_path(args.artifact_root)
    cmmn_root = resolve_path(args.cmmn_artifact_root)
    probability_root = resolve_path(args.probability_cache_root)
    device = pick_device(args.device)
    checkpoint_by_key = {spec.key: spec for spec in CHECKPOINT_SPECS}
    selected_datasets = set(args.dataset or [spec.key for spec in TARGET_SPECS])
    rows: list[dict[str, Any]] = []
    eligibility_rows: list[dict[str, Any]] = []
    for spec in [item for item in TARGET_SPECS if item.key in selected_datasets]:
        checkpoint_spec = checkpoint_by_key[spec.key]
        artifact = StageConditionedSpectralArtifact.load(
            artifact_root / spec.artifact_subdir / "stage_spectral_artifact.npz"
        )
        cmmn_artifact = CMMNArtifact.load(
            cmmn_root / spec.artifact_subdir / "cmmn_artifact.npz"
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
        included = 0
        for record_index, record in enumerate(tqdm(dataset.records, desc=f"adaptive 2x2 {spec.key}")):
            if args.max_records_per_dataset > 0 and included >= args.max_records_per_dataset:
                continue
            cache_path = record_cache_path(
                output_dir, spec.key, record_index, str(record.recording_id)
            )
            payload: dict[str, Any] | None
            cache_complete = False
            if cache_path.exists() and not args.no_cache:
                with np.load(cache_path, allow_pickle=False) as cached:
                    payload = {key: np.asarray(cached[key]) for key in cached.files}
                cache_complete = {
                    "candidate_probabilities",
                    "condition_labels",
                    "dataset",
                    "subject_id",
                    "recording_id",
                    "condition_selected_indices",
                    "condition_curves",
                }.issubset(payload)
                if cache_complete:
                    payload["context_size"] = int(np.asarray(payload["context_size"]).item())
                    payload["medoid_replicate"] = int(
                        np.asarray(payload["medoid_replicate"]).item()
                    )
            if not cache_complete:
                clean_probabilities = clean_probability_map.get(str(record.recording_id))
                if clean_probabilities is None:
                    raise RuntimeError(
                        f"missing clean frozen probabilities: {spec.key}/{record.recording_id}"
                    )
                payload = compute_record(
                    model=model,
                    dataset=dataset,
                    record_index=record_index,
                    spec=spec,
                    artifact=artifact,
                    cmmn_artifact=cmmn_artifact,
                    projection=projection,
                    clean_probabilities=clean_probabilities,
                    args=args,
                    device=device,
                )
                if payload is not None:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(cache_path, **payload)
            if payload is None:
                eligibility_rows.append(
                    {
                        "dataset": spec.key,
                        "subject_id": record.subject_id,
                        "recording_id": record.recording_id,
                        "included": False,
                        "reason": "no_exact_context_at_minimum_size",
                    }
                )
            else:
                rows.extend(
                    payload_rows(
                        payload,
                        dataset=spec.key,
                        subject_id=str(record.subject_id),
                        recording_id=str(record.recording_id),
                    )
                )
                eligibility_rows.append(
                    {
                        "dataset": spec.key,
                        "subject_id": record.subject_id,
                        "recording_id": record.recording_id,
                        "included": True,
                        "reason": None,
                    }
                )
                included += 1
            clear_record_cache(dataset, record_index)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    eligibility = pd.DataFrame(eligibility_rows)
    if frame.empty:
        raise RuntimeError("adaptive selector audit produced no eligible recordings")
    strength_summary = summarize_strengths(frame, args)
    strength_by_domain = summarize_strengths_by_domain(frame)
    contrasts = summarize_condition_contrasts(frame, args)
    component_summary = summarize_components(frame)
    preferences = summarize_preferences(frame)
    frame.to_csv(output_dir / "adaptive_selector_candidates_by_recording.csv", index=False)
    eligibility.to_csv(output_dir / "eligibility_by_recording.csv", index=False)
    strength_summary.to_csv(output_dir / "strength_distribution.csv", index=False)
    strength_by_domain.to_csv(output_dir / "strength_distribution_by_domain.csv", index=False)
    contrasts.to_csv(output_dir / "condition_contrasts.csv", index=False)
    component_summary.to_csv(output_dir / "score_components_summary.csv", index=False)
    preferences.to_csv(output_dir / "component_preferences.csv", index=False)
    protocol = {
        "experiment": "pasf_adaptive_strength_controlled_2x2_audit",
        "conditions": list(CONDITIONS),
        "candidate_strengths": STRENGTHS.tolist(),
        "score": "H + 0.5*D_spec + 0.125*T + 0.125*JS - 0.25*A",
        "normalization": "within_recording_condition_minmax_across_strengths",
        "estimator": "formal_stage_balanced_common_anchor",
        "source_prior": False,
        "seed": args.seed,
        "resamples": args.resamples,
        "replicate_policy": "one joint four-cell curve medoid per recording",
        "temporal_order": "selected epochs restored to original chronological order",
        "classifier_inference_context": "full_recording_then_registered_context_mask",
        "acquisition_family": args.family,
        "amplitude_db": args.amplitude_db,
        "target_labels_used_for_composition_sampling_only": True,
        "selector_uses_target_labels": False,
        "statistical_unit": "recording",
        "domain_weighting": "equal_four_domain_macro",
        "recordings": int(frame.loc[frame["selected"]].shape[0] / len(CONDITIONS)),
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(output_dir, strength_summary, preferences, contrasts, args)
    print(json.dumps(protocol, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
