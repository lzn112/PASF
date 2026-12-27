from __future__ import annotations

"""Add Shared-energy PASF to the controlled 2x2 mechanism table.

This script intentionally reuses the locked Experiment-2 / mixed-shift protocol:

    Base clean, N3-heavy clean, Base acquisition, N3-heavy acquisition.

For each eligible recording it rebuilds the same 50 coupled Base/BaseB/N3-heavy
contexts used by ``run_pasf_mixed_shift_2x2.py`` and evaluates only the final
Shared-energy estimator variants:

    shared_energy       : smooth projection without coefficient prior
    shared_energy_prior : smooth affine projection with source coefficient prior

No final classifier evaluation is performed here.  Frozen source probabilities
are used only as soft pseudo-stage weights for the deployment estimator.
Target labels are used only for controlled composition sampling and metrics.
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
    bootstrap_domain_macro,
    cache_path,
    domain_summary,
    record_metrics,
)
from run_pasf_physiology_only_shift import (  # noqa: E402
    BASE_PROPORTIONS,
    N3_HEAVY_PROPORTIONS,
    TARGET_SPECS,
    load_frozen_probability_cache,
    stable_rng,
)
from run_pasf_shared_energy_strength_downstream import (  # noqa: E402
    estimate_shared_energy_curve,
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
    maximum_exact_context_size,
    sample_coupled_base_n3_heavy,
    smooth_affine_projection,
    smooth_projection_matrix,
)
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    StageConditionedSpectralArtifact,
    compute_log_psd,
    log_power_to_db,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


METHODS = ("shared_energy", "shared_energy_prior")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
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
    parser.add_argument("--resamples", type=int, default=50)
    parser.add_argument("--minimum-context-size", type=int, default=100)
    parser.add_argument("--maximum-context-size", type=int, default=200)
    parser.add_argument("--context-quantum", type=int, default=20)
    parser.add_argument("--family", default="random_smooth_spline", choices=("random_smooth_spline",))
    parser.add_argument("--amplitude-db", type=float, default=3.0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--coefficient-prior-weight", type=float, default=1.0)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--max-records-per-dataset", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    return parser


def corrupted_probability_cache_path(root: Path, dataset: str, index: int, recording_id: str) -> Path:
    safe = "".join(char if char.isalnum() else "_" for char in recording_id)[:80]
    return root / "corrupted_probabilities" / dataset / f"{index:04d}_{safe}.npz"


def summarize(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    metrics = [
        "e_comp_db",
        "e_null_db",
        "excess_rms_db",
        "physiology_leakage_cosine",
        "acquisition_base_rmse_db",
        "acquisition_base_normalized_rmse",
        "acquisition_base_cosine",
        "acquisition_base_slope",
        "acquisition_heavy_rmse_db",
        "acquisition_heavy_normalized_rmse",
        "acquisition_heavy_cosine",
        "acquisition_heavy_slope",
        "mixed_total_rmse_db",
        "mixed_total_normalized_rmse",
        "mixed_total_cosine",
        "mixed_total_slope",
        "interaction_rms_db",
        "retained_resamples",
    ]
    rows: list[dict[str, Any]] = []
    for method, group in frame.groupby("method", sort=False):
        row: dict[str, Any] = {"method": method, "recordings": len(group)}
        for metric in metrics:
            row[metric] = float(group.groupby("dataset")[metric].mean().mean())
            low, high = bootstrap_domain_macro(
                group,
                metric,
                args.bootstrap_samples,
                stable_seed(args.seed, "shared_mechanism_2x2", method, metric),
            )
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        comp_macro = float(group.groupby("dataset")["e_comp_db"].mean().mean())
        null_macro = float(group.groupby("dataset")["e_null_db"].mean().mean())
        row["comp_null_ratio"] = comp_macro / max(null_macro, 1e-8)
        rng = np.random.default_rng(stable_seed(args.seed, "shared_mechanism_2x2", method, "ratio"))
        domain_parts = [part for _, part in group.groupby("dataset", sort=False)]
        ratio_draws = np.empty(args.bootstrap_samples, dtype=np.float64)
        for sample in range(args.bootstrap_samples):
            comp_means = []
            null_means = []
            for part in domain_parts:
                indices = rng.integers(0, len(part), size=len(part))
                comp_means.append(float(part["e_comp_db"].to_numpy(float)[indices].mean()))
                null_means.append(float(part["e_null_db"].to_numpy(float)[indices].mean()))
            ratio_draws[sample] = np.mean(comp_means) / max(np.mean(null_means), 1e-8)
        row["comp_null_ratio_ci_low"], row["comp_null_ratio_ci_high"] = (
            float(value) for value in np.quantile(ratio_draws, (0.025, 0.975))
        )
        rows.append(row)
    return pd.DataFrame(rows)


def estimate_shared_cells(
    *,
    method: str,
    clean_spectra: np.ndarray,
    corrupted_spectra: np.ndarray,
    clean_probabilities: np.ndarray,
    corrupted_probabilities: np.ndarray,
    lookup: np.ndarray,
    selections: dict[str, list[np.ndarray]],
    artifact: StageConditionedSpectralArtifact,
    projection: np.ndarray,
    projection_offset: np.ndarray | None,
    args: argparse.Namespace,
) -> dict[str, np.ndarray]:
    groups = {
        "base_a_clean": ("base_a", False),
        "base_b_clean": ("base_b", False),
        "heavy_clean": ("n3_heavy", False),
        "base_a_corrupt": ("base_a", True),
        "heavy_corrupt": ("n3_heavy", True),
    }
    outputs: dict[str, list[np.ndarray]] = {key: [] for key in groups}
    strength_rows: list[float] = []
    for cell, (selection_key, use_corrupt) in groups.items():
        spectra = corrupted_spectra if use_corrupt else clean_spectra
        probabilities = corrupted_probabilities if use_corrupt else clean_probabilities
        for selected in selections[selection_key]:
            local = lookup[selected]
            if np.any(local < 0):
                raise RuntimeError("selection lookup contains missing indices")
            estimate = estimate_shared_energy_curve(
                spectra[local],
                probabilities[selected],
                artifact.stage_log_psd,
                projection,
                projection_offset=projection_offset,
                max_correction_db=args.max_correction_db,
            )
            outputs[cell].append(np.asarray(estimate["curve"], dtype=np.float64))
            strength_rows.append(float(estimate["strength"]))
    return {
        key: np.stack(values, axis=0)
        for key, values in outputs.items()
    } | {
        "__strengths__": np.asarray(strength_rows, dtype=np.float64),
        "__method__": np.asarray(method),
    }


def main() -> None:
    args = build_parser().parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = resolve_path(args.artifact_root)
    probability_root = resolve_path(args.probability_cache_root)
    device = pick_device(args.device)
    checkpoint_by_key = {spec.key: spec for spec in CHECKPOINT_SPECS}
    selected = set(args.dataset or [spec.key for spec in TARGET_SPECS])
    record_rows: list[dict[str, Any]] = []
    eligibility_rows: list[dict[str, Any]] = []

    for spec in [item for item in TARGET_SPECS if item.key in selected]:
        checkpoint_spec = checkpoint_by_key[spec.key]
        artifact = StageConditionedSpectralArtifact.load(
            artifact_root / spec.artifact_subdir / "stage_spectral_artifact.npz"
        )
        clean_probability_map, _ = load_frozen_probability_cache(
            probability_root / spec.artifact_subdir / "grid" / "strength_grid_candidates.npz"
        )
        model, payload = restore_lodo_model(resolve_path(checkpoint_spec.checkpoint), device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        dataset = build_checkpoint_dataset(
            payload, resolve_path(checkpoint_spec.manifest), split="test"
        )
        projection = smooth_projection_matrix(
            artifact.smooth_basis,
            ridge=args.ridge,
            smoothness=args.smoothness,
        )
        prior_projection, prior_offset = smooth_affine_projection(
            artifact.smooth_basis,
            ridge=args.ridge,
            smoothness=args.smoothness,
            coefficient_prior_mean=artifact.coefficient_mean,
            coefficient_prior_std=artifact.coefficient_std,
            coefficient_prior_weight=args.coefficient_prior_weight,
        )
        physiology_contrast_db = np.asarray(
            log_power_to_db(artifact.stage_log_psd[3] - artifact.stage_log_psd[2]),
            dtype=np.float64,
        )
        included = 0
        for record_index, record in enumerate(tqdm(dataset.records, desc=f"shared mechanism {spec.key}")):
            if args.max_records_per_dataset > 0 and included >= args.max_records_per_dataset:
                continue
            record_cache = cache_path(output_dir, spec.key, record_index, record.recording_id)
            if record_cache.exists() and not args.no_cache:
                with np.load(record_cache, allow_pickle=False) as cached:
                    methods = np.asarray(cached["methods"], dtype=str)
                    metrics_json = np.asarray(cached["metrics_json"], dtype=str)
                included += 1
                for method, metrics in zip(methods, [json.loads(str(item)) for item in metrics_json]):
                    record_rows.append({
                        "dataset": spec.key,
                        "subject_id": record.subject_id,
                        "recording_id": record.recording_id,
                        "method": method,
                        **metrics,
                    })
                eligibility_rows.append({
                    "dataset": spec.key,
                    "subject_id": record.subject_id,
                    "recording_id": record.recording_id,
                    "included": True,
                    "reason": None,
                })
                continue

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
                eligibility_rows.append({
                    "dataset": spec.key,
                    "subject_id": record.subject_id,
                    "recording_id": record.recording_id,
                    "included": False,
                    "reason": "no_exact_context_at_minimum_size",
                })
                clear_record_cache(dataset, record_index)
                continue

            rng = stable_rng(args.seed, spec.key, record.recording_id, "coupled_contexts")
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
                np.concatenate([
                    np.concatenate([draw.base_a, draw.base_b, draw.n3_heavy])
                    for draw in draws
                ])
            )
            design = corruption_response_db(
                artifact.frequency_hz,
                args.family,
                args.amplitude_db,
                seed=stable_seed(args.seed, record.recording_id, args.family),
                smooth_basis=artifact.smooth_basis,
            )
            sampling_rate = float(artifact.metadata.get("sampling_rate", 100.0))
            corrupted_signal = apply_power_response(
                signal,
                sampling_rate=sampling_rate,
                frequency_hz=artifact.frequency_hz,
                response_db=design,
            )
            corrupted_probability_path = corrupted_probability_cache_path(
                output_dir, spec.key, record_index, record.recording_id
            )
            if corrupted_probability_path.exists() and not args.no_cache:
                with np.load(corrupted_probability_path, allow_pickle=False) as prob_payload:
                    corrupted_probs_full = np.asarray(prob_payload["probabilities"], dtype=np.float64)
            else:
                corrupted_probs_full = predict_record_probabilities(
                    model,
                    corrupted_signal,
                    device,
                    n_periods=int(dataset.n_periods),
                    sequence_stride=int(dataset.sequence_stride),
                    batch_size=args.batch_size,
                    num_classes=len(STAGE_NAMES),
                ).astype(np.float64)
                corrupted_probability_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    corrupted_probability_path,
                    probabilities=corrupted_probs_full.astype(np.float32),
                )
            clean_probs_full = clean_probability_map.get(str(record.recording_id))
            if clean_probs_full is None or clean_probs_full.shape[0] != labels.size:
                raise RuntimeError(f"clean probability cache mismatch: {spec.key}/{record.recording_id}")
            clean_probs_full = np.asarray(clean_probs_full, dtype=np.float64)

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
            truth_epoch_db = np.asarray(
                log_power_to_db(corrupted_spectra - clean_spectra), dtype=np.float64
            )
            truth_base = np.stack([
                np.median(truth_epoch_db[lookup[selected]], axis=0)
                for selected in selections["base_a"]
            ])
            truth_heavy = np.stack([
                np.median(truth_epoch_db[lookup[selected]], axis=0)
                for selected in selections["n3_heavy"]
            ])

            method_payloads = {
                "shared_energy": estimate_shared_cells(
                    method="shared_energy",
                    clean_spectra=clean_spectra,
                    corrupted_spectra=corrupted_spectra,
                    clean_probabilities=clean_probs_full,
                    corrupted_probabilities=corrupted_probs_full,
                    lookup=lookup,
                    selections=selections,
                    artifact=artifact,
                    projection=projection,
                    projection_offset=None,
                    args=args,
                ),
                "shared_energy_prior": estimate_shared_cells(
                    method="shared_energy_prior",
                    clean_spectra=clean_spectra,
                    corrupted_spectra=corrupted_spectra,
                    clean_probabilities=clean_probs_full,
                    corrupted_probabilities=corrupted_probs_full,
                    lookup=lookup,
                    selections=selections,
                    artifact=artifact,
                    projection=prior_projection,
                    projection_offset=prior_offset,
                    args=args,
                ),
            }
            retained_methods: list[str] = []
            method_results: list[dict[str, Any]] = []
            for method, curves in method_payloads.items():
                metrics = record_metrics(
                    {key: value for key, value in curves.items() if not key.startswith("__")},
                    truth_base_db=truth_base,
                    truth_heavy_db=truth_heavy,
                    physiology_contrast_db=physiology_contrast_db,
                )
                strengths = np.asarray(curves["__strengths__"], dtype=np.float64)
                metrics["mean_estimated_strength"] = float(np.mean(strengths))
                metrics["median_estimated_strength"] = float(np.median(strengths))
                retained_methods.append(method)
                method_results.append(metrics)
                record_rows.append({
                    "dataset": spec.key,
                    "subject_id": record.subject_id,
                    "recording_id": record.recording_id,
                    "method": method,
                    **metrics,
                })
            record_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                record_cache,
                methods=np.asarray(retained_methods),
                metrics_json=np.asarray([json.dumps(item) for item in method_results]),
                context_size=np.asarray(context_size),
                design_truth_db=design,
            )
            included += 1
            eligibility_rows.append({
                "dataset": spec.key,
                "subject_id": record.subject_id,
                "recording_id": record.recording_id,
                "included": True,
                "reason": None,
            })
            clear_record_cache(dataset, record_index)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    frame = pd.DataFrame(record_rows)
    eligibility = pd.DataFrame(eligibility_rows)
    summary = summarize(frame, args)
    by_domain = domain_summary(frame)
    frame.to_csv(output_dir / "shared_energy_mechanism_by_recording.csv", index=False)
    eligibility.to_csv(output_dir / "eligibility_by_recording.csv", index=False)
    summary.to_csv(output_dir / "shared_energy_mechanism_summary.csv", index=False)
    by_domain.to_csv(output_dir / "shared_energy_mechanism_by_domain.csv", index=False)
    (output_dir / "protocol.json").write_text(json.dumps({
        "experiment": "shared_energy_mechanism_2x2_addon",
        "base_proportions": BASE_PROPORTIONS.tolist(),
        "n3_heavy_proportions": N3_HEAVY_PROPORTIONS.tolist(),
        "acquisition_family": args.family,
        "amplitude_db": args.amplitude_db,
        "methods": list(METHODS),
        "seed": args.seed,
        "resamples": args.resamples,
        "coefficient_prior_weight": args.coefficient_prior_weight,
        "correction_applied_to_classifier": False,
        "target_labels_used_for_composition_sampling_only": True,
        "statistical_unit": "recording",
        "domain_weighting": "equal_four_domain_macro",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output_dir": str(output_dir),
        "recording_method_rows": len(frame),
        "included_recordings": int(eligibility["included"].sum()),
        "methods": list(METHODS),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
