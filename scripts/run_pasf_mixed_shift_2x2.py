from __future__ import annotations

"""Controlled 2x2 physiology-composition by acquisition-corruption audit."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
import matplotlib as mpl
import matplotlib.pyplot as plt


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
from run_pasf_physiology_only_shift import (  # noqa: E402
    BASE_PROPORTIONS,
    N3_HEAVY_PROPORTIONS,
    TARGET_SPECS,
    estimate_cmmn_context_curves,
    estimate_context_curves,
    estimate_cosine_marginal_context_curves,
    estimate_hard_balanced_probability_context_curves,
    estimate_hard_template_probability_context_curves,
    load_frozen_probability_cache,
    row_cosine,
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
    recovery_metrics,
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
    compute_log_psd,
    log_power_to_db,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


METHODS = ("cmmn", "formal", "cosine", "hard_template", "hard_balanced")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--artifact-root", type=Path,
        default=Path("runs/lodo4_full_pasf_cosine_tau05_20260808"),
    )
    parser.add_argument(
        "--cmmn-artifact-root", type=Path,
        default=Path("runs/lodo4_cmmn_true_standard_ep50_pat5_20260810"),
    )
    parser.add_argument(
        "--probability-cache-root", type=Path,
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
    parser.add_argument("--cosine-temperature", type=float, default=0.05)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--max-records-per-dataset", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    return parser


def cache_path(root: Path, dataset: str, index: int, recording_id: str) -> Path:
    safe = "".join(char if char.isalnum() else "_" for char in recording_id)[:80]
    return root / "cache" / dataset / f"{index:04d}_{safe}.npz"


def hard_label_cache_path(root: Path, dataset: str, index: int, recording_id: str) -> Path:
    safe = "".join(char if char.isalnum() else "_" for char in recording_id)[:80]
    return root / "corrupted_hard_labels" / dataset / f"{index:04d}_{safe}.npz"


def one_hot(labels: np.ndarray) -> np.ndarray:
    return np.eye(len(STAGE_NAMES), dtype=np.float64)[np.asarray(labels, dtype=np.int64)]


def estimate_all_cells(
    method: str,
    *,
    clean_spectra: np.ndarray,
    corrupted_spectra: np.ndarray,
    signal: np.ndarray,
    corrupted_signal: np.ndarray,
    lookup: np.ndarray,
    selections: dict[str, list[np.ndarray]],
    artifact: StageConditionedSpectralArtifact,
    cmmn_artifact: CMMNArtifact,
    projection: np.ndarray,
    clean_hard: np.ndarray,
    corrupted_hard: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    groups = {
        "base_a_clean": ("base_a", False),
        "base_b_clean": ("base_b", False),
        "heavy_clean": ("n3_heavy", False),
        "base_a_corrupt": ("base_a", True),
        "heavy_corrupt": ("n3_heavy", True),
    }
    outputs: dict[str, np.ndarray] = {}
    support: dict[str, np.ndarray] = {}
    common_anchor = np.mean(artifact.stage_log_psd, axis=0)
    for cell, (selection_key, use_corrupt) in groups.items():
        spectra = corrupted_spectra if use_corrupt else clean_spectra
        context_signal = corrupted_signal if use_corrupt else signal
        hard = corrupted_hard if use_corrupt else clean_hard
        selected = selections[selection_key]
        if method == "cmmn":
            _raw, clipped, _fraction = estimate_cmmn_context_curves(
                context_signal, lookup, selected,
                artifact=cmmn_artifact,
                target_frequency_hz=artifact.frequency_hz,
            )
            outputs[cell] = clipped
            support[cell] = np.ones(len(selected), dtype=bool)
        elif method == "formal":
            _raw, clipped, _fraction = estimate_context_curves(
                spectra, lookup, selected, anchor=common_anchor,
                projection=projection, max_correction_db=args.max_correction_db,
            )
            outputs[cell] = clipped
            support[cell] = np.ones(len(selected), dtype=bool)
        elif method == "cosine":
            _raw, clipped, _fraction = estimate_cosine_marginal_context_curves(
                spectra, lookup, selected,
                stage_templates=artifact.stage_log_psd,
                cosine_temperature=args.cosine_temperature,
                projection=projection, max_correction_db=args.max_correction_db,
            )
            outputs[cell] = clipped
            support[cell] = np.ones(len(selected), dtype=bool)
        elif method == "hard_template":
            _raw, clipped, _fraction = estimate_hard_template_probability_context_curves(
                spectra, one_hot(hard), lookup, selected,
                stage_templates=artifact.stage_log_psd,
                projection=projection, max_correction_db=args.max_correction_db,
            )
            outputs[cell] = clipped
            support[cell] = np.ones(len(selected), dtype=bool)
        elif method == "hard_balanced":
            _raw, clipped, _fraction, _counts, all_five = (
                estimate_hard_balanced_probability_context_curves(
                    spectra, one_hot(hard), lookup, selected,
                    common_anchor=common_anchor, projection=projection,
                    max_correction_db=args.max_correction_db,
                )
            )
            outputs[cell] = clipped
            support[cell] = all_five
        else:
            raise ValueError(method)
    retained = np.logical_and.reduce(list(support.values()))
    if not np.any(retained):
        return {}, retained
    return {key: value[retained] for key, value in outputs.items()}, retained


def record_metrics(
    curves: dict[str, np.ndarray],
    *,
    truth_base_db: np.ndarray,
    truth_heavy_db: np.ndarray,
    physiology_contrast_db: np.ndarray,
) -> dict[str, float]:
    scale = 10.0 / np.log(10.0)
    values = {key: np.asarray(value, dtype=np.float64) * scale for key, value in curves.items()}
    comp = values["heavy_clean"] - values["base_a_clean"]
    null = values["base_b_clean"] - values["base_a_clean"]
    acq_base = values["base_a_corrupt"] - values["base_a_clean"]
    acq_heavy = values["heavy_corrupt"] - values["heavy_clean"]
    mixed = values["heavy_corrupt"] - values["base_a_clean"]
    interaction = acq_heavy - acq_base
    e_comp = np.sqrt(np.mean(np.square(comp), axis=1))
    e_null = np.sqrt(np.mean(np.square(null), axis=1))
    leakage = row_cosine(comp, physiology_contrast_db)

    def finite_mean(values: Any) -> float:
        array = np.asarray(values, dtype=np.float64)
        finite = np.isfinite(array)
        return float(np.mean(array[finite])) if np.any(finite) else float("nan")

    def mean_recovery(estimate: np.ndarray, truth: np.ndarray, prefix: str) -> dict[str, float]:
        rows = [recovery_metrics(x, y) for x, y in zip(estimate, truth)]
        return {
            f"{prefix}_{metric}": finite_mean([row[metric] for row in rows])
            for metric in ("rmse_db", "normalized_rmse", "cosine", "slope", "r2_centered")
        }

    result = {
        "e_comp_db": float(np.mean(e_comp)),
        "e_null_db": float(np.mean(e_null)),
        "comp_null_ratio": float(np.mean(e_comp) / max(np.mean(e_null), 1e-8)),
        "excess_rms_db": float(np.mean(e_comp) - np.mean(e_null)),
        "physiology_leakage_cosine": finite_mean(leakage),
        "interaction_rms_db": float(np.mean(np.sqrt(np.mean(np.square(interaction), axis=1)))),
        "retained_resamples": int(comp.shape[0]),
    }
    result.update(mean_recovery(acq_base, truth_base_db, "acquisition_base"))
    result.update(mean_recovery(acq_heavy, truth_heavy_db, "acquisition_heavy"))
    # Ideal mixed total contains only the acquisition curve; composition must not enter nuisance.
    result.update(mean_recovery(mixed, truth_heavy_db, "mixed_total"))
    return result


def bootstrap_domain_macro(
    frame: pd.DataFrame, column: str, samples: int, seed: int
) -> tuple[float, float]:
    rng = np.random.default_rng(int(seed))
    arrays = []
    for _, part in frame.groupby("dataset", sort=False):
        values = part[column].to_numpy(float)
        arrays.append(values[np.isfinite(values)])
    arrays = [values for values in arrays if values.size]
    draws = np.asarray([
        np.mean([np.mean(rng.choice(array, len(array), replace=True)) for array in arrays])
        for _ in range(samples)
    ])
    return tuple(float(x) for x in np.quantile(draws, (0.025, 0.975)))


def summarize(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    metrics = [
        "e_comp_db", "e_null_db", "excess_rms_db",
        "physiology_leakage_cosine", "acquisition_base_rmse_db",
        "acquisition_base_normalized_rmse", "acquisition_base_cosine",
        "acquisition_base_slope", "acquisition_heavy_rmse_db",
        "acquisition_heavy_normalized_rmse", "acquisition_heavy_cosine",
        "acquisition_heavy_slope", "mixed_total_rmse_db",
        "mixed_total_normalized_rmse", "mixed_total_cosine", "mixed_total_slope",
        "interaction_rms_db", "retained_resamples",
    ]
    rows: list[dict[str, Any]] = []
    for method, group in frame.groupby("method", sort=False):
        row: dict[str, Any] = {"method": method, "recordings": len(group)}
        for metric in metrics:
            row[metric] = float(group.groupby("dataset")[metric].mean().mean())
            low, high = bootstrap_domain_macro(
                group, metric, args.bootstrap_samples,
                stable_seed(args.seed, "mixed_2x2", method, metric),
            )
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        # This is the preregistered ratio of recording-level mean RMS values,
        # with four domains equally weighted.  Do not average per-recording
        # ratios: a nearly zero null denominator makes that estimand unstable.
        comp_macro = float(group.groupby("dataset")["e_comp_db"].mean().mean())
        null_macro = float(group.groupby("dataset")["e_null_db"].mean().mean())
        row["comp_null_ratio"] = comp_macro / max(null_macro, 1e-8)
        rng = np.random.default_rng(stable_seed(args.seed, "mixed_2x2", method, "ratio"))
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


def domain_summary(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "e_comp_db", "e_null_db", "physiology_leakage_cosine",
        "acquisition_base_normalized_rmse", "acquisition_base_cosine",
        "acquisition_base_slope", "acquisition_heavy_normalized_rmse",
        "mixed_total_normalized_rmse", "mixed_total_cosine", "mixed_total_slope",
        "interaction_rms_db", "retained_resamples",
    ]
    result = frame.groupby(["dataset", "method"], as_index=False)[metrics].mean()
    result["comp_null_ratio"] = result["e_comp_db"] / np.maximum(
        result["e_null_db"], 1e-8
    )
    result["recordings"] = frame.groupby(["dataset", "method"]).size().to_numpy()
    return result


def plot_tradeoff(summary: pd.DataFrame, output_dir: Path) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 8,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.8, "legend.frameon": False,
    })
    labels = {
        "cmmn": "CMMN", "formal": "Formal", "cosine": "Cosine",
        "hard_template": "HT", "hard_balanced": "HB",
    }
    colors = {
        "cmmn": "#4C78A8", "formal": "#A5A5A5", "cosine": "#D19A66",
        "hard_template": "#8E7DBE", "hard_balanced": "#4F8B72",
    }
    order = ["cmmn", "formal", "cosine", "hard_template", "hard_balanced"]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), constrained_layout=True)
    indexed = summary.set_index("method")
    for method in order:
        row = indexed.loc[method]
        axes[0].scatter(
            row.physiology_leakage_cosine, row.acquisition_base_normalized_rmse,
            color=colors[method], s=42, zorder=3,
        )
        axes[0].annotate(
            labels[method],
            (row.physiology_leakage_cosine, row.acquisition_base_normalized_rmse),
            xytext=(4, 4), textcoords="offset points", fontsize=7,
        )
    axes[0].set(
        xlabel="Physiology leakage cosine (lower is better)",
        ylabel="Acquisition recovery NRMSE (lower is better)",
        title="a  Sensitivity–selectivity trade-off",
    )
    values = [indexed.loc[method].mixed_total_normalized_rmse for method in order]
    axes[1].bar(
        np.arange(len(order)), values,
        color=[colors[method] for method in order], width=0.72,
    )
    axes[1].set_xticks(np.arange(len(order)), [labels[method] for method in order])
    axes[1].set(
        ylabel="Mixed-shift total NRMSE (lower is better)",
        title="b  Combined 3 dB acquisition + N3-heavy shift",
    )
    for index, value in enumerate(values):
        axes[1].text(index, value + 0.012, f"{value:.3f}", ha="center", va="bottom", fontsize=6.5)
    axes[1].set_ylim(0.0, max(values) * 1.16)
    for suffix in ("svg", "pdf", "png"):
        kwargs = {"dpi": 600} if suffix == "png" else {}
        fig.savefig(output_dir / f"mixed_shift_tradeoff.{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def write_report(output_dir: Path, summary: pd.DataFrame, args: argparse.Namespace) -> None:
    lines = [
        "# Mixed-shift 2x2 mechanism experiment", "",
        "## Design", "",
        "- Rows: Base versus N3-heavy stage composition.",
        f"- Columns: no acquisition shift versus {args.amplitude_db:g} dB random smooth spline response.",
        "- All four cells share the same recording, channel, preprocessing, exact coupled context size, and seed-42 sampling.",
        "- Hard methods use frozen-source predictions recomputed once on the corrupted recording; the correction never updates the model.",
        "- Statistical unit is recording; resamples are Monte Carlo integration; four domains have equal macro weight.", "",
        "## Four-domain macro", "",
        "| Method | Phys R | Phys leak | Base acq NRMSE | Heavy acq NRMSE | Mixed NRMSE | Mixed cosine | Interaction RMS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.comp_null_ratio:.2f} | "
            f"{row.physiology_leakage_cosine:+.3f} | "
            f"{row.acquisition_base_normalized_rmse:.3f} | "
            f"{row.acquisition_heavy_normalized_rmse:.3f} | "
            f"{row.mixed_total_normalized_rmse:.3f} | "
            f"{row.mixed_total_cosine:.3f} | {row.interaction_rms_db:.3f} |"
        )
    lines.extend([
        "", "`Mixed NRMSE` compares the Base-clean → N3-heavy-corrupted nuisance change against the realized acquisition response only. Therefore any physiology leakage is counted as mixed-shift recovery error.", "",
    ])
    (output_dir / "mixed_shift_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = resolve_path(args.artifact_root)
    cmmn_root = resolve_path(args.cmmn_artifact_root)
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
        cmmn_artifact = CMMNArtifact.load(
            cmmn_root / spec.artifact_subdir / "cmmn_artifact.npz"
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
            artifact.smooth_basis, ridge=args.ridge, smoothness=args.smoothness
        )
        physiology_contrast_db = np.asarray(
            log_power_to_db(artifact.stage_log_psd[3] - artifact.stage_log_psd[2]),
            dtype=np.float64,
        )
        included = 0
        for record_index, record in enumerate(tqdm(dataset.records, desc=f"mixed 2x2 {spec.key}")):
            if args.max_records_per_dataset > 0 and included >= args.max_records_per_dataset:
                continue
            record_cache = cache_path(output_dir, spec.key, record_index, record.recording_id)
            if record_cache.exists() and not args.no_cache:
                with np.load(record_cache, allow_pickle=False) as cached:
                    methods = np.asarray(cached["methods"], dtype=str)
                    metrics_json = np.asarray(cached["metrics_json"], dtype=str)
                    result_by_method = [json.loads(str(item)) for item in metrics_json]
                included += 1
                for method, metrics in zip(methods, result_by_method):
                    record_rows.append({
                        "dataset": spec.key, "subject_id": record.subject_id,
                        "recording_id": record.recording_id, "method": method, **metrics,
                    })
                eligibility_rows.append({
                    "dataset": spec.key, "subject_id": record.subject_id,
                    "recording_id": record.recording_id, "included": True,
                    "reason": None,
                })
                continue
            signal, labels = normalized_record_signal(dataset, record_index, load_labels=True)
            assert labels is not None
            stage_counts = np.bincount(labels, minlength=len(STAGE_NAMES))
            context_size = maximum_exact_context_size(
                stage_counts, (BASE_PROPORTIONS, N3_HEAVY_PROPORTIONS),
                maximum=args.maximum_context_size, minimum=args.minimum_context_size,
                quantum=args.context_quantum,
            )
            if context_size < args.minimum_context_size:
                eligibility_rows.append({
                    "dataset": spec.key, "subject_id": record.subject_id,
                    "recording_id": record.recording_id, "included": False,
                    "reason": "no_exact_context_at_minimum_size",
                })
                clear_record_cache(dataset, record_index)
                continue
            rng = stable_rng(args.seed, spec.key, record.recording_id, "coupled_contexts")
            draws = [
                sample_coupled_base_n3_heavy(
                    labels, context_size=context_size,
                    base_proportions=BASE_PROPORTIONS,
                    heavy_proportions=N3_HEAVY_PROPORTIONS, rng=rng,
                )
                for _ in range(args.resamples)
            ]
            selections = {
                "base_a": [draw.base_a for draw in draws],
                "base_b": [draw.base_b for draw in draws],
                "n3_heavy": [draw.n3_heavy for draw in draws],
            }
            all_indices = np.unique(np.concatenate([
                np.concatenate([draw.base_a, draw.base_b, draw.n3_heavy]) for draw in draws
            ]))
            design = corruption_response_db(
                artifact.frequency_hz, args.family, args.amplitude_db,
                seed=stable_seed(args.seed, record.recording_id, args.family),
                smooth_basis=artifact.smooth_basis,
            )
            corrupted_signal = apply_power_response(
                signal, sampling_rate=float(artifact.metadata.get("sampling_rate", 100.0)),
                frequency_hz=artifact.frequency_hz, response_db=design,
            )
            hard_path = hard_label_cache_path(output_dir, spec.key, record_index, record.recording_id)
            if hard_path.exists() and not args.no_cache:
                with np.load(hard_path, allow_pickle=False) as hard_payload:
                    corrupted_hard_full = np.asarray(hard_payload["hard_labels"], dtype=np.int64)
            else:
                corrupted_probs = predict_record_probabilities(
                    model, corrupted_signal, device,
                    n_periods=int(dataset.n_periods),
                    sequence_stride=int(dataset.sequence_stride),
                    batch_size=args.batch_size, num_classes=len(STAGE_NAMES),
                )
                corrupted_hard_full = np.argmax(corrupted_probs, axis=1).astype(np.int64)
                hard_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(hard_path, hard_labels=corrupted_hard_full.astype(np.int8))
            clean_probs_full = clean_probability_map.get(str(record.recording_id))
            if clean_probs_full is None or clean_probs_full.shape[0] != labels.size:
                raise RuntimeError(f"clean probability cache mismatch: {spec.key}/{record.recording_id}")
            clean_hard = np.argmax(clean_probs_full[all_indices], axis=1)
            corrupted_hard = corrupted_hard_full[all_indices]
            selected_signal = signal[all_indices]
            selected_corrupted_signal = corrupted_signal[all_indices]
            sampling_rate = float(artifact.metadata.get("sampling_rate", 100.0))
            _, clean_spectra = compute_log_psd(
                selected_signal, sampling_rate=sampling_rate,
                nperseg=int(artifact.metadata.get("welch_nperseg", 512)),
                frequency_hz=artifact.frequency_hz,
            )
            _, corrupted_spectra = compute_log_psd(
                selected_corrupted_signal, sampling_rate=sampling_rate,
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
            method_results: list[dict[str, Any]] = []
            retained_methods: list[str] = []
            for method in METHODS:
                curves, retained = estimate_all_cells(
                    method, clean_spectra=clean_spectra,
                    corrupted_spectra=corrupted_spectra,
                    signal=selected_signal, corrupted_signal=selected_corrupted_signal,
                    lookup=lookup, selections=selections, artifact=artifact,
                    cmmn_artifact=cmmn_artifact, projection=projection,
                    clean_hard=clean_hard, corrupted_hard=corrupted_hard, args=args,
                )
                if not curves:
                    continue
                metrics = record_metrics(
                    curves, truth_base_db=truth_base[retained],
                    truth_heavy_db=truth_heavy[retained],
                    physiology_contrast_db=physiology_contrast_db,
                )
                retained_methods.append(method)
                method_results.append(metrics)
                record_rows.append({
                    "dataset": spec.key, "subject_id": record.subject_id,
                    "recording_id": record.recording_id, "method": method, **metrics,
                })
            record_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                record_cache, methods=np.asarray(retained_methods),
                metrics_json=np.asarray([json.dumps(item) for item in method_results]),
                context_size=np.asarray(context_size), design_truth_db=design,
            )
            included += 1
            eligibility_rows.append({
                "dataset": spec.key, "subject_id": record.subject_id,
                "recording_id": record.recording_id, "included": True,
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
    frame.to_csv(output_dir / "mixed_shift_by_recording.csv", index=False)
    eligibility.to_csv(output_dir / "eligibility_by_recording.csv", index=False)
    summary.to_csv(output_dir / "mixed_shift_summary.csv", index=False)
    by_domain.to_csv(output_dir / "mixed_shift_by_domain.csv", index=False)
    plot_tradeoff(summary, output_dir)
    write_report(output_dir, summary, args)
    (output_dir / "protocol.json").write_text(json.dumps({
        "experiment": "mixed_shift_2x2",
        "cells": ["base_clean", "base_acquisition", "n3_heavy_clean", "n3_heavy_acquisition"],
        "base_proportions": BASE_PROPORTIONS.tolist(),
        "n3_heavy_proportions": N3_HEAVY_PROPORTIONS.tolist(),
        "acquisition_family": args.family, "amplitude_db": args.amplitude_db,
        "methods": METHODS, "seed": args.seed, "resamples": args.resamples,
        "hard_predictions": "frozen source model; recomputed once on corrupted full recording",
        "correction_applied": False, "classifier_final_evaluation": False,
        "target_labels_used_for_composition_sampling_only": True,
        "statistical_unit": "recording", "domain_weighting": "equal_four_domain_macro",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "output_dir": str(output_dir), "recording_method_rows": len(frame),
        "included_recordings": int(eligibility["included"].sum()),
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
