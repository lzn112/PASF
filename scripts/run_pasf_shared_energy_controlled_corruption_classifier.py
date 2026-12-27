from __future__ import annotations

"""Full Experiment 3 recovery for the current Shared-energy PASF.

This runner exactly reuses the eligible recordings, context indices, corruption
families, amplitudes, and designed Fourier responses cached by the original
controlled-corruption experiment.  Unlike the legacy classifier runner, it
recomputes the current Shared-energy estimator for every clean/corrupted
recording using frozen source-model probabilities and applies the corresponding
recording-adaptive strength

    gamma = E_shared / (E_shared + E_stage + eps).

All classifier metrics use complete recordings.  Target labels are loaded only
for final evaluation and never enter curve estimation or strength selection.
Per-record caches make the full run safely resumable.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Iterable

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
    TARGET_SPECS,
    record_cache_path,
    resolve_path,
)
from run_pasf_controlled_corruption_classifier import (  # noqa: E402
    locate_spectral_cache_root,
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
    recovery_metrics,
    stable_seed,
)
from tentsleep.mechanism_analysis import smooth_projection_matrix  # noqa: E402
from tentsleep.metrics import compute_metrics  # noqa: E402
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    StageConditionedSpectralArtifact,
    apply_log_psd_correction,
    compute_log_psd,
    log_power_to_db,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


METRIC_NAMES = (
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "cohen_kappa",
    *[f"f1_{stage}" for stage in STAGE_NAMES],
)
SUMMARY_METRICS = (
    "raw_clean_macro_f1",
    "raw_corrupted_macro_f1",
    "corrected_clean_macro_f1",
    "corrected_corrupted_macro_f1",
    "raw_drop",
    "corrected_drop",
    "drop_reduction",
    "clean_gain_vs_raw",
    "corrupted_gain_vs_raw",
    "clean_strength",
    "corrupted_strength",
)
SPECTRAL_METRICS = (
    "rmse_db",
    "normalized_rmse",
    "cosine",
    "slope",
    "r2_centered",
    "mean_error_db",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spectral-run-root",
        type=Path,
        default=Path("runs/pasf_experiment3_controlled_corruption_20260813"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("runs/lodo4_full_pasf_cosine_tau05_20260808"),
    )
    parser.add_argument("--dataset", action="append", choices=tuple(x.key for x in TARGET_SPECS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    # Match the five-seed Shared-energy PASF main evaluation protocol.  A
    # legacy-protocol bridge can still be requested explicitly with
    # ``--batch-size 16``.
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--permutation-samples", type=int, default=10000)
    parser.add_argument("--max-records-per-dataset", type=int, default=0)
    parser.add_argument(
        "--recording-id",
        action="append",
        help="Optional exact recording ID filter; repeat to select multiple recordings.",
    )
    parser.add_argument("--no-cache", action="store_true")
    return parser


def classifier_cache_path(
    output_dir: Path, dataset: str, index: int, recording_id: str
) -> Path:
    safe = "".join(c if c.isalnum() else "_" for c in recording_id)[:70]
    return output_dir / "cache" / dataset / f"{index:04d}_{safe}.npz"


def cache_complete(path: Path) -> bool:
    if not path.exists():
        return False
    required = {
        "condition_family",
        "condition_amplitude_db",
        "raw_clean_metrics",
        "corrected_clean_metrics",
        "raw_corrupted_metrics",
        "corrected_corrupted_metrics",
        "clean_curve_log_power",
        "corrupted_curves_log_power",
        "clean_strength",
        "corrupted_strengths",
        "differential_curve_db",
        "realized_truth_db",
    }
    try:
        with np.load(path, allow_pickle=False) as payload:
            return required.issubset(payload.files)
    except (OSError, ValueError):
        return False


def metric_vector(labels: np.ndarray, probabilities: np.ndarray) -> np.ndarray:
    bundle = compute_metrics(
        np.asarray(labels, dtype=np.int64),
        np.asarray(probabilities).argmax(axis=1),
        len(STAGE_NAMES),
    )
    values = (
        bundle.accuracy,
        bundle.balanced_accuracy,
        bundle.macro_f1,
        bundle.cohen_kappa,
        *[bundle.per_stage_f1[stage] for stage in STAGE_NAMES],
    )
    return np.asarray(values, dtype=np.float32)


def predict(
    model: torch.nn.Module,
    signal: np.ndarray,
    device: torch.device,
    dataset: Any,
    batch_size: int,
) -> np.ndarray:
    return predict_record_probabilities(
        model,
        signal,
        device,
        n_periods=int(dataset.n_periods),
        sequence_stride=int(dataset.sequence_stride),
        batch_size=int(batch_size),
        num_classes=len(STAGE_NAMES),
    )


def process_record(
    *,
    record_index: int,
    dataset: Any,
    model: torch.nn.Module,
    device: torch.device,
    artifact: StageConditionedSpectralArtifact,
    projection: np.ndarray,
    spectral: dict[str, np.ndarray],
    args: argparse.Namespace,
    output_cache: Path,
) -> dict[str, np.ndarray]:
    if cache_complete(output_cache) and not args.no_cache:
        with np.load(output_cache, allow_pickle=False) as payload:
            return {key: np.asarray(payload[key]) for key in payload.files}

    signal, labels = normalized_record_signal(dataset, record_index, load_labels=True)
    assert labels is not None
    context_indices = np.asarray(spectral["context_indices"], dtype=np.int64)
    if context_indices.size == 0 or int(context_indices.max()) >= signal.shape[0]:
        raise ValueError(f"invalid context indices for record {record_index}")
    sampling_rate = float(artifact.metadata.get("sampling_rate", 100.0))
    nperseg = int(artifact.metadata.get("welch_nperseg", 512))

    clean_probabilities = predict(model, signal, device, dataset, args.batch_size)
    raw_clean_metrics = metric_vector(labels, clean_probabilities)
    _, clean_spectra = compute_log_psd(
        signal[context_indices],
        sampling_rate=sampling_rate,
        nperseg=nperseg,
        frequency_hz=artifact.frequency_hz,
    )
    clean_estimate = estimate_shared_energy_curve(
        clean_spectra,
        clean_probabilities[context_indices],
        artifact.stage_log_psd,
        projection,
        max_correction_db=args.max_correction_db,
    )
    clean_curve = np.asarray(clean_estimate["curve"], dtype=np.float64)
    clean_strength = float(clean_estimate["strength"])
    corrected_clean_signal = apply_log_psd_correction(
        signal,
        sampling_rate=sampling_rate,
        frequency_hz=artifact.frequency_hz,
        nuisance_log_power=clean_curve,
        strength=clean_strength,
    )
    corrected_clean_metrics = metric_vector(
        labels,
        predict(model, corrected_clean_signal, device, dataset, args.batch_size),
    )

    families = np.asarray(spectral["condition_family"], dtype=str)
    amplitudes = np.asarray(spectral["condition_amplitude_db"], dtype=np.float64)
    cached_designs = np.asarray(spectral["design_truth_db"], dtype=np.float64)
    realized_truth = np.asarray(spectral["realized_truth_db"], dtype=np.float64)
    condition_count = len(families)
    raw_corrupted_metrics = np.empty((condition_count, len(METRIC_NAMES)), dtype=np.float32)
    corrected_corrupted_metrics = np.empty_like(raw_corrupted_metrics)
    corrupted_curves = np.empty((condition_count, artifact.frequency_hz.size), dtype=np.float32)
    differential_curve_db = np.empty_like(corrupted_curves)
    corrupted_strengths = np.empty(condition_count, dtype=np.float32)
    e_shared = np.empty(condition_count, dtype=np.float32)
    e_stage = np.empty(condition_count, dtype=np.float32)
    clipped_fraction = np.empty(condition_count, dtype=np.float32)

    for condition_index in range(condition_count):
        family = str(families[condition_index])
        amplitude = float(amplitudes[condition_index])
        design = corruption_response_db(
            artifact.frequency_hz,
            family,
            amplitude,
            seed=stable_seed(
                args.seed,
                dataset.records[record_index].recording_id,
                family,
            ),
            smooth_basis=artifact.smooth_basis,
        )
        if not np.allclose(
            design, cached_designs[condition_index], atol=2e-6, rtol=2e-6
        ):
            raise RuntimeError(
                f"regenerated corruption does not match cached design for "
                f"{dataset.records[record_index].recording_id}/{family}/{amplitude:g}dB"
            )
        corrupted_signal = apply_power_response(
            signal,
            sampling_rate=sampling_rate,
            frequency_hz=artifact.frequency_hz,
            response_db=design,
        )
        corrupted_probabilities = predict(
            model, corrupted_signal, device, dataset, args.batch_size
        )
        raw_corrupted_metrics[condition_index] = metric_vector(
            labels, corrupted_probabilities
        )
        _, corrupted_spectra = compute_log_psd(
            corrupted_signal[context_indices],
            sampling_rate=sampling_rate,
            nperseg=nperseg,
            frequency_hz=artifact.frequency_hz,
        )
        estimate = estimate_shared_energy_curve(
            corrupted_spectra,
            corrupted_probabilities[context_indices],
            artifact.stage_log_psd,
            projection,
            max_correction_db=args.max_correction_db,
        )
        curve = np.asarray(estimate["curve"], dtype=np.float64)
        strength = float(estimate["strength"])
        corrected_signal = apply_log_psd_correction(
            corrupted_signal,
            sampling_rate=sampling_rate,
            frequency_hz=artifact.frequency_hz,
            nuisance_log_power=curve,
            strength=strength,
        )
        corrected_corrupted_metrics[condition_index] = metric_vector(
            labels,
            predict(model, corrected_signal, device, dataset, args.batch_size),
        )
        corrupted_curves[condition_index] = curve.astype(np.float32)
        differential_curve_db[condition_index] = log_power_to_db(
            curve - clean_curve
        ).astype(np.float32)
        corrupted_strengths[condition_index] = strength
        e_shared[condition_index] = float(estimate["e_shared"])
        e_stage[condition_index] = float(estimate["e_stage"])
        clipped_fraction[condition_index] = float(estimate["clipped_fraction"])

    result = {
        "metric_names": np.asarray(METRIC_NAMES),
        "frequency_hz": np.asarray(artifact.frequency_hz, dtype=np.float64),
        "context_indices": context_indices.astype(np.int32),
        "condition_family": families,
        "condition_amplitude_db": amplitudes.astype(np.float32),
        "raw_clean_metrics": raw_clean_metrics,
        "corrected_clean_metrics": corrected_clean_metrics,
        "raw_corrupted_metrics": raw_corrupted_metrics,
        "corrected_corrupted_metrics": corrected_corrupted_metrics,
        "clean_curve_log_power": clean_curve.astype(np.float32),
        "corrupted_curves_log_power": corrupted_curves,
        "clean_strength": np.asarray(clean_strength, dtype=np.float32),
        "corrupted_strengths": corrupted_strengths,
        "clean_e_shared": np.asarray(clean_estimate["e_shared"], dtype=np.float32),
        "clean_e_stage": np.asarray(clean_estimate["e_stage"], dtype=np.float32),
        "corrupted_e_shared": e_shared,
        "corrupted_e_stage": e_stage,
        "clean_clipped_fraction": np.asarray(
            clean_estimate["clipped_fraction"], dtype=np.float32
        ),
        "corrupted_clipped_fraction": clipped_fraction,
        "differential_curve_db": differential_curve_db,
        "realized_truth_db": realized_truth.astype(np.float32),
        "design_truth_db": cached_designs.astype(np.float32),
    }
    output_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_cache, **result)
    clear_record_cache(dataset, record_index)
    return result


def result_rows(
    result: dict[str, np.ndarray], *, dataset: str, subject_id: str, recording_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    metric_names = np.asarray(result["metric_names"], dtype=str)
    macro_index = int(np.flatnonzero(metric_names == "macro_f1")[0])
    raw_clean = float(result["raw_clean_metrics"][macro_index])
    corrected_clean = float(result["corrected_clean_metrics"][macro_index])
    clean_strength = float(np.asarray(result["clean_strength"]).item())
    families = np.asarray(result["condition_family"], dtype=str)
    amplitudes = np.asarray(result["condition_amplitude_db"], dtype=float)
    rows: list[dict[str, Any]] = []
    spectral_rows: list[dict[str, Any]] = []
    for index, (family, amplitude) in enumerate(zip(families, amplitudes)):
        raw_corrupted = float(result["raw_corrupted_metrics"][index, macro_index])
        corrected_corrupted = float(
            result["corrected_corrupted_metrics"][index, macro_index]
        )
        raw_drop = raw_clean - raw_corrupted
        corrected_drop = corrected_clean - corrected_corrupted
        rows.append(
            {
                "dataset": dataset,
                "subject_id": subject_id,
                "recording_id": recording_id,
                "family": family,
                "amplitude_db": float(amplitude),
                "raw_clean_macro_f1": raw_clean,
                "raw_corrupted_macro_f1": raw_corrupted,
                "corrected_clean_macro_f1": corrected_clean,
                "corrected_corrupted_macro_f1": corrected_corrupted,
                "raw_drop": raw_drop,
                "corrected_drop": corrected_drop,
                "drop_reduction": raw_drop - corrected_drop,
                "clean_gain_vs_raw": corrected_clean - raw_clean,
                "corrupted_gain_vs_raw": corrected_corrupted - raw_corrupted,
                "clean_strength": clean_strength,
                "corrupted_strength": float(result["corrupted_strengths"][index]),
                "clean_e_shared": float(np.asarray(result["clean_e_shared"]).item()),
                "clean_e_stage": float(np.asarray(result["clean_e_stage"]).item()),
                "corrupted_e_shared": float(result["corrupted_e_shared"][index]),
                "corrupted_e_stage": float(result["corrupted_e_stage"][index]),
                "clean_clipped_fraction": float(
                    np.asarray(result["clean_clipped_fraction"]).item()
                ),
                "corrupted_clipped_fraction": float(
                    result["corrupted_clipped_fraction"][index]
                ),
            }
        )
        metrics = recovery_metrics(
            np.asarray(result["differential_curve_db"][index], dtype=np.float64),
            np.asarray(result["realized_truth_db"][index], dtype=np.float64),
        )
        spectral_rows.append(
            {
                "dataset": dataset,
                "subject_id": subject_id,
                "recording_id": recording_id,
                "family": family,
                "amplitude_db": float(amplitude),
                **metrics,
            }
        )
    return rows, spectral_rows


def domain_macro_point(frame: pd.DataFrame, columns: Iterable[str]) -> dict[str, float]:
    return {
        column: float(frame.groupby("dataset", sort=False)[column].mean().mean())
        for column in columns
    }


def bootstrap_domain_macro(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    samples: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(int(seed))
    parts = [part.reset_index(drop=True) for _, part in frame.groupby("dataset", sort=False)]
    draws = {column: np.empty(samples, dtype=np.float64) for column in columns}
    for draw_index in range(samples):
        sampled = [part.iloc[rng.integers(0, len(part), len(part))] for part in parts]
        for column in columns:
            domain_means = np.asarray(
                [sample[column].mean() for sample in sampled], dtype=np.float64
            )
            draws[column][draw_index] = float(np.nanmean(domain_means))
    return {
        column: tuple(float(x) for x in np.nanquantile(values, [0.025, 0.975]))
        for column, values in draws.items()
    }


def domain_macro_sign_flip_p(
    frame: pd.DataFrame, column: str, *, samples: int, seed: int
) -> float:
    parts = [part[column].to_numpy(float) for _, part in frame.groupby("dataset", sort=False)]
    observed = float(np.mean([values.mean() for values in parts]))
    rng = np.random.default_rng(int(seed))
    exceed = 0
    for _ in range(samples):
        statistic = float(
            np.mean(
                [
                    np.mean(values * rng.choice((-1.0, 1.0), size=len(values)))
                    for values in parts
                ]
            )
        )
        exceed += statistic >= observed
    return float((exceed + 1) / (samples + 1))


def summarize_group(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    samples: int,
    permutations: int,
    seed: int,
) -> dict[str, Any]:
    row: dict[str, Any] = {"n": int(frame[["dataset", "recording_id"]].drop_duplicates().shape[0])}
    row.update(domain_macro_point(frame, columns))
    intervals = bootstrap_domain_macro(frame, columns, samples=samples, seed=seed)
    for column, (low, high) in intervals.items():
        row[f"{column}_ci_low"] = low
        row[f"{column}_ci_high"] = high
    if "raw_drop" in row and abs(row["raw_drop"]) > np.finfo(np.float64).eps:
        row["recovery_fraction"] = row["drop_reduction"] / row["raw_drop"]
    else:
        row["recovery_fraction"] = float("nan")
    if "drop_reduction" in frame:
        row["drop_reduction_p_one_sided"] = domain_macro_sign_flip_p(
            frame,
            "drop_reduction",
            samples=permutations,
            seed=stable_seed(seed, "drop_reduction", "sign_flip"),
        )
    return row


def condition_summary(
    frame: pd.DataFrame,
    columns: tuple[str, ...],
    *,
    samples: int,
    permutations: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (family, amplitude), part in frame.groupby(
        ["family", "amplitude_db"], sort=False
    ):
        row = {
            "scope": "four_domain_macro",
            "family": family,
            "amplitude_db": float(amplitude),
        }
        row.update(
            summarize_group(
                part,
                columns,
                samples=samples,
                permutations=permutations,
                seed=stable_seed(seed, family, amplitude),
            )
        )
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_primary_frame(frame: pd.DataFrame) -> pd.DataFrame:
    selected = frame.loc[frame["amplitude_db"].isin((3.0, 6.0))].copy()
    value_columns = [
        column
        for column in selected.columns
        if column not in {"dataset", "subject_id", "recording_id", "family", "amplitude_db"}
        and pd.api.types.is_numeric_dtype(selected[column])
    ]
    return (
        selected.groupby(["dataset", "subject_id", "recording_id"], sort=False)[value_columns]
        .mean()
        .reset_index()
    )


def raw_reproduction_audit(frame: pd.DataFrame, spectral_root: Path) -> dict[str, Any]:
    reference_path = spectral_root / "raw_classifier_sensitivity_by_recording.csv"
    if not reference_path.exists():
        return {"status": "reference_missing", "path": str(reference_path)}
    reference = pd.read_csv(reference_path)
    keys = ["dataset", "recording_id", "family", "amplitude_db"]
    left = frame[keys + ["raw_clean_macro_f1", "raw_corrupted_macro_f1"]].copy()
    right = reference[
        keys + ["clean_macro_f1", "corrupted_macro_f1"]
    ].rename(
        columns={
            "clean_macro_f1": "reference_clean_macro_f1",
            "corrupted_macro_f1": "reference_corrupted_macro_f1",
        }
    )
    left["recording_id"] = left["recording_id"].astype(str)
    right["recording_id"] = right["recording_id"].astype(str)
    merged = left.merge(right, on=keys, how="outer", indicator=True)
    matched = merged.loc[merged["_merge"].eq("both")].copy()
    clean_error = np.abs(
        matched["raw_clean_macro_f1"] - matched["reference_clean_macro_f1"]
    )
    corrupted_error = np.abs(
        matched["raw_corrupted_macro_f1"]
        - matched["reference_corrupted_macro_f1"]
    )
    left_complete = len(matched) == len(left) and not merged["_merge"].eq("left_only").any()
    full_match = left_complete and len(matched) == len(right)
    tolerance = 1e-10
    max_clean_error = float(clean_error.max()) if len(clean_error) else float("inf")
    max_corrupted_error = (
        float(corrupted_error.max()) if len(corrupted_error) else float("inf")
    )
    numeric_match = (
        max_clean_error <= tolerance and max_corrupted_error <= tolerance
    )
    if not left_complete:
        status = "row_mismatch"
    elif not numeric_match:
        status = "numeric_mismatch"
    else:
        status = "ok" if full_match else "ok_subset"
    return {
        "status": status,
        "numeric_tolerance": tolerance,
        "numeric_match": numeric_match,
        "rows_current": int(len(left)),
        "rows_reference": int(len(right)),
        "rows_matched": int(len(matched)),
        "left_only": int(merged["_merge"].eq("left_only").sum()),
        "right_only": int(merged["_merge"].eq("right_only").sum()),
        "max_abs_clean_macro_f1_difference": max_clean_error,
        "max_abs_corrupted_macro_f1_difference": max_corrupted_error,
        "mean_abs_corrupted_macro_f1_difference": (
            float(corrupted_error.mean()) if len(corrupted_error) else float("inf")
        ),
    }


def fmt_ci(row: Any, field: str, scale: float = 1.0, digits: int = 3) -> str:
    value = scale * float(getattr(row, field))
    low = scale * float(getattr(row, f"{field}_ci_low"))
    high = scale * float(getattr(row, f"{field}_ci_high"))
    return f"{value:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def write_report(
    output_dir: Path,
    summary: pd.DataFrame,
    pooled: dict[str, Any],
    spectral_summary: pd.DataFrame,
    spectral_pooled: dict[str, Any],
    audit: dict[str, Any],
    protocol: dict[str, Any],
) -> None:
    lines = [
        "# Experiment 3: Full controlled recovery with current Shared-energy PASF",
        "",
        "## Outcome",
        "",
        "This run evaluates the current Shared-energy estimator under the same full",
        "four-family, 1/3/6 dB, complete-recording protocol as the legacy Formal PASF.",
        "The clean and corrupted curves are independently estimated from frozen",
        "source-model soft pseudo-stage probabilities, and each recording uses its",
        "own adaptive sharedness coefficient gamma.",
        "",
        "## Locked protocol",
        "",
        f"- Eligible recordings: {protocol['recordings']} across four target domains.",
        f"- Inference batch size: {protocol['batch_size']}.",
        "- Corruptions: spectral tilt, low-frequency boost, high-frequency attenuation, and random smooth spline.",
        "- Amplitudes: 1, 3, and 6 dB.",
        "- Complete-recording classification for clean, raw corrupted, clean-corrected, and corrupted-corrected branches.",
        "- The original Experiment 3 cache fixes record eligibility, context indices, and the exact designed response.",
        "- Target labels are used only after inference for metric computation.",
        "- Statistical unit: recording; target domains receive equal macro weight.",
        "",
        "## Frozen-classifier recovery by condition",
        "",
        "All values below are Macro-F1 percentage points. Positive drop reduction means Shared-energy reduced corruption sensitivity.",
        "",
        "| Family | Amp | Raw clean | Raw corrupted | Raw drop | SE clean | SE corrupted | SE drop | Drop reduction | Recovery |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.family} | {row.amplitude_db:.0f} dB | "
            f"{100*row.raw_clean_macro_f1:.2f} | {100*row.raw_corrupted_macro_f1:.2f} | "
            f"{100*row.raw_drop:.2f} | {100*row.corrected_clean_macro_f1:.2f} | "
            f"{100*row.corrected_corrupted_macro_f1:.2f} | {100*row.corrected_drop:.2f} | "
            f"{100*row.drop_reduction:+.2f} | {100*row.recovery_fraction:.1f}% |"
        )
    lines.extend(
        [
            "",
            "## Primary pooled result: four families at 3/6 dB",
            "",
            f"- Raw corruption drop: {100*pooled['raw_drop']:.2f} points "
            f"[95% CI {100*pooled['raw_drop_ci_low']:.2f}, {100*pooled['raw_drop_ci_high']:.2f}].",
            f"- Shared-energy corrected drop: {100*pooled['corrected_drop']:.2f} points "
            f"[95% CI {100*pooled['corrected_drop_ci_low']:.2f}, {100*pooled['corrected_drop_ci_high']:.2f}].",
            f"- Drop reduction: {100*pooled['drop_reduction']:.2f} points "
            f"[95% CI {100*pooled['drop_reduction_ci_low']:.2f}, {100*pooled['drop_reduction_ci_high']:.2f}], "
            f"one-sided paired sign-flip p={pooled['drop_reduction_p_one_sided']:.5f}.",
            f"- Recovery fraction (ratio of domain-macro point estimates): {100*pooled['recovery_fraction']:.1f}%.",
            f"- Mean adaptive strength: clean {pooled['clean_strength']:.3f}, corrupted {pooled['corrupted_strength']:.3f}.",
            "",
            "## Differential spectral recovery by condition",
            "",
            "| Family | Amp | RMSE dB | NRMSE | Cosine | Slope |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in spectral_summary.itertuples(index=False):
        lines.append(
            f"| {row.family} | {row.amplitude_db:.0f} dB | {row.rmse_db:.3f} | "
            f"{row.normalized_rmse:.3f} | {row.cosine:.3f} | {row.slope:.3f} |"
        )
    lines.extend(
        [
            "",
            "For the primary 3/6 dB pool:",
            "",
            f"- Differential-curve RMSE: {spectral_pooled['rmse_db']:.3f} dB.",
            f"- NRMSE: {spectral_pooled['normalized_rmse']:.3f}.",
            f"- Cosine: {spectral_pooled['cosine']:.3f}.",
            f"- Slope: {spectral_pooled['slope']:.3f}.",
            "",
            "## Raw-branch reproduction audit",
            "",
            f"- Status: `{audit.get('status')}`.",
            f"- Matched condition rows: {audit.get('rows_matched', 0)}.",
            f"- Maximum absolute clean Macro-F1 difference from the legacy raw branch: {audit.get('max_abs_clean_macro_f1_difference', float('nan')):.3e}.",
            f"- Maximum absolute corrupted Macro-F1 difference: {audit.get('max_abs_corrupted_macro_f1_difference', float('nan')):.3e}.",
            "",
            "## Claim boundary",
            "",
            "These clean/raw/corrected values form a self-consistent recovery chain for",
            "the current Shared-energy PASF at the batch size recorded in this run's",
            "protocol. A non-passing raw-branch audit means that the chain is not an",
            "exact numerical reproduction of the legacy Formal experiment; it does not",
            "invalidate the current configuration's own paired recovery estimate. The",
            "legacy Formal-only 6.21 -> 2.10 -> 4.11 values remain a historical ablation",
            "and must not be relabeled as Shared-energy results.",
            "",
        ]
    )
    (output_dir / "shared_energy_experiment3_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    args = build_parser().parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    spectral_root = resolve_path(args.spectral_run_root)
    spectral_cache_root = locate_spectral_cache_root(spectral_root)
    artifact_root = resolve_path(args.artifact_root)
    selected = set(args.dataset or [spec.key for spec in TARGET_SPECS])
    selected_recordings = set(args.recording_id or [])
    device = pick_device(args.device)

    rows: list[dict[str, Any]] = []
    spectral_rows: list[dict[str, Any]] = []
    completed_by_dataset: dict[str, int] = {}
    for spec in [candidate for candidate in TARGET_SPECS if candidate.key in selected]:
        artifact = StageConditionedSpectralArtifact.load(
            artifact_root / spec.artifact_subdir / "stage_spectral_artifact.npz"
        )
        projection = smooth_projection_matrix(
            artifact.smooth_basis, ridge=args.ridge, smoothness=args.smoothness
        )
        model, checkpoint_payload = restore_lodo_model(resolve_path(spec.checkpoint), device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        dataset = build_checkpoint_dataset(
            checkpoint_payload, resolve_path(spec.manifest), split="test"
        )
        completed = 0
        for record_index, record in enumerate(
            tqdm(dataset.records, desc=f"Shared-energy full Exp3 {spec.key}")
        ):
            if selected_recordings and str(record.recording_id) not in selected_recordings:
                continue
            if args.max_records_per_dataset > 0 and completed >= args.max_records_per_dataset:
                break
            spectral_path = record_cache_path(
                spectral_cache_root / spec.key,
                record_index,
                record.recording_id,
            )
            if not spectral_path.exists():
                continue
            with np.load(spectral_path, allow_pickle=False) as payload:
                spectral = {key: np.asarray(payload[key]) for key in payload.files}
            output_cache = classifier_cache_path(
                output_dir, spec.key, record_index, record.recording_id
            )
            result = process_record(
                record_index=record_index,
                dataset=dataset,
                model=model,
                device=device,
                artifact=artifact,
                projection=projection,
                spectral=spectral,
                args=args,
                output_cache=output_cache,
            )
            record_rows, record_spectral_rows = result_rows(
                result,
                dataset=spec.key,
                subject_id=str(record.subject_id),
                recording_id=str(record.recording_id),
            )
            rows.extend(record_rows)
            spectral_rows.extend(record_spectral_rows)
            completed += 1
            clear_record_cache(dataset, record_index)
        completed_by_dataset[spec.key] = completed
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    frame = pd.DataFrame(rows)
    spectral_frame = pd.DataFrame(spectral_rows)
    if frame.empty:
        raise RuntimeError("no Shared-energy Experiment 3 rows were produced")
    summary = condition_summary(
        frame,
        SUMMARY_METRICS,
        samples=args.bootstrap_samples,
        permutations=args.permutation_samples,
        seed=args.seed,
    )
    spectral_summary = condition_summary(
        spectral_frame,
        SPECTRAL_METRICS,
        samples=args.bootstrap_samples,
        permutations=0,
        seed=stable_seed(args.seed, "spectral"),
    )
    pooled_frame = pooled_primary_frame(frame)
    pooled = summarize_group(
        pooled_frame,
        SUMMARY_METRICS,
        samples=args.bootstrap_samples,
        permutations=args.permutation_samples,
        seed=stable_seed(args.seed, "primary_3to6db"),
    )
    spectral_pooled_frame = pooled_primary_frame(spectral_frame)
    spectral_pooled = summarize_group(
        spectral_pooled_frame,
        SPECTRAL_METRICS,
        samples=args.bootstrap_samples,
        permutations=0,
        seed=stable_seed(args.seed, "spectral_primary_3to6db"),
    )
    audit = raw_reproduction_audit(frame, spectral_root)
    protocol = {
        "experiment": "shared_energy_full_controlled_corruption_classifier_recovery",
        "method": "pasf_shared_energy_adaptive_strength_v1",
        "estimator": "soft_pseudostage_stage_conditioned_residual_shared_curve",
        "strength_rule": "E_shared / (E_shared + E_stage + eps)",
        "recordings": int(frame[["dataset", "recording_id"]].drop_duplicates().shape[0]),
        "condition_rows": int(len(frame)),
        "completed_by_dataset": completed_by_dataset,
        "families": list(dict.fromkeys(frame["family"].tolist())),
        "amplitudes_db": sorted(float(x) for x in frame["amplitude_db"].unique()),
        "spectral_run_root": str(spectral_root),
        "artifact_root": str(artifact_root),
        "seed": int(args.seed),
        "batch_size": int(args.batch_size),
        "ridge": float(args.ridge),
        "smoothness": float(args.smoothness),
        "max_correction_db": float(args.max_correction_db),
        "target_labels_used_for_estimation": False,
        "target_labels_used_for_strength": False,
        "target_labels_used_for_evaluation_only": True,
        "classifier": "frozen source model",
        "classification_scope": "complete_recording",
        "statistical_unit": "recording",
        "domain_weighting": "equal_four_domain_macro",
        "raw_reproduction_audit": audit,
    }
    frame.to_csv(output_dir / "shared_energy_classifier_recovery_by_recording.csv", index=False)
    summary.to_csv(output_dir / "shared_energy_classifier_recovery_summary.csv", index=False)
    pooled_frame.to_csv(output_dir / "primary_3to6db_by_recording.csv", index=False)
    pd.DataFrame([pooled]).to_csv(output_dir / "primary_3to6db_summary.csv", index=False)
    spectral_frame.to_csv(output_dir / "shared_energy_spectral_recovery_by_recording.csv", index=False)
    spectral_summary.to_csv(output_dir / "shared_energy_spectral_recovery_summary.csv", index=False)
    pd.DataFrame([spectral_pooled]).to_csv(
        output_dir / "primary_3to6db_spectral_summary.csv", index=False
    )
    (output_dir / "raw_reproduction_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(
        output_dir,
        summary,
        pooled,
        spectral_summary,
        spectral_pooled,
        audit,
        protocol,
    )
    print(json.dumps(protocol, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
