from __future__ import annotations

"""Experiment 3: controlled acquisition-corruption recovery for PASF.

This is a paired, recording-level mechanism experiment.  Every target
recording is evaluated clean and after a known smooth Fourier response.  The
primary recovery quantity is differential:

    delta_b_hat = b_hat(corrupted) - b_hat(clean)

which cancels the recording's pre-existing natural spectral bias.  Target
labels are loaded only after all nuisance estimates and frozen predictions are
complete; the optional Oracle estimator is explicitly marked as offline.
"""

import argparse
from dataclasses import dataclass
import hashlib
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

from run_stage_conditioned_spectral_pilot import (  # noqa: E402
    clear_record_cache,
    normalized_record_signal,
    predict_record_probabilities,
)
from tentsleep.cmmn import CMMNArtifact, estimate_cmmn_psd  # noqa: E402
from tentsleep.controlled_corruption import (  # noqa: E402
    CORRUPTION_FAMILIES,
    apply_power_response,
    corruption_response_db,
    recovery_metrics,
    stable_seed,
)
from tentsleep.metrics import compute_metrics  # noqa: E402
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    StageConditionedSpectralArtifact,
    compute_log_psd,
    infer_recording_nuisance,
    log_power_to_db,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("sigma", 12.0, 16.0),
    ("beta", 16.0, 30.0),
)
DEPLOYMENT_METHODS = ("formal", "cosine", "hard_template", "hard_balanced", "cmmn")
ALL_METHODS = (*DEPLOYMENT_METHODS, "oracle")


@dataclass(frozen=True)
class TargetSpec:
    key: str
    label: str
    manifest: str
    checkpoint: str
    artifact_subdir: str


TARGET_SPECS: tuple[TargetSpec, ...] = (
    TargetSpec(
        "hmc", "HMC", "data/manifests/hmc_c4_like_all.csv",
        "runs/lodo4_full/lodo4_full_isruc_shhs_sleepedf_to_hmc_usleep/best.ckpt", "hmc",
    ),
    TargetSpec(
        "isruc", "ISRUC", "data/manifests/isruc_c4_like_all.csv",
        "runs/lodo4_full/lodo4_full_hmc_shhs_sleepedf_to_isruc_usleep/best.ckpt", "isruc",
    ),
    TargetSpec(
        "shhs_ahi_lt5", "SHHS AHI<5", "data/manifests/shhs_ahi_lt5_c4_like_all.csv",
        "runs/lodo4_full/lodo4_full_hmc_isruc_sleepedf_to_shhs_usleep/best.ckpt", "shhs_ahi_lt5",
    ),
    TargetSpec(
        "sleepedf", "Sleep-EDF", "data/manifests/sleepedf_all.csv",
        "runs/lodo4_full/lodo4_full_hmc_isruc_shhs_to_sleepedf_usleep/best.ckpt", "sleepedf",
    ),
)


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
    parser.add_argument("--dataset", action="append", choices=tuple(x.key for x in TARGET_SPECS))
    parser.add_argument("--method", action="append", choices=ALL_METHODS)
    parser.add_argument("--family", action="append", choices=CORRUPTION_FAMILIES)
    parser.add_argument("--amplitude-db", action="append", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--maximum-context-epochs", type=int, default=200)
    parser.add_argument("--minimum-context-epochs", type=int, default=100)
    parser.add_argument("--welch-nperseg", type=int, default=512)
    parser.add_argument("--cosine-temperature", type=float, default=0.05)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--permutation-samples", type=int, default=10000)
    parser.add_argument("--max-records-per-dataset", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    return parser


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def cache_signature(args: argparse.Namespace, methods: list[str], families: list[str], amplitudes: list[float]) -> str:
    payload = {
        "version": 2,
        "seed": args.seed,
        "methods": methods,
        "families": families,
        "amplitudes_db": amplitudes,
        "max_context": args.maximum_context_epochs,
        "min_context": args.minimum_context_epochs,
        "welch_nperseg": args.welch_nperseg,
        "cosine_temperature": args.cosine_temperature,
        "ridge": args.ridge,
        "smoothness": args.smoothness,
        "max_correction_db": args.max_correction_db,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:16]


def selected_context_indices(total: int, maximum: int, seed: int) -> np.ndarray:
    if total < 1:
        return np.empty(0, dtype=np.int64)
    if maximum <= 0 or total <= maximum:
        return np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    return np.sort(rng.choice(total, size=maximum, replace=False).astype(np.int64))


def estimate_pasf_curve_db(
    method: str,
    spectra: np.ndarray,
    artifact: StageConditionedSpectralArtifact,
    *,
    probabilities: np.ndarray | None,
    labels: np.ndarray | None,
    args: argparse.Namespace,
) -> tuple[np.ndarray, dict[str, Any]]:
    if method == "formal":
        mode = "uniform"
        probs = None
        stage_equal = False
    elif method == "cosine":
        mode = "cosine"
        probs = None
        stage_equal = False
    elif method == "hard_template":
        mode = "hard_template_probability"
        probs = probabilities
        stage_equal = False
    elif method == "hard_balanced":
        mode = "hard_balanced_probability"
        probs = probabilities
        stage_equal = False
    elif method == "oracle":
        if labels is None:
            raise ValueError("oracle requires target labels")
        hard = np.eye(len(STAGE_NAMES), dtype=np.float64)[np.asarray(labels, dtype=np.int64)]
        mode = "probability"
        probs = hard
        stage_equal = True
    else:
        raise ValueError(f"not a PASF method: {method}")
    estimate = infer_recording_nuisance(
        spectra,
        probs,
        artifact,
        ridge=args.ridge,
        smoothness=args.smoothness,
        max_correction_db=args.max_correction_db,
        coefficient_prior_weight=0.0,
        stage_equal=stage_equal,
        stage_probability_power=1.0,
        entropy_reliability_weight=0.0,
        min_stage_effective_size=1.0,
        min_stage_weight_mass=1.0,
        min_valid_stages=5,
        required_stage_index=None,
        physiology_weight=mode,
        cosine_temperature=args.cosine_temperature,
    )
    return np.asarray(log_power_to_db(estimate.curve_log_power), dtype=np.float64), {
        "inference_mode": estimate.inference_mode,
        "fallback_reason": estimate.fallback_reason,
        "valid_stage_count": estimate.valid_stage_count,
        "clipped_fraction": estimate.clipped_fraction,
    }


def estimate_cmmn_curve_db(
    signal: np.ndarray,
    artifact: CMMNArtifact,
    target_frequency: np.ndarray,
) -> np.ndarray:
    target_psd = estimate_cmmn_psd(
        signal,
        filter_size=artifact.filter_size,
        sampling_rate=artifact.sampling_rate,
        reg=artifact.reg,
    ).mean(axis=0)
    target_log = np.log(np.maximum(target_psd, artifact.reg))
    bary_log = np.log(np.maximum(artifact.barycenter_psd.mean(axis=0), artifact.reg))
    curve = target_log - bary_log
    interpolated = np.interp(target_frequency, artifact.frequency_hz, curve)
    return np.asarray(log_power_to_db(interpolated), dtype=np.float64)


def band_error_rows(
    estimate: np.ndarray,
    truth: np.ndarray,
    frequency: np.ndarray,
    base: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    error = estimate - truth
    for band, low, high in BANDS_HZ:
        mask = (frequency >= low) & (frequency < high)
        if not np.any(mask):
            continue
        rows.append({
            **base,
            "band": band,
            "estimate_mean_db": float(np.mean(estimate[mask])),
            "truth_mean_db": float(np.mean(truth[mask])),
            "mean_error_db": float(np.mean(error[mask])),
            "rmse_db": float(np.sqrt(np.mean(np.square(error[mask])))),
        })
    return rows


def record_cache_path(cache_dir: Path, index: int, recording_id: str) -> Path:
    safe = "".join(c if c.isalnum() else "_" for c in recording_id)[:70]
    return cache_dir / f"{index:04d}_{safe}.npz"


def process_record(
    *,
    record_idx: int,
    dataset: Any,
    model: torch.nn.Module | None,
    device: torch.device,
    artifact: StageConditionedSpectralArtifact,
    cmmn_artifact: CMMNArtifact | None,
    methods: list[str],
    families: list[str],
    amplitudes: list[float],
    args: argparse.Namespace,
    cache_path: Path,
) -> dict[str, np.ndarray] | None:
    if cache_path.exists() and not args.no_cache:
        with np.load(cache_path, allow_pickle=False) as payload:
            return {key: np.asarray(payload[key]) for key in payload.files}

    signal, labels = normalized_record_signal(dataset, record_idx, load_labels=True)
    assert labels is not None
    if signal.shape[0] < args.minimum_context_epochs:
        clear_record_cache(dataset, record_idx)
        return None
    record = dataset.records[record_idx]
    context_indices = selected_context_indices(
        signal.shape[0],
        args.maximum_context_epochs,
        stable_seed(args.seed, record.recording_id, "context"),
    )
    context_signal = signal[context_indices]
    context_labels = labels[context_indices]
    sampling_rate = float(artifact.metadata.get("sampling_rate", 100.0))
    _, clean_spectra = compute_log_psd(
        context_signal,
        sampling_rate=sampling_rate,
        nperseg=args.welch_nperseg,
        frequency_hz=artifact.frequency_hz,
    )

    needs_probabilities = bool({"hard_template", "hard_balanced"} & set(methods))
    clean_probabilities = None
    clean_raw_metrics = None
    if needs_probabilities:
        if model is None:
            raise RuntimeError("hard estimators require a frozen classifier")
        all_clean_probabilities = predict_record_probabilities(
            model, signal, device,
            n_periods=int(dataset.n_periods),
            sequence_stride=int(dataset.sequence_stride),
            batch_size=args.batch_size,
            num_classes=len(STAGE_NAMES),
        )
        clean_probabilities = all_clean_probabilities[context_indices]
        clean_raw_metrics = compute_metrics(
            labels, np.argmax(all_clean_probabilities, axis=1), len(STAGE_NAMES)
        )

    clean_curves: dict[str, np.ndarray] = {}
    clean_diagnostics: dict[str, dict[str, Any]] = {}
    for method in methods:
        if method == "cmmn":
            if cmmn_artifact is None:
                raise RuntimeError("CMMN artifact is unavailable")
            clean_curves[method] = estimate_cmmn_curve_db(
                context_signal, cmmn_artifact, artifact.frequency_hz
            )
            clean_diagnostics[method] = {"inference_mode": "cmmn_psd_ratio"}
        else:
            clean_curves[method], clean_diagnostics[method] = estimate_pasf_curve_db(
                method,
                clean_spectra,
                artifact,
                probabilities=clean_probabilities,
                labels=context_labels if method == "oracle" else None,
                args=args,
            )

    conditions = [(family, amplitude) for family in families for amplitude in amplitudes]
    estimate_curves = np.empty((len(conditions), len(methods), artifact.frequency_hz.size), dtype=np.float32)
    truth_curves = np.empty((len(conditions), artifact.frequency_hz.size), dtype=np.float32)
    design_curves = np.empty_like(truth_curves)
    corrupted_raw_macro_f1 = np.full(len(conditions), np.nan, dtype=np.float32)
    fallback = np.zeros((len(conditions), len(methods)), dtype=np.uint8)

    for condition_idx, (family, amplitude) in enumerate(conditions):
        design = corruption_response_db(
            artifact.frequency_hz,
            family,
            amplitude,
            seed=stable_seed(args.seed, record.recording_id, family),
            smooth_basis=artifact.smooth_basis,
        )
        corrupted_signal = apply_power_response(
            signal,
            sampling_rate=sampling_rate,
            frequency_hz=artifact.frequency_hz,
            response_db=design,
        )
        _, corrupted_spectra = compute_log_psd(
            corrupted_signal[context_indices],
            sampling_rate=sampling_rate,
            nperseg=args.welch_nperseg,
            frequency_hz=artifact.frequency_hz,
        )
        realized = np.median(corrupted_spectra - clean_spectra, axis=0)
        realized_db = np.asarray(log_power_to_db(realized), dtype=np.float64)
        corrupted_probabilities = None
        if needs_probabilities:
            assert model is not None
            all_corrupted_probabilities = predict_record_probabilities(
                model, corrupted_signal, device,
                n_periods=int(dataset.n_periods),
                sequence_stride=int(dataset.sequence_stride),
                batch_size=args.batch_size,
                num_classes=len(STAGE_NAMES),
            )
            corrupted_probabilities = all_corrupted_probabilities[context_indices]
            corrupted_raw_macro_f1[condition_idx] = compute_metrics(
                labels,
                np.argmax(all_corrupted_probabilities, axis=1),
                len(STAGE_NAMES),
            ).macro_f1
        for method_idx, method in enumerate(methods):
            if method == "cmmn":
                assert cmmn_artifact is not None
                corrupted_curve = estimate_cmmn_curve_db(
                    corrupted_signal[context_indices], cmmn_artifact, artifact.frequency_hz
                )
                diagnostic = {}
            else:
                corrupted_curve, diagnostic = estimate_pasf_curve_db(
                    method,
                    corrupted_spectra,
                    artifact,
                    probabilities=corrupted_probabilities,
                    labels=context_labels if method == "oracle" else None,
                    args=args,
                )
            estimate_curves[condition_idx, method_idx] = (
                corrupted_curve - clean_curves[method]
            ).astype(np.float32)
            fallback[condition_idx, method_idx] = int(
                diagnostic.get("fallback_reason") is not None
            )
        truth_curves[condition_idx] = realized_db.astype(np.float32)
        design_curves[condition_idx] = design.astype(np.float32)

    result = {
        "frequency_hz": artifact.frequency_hz.astype(np.float64),
        "context_indices": context_indices.astype(np.int32),
        "condition_family": np.asarray([x[0] for x in conditions]),
        "condition_amplitude_db": np.asarray([x[1] for x in conditions], dtype=np.float32),
        "methods": np.asarray(methods),
        "estimate_delta_db": estimate_curves,
        "realized_truth_db": truth_curves,
        "design_truth_db": design_curves,
        "fallback": fallback,
        "clean_raw_macro_f1": np.asarray(
            np.nan if clean_raw_metrics is None else clean_raw_metrics.macro_f1,
            dtype=np.float32,
        ),
        "corrupted_raw_macro_f1": corrupted_raw_macro_f1,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **result)
    clear_record_cache(dataset, record_idx)
    return result


def bootstrap_macro_ci(
    frame: pd.DataFrame,
    column: str,
    *,
    datasets: list[str],
    samples: int,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(int(seed))
    arrays = [frame.loc[frame["dataset"].eq(key), column].to_numpy(float) for key in datasets]
    draws = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        means = [float(np.mean(rng.choice(values, size=len(values), replace=True))) for values in arrays if len(values)]
        draws[index] = float(np.mean(means))
    return tuple(float(x) for x in np.quantile(draws, [0.025, 0.975]))


def sign_flip_p(values: np.ndarray, samples: int, seed: int) -> float:
    data = np.asarray(values, dtype=np.float64)
    data = data[np.isfinite(data)]
    if not data.size:
        return float("nan")
    observed = float(np.mean(data))
    rng = np.random.default_rng(int(seed))
    exceed = 0
    for _ in range(samples):
        statistic = float(np.mean(data * rng.choice((-1.0, 1.0), size=data.size)))
        exceed += statistic >= observed
    return float((exceed + 1) / (samples + 1))


def summarize_metrics(recording: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    datasets = [spec.key for spec in TARGET_SPECS if spec.key in set(recording["dataset"])]
    group_columns = ["family", "amplitude_db", "method"]
    metric_columns = [
        "rmse_db", "normalized_rmse", "cosine", "centered_cosine", "slope",
        "centered_slope", "r2_centered", "mean_error_db", "zero_rmse_gain_db",
    ]
    for keys, group in recording.groupby(group_columns, sort=False):
        family, amplitude, method = keys
        for dataset, part in group.groupby("dataset", sort=False):
            row = {"scope": dataset, "family": family, "amplitude_db": amplitude, "method": method, "n": len(part)}
            row.update({column: float(part[column].mean()) for column in metric_columns})
            rows.append(row)
        row = {"scope": "four_domain_macro", "family": family, "amplitude_db": amplitude, "method": method, "n": len(group)}
        for metric_idx, column in enumerate(metric_columns):
            point = float(group.groupby("dataset")[column].mean().mean())
            low, high = bootstrap_macro_ci(
                group, column, datasets=datasets, samples=args.bootstrap_samples,
                seed=stable_seed(args.seed, family, amplitude, method, column, metric_idx),
            )
            row[column] = point
            row[f"{column}_ci_low"] = low
            row[f"{column}_ci_high"] = high
        row["zero_rmse_gain_p_one_sided"] = sign_flip_p(
            group["zero_rmse_gain_db"].to_numpy(float),
            args.permutation_samples,
            stable_seed(args.seed, family, amplitude, method, "permutation"),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(
    output_dir: Path,
    summary: pd.DataFrame,
    fidelity_summary: pd.DataFrame,
    raw_classifier: pd.DataFrame,
    methods: list[str],
    args: argparse.Namespace,
) -> None:
    primary = summary.loc[summary["scope"].eq("four_domain_macro")].copy()
    lines = [
        "# Experiment 3: Controlled acquisition-corruption recovery",
        "",
        "## Protocol",
        "",
        "- Four-domain full LODO, seed 42, original manifests/checkpoints/PSD artifacts.",
        "- Paired clean and corrupted signals; four smooth responses at 1/3/6 dB max-absolute amplitude.",
        f"- At most {args.maximum_context_epochs} identically selected epochs per recording estimate each curve.",
        "- Hard pseudo-labels are recomputed by the frozen source model on each corrupted full recording.",
        "- Primary target is the realized Welch shift, and the estimate is differential: b_hat(corrupt)-b_hat(clean).",
        "- Target labels do not enter any deployment estimator; Oracle is an explicitly offline ceiling.",
        "- Statistical unit is recording; four domains receive equal macro weight.",
        "",
        "## Injection fidelity",
        "",
        "The realized Welch shift is compared with the designed Fourier response before estimator scoring.",
        "",
        "| Family | Amplitude | RMSE (dB) | Cosine | Slope |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in fidelity_summary.itertuples(index=False):
        lines.append(
            f"| {row.family} | {row.amplitude_db:.0f} dB | {row.rmse_db:.3f} | "
            f"{row.cosine:.3f} | {row.slope:.3f} |"
        )
    lines.extend([
        "",
        "## Differential nuisance recovery: four-domain macro",
        "",
        "| Family | Amp | Method | RMSE | NRMSE | Cosine | Slope | R2 | Zero-RMSE gain |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for row in primary.itertuples(index=False):
        lines.append(
            f"| {row.family} | {row.amplitude_db:.0f} | {row.method} | "
            f"{row.rmse_db:.3f} | {row.normalized_rmse:.3f} | {row.cosine:.3f} | "
            f"{row.slope:.3f} | {row.r2_centered:.3f} | {row.zero_rmse_gain_db:+.3f} |"
        )
    lines.extend([
        "",
        "## Frozen source classifier sensitivity before correction",
        "",
        "This table is diagnostic only. Corrected-classifier recovery is a second-stage run after spectral recovery is audited.",
        "",
        "| Family | Amp | Clean Macro-F1 | Corrupted Macro-F1 | Drop |",
        "|---|---:|---:|---:|---:|",
    ])
    for row in raw_classifier.itertuples(index=False):
        lines.append(
            f"| {row.family} | {row.amplitude_db:.0f} | {100*row.clean_macro_f1:.2f}% | "
            f"{100*row.corrupted_macro_f1:.2f}% | {100*row.drop_macro_f1:+.2f} pt |"
        )
    lines.extend([
        "",
        "## Interpretation boundary",
        "",
        "Curve recovery is evaluated independently of downstream labels. A method may recover the injected response without improving the classifier, or improve classification without accurately recovering the known nuisance; these are reported as separate claims.",
        "",
        f"Methods: {', '.join(methods)}.",
        "Detailed recording-level metrics, band errors, curve arrays, protocol, and eligibility are saved beside this report.",
        "",
    ])
    (output_dir / "experiment3_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    methods = list(dict.fromkeys(args.method or list(ALL_METHODS)))
    families = list(dict.fromkeys(args.family or list(CORRUPTION_FAMILIES)))
    amplitudes = sorted(set(args.amplitude_db or [1.0, 3.0, 6.0]))
    if any(not np.isfinite(x) or x <= 0 for x in amplitudes):
        raise ValueError("amplitudes must be finite and positive")
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = resolve_path(args.artifact_root)
    cmmn_root = resolve_path(args.cmmn_artifact_root)
    selected_keys = set(args.dataset or [x.key for x in TARGET_SPECS])
    specs = [x for x in TARGET_SPECS if x.key in selected_keys]
    signature = cache_signature(args, methods, families, amplitudes)
    device = pick_device(args.device)

    recording_rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []
    fidelity_rows: list[dict[str, Any]] = []
    classifier_rows: list[dict[str, Any]] = []
    eligibility_rows: list[dict[str, Any]] = []
    provenance: dict[str, Any] = {}

    for spec in specs:
        artifact_path = artifact_root / spec.artifact_subdir / "stage_spectral_artifact.npz"
        artifact = StageConditionedSpectralArtifact.load(artifact_path)
        checkpoint_path = resolve_path(spec.checkpoint)
        manifest_path = resolve_path(spec.manifest)
        needs_model = bool({"hard_template", "hard_balanced"} & set(methods))
        model = None
        checkpoint_payload = None
        if needs_model:
            model, checkpoint_payload = restore_lodo_model(checkpoint_path, device)
            for parameter in model.parameters():
                parameter.requires_grad_(False)
            model.eval()
        else:
            # The dataset must still reproduce checkpoint scaling/preprocessing.
            _temporary_model, checkpoint_payload = restore_lodo_model(checkpoint_path, torch.device("cpu"))
            del _temporary_model
        assert checkpoint_payload is not None
        dataset = build_checkpoint_dataset(checkpoint_payload, manifest_path, split="test")
        cmmn_artifact = None
        cmmn_path = cmmn_root / spec.artifact_subdir / "cmmn_artifact.npz"
        if "cmmn" in methods:
            if not cmmn_path.exists():
                raise FileNotFoundError(f"missing CMMN artifact: {cmmn_path}")
            cmmn_artifact = CMMNArtifact.load(cmmn_path)
        cache_dir = output_dir / "cache" / signature / spec.key
        included = 0
        for record_idx, record in enumerate(tqdm(dataset.records, desc=f"controlled corruption {spec.key}")):
            if args.max_records_per_dataset > 0 and included >= args.max_records_per_dataset:
                eligibility_rows.append({
                    "dataset": spec.key, "subject_id": record.subject_id,
                    "recording_id": record.recording_id, "included": False,
                    "reason": "smoke_test_record_limit",
                })
                continue
            result = process_record(
                record_idx=record_idx,
                dataset=dataset,
                model=model,
                device=device,
                artifact=artifact,
                cmmn_artifact=cmmn_artifact,
                methods=methods,
                families=families,
                amplitudes=amplitudes,
                args=args,
                cache_path=record_cache_path(cache_dir, record_idx, record.recording_id),
            )
            eligibility_rows.append({
                "dataset": spec.key, "subject_id": record.subject_id,
                "recording_id": record.recording_id, "included": result is not None,
                "reason": None if result is not None else "fewer_than_minimum_context_epochs",
            })
            if result is None:
                continue
            included += 1
            frequency = np.asarray(result["frequency_hz"], dtype=np.float64)
            result_methods = np.asarray(result["methods"], dtype=str)
            for condition_idx, (family, amplitude) in enumerate(zip(
                np.asarray(result["condition_family"], dtype=str),
                np.asarray(result["condition_amplitude_db"], dtype=float),
            )):
                realized = np.asarray(result["realized_truth_db"][condition_idx], dtype=np.float64)
                design = np.asarray(result["design_truth_db"][condition_idx], dtype=np.float64)
                fidelity = recovery_metrics(realized, design)
                fidelity_rows.append({
                    "dataset": spec.key, "subject_id": record.subject_id,
                    "recording_id": record.recording_id, "family": family,
                    "amplitude_db": amplitude, **fidelity,
                })
                clean_f1 = float(np.asarray(result["clean_raw_macro_f1"]).item())
                corrupt_f1 = float(result["corrupted_raw_macro_f1"][condition_idx])
                classifier_rows.append({
                    "dataset": spec.key, "subject_id": record.subject_id,
                    "recording_id": record.recording_id, "family": family,
                    "amplitude_db": amplitude, "clean_macro_f1": clean_f1,
                    "corrupted_macro_f1": corrupt_f1,
                    "drop_macro_f1": clean_f1 - corrupt_f1,
                })
                for method_idx, method in enumerate(result_methods):
                    estimate = np.asarray(result["estimate_delta_db"][condition_idx, method_idx], dtype=np.float64)
                    metrics = recovery_metrics(estimate, realized)
                    base = {
                        "dataset": spec.key, "dataset_label": spec.label,
                        "subject_id": record.subject_id, "recording_id": record.recording_id,
                        "family": family, "amplitude_db": amplitude, "method": method,
                    }
                    recording_rows.append({
                        **base, **metrics,
                        "zero_rmse_db": metrics["truth_rms_db"],
                        "zero_rmse_gain_db": metrics["truth_rms_db"] - metrics["rmse_db"],
                        "fallback": int(result["fallback"][condition_idx, method_idx]),
                    })
                    band_rows.extend(band_error_rows(estimate, realized, frequency, base))
        provenance[spec.key] = {
            "manifest": str(manifest_path), "checkpoint": str(checkpoint_path),
            "pasf_artifact": str(artifact_path),
            "cmmn_artifact": str(cmmn_path) if cmmn_artifact is not None else None,
            "included_recordings": included,
        }
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    recording = pd.DataFrame(recording_rows)
    bands = pd.DataFrame(band_rows)
    fidelity = pd.DataFrame(fidelity_rows)
    classifier = pd.DataFrame(classifier_rows)
    eligibility = pd.DataFrame(eligibility_rows)
    if recording.empty:
        raise RuntimeError("no eligible recording results were produced")
    summary = summarize_metrics(recording, args)
    # Preserve the preregistered equal-domain weighting rather than allowing
    # SHHS's larger recording count to dominate either diagnostic table.
    fidelity_summary = (
        fidelity.groupby(["dataset", "family", "amplitude_db"], as_index=False)[
            ["rmse_db", "cosine", "slope"]
        ].mean()
        .groupby(["family", "amplitude_db"], as_index=False)[
            ["rmse_db", "cosine", "slope"]
        ].mean()
    )
    raw_classifier = (
        classifier.groupby(["dataset", "family", "amplitude_db"], as_index=False)[
            ["clean_macro_f1", "corrupted_macro_f1", "drop_macro_f1"]
        ].mean()
        .groupby(["family", "amplitude_db"], as_index=False)[
            ["clean_macro_f1", "corrupted_macro_f1", "drop_macro_f1"]
        ].mean()
    )

    recording.to_csv(output_dir / "recording_recovery_metrics.csv", index=False)
    bands.to_csv(output_dir / "band_recovery_metrics.csv", index=False)
    fidelity.to_csv(output_dir / "injection_fidelity_by_recording.csv", index=False)
    classifier.to_csv(output_dir / "raw_classifier_sensitivity_by_recording.csv", index=False)
    eligibility.to_csv(output_dir / "eligibility_by_recording.csv", index=False)
    summary.to_csv(output_dir / "recovery_summary.csv", index=False)
    fidelity_summary.to_csv(output_dir / "injection_fidelity_summary.csv", index=False)
    raw_classifier.to_csv(output_dir / "raw_classifier_sensitivity_summary.csv", index=False)
    protocol = {
        "experiment": "controlled_acquisition_corruption_recovery",
        "seed": args.seed, "methods": methods, "families": families,
        "amplitudes_db": amplitudes, "amplitude_definition": "max_abs_power_db",
        "primary_truth": "realized_median_welch_log_psd_shift",
        "primary_estimate": "b_hat_corrupted_minus_b_hat_clean",
        "target_labels_used_by_deployment_estimators": False,
        "oracle_uses_target_labels": "oracle" in methods,
        "statistical_unit": "recording", "domain_weighting": "four_domain_equal_macro",
        "provenance": provenance, "cache_signature": signature,
        "arguments": vars(args) | {"output_dir": str(output_dir)},
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    write_report(output_dir, summary, fidelity_summary, raw_classifier, methods, args)
    print(json.dumps({
        "output_dir": str(output_dir), "recordings": int(eligibility["included"].sum()),
        "conditions": len(families) * len(amplitudes), "methods": methods,
    }, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
