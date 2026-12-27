from __future__ import annotations

"""Experiment 3B: frozen-classifier recovery after controlled corruption.

The spectral Experiment 3 cache supplies each differential estimate.  This
runner reconstructs the absolute corrupted nuisance curve from a newly
estimated clean curve plus the cached paired difference, freezes it, applies
the preregistered PASF strength, and evaluates the same frozen source model.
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
    TARGET_SPECS,
    estimate_pasf_curve_db,
    record_cache_path,
    resolve_path,
)
from run_stage_conditioned_spectral_pilot import (  # noqa: E402
    clear_record_cache,
    normalized_record_signal,
    predict_record_probabilities,
)
from tentsleep.controlled_corruption import apply_power_response  # noqa: E402
from tentsleep.metrics import compute_metrics  # noqa: E402
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    StageConditionedSpectralArtifact,
    apply_log_psd_correction,
    compute_log_psd,
    db_to_log_power,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


METHODS = ("formal", "cosine", "hard_template", "hard_balanced")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--spectral-run-root", type=Path,
        default=Path("runs/pasf_experiment3_controlled_corruption_20260813"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--artifact-root", type=Path,
        default=Path("runs/lodo4_full_pasf_cosine_tau05_20260808"),
    )
    parser.add_argument("--dataset", action="append", choices=tuple(x.key for x in TARGET_SPECS))
    parser.add_argument("--method", action="append", choices=METHODS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--strength", type=float, default=0.5)
    parser.add_argument("--welch-nperseg", type=int, default=512)
    parser.add_argument("--cosine-temperature", type=float, default=0.05)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--max-records-per-dataset", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    return parser


def locate_spectral_cache_root(root: Path) -> Path:
    candidates = [item for item in (root / "cache").iterdir() if item.is_dir()]
    if len(candidates) != 1:
        raise RuntimeError(f"expected one spectral cache signature under {root / 'cache'}")
    return candidates[0]


def classifier_cache_path(output_dir: Path, dataset: str, index: int, recording_id: str) -> Path:
    safe = "".join(c if c.isalnum() else "_" for c in recording_id)[:70]
    return output_dir / "cache" / dataset / f"{index:04d}_{safe}.npz"


def metric_row(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    bundle = compute_metrics(y_true, np.argmax(probabilities, axis=1), len(STAGE_NAMES))
    return {
        "accuracy": bundle.accuracy,
        "balanced_accuracy": bundle.balanced_accuracy,
        "macro_f1": bundle.macro_f1,
        **{f"f1_{stage}": bundle.per_stage_f1[stage] for stage in STAGE_NAMES},
    }


def process_record(
    *,
    record_idx: int,
    dataset: Any,
    model: torch.nn.Module,
    device: torch.device,
    artifact: StageConditionedSpectralArtifact,
    spectral: dict[str, np.ndarray],
    methods: list[str],
    args: argparse.Namespace,
    output_cache: Path,
) -> dict[str, np.ndarray]:
    if output_cache.exists() and not args.no_cache:
        with np.load(output_cache, allow_pickle=False) as payload:
            return {key: np.asarray(payload[key]) for key in payload.files}
    signal, labels = normalized_record_signal(dataset, record_idx, load_labels=True)
    assert labels is not None
    clean_probabilities = predict_record_probabilities(
        model, signal, device,
        n_periods=int(dataset.n_periods), sequence_stride=int(dataset.sequence_stride),
        batch_size=args.batch_size, num_classes=len(STAGE_NAMES),
    )
    context_indices = np.asarray(spectral["context_indices"], dtype=np.int64)
    context_signal = signal[context_indices]
    context_probabilities = clean_probabilities[context_indices]
    sampling_rate = float(artifact.metadata.get("sampling_rate", 100.0))
    _, clean_spectra = compute_log_psd(
        context_signal, sampling_rate=sampling_rate, nperseg=args.welch_nperseg,
        frequency_hz=artifact.frequency_hz,
    )
    clean_curves: dict[str, np.ndarray] = {}
    clean_metrics = np.empty((len(methods), 8), dtype=np.float32)
    for method_idx, method in enumerate(methods):
        clean_curve, _diagnostic = estimate_pasf_curve_db(
            method, clean_spectra, artifact,
            probabilities=context_probabilities, labels=None, args=args,
        )
        clean_curves[method] = clean_curve
        corrected_clean = apply_log_psd_correction(
            signal, sampling_rate=sampling_rate, frequency_hz=artifact.frequency_hz,
            nuisance_log_power=db_to_log_power(clean_curve), strength=args.strength,
        )
        clean_metrics[method_idx] = np.asarray(list(metric_row(
            labels,
            predict_record_probabilities(
                model, corrected_clean, device,
                n_periods=int(dataset.n_periods), sequence_stride=int(dataset.sequence_stride),
                batch_size=args.batch_size, num_classes=len(STAGE_NAMES),
            ),
        ).values()), dtype=np.float32)

    spectral_methods = np.asarray(spectral["methods"], dtype=str)
    spectral_method_index = {name: index for index, name in enumerate(spectral_methods)}
    condition_count = len(spectral["condition_family"])
    corrected_metrics = np.empty((condition_count, len(methods), 8), dtype=np.float32)
    for condition_idx in range(condition_count):
        design = np.asarray(spectral["design_truth_db"][condition_idx], dtype=np.float64)
        corrupted = apply_power_response(
            signal, sampling_rate=sampling_rate, frequency_hz=artifact.frequency_hz,
            response_db=design,
        )
        for method_idx, method in enumerate(methods):
            delta = np.asarray(
                spectral["estimate_delta_db"][condition_idx, spectral_method_index[method]],
                dtype=np.float64,
            )
            absolute_corrupted_curve = clean_curves[method] + delta
            corrected = apply_log_psd_correction(
                corrupted, sampling_rate=sampling_rate, frequency_hz=artifact.frequency_hz,
                nuisance_log_power=db_to_log_power(absolute_corrupted_curve),
                strength=args.strength,
            )
            corrected_metrics[condition_idx, method_idx] = np.asarray(list(metric_row(
                labels,
                predict_record_probabilities(
                    model, corrected, device,
                    n_periods=int(dataset.n_periods), sequence_stride=int(dataset.sequence_stride),
                    batch_size=args.batch_size, num_classes=len(STAGE_NAMES),
                ),
            ).values()), dtype=np.float32)
    result = {
        "methods": np.asarray(methods),
        "metric_names": np.asarray([
            "accuracy", "balanced_accuracy", "macro_f1", *[f"f1_{x}" for x in STAGE_NAMES]
        ]),
        "condition_family": np.asarray(spectral["condition_family"]),
        "condition_amplitude_db": np.asarray(spectral["condition_amplitude_db"], dtype=np.float32),
        "clean_metrics": clean_metrics,
        "corrected_metrics": corrected_metrics,
    }
    output_cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_cache, **result)
    clear_record_cache(dataset, record_idx)
    return result


def bootstrap_domain_macro(frame: pd.DataFrame, column: str, samples: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    arrays = [part[column].to_numpy(float) for _, part in frame.groupby("dataset", sort=False)]
    draws = [
        np.mean([np.mean(rng.choice(values, size=len(values), replace=True)) for values in arrays])
        for _ in range(samples)
    ]
    return tuple(float(x) for x in np.quantile(draws, [0.025, 0.975]))


def summarize(frame: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for keys, group in frame.groupby(["family", "amplitude_db", "method"], sort=False):
        family, amplitude, method = keys
        row: dict[str, Any] = {
            "family": family, "amplitude_db": amplitude, "method": method,
            "n": len(group),
        }
        for metric in (
            "clean_macro_f1", "raw_corrupted_macro_f1", "corrected_macro_f1",
            "raw_drop", "corrected_drop", "drop_reduction", "recovery_fraction",
        ):
            row[metric] = float(group.groupby("dataset")[metric].mean().mean())
            low, high = bootstrap_domain_macro(
                group, metric, args.bootstrap_samples,
                int(abs(hash((args.seed, family, amplitude, method, metric))) % (2**32)),
            )
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def write_report(output_dir: Path, summary: pd.DataFrame, strength: float) -> None:
    lines = [
        "# Experiment 3B: Frozen-classifier recovery",
        "",
        "- Same full LODO checkpoints and target recordings as Experiment 3A.",
        f"- PASF correction strength is fixed at s={strength:.2f}.",
        "- Each corrupted curve is estimated once and frozen before classifier inference.",
        "- Clean and corrupted evaluation use exactly the same complete recording labels; labels never enter correction estimation.",
        "- Statistics are recording-level with equal weighting across four target domains.",
        "",
        "| Family | Amp | Method | Clean F1 | Raw corrupted | Corrected | Raw drop | Corrected drop | Drop reduction |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"| {row.family} | {row.amplitude_db:.0f} | {row.method} | "
            f"{100*row.clean_macro_f1:.2f} | {100*row.raw_corrupted_macro_f1:.2f} | "
            f"{100*row.corrected_macro_f1:.2f} | {100*row.raw_drop:+.2f} | "
            f"{100*row.corrected_drop:+.2f} | {100*row.drop_reduction:+.2f} |"
        )
    lines.extend([
        "",
        "`Drop reduction = raw corruption drop - method-specific corrected drop`. Positive values mean the fixed PASF input reduced sensitivity to the injected acquisition response.",
        "",
    ])
    (output_dir / "experiment3_classifier_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = build_parser().parse_args()
    if not 0.0 <= args.strength <= 1.0:
        raise ValueError("strength must be in [0,1]")
    methods = list(dict.fromkeys(args.method or list(METHODS)))
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    spectral_root = resolve_path(args.spectral_run_root)
    spectral_cache_root = locate_spectral_cache_root(spectral_root)
    artifact_root = resolve_path(args.artifact_root)
    raw_sensitivity = pd.read_csv(spectral_root / "raw_classifier_sensitivity_by_recording.csv")
    selected = set(args.dataset or [x.key for x in TARGET_SPECS])
    rows: list[dict[str, Any]] = []
    device = pick_device(args.device)
    for spec in [x for x in TARGET_SPECS if x.key in selected]:
        checkpoint = resolve_path(spec.checkpoint)
        artifact = StageConditionedSpectralArtifact.load(
            artifact_root / spec.artifact_subdir / "stage_spectral_artifact.npz"
        )
        model, payload = restore_lodo_model(checkpoint, device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.eval()
        dataset = build_checkpoint_dataset(payload, resolve_path(spec.manifest), split="test")
        completed = 0
        for record_idx, record in enumerate(tqdm(dataset.records, desc=f"classifier recovery {spec.key}")):
            if args.max_records_per_dataset > 0 and completed >= args.max_records_per_dataset:
                continue
            spectral_path = record_cache_path(
                spectral_cache_root / spec.key, record_idx, record.recording_id
            )
            if not spectral_path.exists():
                continue
            with np.load(spectral_path, allow_pickle=False) as payload_npz:
                spectral = {key: np.asarray(payload_npz[key]) for key in payload_npz.files}
            result = process_record(
                record_idx=record_idx, dataset=dataset, model=model, device=device,
                artifact=artifact, spectral=spectral, methods=methods, args=args,
                output_cache=classifier_cache_path(output_dir, spec.key, record_idx, record.recording_id),
            )
            completed += 1
            metric_names = np.asarray(result["metric_names"], dtype=str)
            macro_index = int(np.flatnonzero(metric_names == "macro_f1")[0])
            raw = raw_sensitivity.loc[
                raw_sensitivity["dataset"].eq(spec.key)
                & raw_sensitivity["recording_id"].astype(str).eq(str(record.recording_id))
            ]
            for condition_idx, (family, amplitude) in enumerate(zip(
                np.asarray(result["condition_family"], dtype=str),
                np.asarray(result["condition_amplitude_db"], dtype=float),
            )):
                raw_condition = raw.loc[
                    raw["family"].eq(family) & np.isclose(raw["amplitude_db"], amplitude)
                ].iloc[0]
                for method_idx, method in enumerate(np.asarray(result["methods"], dtype=str)):
                    clean_f1 = float(result["clean_metrics"][method_idx, macro_index])
                    corrected_f1 = float(result["corrected_metrics"][condition_idx, method_idx, macro_index])
                    raw_clean = float(raw_condition.clean_macro_f1)
                    raw_corrupt = float(raw_condition.corrupted_macro_f1)
                    raw_drop = raw_clean - raw_corrupt
                    corrected_drop = clean_f1 - corrected_f1
                    rows.append({
                        "dataset": spec.key, "subject_id": record.subject_id,
                        "recording_id": record.recording_id, "family": family,
                        "amplitude_db": amplitude, "method": method,
                        "clean_macro_f1": clean_f1,
                        "raw_clean_macro_f1": raw_clean,
                        "raw_corrupted_macro_f1": raw_corrupt,
                        "corrected_macro_f1": corrected_f1,
                        "raw_drop": raw_drop, "corrected_drop": corrected_drop,
                        "drop_reduction": raw_drop - corrected_drop,
                        "recovery_fraction": (raw_drop - corrected_drop) / max(abs(raw_drop), 1e-4),
                    })
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    frame = pd.DataFrame(rows)
    summary = summarize(frame, args)
    frame.to_csv(output_dir / "classifier_recovery_by_recording.csv", index=False)
    summary.to_csv(output_dir / "classifier_recovery_summary.csv", index=False)
    (output_dir / "protocol.json").write_text(json.dumps({
        "experiment": "controlled_corruption_frozen_classifier_recovery",
        "methods": methods, "strength": args.strength, "seed": args.seed,
        "target_labels_used_for_correction": False,
        "statistical_unit": "recording", "domain_weighting": "equal_four_domain_macro",
        "spectral_run_root": str(spectral_root),
    }, indent=2), encoding="utf-8")
    write_report(output_dir, summary, args.strength)
    print(json.dumps({"output_dir": str(output_dir), "rows": len(frame)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
