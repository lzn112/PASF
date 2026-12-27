from __future__ import annotations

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
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tentsleep.metrics import (  # noqa: E402
    compute_metrics_from_predictions,
    compute_subject_metrics_from_predictions,
)
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    SourceSpectralRecord,
    StageConditionedSpectralArtifact,
    apply_log_psd_correction,
    compute_log_psd,
    fit_stage_conditioned_artifact,
    infer_persistent_smooth_nuisance,
    infer_recording_nuisance,
    log_power_to_db,
    nuisance_to_dict,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run source-anchored persistent spectral-nuisance inference. "
            "The target classifier remains frozen; only one smooth frequency "
            "response per target recording is inferred."
        )
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument(
        "--source-manifest",
        type=Path,
        action="append",
        default=None,
        help="Labeled source manifest used to fit stage spectra; repeat as needed. Defaults to checkpoint train manifests.",
    )
    parser.add_argument(
        "--target-manifest",
        type=Path,
        default=None,
        help="Unlabeled-during-inference target manifest. Defaults to the checkpoint target manifest.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--artifact",
        type=Path,
        default=None,
        help="Load an existing artifact, or write a newly fitted artifact to this path.",
    )
    parser.add_argument("--rebuild-artifact", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8, help="Number of model sequences per forward pass.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-source-records-per-manifest", type=int, default=32)
    parser.add_argument("--max-source-epochs-per-stage-record", type=int, default=24)
    parser.add_argument("--max-target-records", type=int, default=0, help="0 evaluates the full target manifest.")
    parser.add_argument("--welch-nperseg", type=int, default=512)
    parser.add_argument("--frequency-min", type=float, default=0.3)
    parser.add_argument("--frequency-max", type=float, default=40.0)
    parser.add_argument("--num-basis", type=int, default=10)
    parser.add_argument("--decomposition-iterations", type=int, default=3)
    parser.add_argument(
        "--target-iterations",
        type=int,
        default=1,
        help="Primary stage-balanced PASF needs one pass; values >1 are for epoch-weighted extensions.",
    )
    parser.add_argument(
        "--pasf-physiology-weight",
        choices=("uniform", "probability", "cosine", "none"),
        default="uniform",
        help="uniform is the primary label-free stage-balanced anchor; other modes are extensions/ablations.",
    )
    parser.add_argument("--cosine-temperature", type=float, default=0.1)
    parser.add_argument("--correction-strength", type=float, default=0.5)
    parser.add_argument("--max-correction-db", type=float, default=6.0)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--convergence-db", type=float, default=0.05)
    return parser


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def checkpoint_manifest_paths(payload: dict[str, Any], key: str) -> list[Path]:
    raw = payload["data"].get(key, [])
    values = raw if isinstance(raw, (list, tuple)) else [raw]
    return [resolve_project_path(value) for value in values if str(value).strip()]


def selected_record_indices(total: int, maximum: int, rng: np.random.Generator) -> np.ndarray:
    if total < 1:
        return np.empty(0, dtype=np.int64)
    if maximum <= 0 or maximum >= total:
        return np.arange(total, dtype=np.int64)
    return np.sort(rng.choice(total, size=maximum, replace=False).astype(np.int64))


def normalized_record_signal(dataset, record_idx: int, *, load_labels: bool) -> tuple[np.ndarray, np.ndarray | None]:
    if load_labels:
        signal, labels = dataset._load_record(record_idx)
    else:
        signal = dataset._load_signal_only(record_idx)
        labels = None
    epochs = [dataset._normalize_epoch_array(epoch) for epoch in signal]
    normalized = np.stack(epochs, axis=0) if epochs else np.empty(
        (0, dataset.input_channels, dataset.input_samples), dtype=np.float32
    )
    label_values = None if labels is None else np.asarray(labels, dtype=np.int64)
    return normalized, label_values


def clear_record_cache(dataset, record_idx: int) -> None:
    dataset._cache.pop(record_idx, None)
    dataset._signal_only_cache.pop(record_idx, None)


def collect_source_records(
    payload: dict[str, Any],
    manifests: list[Path],
    *,
    rng: np.random.Generator,
    max_records_per_manifest: int,
    max_epochs_per_stage_record: int,
    sampling_rate: float,
    nperseg: int,
    frequency_min: float,
    frequency_max: float,
    num_classes: int,
) -> tuple[np.ndarray, list[SourceSpectralRecord], list[dict[str, Any]]]:
    frequency_hz: np.ndarray | None = None
    records: list[SourceSpectralRecord] = []
    provenance: list[dict[str, Any]] = []
    for manifest in manifests:
        dataset = build_checkpoint_dataset(payload, manifest, split="train")
        indices = selected_record_indices(len(dataset.records), max_records_per_manifest, rng)
        manifest_epochs = 0
        for record_idx in tqdm(indices, desc=f"source PSD {manifest.stem}", leave=False):
            signal, labels = normalized_record_signal(dataset, int(record_idx), load_labels=True)
            assert labels is not None
            selected: list[int] = []
            per_stage: dict[str, int] = {}
            for stage in range(num_classes):
                candidates = np.flatnonzero(labels == stage)
                if max_epochs_per_stage_record > 0 and candidates.size > max_epochs_per_stage_record:
                    candidates = np.sort(
                        rng.choice(candidates, size=max_epochs_per_stage_record, replace=False)
                    )
                selected.extend(int(value) for value in candidates)
                per_stage[str(stage)] = int(candidates.size)
            selected_array = np.asarray(sorted(set(selected)), dtype=np.int64)
            if selected_array.size:
                frequency_hz, spectra = compute_log_psd(
                    signal[selected_array],
                    sampling_rate=sampling_rate,
                    nperseg=nperseg,
                    frequency_min=frequency_min,
                    frequency_max=frequency_max,
                    frequency_hz=frequency_hz,
                )
                record = dataset.records[int(record_idx)]
                records.append(
                    SourceSpectralRecord(
                        recording_id=record.recording_id,
                        domain=record.domain,
                        log_psd=spectra,
                        labels=labels[selected_array],
                    )
                )
                manifest_epochs += int(selected_array.size)
                provenance.append(
                    {
                        "manifest": str(manifest),
                        "recording_id": record.recording_id,
                        "subject_id": record.subject_id,
                        "domain": record.domain,
                        "sampled_epochs": int(selected_array.size),
                        "sampled_by_stage": per_stage,
                    }
                )
            clear_record_cache(dataset, int(record_idx))
        print(
            json.dumps(
                {
                    "source_manifest": str(manifest),
                    "sampled_records": int(len(indices)),
                    "sampled_epochs": int(manifest_epochs),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if frequency_hz is None or not records:
        raise RuntimeError("No labeled source epochs were collected for the artifact")
    return frequency_hz, records, provenance


def predict_record_probabilities(
    model: torch.nn.Module,
    signal: np.ndarray,
    device: torch.device,
    *,
    n_periods: int,
    sequence_stride: int,
    batch_size: int,
    num_classes: int,
) -> np.ndarray:
    """Predict every epoch once, averaging probabilities for overlapping windows."""

    if signal.ndim != 3 or signal.shape[0] < 1:
        raise ValueError("signal must contain at least one (channels, samples) epoch")
    if sequence_stride < 1 or sequence_stride > n_periods:
        raise ValueError("This pilot requires 1 <= sequence_stride <= n_periods")
    starts = list(range(0, signal.shape[0], sequence_stride))
    probability_sum = np.zeros((signal.shape[0], num_classes), dtype=np.float64)
    probability_count = np.zeros(signal.shape[0], dtype=np.int64)
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(starts), batch_size):
            batch_starts = starts[offset : offset + batch_size]
            sequences = np.zeros(
                (len(batch_starts), n_periods, signal.shape[1], signal.shape[2]),
                dtype=np.float32,
            )
            lengths: list[int] = []
            for batch_idx, start in enumerate(batch_starts):
                length = min(n_periods, signal.shape[0] - start)
                sequences[batch_idx, :length] = signal[start : start + length]
                lengths.append(length)
            logits = model(torch.from_numpy(sequences).to(device))
            probabilities = logits.softmax(dim=-1).detach().cpu().numpy()
            for batch_idx, (start, length) in enumerate(zip(batch_starts, lengths)):
                probability_sum[start : start + length] += probabilities[batch_idx, :length]
                probability_count[start : start + length] += 1
    if np.any(probability_count == 0):
        missing = np.flatnonzero(probability_count == 0)
        raise RuntimeError(f"Model prediction did not cover target epochs: {missing[:10].tolist()}")
    return probability_sum / probability_count[:, None]


def entropy_from_probabilities(probabilities: np.ndarray) -> float:
    values = np.asarray(probabilities, dtype=np.float64)
    return float(np.mean(-np.sum(values * np.log(np.maximum(values, 1e-12)), axis=1)))


def prediction_rows(
    probabilities: np.ndarray,
    *,
    subject_id: str,
    recording_id: str,
) -> pd.DataFrame:
    rows = pd.DataFrame(
        {
            "subject_id": str(subject_id),
            "recording_id": str(recording_id),
            "epoch_idx": np.arange(probabilities.shape[0], dtype=np.int64),
            "y_pred": probabilities.argmax(axis=1).astype(np.int64),
        }
    )
    for stage, label in enumerate(STAGE_NAMES[: probabilities.shape[1]]):
        rows[f"prob_{label}"] = probabilities[:, stage]
    return rows


def attach_target_labels(
    predictions: pd.DataFrame,
    dataset,
    selected_indices: np.ndarray,
) -> pd.DataFrame:
    label_frames: list[pd.DataFrame] = []
    for record_idx in selected_indices:
        _signal, labels = dataset._load_record(int(record_idx))
        record = dataset.records[int(record_idx)]
        label_frames.append(
            pd.DataFrame(
                {
                    "subject_id": str(record.subject_id),
                    "recording_id": str(record.recording_id),
                    "epoch_idx": np.arange(len(labels), dtype=np.int64),
                    "y_true": np.asarray(labels, dtype=np.int64),
                }
            )
        )
        clear_record_cache(dataset, int(record_idx))
    labels = pd.concat(label_frames, ignore_index=True)
    keys = ["subject_id", "recording_id", "epoch_idx"]
    merged = predictions.merge(labels, on=keys, how="left", validate="one_to_one", sort=False)
    if merged["y_true"].isna().any():
        raise RuntimeError("Could not attach all target labels after label-free inference")
    merged["y_true"] = merged["y_true"].astype(np.int64)
    ordered = keys + ["y_true", "y_pred"] + [column for column in merged if column.startswith("prob_")]
    return merged[ordered]


def merge_subject_metrics(
    raw_predictions: pd.DataFrame,
    corrected_predictions: pd.DataFrame,
    *,
    num_classes: int,
) -> pd.DataFrame:
    raw = compute_subject_metrics_from_predictions(raw_predictions, num_classes=num_classes)
    corrected = compute_subject_metrics_from_predictions(corrected_predictions, num_classes=num_classes)
    merged = raw.merge(corrected, on="subject_id", suffixes=("_source_only", "_corrected"))
    for metric in ("accuracy", "macro_f1", "balanced_accuracy", "cohen_kappa"):
        merged[f"{metric}_delta"] = merged[f"{metric}_corrected"] - merged[f"{metric}_source_only"]
    return merged


def write_stage_template_table(artifact: StageConditionedSpectralArtifact, output: Path) -> None:
    rows: list[dict[str, Any]] = []
    for stage in range(artifact.num_classes):
        for frequency_idx, frequency in enumerate(artifact.frequency_hz):
            rows.append(
                {
                    "stage": STAGE_NAMES[stage] if stage < len(STAGE_NAMES) else str(stage),
                    "frequency_hz": float(frequency),
                    "log_psd": float(artifact.stage_log_psd[stage, frequency_idx]),
                    "sampled_stage_epochs": int(artifact.stage_counts[stage]),
                }
            )
    pd.DataFrame(rows).to_csv(output, index=False)


def main() -> None:
    args = build_parser().parse_args()
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1")
    if not 0 <= args.correction_strength <= 1:
        raise ValueError("--correction-strength must be in [0, 1]")
    checkpoint = resolve_project_path(args.checkpoint)
    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    model, payload = restore_lodo_model(checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()

    data_cfg = payload["data"]
    num_classes = int(data_cfg.get("num_classes", 5))
    sampling_rate = float(data_cfg.get("sampling_rate", 100))
    source_manifests = (
        [resolve_project_path(path) for path in args.source_manifest]
        if args.source_manifest
        else checkpoint_manifest_paths(payload, "train_manifests")
    )
    target_manifest = (
        resolve_project_path(args.target_manifest)
        if args.target_manifest is not None
        else checkpoint_manifest_paths(payload, "target_test_manifest")[0]
    )
    missing = [str(path) for path in [checkpoint, target_manifest, *source_manifests] if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(missing))

    artifact_path = resolve_project_path(args.artifact) if args.artifact else output_dir / "stage_spectral_artifact.npz"
    rng = np.random.default_rng(args.seed)
    source_provenance: list[dict[str, Any]] = []
    if artifact_path.exists() and not args.rebuild_artifact:
        artifact = StageConditionedSpectralArtifact.load(artifact_path)
        print(json.dumps({"loaded_artifact": str(artifact_path)}, ensure_ascii=False), flush=True)
    else:
        frequency_hz, source_records, source_provenance = collect_source_records(
            payload,
            source_manifests,
            rng=rng,
            max_records_per_manifest=args.max_source_records_per_manifest,
            max_epochs_per_stage_record=args.max_source_epochs_per_stage_record,
            sampling_rate=sampling_rate,
            nperseg=args.welch_nperseg,
            frequency_min=args.frequency_min,
            frequency_max=args.frequency_max,
            num_classes=num_classes,
        )
        artifact = fit_stage_conditioned_artifact(
            source_records,
            frequency_hz=frequency_hz,
            num_classes=num_classes,
            num_basis=args.num_basis,
            decomposition_iterations=args.decomposition_iterations,
            ridge=args.ridge,
            smoothness=args.smoothness,
            metadata={
                "checkpoint": str(checkpoint),
                "source_manifests": [str(path) for path in source_manifests],
                "sampling_rate": sampling_rate,
                "welch_nperseg": int(args.welch_nperseg),
                "frequency_min": float(args.frequency_min),
                "frequency_max": float(args.frequency_max),
                "max_source_records_per_manifest": int(args.max_source_records_per_manifest),
                "max_source_epochs_per_stage_record": int(args.max_source_epochs_per_stage_record),
                "seed": int(args.seed),
            },
        )
        artifact.save(artifact_path)
        pd.DataFrame(source_provenance).to_csv(output_dir / "source_artifact_provenance.csv", index=False)
        print(json.dumps({"saved_artifact": str(artifact_path)}, ensure_ascii=False), flush=True)
    write_stage_template_table(artifact, output_dir / "stage_spectral_templates.csv")

    target_dataset = build_checkpoint_dataset(payload, target_manifest, split="test")
    selected_indices = selected_record_indices(
        len(target_dataset.records), args.max_target_records, np.random.default_rng(args.seed + 1)
    )
    n_periods = int(data_cfg.get("n_periods", 1))
    sequence_stride = int(
        data_cfg.get("test_sequence_stride")
        or data_cfg.get("sequence_stride")
        or n_periods
    )
    raw_frames: list[pd.DataFrame] = []
    corrected_frames: list[pd.DataFrame] = []
    diagnostic_rows: list[dict[str, Any]] = []
    nuisance_rows: list[dict[str, Any]] = []

    # Target labels are deliberately inaccessible throughout this loop.
    for record_idx in tqdm(selected_indices, desc="target nuisance inference"):
        signal, _labels = normalized_record_signal(target_dataset, int(record_idx), load_labels=False)
        record = target_dataset.records[int(record_idx)]
        raw_probabilities = predict_record_probabilities(
            model,
            signal,
            device,
            n_periods=n_periods,
            sequence_stride=sequence_stride,
            batch_size=args.batch_size,
            num_classes=num_classes,
        )
        _, target_log_psd = compute_log_psd(
            signal,
            sampling_rate=sampling_rate,
            nperseg=args.welch_nperseg,
            frequency_hz=artifact.frequency_hz,
        )
        probabilities = raw_probabilities
        previous_curve: np.ndarray | None = None
        estimate = None
        corrected_signal = signal
        completed_iterations = 0
        curve_change_db = float("nan")
        for iteration in range(max(1, int(args.target_iterations))):
            nuisance_probabilities = (
                probabilities if args.pasf_physiology_weight == "probability" else None
            )
            if args.pasf_physiology_weight == "uniform":
                estimate = infer_persistent_smooth_nuisance(
                    target_log_psd,
                    artifact,
                    ridge=args.ridge,
                    smoothness=args.smoothness,
                    max_correction_db=args.max_correction_db,
                )
            else:
                estimate = infer_recording_nuisance(
                    target_log_psd,
                    nuisance_probabilities,
                    artifact,
                    ridge=args.ridge,
                    smoothness=args.smoothness,
                    max_correction_db=args.max_correction_db,
                    physiology_weight=args.pasf_physiology_weight,
                    cosine_temperature=args.cosine_temperature,
                )
            if previous_curve is not None:
                curve_change_db = float(
                    np.sqrt(
                        np.mean(
                            np.asarray(
                                log_power_to_db(estimate.curve_log_power - previous_curve)
                            )
                            ** 2
                        )
                    )
                )
            corrected_signal = apply_log_psd_correction(
                signal,
                sampling_rate=sampling_rate,
                frequency_hz=artifact.frequency_hz,
                nuisance_log_power=estimate.curve_log_power,
                strength=args.correction_strength,
            )
            probabilities = predict_record_probabilities(
                model,
                corrected_signal,
                device,
                n_periods=n_periods,
                sequence_stride=sequence_stride,
                batch_size=args.batch_size,
                num_classes=num_classes,
            )
            completed_iterations = iteration + 1
            if previous_curve is not None and curve_change_db <= args.convergence_db:
                break
            previous_curve = estimate.curve_log_power.copy()
        assert estimate is not None
        raw_frames.append(
            prediction_rows(
                raw_probabilities,
                subject_id=record.subject_id,
                recording_id=record.recording_id,
            )
        )
        corrected_frames.append(
            prediction_rows(
                probabilities,
                subject_id=record.subject_id,
                recording_id=record.recording_id,
            )
        )
        raw_distribution = raw_probabilities.mean(axis=0)
        corrected_distribution = probabilities.mean(axis=0)
        diagnostic = {
            "subject_id": record.subject_id,
            "recording_id": record.recording_id,
            "domain": record.domain,
            "epochs": int(signal.shape[0]),
            "iterations": int(completed_iterations),
            "correction_strength": float(args.correction_strength),
            "curve_change_rms_db": curve_change_db,
            "raw_entropy": entropy_from_probabilities(raw_probabilities),
            "corrected_entropy": entropy_from_probabilities(probabilities),
            "prediction_disagreement_rate": float(
                np.mean(raw_probabilities.argmax(axis=1) != probabilities.argmax(axis=1))
            ),
            **nuisance_to_dict(estimate),
        }
        for stage, label in enumerate(STAGE_NAMES[:num_classes]):
            diagnostic[f"raw_pred_ratio_{label}"] = float(raw_distribution[stage])
            diagnostic[f"corrected_pred_ratio_{label}"] = float(corrected_distribution[stage])
        for coefficient_idx, value in enumerate(estimate.coefficients):
            diagnostic[f"nuisance_coefficient_{coefficient_idx}"] = float(value)
        diagnostic_rows.append(diagnostic)
        curve_db = np.asarray(log_power_to_db(estimate.curve_log_power), dtype=np.float64)
        for frequency, value_db in zip(artifact.frequency_hz, curve_db):
            nuisance_rows.append(
                {
                    "subject_id": record.subject_id,
                    "recording_id": record.recording_id,
                    "frequency_hz": float(frequency),
                    "nuisance_log_power_db": float(value_db),
                    "applied_log_power_db": float(args.correction_strength * value_db),
                }
            )
        clear_record_cache(target_dataset, int(record_idx))

    raw_label_free = pd.concat(raw_frames, ignore_index=True)
    corrected_label_free = pd.concat(corrected_frames, ignore_index=True)
    raw_predictions = attach_target_labels(raw_label_free, target_dataset, selected_indices)
    corrected_predictions = attach_target_labels(corrected_label_free, target_dataset, selected_indices)
    aggregation = str(payload.get("eval", {}).get("aggregation", "subject_mean"))
    raw_metrics = compute_metrics_from_predictions(
        raw_predictions, num_classes=num_classes, aggregation=aggregation
    )
    corrected_metrics = compute_metrics_from_predictions(
        corrected_predictions, num_classes=num_classes, aggregation=aggregation
    )
    deltas = {
        metric: float(getattr(corrected_metrics, metric) - getattr(raw_metrics, metric))
        for metric in ("accuracy", "macro_f1", "balanced_accuracy", "cohen_kappa")
    }
    metrics_payload = {
        "method": "pasf_stage_balanced_persistent_nuisance_v2",
        "checkpoint": str(checkpoint),
        "artifact": str(artifact_path),
        "target_manifest": str(target_manifest),
        "target_inference_uses_labels": False,
        "labels_attached_after_all_target_forwards": True,
        "classifier_parameters_updated": 0,
        "normalization_state_updated": False,
        "aggregation": aggregation,
        "records": int(len(selected_indices)),
        "subjects": int(raw_predictions["subject_id"].nunique()),
        "source_only": raw_metrics.to_dict(),
        "corrected": corrected_metrics.to_dict(),
        "delta": deltas,
        "config": {
            key: json_safe(value)
            for key, value in vars(args).items()
        },
    }
    raw_predictions.to_csv(output_dir / "source_only_predictions.csv", index=False)
    corrected_predictions.to_csv(output_dir / "corrected_predictions.csv", index=False)
    merge_subject_metrics(
        raw_predictions, corrected_predictions, num_classes=num_classes
    ).to_csv(output_dir / "metrics_by_subject.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(output_dir / "recording_diagnostics.csv", index=False)
    pd.DataFrame(nuisance_rows).to_csv(output_dir / "nuisance_curves.csv", index=False)
    with (output_dir / "metrics_overall.json").open("w", encoding="utf-8") as handle:
        json.dump(metrics_payload, handle, ensure_ascii=False, indent=2)
    with (output_dir / "effective_paths.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "checkpoint": str(checkpoint),
                "artifact": str(artifact_path),
                "source_manifests": [str(path) for path in source_manifests],
                "target_manifest": str(target_manifest),
                "output_dir": str(output_dir),
            },
            handle,
            ensure_ascii=False,
            indent=2,
        )
    print(json.dumps(metrics_payload, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
