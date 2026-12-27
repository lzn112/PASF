from __future__ import annotations

"""Materialize full-recording PASF curves with shared-energy adaptive strength."""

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

from run_pasf_shared_energy_strength_downstream import (  # noqa: E402
    estimate_shared_energy_curve,
)
from run_pasf_strength_grid_target import (  # noqa: E402
    probability_frame,
    selected_indices,
)
from run_stage_conditioned_spectral_pilot import (  # noqa: E402
    clear_record_cache,
    normalized_record_signal,
    predict_record_probabilities,
)
from tentsleep.metrics import compute_metrics_from_predictions  # noqa: E402
from tentsleep.mechanism_analysis import smooth_projection_matrix  # noqa: E402
from tentsleep.mechanism_analysis import smooth_affine_projection  # noqa: E402
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    StageConditionedSpectralArtifact,
    apply_log_psd_correction,
    compute_log_psd,
    log_power_to_db,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    probability_source = parser.add_mutually_exclusive_group(required=True)
    probability_source.add_argument("--candidate-cache", type=Path)
    probability_source.add_argument(
        "--source-predictions",
        type=Path,
        help=(
            "Frozen source-only prediction CSV produced by the matching checkpoint. "
            "This avoids rebuilding a strength-grid cache for multi-seed evaluation."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--coefficient-prior-weight", type=float, default=0.0)
    parser.add_argument("--welch-nperseg", type=int, default=512)
    parser.add_argument("--max-target-records", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _record_key(record: Any) -> tuple[str, str]:
    return str(record.subject_id), str(record.recording_id)


def _load_candidate_cache(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as payload:
        strengths = np.asarray(payload["strengths"], dtype=np.float64)
        zero = np.flatnonzero(np.isclose(strengths, 0.0))
        if zero.size != 1:
            raise RuntimeError(f"expected exactly one strength=0 candidate in {path}")
        iterations = np.asarray(payload["iterations"], dtype=np.int64)
        iteration_zero = np.flatnonzero(iterations == 0)
        if iteration_zero.size:
            iteration_index = int(iteration_zero[0])
        else:
            iteration_index = 0
        probabilities = np.asarray(
            payload["probabilities"][int(zero[0]), iteration_index], dtype=np.float32
        )
        return {
            "strengths": strengths,
            "iterations": iterations,
            "zero_strength_index": int(zero[0]),
            "iteration_index": int(iteration_index),
            "probabilities": probabilities,
            "labels": np.asarray(payload["labels"], dtype=np.int64),
            "record_offsets": np.asarray(payload["record_offsets"], dtype=np.int64),
            "subject_ids": np.asarray(payload["subject_ids"], dtype=str),
            "recording_ids": np.asarray(payload["recording_ids"], dtype=str),
        }


def _load_source_predictions(path: Path) -> dict[str, Any]:
    frame = pd.read_csv(path)
    probability_columns = ["prob_W", "prob_N1", "prob_N2", "prob_N3", "prob_REM"]
    required = {
        "subject_id",
        "recording_id",
        "epoch_idx",
        "y_true",
        *probability_columns,
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"source prediction CSV is missing columns: {missing}")
    if frame.empty:
        raise ValueError("source prediction CSV is empty")

    subject_values = frame["subject_id"].astype(str).to_numpy()
    recording_values = frame["recording_id"].astype(str).to_numpy()
    keys = list(zip(subject_values.tolist(), recording_values.tolist()))
    starts = [0]
    for index in range(1, len(keys)):
        if keys[index] != keys[index - 1]:
            starts.append(index)
    starts.append(len(keys))

    block_keys = [keys[start] for start in starts[:-1]]
    if len(block_keys) != len(set(block_keys)):
        raise ValueError("source prediction CSV contains non-contiguous recording blocks")
    for start, stop in zip(starts[:-1], starts[1:]):
        epoch_indices = frame["epoch_idx"].iloc[start:stop].to_numpy(dtype=np.int64)
        if not np.array_equal(epoch_indices, np.arange(stop - start, dtype=np.int64)):
            raise ValueError(f"non-contiguous epoch_idx values for recording {keys[start]}")

    probabilities = frame[probability_columns].to_numpy(dtype=np.float32)
    labels = frame["y_true"].to_numpy(dtype=np.int64)
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
        raise ValueError("source prediction probabilities must be finite and non-negative")
    if not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("source prediction probabilities must sum to one")
    if "y_pred" in frame.columns:
        predictions = frame["y_pred"].to_numpy(dtype=np.int64)
        if not np.array_equal(predictions, probabilities.argmax(axis=1)):
            raise ValueError("source prediction y_pred differs from probability argmax")

    return {
        "strengths": np.asarray([0.0], dtype=np.float64),
        "iterations": np.asarray([0], dtype=np.int64),
        "zero_strength_index": 0,
        "iteration_index": 0,
        "probabilities": probabilities,
        "labels": labels,
        "record_offsets": np.asarray(starts, dtype=np.int64),
        "subject_ids": np.asarray([key[0] for key in block_keys], dtype=str),
        "recording_ids": np.asarray([key[1] for key in block_keys], dtype=str),
    }


def _validate_candidate_alignment(
    *,
    dataset_keys: list[tuple[str, str]],
    cache_subject_ids: np.ndarray,
    cache_recording_ids: np.ndarray,
    offsets: np.ndarray,
    probabilities: np.ndarray,
    labels: np.ndarray,
) -> None:
    cache_keys = list(zip(cache_subject_ids.tolist(), cache_recording_ids.tolist()))
    if dataset_keys != cache_keys:
        raise RuntimeError("Dataset recording order differs from the candidate cache")
    if offsets.shape != (len(dataset_keys) + 1,):
        raise RuntimeError("Candidate record_offsets shape does not match recordings")
    if int(offsets[-1]) != probabilities.shape[0] or labels.shape[0] != probabilities.shape[0]:
        raise RuntimeError("Candidate offsets do not cover probabilities/labels")


def main() -> None:
    args = build_parser().parse_args()
    checkpoint = resolve_path(args.checkpoint)
    artifact_path = resolve_path(args.artifact)
    target_manifest = resolve_path(args.target_manifest)
    candidate_path = (
        resolve_path(args.candidate_cache) if args.candidate_cache is not None else None
    )
    source_predictions_path = (
        resolve_path(args.source_predictions)
        if args.source_predictions is not None
        else None
    )
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = pick_device(args.device)
    model, checkpoint_payload = restore_lodo_model(checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()

    artifact = StageConditionedSpectralArtifact.load(artifact_path)
    dataset = build_checkpoint_dataset(checkpoint_payload, target_manifest, split="test")
    selected_record_indices = selected_indices(
        len(dataset.records), args.max_target_records, args.seed + 1
    )
    selected_records = [dataset.records[int(record_idx)] for record_idx in selected_record_indices]
    if len(selected_records) != len(dataset.records):
        raise ValueError("shared-energy full LODO materialization expects all records")

    cache = (
        _load_candidate_cache(candidate_path)
        if candidate_path is not None
        else _load_source_predictions(source_predictions_path)
    )
    dataset_keys = [_record_key(record) for record in selected_records]
    _validate_candidate_alignment(
        dataset_keys=dataset_keys,
        cache_subject_ids=cache["subject_ids"],
        cache_recording_ids=cache["recording_ids"],
        offsets=cache["record_offsets"],
        probabilities=cache["probabilities"],
        labels=cache["labels"],
    )

    data_cfg = checkpoint_payload["data"]
    sampling_rate = float(data_cfg.get("sampling_rate", 100.0))
    n_periods = int(data_cfg.get("n_periods", 1))
    sequence_stride = int(
        data_cfg.get("test_sequence_stride")
        or data_cfg.get("sequence_stride")
        or n_periods
    )
    num_classes = int(data_cfg.get("num_classes", checkpoint_payload["model"]["num_classes"]))
    aggregation = str(checkpoint_payload.get("eval", {}).get("aggregation", "subject_mean"))
    projection_offset: np.ndarray | None = None
    if args.coefficient_prior_weight > 0.0:
        projection, projection_offset = smooth_affine_projection(
            artifact.smooth_basis,
            ridge=args.ridge,
            smoothness=args.smoothness,
            coefficient_prior_mean=artifact.coefficient_mean,
            coefficient_prior_std=artifact.coefficient_std,
            coefficient_prior_weight=args.coefficient_prior_weight,
        )
    else:
        projection = smooth_projection_matrix(
            artifact.smooth_basis, ridge=args.ridge, smoothness=args.smoothness
        )

    curve_rows: list[dict[str, Any]] = []
    diagnostic_rows: list[dict[str, Any]] = []
    corrected_probability_parts: list[np.ndarray] = []
    for position, record_idx in enumerate(
        tqdm(selected_record_indices, desc="materialize shared-energy PASF")
    ):
        record_idx = int(record_idx)
        record = dataset.records[record_idx]
        key = _record_key(record)
        start, stop = cache["record_offsets"][position : position + 2]
        raw_probabilities = np.asarray(cache["probabilities"][start:stop], dtype=np.float64)
        signal, _ = normalized_record_signal(dataset, record_idx, load_labels=False)
        _, log_psd = compute_log_psd(
            signal,
            sampling_rate=sampling_rate,
            nperseg=args.welch_nperseg,
            frequency_hz=artifact.frequency_hz,
        )
        estimate = estimate_shared_energy_curve(
            log_psd,
            raw_probabilities,
            artifact.stage_log_psd,
            projection,
            projection_offset=projection_offset,
            max_correction_db=args.max_correction_db,
        )
        nuisance_curve = np.asarray(estimate["curve"], dtype=np.float64)
        strength = float(estimate["strength"])
        corrected_signal = apply_log_psd_correction(
            signal,
            sampling_rate=sampling_rate,
            frequency_hz=artifact.frequency_hz,
            nuisance_log_power=nuisance_curve,
            strength=strength,
        )
        corrected_probabilities = predict_record_probabilities(
            model,
            corrected_signal,
            device,
            n_periods=n_periods,
            sequence_stride=sequence_stride,
            batch_size=args.batch_size,
            num_classes=num_classes,
        )
        if corrected_probabilities.shape != raw_probabilities.shape:
            raise RuntimeError(
                f"corrected probability shape mismatch for {key}: "
                f"{corrected_probabilities.shape} != {raw_probabilities.shape}"
            )
        corrected_probability_parts.append(corrected_probabilities.astype(np.float32))

        nuisance_db = np.asarray(log_power_to_db(nuisance_curve), dtype=np.float64)
        applied_db = strength * nuisance_db
        for frequency, raw_db, used_db in zip(
            artifact.frequency_hz, nuisance_db, applied_db
        ):
            curve_rows.append(
                {
                    "subject_id": key[0],
                    "recording_id": key[1],
                    "frequency_hz": float(frequency),
                    "nuisance_log_power_db": float(raw_db),
                    "applied_log_power_db": float(used_db),
                }
            )
        pseudo_mass = np.asarray(estimate["pseudo_stage_mass"], dtype=np.float64)
        total_mass = float(np.sum(pseudo_mass))
        diagnostic = {
            "record_idx": int(record_idx),
            "selected_position": int(position),
            "subject_id": key[0],
            "recording_id": key[1],
            "selected_strength": strength,
            "e_shared": float(estimate["e_shared"]),
            "e_stage": float(estimate["e_stage"]),
            "stage_to_shared_ratio": float(estimate["stage_to_shared_ratio"]),
            "clipped_fraction": float(estimate["clipped_fraction"]),
            "applied_curve_rms_db": float(np.sqrt(np.mean(np.square(applied_db)))),
            "max_abs_applied_db": float(np.max(np.abs(applied_db))),
            "inference_mode": "shared_energy_soft_pseudostage",
            "valid_stage_count": int(len(pseudo_mass)),
            "fallback_reason": None,
        }
        for stage_index, stage_name in enumerate(("W", "N1", "N2", "N3", "REM")):
            diagnostic[f"pseudo_mass_{stage_name}"] = float(pseudo_mass[stage_index])
            diagnostic[f"pseudo_frac_{stage_name}"] = float(
                pseudo_mass[stage_index] / max(total_mass, 1e-12)
            )
        diagnostic_rows.append(diagnostic)
        clear_record_cache(dataset, record_idx)

    labels = np.asarray(cache["labels"], dtype=np.int64)
    raw_probabilities_all = np.asarray(cache["probabilities"], dtype=np.float32)
    corrected_probabilities_all = np.concatenate(corrected_probability_parts, axis=0)
    if corrected_probabilities_all.shape != raw_probabilities_all.shape:
        raise RuntimeError("concatenated corrected probabilities have wrong shape")

    total_epochs = int(labels.size)
    epoch_subject_ids = np.empty(total_epochs, dtype=object)
    epoch_recording_ids = np.empty(total_epochs, dtype=object)
    epoch_indices = np.empty(total_epochs, dtype=np.int64)
    for record_idx, key in enumerate(dataset_keys):
        start, stop = cache["record_offsets"][record_idx : record_idx + 2]
        epoch_subject_ids[start:stop] = key[0]
        epoch_recording_ids[start:stop] = key[1]
        epoch_indices[start:stop] = np.arange(stop - start, dtype=np.int64)

    raw_frame = probability_frame(
        raw_probabilities_all,
        labels=labels,
        subject_ids=epoch_subject_ids,
        recording_ids=epoch_recording_ids,
        epoch_indices=epoch_indices,
    )
    corrected_frame = probability_frame(
        corrected_probabilities_all,
        labels=labels,
        subject_ids=epoch_subject_ids,
        recording_ids=epoch_recording_ids,
        epoch_indices=epoch_indices,
    )
    raw_metrics = compute_metrics_from_predictions(
        raw_frame, num_classes=num_classes, aggregation=aggregation
    )
    corrected_metrics = compute_metrics_from_predictions(
        corrected_frame, num_classes=num_classes, aggregation=aggregation
    )

    pd.DataFrame.from_records(curve_rows).to_csv(output_dir / "nuisance_curves.csv", index=False)
    pd.DataFrame.from_records(diagnostic_rows).to_csv(
        output_dir / "recording_diagnostics.csv", index=False
    )
    raw_frame.to_csv(output_dir / "source_only_predictions.csv", index=False)
    corrected_frame.to_csv(output_dir / "corrected_predictions.csv", index=False)

    summary = {
        "method": "pasf_shared_energy_adaptive_strength_v1",
        "seed": int(args.seed),
        "checkpoint": str(checkpoint),
        "artifact": str(artifact_path),
        "candidate_cache": str(candidate_path) if candidate_path is not None else None,
        "source_predictions": (
            str(source_predictions_path) if source_predictions_path is not None else None
        ),
        "target_manifest": str(target_manifest),
        "target_inference_uses_labels": False,
        "selector": {
            "selection_mode": "recording_adaptive_shared_energy",
            "strength_rule": "E_shared / (E_shared + E_stage + eps)",
            "stage_residual_aggregation": "soft_pseudostage_weighted_frequency_median",
        },
        "candidate_prediction_audit": None,
        "official_predictions_source": "materialization_rerun",
        "physiology_probability_source": (
            "frozen_candidate_cache"
            if candidate_path is not None
            else "frozen_source_predictions_csv"
        ),
        "pasf_physiology_weight": "shared_energy_soft_pseudostage",
        "stage_residuals_smoothed_before_energy": True,
        "max_correction_db": float(args.max_correction_db),
        "ridge": float(args.ridge),
        "smoothness": float(args.smoothness),
        "source_prior": bool(args.coefficient_prior_weight > 0.0),
        "coefficient_prior_weight": float(args.coefficient_prior_weight),
        "candidate_strengths": None,
        "source_only": raw_metrics.to_dict(),
        "corrected": corrected_metrics.to_dict(),
        "records": len(selected_records),
        "subjects": int(len(set(epoch_subject_ids))),
        "aggregation": aggregation,
    }
    (output_dir / "metrics_overall.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
