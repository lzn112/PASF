from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tentsleep.adaptation import SHOTAdapter, SHOTConfig
from tentsleep.metrics import (
    compute_metrics_from_predictions,
    compute_subject_metrics_from_predictions,
    stage_labels_for_num_classes,
)
from tentsleep.train import pick_device
from tentsleep.tta_pipeline import (
    build_checkpoint_dataset,
    resolve_checkpoint_data_path,
    restore_lodo_model,
    set_tta_seed,
    validate_prediction_temporal_order,
)


class LabelFreeDatasetView(Dataset):
    """Expose target signals and metadata without reading NPZ target labels."""

    def __init__(self, dataset) -> None:
        self.dataset = dataset
        self.index = dataset.index
        self.records = dataset.records

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, item: int) -> dict[str, Any]:
        return self.dataset.get_unlabeled_item(item)


def iter_subject_loaders(dataset, *, batch_size: int, num_workers: int):
    grouped: dict[str, list[int]] = {}
    for item_idx, (record_idx, _start_idx) in enumerate(dataset.index):
        subject_id = str(dataset.records[record_idx].subject_id)
        grouped.setdefault(subject_id, []).append(item_idx)
    for subject_id, indices in grouped.items():
        yield subject_id, DataLoader(
            Subset(dataset, indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )


def prediction_rows(
    logits: torch.Tensor,
    batch: dict[str, Any],
    *,
    num_classes: int,
) -> pd.DataFrame:
    probabilities = logits.float().softmax(dim=-1).detach().cpu().numpy()
    predictions = probabilities.argmax(axis=-1)
    valid_mask = batch["valid_mask"].detach().cpu().numpy().astype(bool)
    epoch_indices = batch["epoch_idx"].detach().cpu().numpy()
    labels = stage_labels_for_num_classes(num_classes)
    rows: list[dict[str, Any]] = []
    for batch_idx, subject_id in enumerate(batch["subject_id"]):
        for period_idx in range(probabilities.shape[1]):
            if not valid_mask[batch_idx, period_idx]:
                continue
            row: dict[str, Any] = {
                "subject_id": str(subject_id),
                "recording_id": str(batch["recording_id"][batch_idx]),
                "epoch_idx": int(epoch_indices[batch_idx, period_idx]),
                "y_pred": int(predictions[batch_idx, period_idx]),
            }
            for class_idx, label in enumerate(labels):
                row[f"prob_{label}"] = float(probabilities[batch_idx, period_idx, class_idx])
            rows.append(row)
    return pd.DataFrame.from_records(rows)


@torch.no_grad()
def predict_loader(model, loader, device: torch.device, *, num_classes: int) -> pd.DataFrame:
    model.eval()
    frames: list[pd.DataFrame] = []
    for batch in loader:
        logits = model(batch["x"].to(device, non_blocking=True))
        frames.append(prediction_rows(logits, batch, num_classes=num_classes))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def attach_labels(
    predictions: pd.DataFrame,
    dataset,
    *,
    batch_size: int,
    num_workers: int,
    included_subjects: set[str],
) -> pd.DataFrame:
    """Attach target labels only after every selected subject has adapted."""

    rows: list[dict[str, Any]] = []
    for subject_id, loader in iter_subject_loaders(
        dataset, batch_size=batch_size, num_workers=num_workers
    ):
        if subject_id not in included_subjects:
            continue
        for batch in loader:
            y_true = batch["y"].detach().cpu().numpy()
            valid_mask = batch["valid_mask"].detach().cpu().numpy().astype(bool)
            epoch_indices = batch["epoch_idx"].detach().cpu().numpy()
            for batch_idx, row_subject_id in enumerate(batch["subject_id"]):
                for period_idx in range(y_true.shape[1]):
                    if valid_mask[batch_idx, period_idx]:
                        rows.append(
                            {
                                "subject_id": str(row_subject_id),
                                "recording_id": str(batch["recording_id"][batch_idx]),
                                "epoch_idx": int(epoch_indices[batch_idx, period_idx]),
                                "y_true": int(y_true[batch_idx, period_idx]),
                            }
                        )
    label_frame = pd.DataFrame.from_records(rows)
    keys = ["subject_id", "recording_id", "epoch_idx"]
    merged = predictions.merge(label_frame, on=keys, how="left", sort=False, validate="one_to_one")
    if merged["y_true"].isna().any():
        raise RuntimeError("Could not attach every target label after SHOT adaptation")
    merged["y_true"] = merged["y_true"].astype(np.int64)
    probability_columns = [column for column in merged.columns if column.startswith("prob_")]
    return merged[keys + ["y_true", "y_pred"] + probability_columns]


def build_subject_comparison(
    source_predictions: pd.DataFrame,
    shot_predictions: pd.DataFrame,
    *,
    num_classes: int,
) -> pd.DataFrame:
    source = compute_subject_metrics_from_predictions(source_predictions, num_classes=num_classes)
    shot = compute_subject_metrics_from_predictions(shot_predictions, num_classes=num_classes)
    comparison = source.merge(
        shot,
        on="subject_id",
        suffixes=("_source_only", "_shot"),
        validate="one_to_one",
    )
    for metric in ("accuracy", "macro_f1", "balanced_accuracy", "cohen_kappa"):
        comparison[f"{metric}_delta"] = (
            comparison[f"{metric}_shot"] - comparison[f"{metric}_source_only"]
        )
    return comparison


def changed_prediction_summary(
    source_predictions: pd.DataFrame,
    shot_predictions: pd.DataFrame,
) -> dict[str, int | float]:
    keys = ["subject_id", "recording_id", "epoch_idx"]
    paired = source_predictions[keys + ["y_pred"]].merge(
        shot_predictions[keys + ["y_pred"]],
        on=keys,
        suffixes=("_source_only", "_shot"),
        validate="one_to_one",
    )
    changed = int((paired["y_pred_source_only"] != paired["y_pred_shot"]).sum())
    return {
        "changed_epochs": changed,
        "total_epochs": int(len(paired)),
        "changed_fraction": float(changed / max(1, len(paired))),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run conservative individual offline source-free adaptation."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Optional evaluation manifest override, used for source-validation tuning.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Subject loader batch size; defaults to the checkpoint training batch size.",
    )
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--adapt-epochs", type=int, default=5)
    parser.add_argument("--feature-learning-rate", type=float, default=1e-5)
    parser.add_argument("--bottleneck-learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--pseudo-label-weight", type=float, default=1.0)
    parser.add_argument(
        "--pseudo-label-mode", choices=("cluster", "teacher"), default="teacher"
    )
    parser.add_argument("--pseudo-confidence-threshold", type=float, default=0.8)
    parser.add_argument(
        "--information-max-weight",
        type=float,
        default=0.05,
        help="Conditional-entropy weight; kept small for individual adaptation.",
    )
    parser.add_argument(
        "--marginal-entropy-weight",
        type=float,
        default=0.0,
        help="Diversity weight. Zero avoids forcing each night toward uniform stage prevalence.",
    )
    parser.add_argument("--source-consistency-weight", type=float, default=1.0)
    parser.add_argument("--cluster-rounds", type=int, default=2)
    parser.add_argument("--scheduler-gamma", type=float, default=10.0)
    parser.add_argument("--scheduler-power", type=float, default=0.75)
    parser.add_argument("--gradient-clip-norm", type=float, default=5.0)
    parser.add_argument("--sequence-consistency-weight", type=float, default=0.0)
    parser.add_argument(
        "--stable-model-mode",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze BN running statistics and dropout while retaining gradients.",
    )
    parser.add_argument(
        "--sequence-consistency-metric",
        choices=("transition",),
        default="transition",
    )
    parser.add_argument("--aggregation", choices=("pooled", "subject_mean"), default="subject_mean")
    parser.add_argument("--max-subjects", type=int, default=None, help="Optional pilot limit.")
    parser.add_argument(
        "--subject-sample-seed",
        type=int,
        default=42,
        help="Seed for deterministic subject subsampling when --max-subjects is set.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError("batch-size must be >= 1")
    if args.num_workers < 0:
        raise ValueError("num-workers must be >= 0")
    if args.max_subjects is not None and args.max_subjects < 1:
        raise ValueError("max-subjects must be >= 1")

    checkpoint = args.checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    set_tta_seed(args.seed)
    source_model, payload = restore_lodo_model(checkpoint, device)
    model_name = str(payload.get("model", {}).get("name", "")).lower()
    model_norm = str(payload.get("model", {}).get("norm", "batchnorm")).lower()
    if model_name not in {
        "usleep_standard",
        "usleep_official",
        "usleep",
        "sleepband_official_1eeg",
    }:
        raise TypeError(
            "SHOT requires a USleepStandard or OfficialSleepBand1EEG checkpoint, "
            f"got {model_name!r}"
        )
    if model_norm not in {"batchnorm", "bn"}:
        raise ValueError(f"SHOT pilot is restricted to BatchNorm checkpoints, got norm={model_norm!r}")

    batch_size = int(args.batch_size or payload["train"]["batch_size"])
    target_manifest = resolve_checkpoint_data_path(
        args.manifest if args.manifest is not None else payload["data"]["target_test_manifest"]
    )
    dataset = build_checkpoint_dataset(payload, target_manifest, split="test")
    inference_dataset = LabelFreeDatasetView(dataset)
    num_classes = int(payload["model"]["num_classes"])
    config = SHOTConfig(
        feature_learning_rate=args.feature_learning_rate,
        bottleneck_learning_rate=args.bottleneck_learning_rate,
        weight_decay=args.weight_decay,
        momentum=args.momentum,
        adapt_epochs=args.adapt_epochs,
        pseudo_label_weight=args.pseudo_label_weight,
        pseudo_label_mode=args.pseudo_label_mode,
        pseudo_confidence_threshold=args.pseudo_confidence_threshold,
        information_max_weight=args.information_max_weight,
        marginal_entropy_weight=args.marginal_entropy_weight,
        source_consistency_weight=args.source_consistency_weight,
        cluster_rounds=args.cluster_rounds,
        scheduler_gamma=args.scheduler_gamma,
        scheduler_power=args.scheduler_power,
        gradient_clip_norm=args.gradient_clip_norm,
        sequence_consistency_weight=args.sequence_consistency_weight,
        sequence_consistency_metric=args.sequence_consistency_metric,
        stable_model_mode=args.stable_model_mode,
        seed=args.seed,
    )
    config.validate()

    subject_loaders = list(
        iter_subject_loaders(
            inference_dataset,
            batch_size=batch_size,
            num_workers=args.num_workers,
        )
    )
    if args.max_subjects is not None and args.max_subjects < len(subject_loaders):
        generator = np.random.default_rng(args.subject_sample_seed)
        selected_indices = sorted(
            generator.choice(len(subject_loaders), size=args.max_subjects, replace=False).tolist()
        )
        subject_loaders = [subject_loaders[index] for index in selected_indices]
    included_subjects = {subject_id for subject_id, _loader in subject_loaders}

    print(
        f"device={device} target={payload['data'].get('target_dataset')} "
        f"subjects={len(subject_loaders)} checkpoint={checkpoint}"
    )
    source_frames: list[pd.DataFrame] = []
    shot_frames: list[pd.DataFrame] = []
    trace_rows: list[dict[str, Any]] = []
    trainable_parameters = None
    frozen_classifier_parameters = None
    for subject_id, loader in tqdm(subject_loaders, desc="SHOT subjects"):
        source_frames.append(predict_loader(source_model, loader, device, num_classes=num_classes))
        adapter = SHOTAdapter(
            source_model,
            num_classes=num_classes,
            device=device,
            config=config,
        )
        try:
            trainable_parameters = adapter.trainable_parameters
            frozen_classifier_parameters = adapter.frozen_classifier_parameters
            history = adapter.adapt(loader)
            subject_frames: list[pd.DataFrame] = []
            for batch in loader:
                logits = adapter.predict(batch["x"])
                subject_frames.append(prediction_rows(logits, batch, num_classes=num_classes))
            shot_frames.append(pd.concat(subject_frames, ignore_index=True))
            for stats in history:
                trace_rows.append({"subject_id": str(subject_id), **stats.to_dict()})
        finally:
            adapter.close()
            del adapter

    source_unlabeled = pd.concat(source_frames, ignore_index=True)
    shot_unlabeled = pd.concat(shot_frames, ignore_index=True)
    # This is the first point at which the target label key is accessed.
    source_predictions = attach_labels(
        source_unlabeled,
        dataset,
        batch_size=batch_size,
        num_workers=args.num_workers,
        included_subjects=included_subjects,
    )
    shot_predictions = attach_labels(
        shot_unlabeled,
        dataset,
        batch_size=batch_size,
        num_workers=args.num_workers,
        included_subjects=included_subjects,
    )

    source_metrics = compute_metrics_from_predictions(
        source_predictions, num_classes=num_classes, aggregation=args.aggregation
    )
    shot_metrics = compute_metrics_from_predictions(
        shot_predictions, num_classes=num_classes, aggregation=args.aggregation
    )
    comparison = build_subject_comparison(
        source_predictions, shot_predictions, num_classes=num_classes
    )
    trace = pd.DataFrame.from_records(trace_rows)
    temporal_validation = {
        "source_only": validate_prediction_temporal_order(source_predictions),
        "shot": validate_prediction_temporal_order(shot_predictions),
    }
    deltas = {
        metric: float(getattr(shot_metrics, metric) - getattr(source_metrics, metric))
        for metric in ("accuracy", "macro_f1", "balanced_accuracy", "cohen_kappa")
    }
    changed = changed_prediction_summary(source_predictions, shot_predictions)
    payload_out = {
        "method": "shot_individual_sfda",
        "protocol_version": "individual_sfda_v2_safe",
        "screening_result": args.max_subjects is not None,
        "checkpoint": str(checkpoint),
        "target_manifest": str(target_manifest),
        "target_dataset": (
            target_manifest.stem if args.manifest is not None else payload["data"].get("target_dataset")
        ),
        "is_source_validation_tuning": args.manifest is not None,
        "uses_source_data_for_adaptation": False,
        "uses_target_labels_for_adaptation": False,
        "adaptation_scope": "subject_reset_offline_transductive",
        "subjects": int(len(subject_loaders)),
        "subject_ids": sorted(included_subjects),
        "subject_sample_seed": args.subject_sample_seed if args.max_subjects is not None else None,
        "epochs": int(len(source_predictions)),
        "aggregation": args.aggregation,
        "config": asdict(config),
        "batch_size": batch_size,
        "trainable_parameters": trainable_parameters,
        "frozen_classifier_parameters": frozen_classifier_parameters,
        "frozen_classifier_unchanged": True,
        "source_only": source_metrics.to_dict(),
        "shot": shot_metrics.to_dict(),
        "delta": deltas,
        "per_stage_f1_delta": {
            stage: float(shot_metrics.per_stage_f1[stage] - source_metrics.per_stage_f1[stage])
            for stage in shot_metrics.per_stage_f1
        },
        "subject_direction": {
            "improved": int((comparison["macro_f1_delta"] > 0).sum()),
            "worsened": int((comparison["macro_f1_delta"] < 0).sum()),
            "unchanged": int((comparison["macro_f1_delta"] == 0).sum()),
        },
        "prediction_changes": changed,
        "temporal_order_validation": temporal_validation,
    }

    source_predictions.to_csv(output_dir / "source_only_predictions.csv", index=False)
    shot_predictions.to_csv(output_dir / "shot_predictions.csv", index=False)
    comparison.to_csv(output_dir / "metrics_by_subject.csv", index=False)
    trace.to_csv(output_dir / "adaptation_trace.csv", index=False)
    (output_dir / "metrics_overall.json").write_text(
        json.dumps(payload_out, indent=2), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "source_only": source_metrics.to_dict(),
                "shot": shot_metrics.to_dict(),
                "delta": deltas,
                "subject_direction": payload_out["subject_direction"],
                "prediction_changes": changed,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
