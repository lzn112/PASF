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
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
for candidate in (SRC_ROOT, SCRIPTS_ROOT):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from run_shot import (  # noqa: E402
    LabelFreeDatasetView,
    attach_labels,
    build_subject_comparison,
    changed_prediction_summary,
    iter_subject_loaders,
    predict_loader,
    prediction_rows,
)
from tentsleep.adaptation import SFUIDAAdapter, SFUIDAConfig  # noqa: E402
from tentsleep.metrics import compute_metrics_from_predictions  # noqa: E402
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import (  # noqa: E402
    build_checkpoint_dataset,
    resolve_checkpoint_data_path,
    restore_lodo_model,
    set_tta_seed,
    validate_prediction_temporal_order,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the two-stage single-channel SF-UIDA reimplementation."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--ssl-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=10)
    parser.add_argument("--ssl-learning-rate", type=float, default=1e-7)
    parser.add_argument("--finetune-learning-rate", type=float, default=1e-7)
    parser.add_argument("--weight-decay", type=float, default=3e-4)
    parser.add_argument("--contrast-temperature", type=float, default=0.1)
    parser.add_argument("--amplitude-jitter", type=float, default=0.1)
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--sequence-confidence-threshold", type=float, default=0.8)
    parser.add_argument("--sequence-confident-fraction", type=float, default=0.75)
    parser.add_argument("--epoch-confidence-threshold", type=float, default=0.9)
    parser.add_argument("--teacher-momentum", type=float, default=0.996)
    parser.add_argument("--gradient-clip-norm", type=float, default=5.0)
    parser.add_argument("--aggregation", choices=("pooled", "subject_mean"), default="subject_mean")
    parser.add_argument("--max-subjects", type=int, default=None)
    parser.add_argument("--subject-sample-seed", type=int, default=42)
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
    if model_name != "sleepband_official_1eeg":
        raise TypeError(
            "The fair single-channel SF-UIDA port requires the CNN+Transformer "
            f"sleepband_official_1eeg checkpoint, got {model_name!r}"
        )

    batch_size = int(args.batch_size or payload["train"]["batch_size"])
    target_manifest = resolve_checkpoint_data_path(
        args.manifest if args.manifest is not None else payload["data"]["target_test_manifest"]
    )
    dataset = build_checkpoint_dataset(payload, target_manifest, split="test")
    inference_dataset = LabelFreeDatasetView(dataset)
    num_classes = int(payload["model"]["num_classes"])
    config = SFUIDAConfig(
        ssl_epochs=args.ssl_epochs,
        finetune_epochs=args.finetune_epochs,
        ssl_learning_rate=args.ssl_learning_rate,
        finetune_learning_rate=args.finetune_learning_rate,
        weight_decay=args.weight_decay,
        contrast_temperature=args.contrast_temperature,
        amplitude_jitter=args.amplitude_jitter,
        noise_std=args.noise_std,
        sequence_confidence_threshold=args.sequence_confidence_threshold,
        sequence_confident_fraction=args.sequence_confident_fraction,
        epoch_confidence_threshold=args.epoch_confidence_threshold,
        teacher_momentum=args.teacher_momentum,
        gradient_clip_norm=args.gradient_clip_norm,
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
        indices = sorted(
            generator.choice(len(subject_loaders), size=args.max_subjects, replace=False).tolist()
        )
        subject_loaders = [subject_loaders[index] for index in indices]
    included_subjects = {subject_id for subject_id, _loader in subject_loaders}

    print(
        f"device={device} target={payload['data'].get('target_dataset')} "
        f"subjects={len(subject_loaders)} checkpoint={checkpoint}"
    )
    source_frames: list[pd.DataFrame] = []
    adapted_frames: list[pd.DataFrame] = []
    trace_rows: list[dict[str, Any]] = []
    for subject_id, loader in tqdm(subject_loaders, desc="SF-UIDA subjects"):
        source_frames.append(predict_loader(source_model, loader, device, num_classes=num_classes))
        adapter = SFUIDAAdapter(
            source_model,
            num_classes=num_classes,
            device=device,
            config=config,
        )
        try:
            history = adapter.adapt(loader)
            subject_frames: list[pd.DataFrame] = []
            for batch in loader:
                logits = adapter.predict(batch["x"], batch["valid_mask"])
                subject_frames.append(prediction_rows(logits, batch, num_classes=num_classes))
            adapted_frames.append(pd.concat(subject_frames, ignore_index=True))
            for stats in history:
                trace_rows.append({"subject_id": str(subject_id), **stats.to_dict()})
        finally:
            adapter.close()
            del adapter

    source_unlabeled = pd.concat(source_frames, ignore_index=True)
    adapted_unlabeled = pd.concat(adapted_frames, ignore_index=True)
    # Target labels are accessed for the first time only after adaptation of all
    # selected subjects has completed.
    source_predictions = attach_labels(
        source_unlabeled,
        dataset,
        batch_size=batch_size,
        num_workers=args.num_workers,
        included_subjects=included_subjects,
    )
    adapted_predictions = attach_labels(
        adapted_unlabeled,
        dataset,
        batch_size=batch_size,
        num_workers=args.num_workers,
        included_subjects=included_subjects,
    )
    source_metrics = compute_metrics_from_predictions(
        source_predictions, num_classes=num_classes, aggregation=args.aggregation
    )
    adapted_metrics = compute_metrics_from_predictions(
        adapted_predictions, num_classes=num_classes, aggregation=args.aggregation
    )
    comparison = build_subject_comparison(
        source_predictions, adapted_predictions, num_classes=num_classes
    )
    comparison.columns = [column.replace("_shot", "_sf_uida") for column in comparison.columns]
    deltas = {
        metric: float(getattr(adapted_metrics, metric) - getattr(source_metrics, metric))
        for metric in ("accuracy", "macro_f1", "balanced_accuracy", "cohen_kappa")
    }
    changed = changed_prediction_summary(source_predictions, adapted_predictions)
    temporal_validation = {
        "source_only": validate_prediction_temporal_order(source_predictions),
        "sf_uida": validate_prediction_temporal_order(adapted_predictions),
    }
    payload_out = {
        "method": "sf_uida_single_channel_reimplementation",
        "protocol_version": "sf_uida_sc_v1",
        "implementation_status": "mechanism_consistent_port_not_strict_official_multimodal",
        "official_reference": "Zhou et al., AAAI 2025, doi:10.1609/aaai.v39i13.33592",
        "official_mechanisms_retained": [
            "individual_subject_domain_reset",
            "source_free_unlabeled_target_adaptation",
            "sequential_cross_view_representation_adaptation",
            "ema_teacher",
            "sequence_confidence_pseudolabel_finetuning",
        ],
        "single_channel_deviation": (
            "weak amplitude/noise views replace the official EEG/EOG channel-reversal views"
        ),
        "screening_result": args.max_subjects is not None,
        "checkpoint": str(checkpoint),
        "target_manifest": str(target_manifest),
        "target_dataset": payload["data"].get("target_dataset"),
        "uses_source_data_for_adaptation": False,
        "uses_target_labels_for_adaptation": False,
        "adaptation_scope": "subject_reset_offline_transductive",
        "subjects": int(len(subject_loaders)),
        "subject_ids": sorted(included_subjects),
        "subject_sample_seed": args.subject_sample_seed if args.max_subjects is not None else None,
        "epochs": int(len(source_predictions)),
        "aggregation": args.aggregation,
        "batch_size": batch_size,
        "config": asdict(config),
        "source_only": source_metrics.to_dict(),
        "sf_uida": adapted_metrics.to_dict(),
        "delta": deltas,
        "prediction_changes": changed,
        "temporal_order_validation": temporal_validation,
    }

    source_predictions.to_csv(output_dir / "source_only_predictions.csv", index=False)
    adapted_predictions.to_csv(output_dir / "sf_uida_predictions.csv", index=False)
    comparison.to_csv(output_dir / "metrics_by_subject.csv", index=False)
    pd.DataFrame.from_records(trace_rows).to_csv(output_dir / "adaptation_trace.csv", index=False)
    (output_dir / "metrics_overall.json").write_text(
        json.dumps(payload_out, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"source_only": source_metrics.to_dict(), "sf_uida": adapted_metrics.to_dict(), "delta": deltas}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
