from __future__ import annotations

"""Evaluate BN Stats, Tent, EATA, and SAR on one LODO target checkpoint."""

import argparse
import gc
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

import pandas as pd
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tentsleep.metrics import compute_metrics_from_predictions  # noqa: E402
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import (  # noqa: E402
    build_checkpoint_dataset,
    build_subject_comparison,
    estimate_fisher_from_checkpoint,
    evaluate_bn_stats_subjectwise,
    evaluate_eata_subjectwise,
    evaluate_sar_subjectwise,
    evaluate_tent_subjectwise,
    restore_lodo_model,
    set_tta_seed,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--source-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-seed", type=int, required=True)
    parser.add_argument("--tta-seed", type=int, default=42)
    parser.add_argument("--tent-learning-rate", type=float, default=1e-3)
    parser.add_argument("--eata-learning-rate", type=float, default=1e-4)
    parser.add_argument("--sar-learning-rate", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--steps-per-batch", type=int, default=1)
    parser.add_argument("--fisher-examples", type=int, default=2048)
    parser.add_argument("--fisher-batch-size", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    return parser


def release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> int:
    args = build_parser().parse_args()
    if min(args.tent_learning_rate, args.eata_learning_rate, args.sar_learning_rate) <= 0.0:
        raise ValueError("all method learning rates must be positive")
    if args.batch_size < 1 or args.steps_per_batch < 1:
        raise ValueError("batch size and steps per batch must be positive")

    checkpoint = args.checkpoint.resolve()
    manifest = args.manifest.resolve()
    source_predictions_path = args.source_predictions.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    set_tta_seed(args.tta_seed)
    device = pick_device(args.device)
    source_model, payload = restore_lodo_model(checkpoint, device)
    saved_seed = int(payload.get("experiment", {}).get("seed", args.model_seed))
    if saved_seed != args.model_seed:
        raise RuntimeError(
            f"checkpoint seed {saved_seed} does not match --model-seed {args.model_seed}"
        )
    dataset = build_checkpoint_dataset(payload, manifest, split="test")
    num_classes = int(payload["model"]["num_classes"])
    aggregation = "subject_mean"

    source_predictions = pd.read_csv(source_predictions_path)
    source_metrics = compute_metrics_from_predictions(
        source_predictions, num_classes=num_classes, aggregation=aggregation
    )
    methods: dict[str, dict[str, Any]] = {"source_only": source_metrics.to_dict()}
    method_info: dict[str, dict[str, Any]] = {}

    def save_method(
        name: str,
        bundle: Any,
        predictions: pd.DataFrame,
        trace: pd.DataFrame,
        info: dict[str, Any],
    ) -> None:
        comparison = build_subject_comparison(
            source_predictions,
            predictions,
            num_classes=num_classes,
            method_name=name,
        )
        comparison.to_csv(output_dir / f"{name}_metrics_by_subject.csv", index=False)
        methods[name] = bundle.to_dict()
        method_info[name] = {
            **info,
            "trace_rows": int(len(trace)),
            "improved_subjects": int((comparison["macro_f1_delta"] > 0).sum()),
            "worsened_subjects": int((comparison["macro_f1_delta"] < 0).sum()),
            "unchanged_subjects": int((comparison["macro_f1_delta"] == 0).sum()),
        }

    bn_bundle, bn_predictions, bn_trace, bn_info = evaluate_bn_stats_subjectwise(
        source_model,
        dataset,
        device,
        num_classes=num_classes,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        aggregation=aggregation,
        desc="BN Stats",
    )
    save_method("bn_stats", bn_bundle, bn_predictions, bn_trace, bn_info)
    del bn_predictions, bn_trace
    release()

    tent_bundle, tent_predictions, tent_trace, tent_info = evaluate_tent_subjectwise(
        source_model,
        dataset,
        device,
        num_classes=num_classes,
        learning_rate=args.tent_learning_rate,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        steps_per_batch=args.steps_per_batch,
        weight_decay=0.0,
        aggregation=aggregation,
        desc="Tent",
        prediction_timing="post_update",
    )
    save_method("tent", tent_bundle, tent_predictions, tent_trace, tent_info)
    del tent_predictions, tent_trace
    release()

    fishers, fisher_info = estimate_fisher_from_checkpoint(
        source_model,
        payload,
        device,
        batch_size=args.fisher_batch_size,
        num_workers=args.num_workers,
        max_examples=args.fisher_examples,
    )
    entropy_margin = 0.4 * math.log(max(2, num_classes))
    eata_bundle, eata_predictions, eata_trace, eata_info = evaluate_eata_subjectwise(
        source_model,
        dataset,
        device,
        num_classes=num_classes,
        learning_rate=args.eata_learning_rate,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        steps_per_batch=args.steps_per_batch,
        weight_decay=0.0,
        aggregation=aggregation,
        desc="EATA",
        fishers=fishers,
        fisher_alpha=50.0,
        entropy_margin=entropy_margin,
        redundancy_margin=0.05,
        probs_momentum=0.9,
        prediction_timing="post_update",
    )
    save_method("eata", eata_bundle, eata_predictions, eata_trace, {**eata_info, **fisher_info})
    del eata_predictions, eata_trace, fishers
    release()

    sar_bundle, sar_predictions, sar_trace, sar_info = evaluate_sar_subjectwise(
        source_model,
        dataset,
        device,
        num_classes=num_classes,
        learning_rate=args.sar_learning_rate,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        steps_per_batch=args.steps_per_batch,
        weight_decay=0.0,
        aggregation=aggregation,
        desc="SAR",
        rho=0.05,
        margin_factor=0.4,
        reset_constant_em=0.2,
        prediction_timing="post_update",
    )
    save_method("sar", sar_bundle, sar_predictions, sar_trace, sar_info)
    del sar_predictions, sar_trace
    release()

    scalar_metrics = ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa")
    deltas = {
        method: {
            metric: float(metrics[metric]) - float(methods["source_only"][metric])
            for metric in scalar_metrics
        }
        for method, metrics in methods.items()
        if method != "source_only"
    }
    result = {
        "experiment": "lodo4_tta_baselines_multiseed",
        "model_seed": int(args.model_seed),
        "tta_seed": int(args.tta_seed),
        "checkpoint": str(checkpoint),
        "manifest": str(manifest),
        "source_predictions": str(source_predictions_path),
        "subjects": int(source_predictions["subject_id"].nunique()),
        "epochs": int(len(source_predictions)),
        "protocol": {
            "adaptation_scope": "subject_reset",
            "prediction_timing": "post_update",
            "aggregation": aggregation,
            "tent_learning_rate": float(args.tent_learning_rate),
            "eata_learning_rate": float(args.eata_learning_rate),
            "sar_learning_rate": float(args.sar_learning_rate),
            "batch_size": int(args.batch_size),
            "steps_per_batch": int(args.steps_per_batch),
            "weight_decay": 0.0,
            "parameter_scope": "bn_affine",
            "bn_stats_mode": "target",
            "eata_fisher_examples": int(args.fisher_examples),
            "eata_fisher_batch_size": int(args.fisher_batch_size),
            "eata_fisher_alpha": 50.0,
            "eata_entropy_margin_factor": 0.4,
            "eata_redundancy_margin": 0.05,
            "sar_rho": 0.05,
            "sar_margin_factor": 0.4,
            "sar_reset_constant_em": 0.2,
        },
        "storage_policy": "metrics_and_subject_comparisons_only",
        **methods,
        "delta_from_source": deltas,
        "method_info": method_info,
    }
    (output_dir / "metrics_overall.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({name: value["macro_f1"] for name, value in methods.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
