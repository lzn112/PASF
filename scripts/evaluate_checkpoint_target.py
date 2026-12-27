from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tentsleep.metrics import compute_subject_metrics_from_predictions  # noqa: E402
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import (  # noqa: E402
    build_checkpoint_dataset,
    evaluate_source_only_reference_order,
    restore_lodo_model,
    set_tta_seed,
)


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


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
        description="Evaluate one existing sleep-staging checkpoint on an arbitrary target manifest."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    parser.add_argument("--target-name", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--aggregation", choices=("subject_mean", "epoch_global"), default="subject_mean")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    checkpoint = resolve_path(args.checkpoint)
    target_manifest = resolve_path(args.target_manifest)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    set_tta_seed(args.seed)

    model, checkpoint_payload = restore_lodo_model(checkpoint, device)
    dataset = build_checkpoint_dataset(checkpoint_payload, target_manifest, split="test")
    num_classes = int(checkpoint_payload["model"]["num_classes"])
    batch_size = int(args.batch_size or checkpoint_payload["train"]["batch_size"])
    metrics, predictions = evaluate_source_only_reference_order(
        model,
        dataset,
        device,
        num_classes=num_classes,
        batch_size=batch_size,
        num_workers=args.num_workers,
        aggregation=args.aggregation,
        desc=f"source-only->{args.target_name}",
    )
    predictions.to_csv(output_dir / "source_only_predictions.csv", index=False)
    subject_metrics = compute_subject_metrics_from_predictions(predictions, num_classes=num_classes)
    subject_metrics.to_csv(output_dir / "metrics_by_subject.csv", index=False)
    metric_dict = metrics.to_dict()
    result = {
        "method": "source_only",
        "checkpoint": str(checkpoint),
        "target_manifest": str(target_manifest),
        "target_name": args.target_name,
        "device": str(device),
        "batch_size": batch_size,
        "aggregation": args.aggregation,
        "records": int(len(dataset.records)),
        "subjects": int(predictions["subject_id"].nunique()),
        "epochs": int(len(predictions)),
        "metrics": metric_dict,
    }
    with (output_dir / "metrics_overall.json").open("w", encoding="utf-8") as handle:
        json.dump(json_safe(result), handle, ensure_ascii=False, indent=2)
    print(json.dumps(json_safe(result), ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

