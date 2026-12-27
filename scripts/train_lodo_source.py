from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train a leave-one-dataset-out multi-source sleep staging model.")
    parser.add_argument("--config", type=Path, required=True, help="Path to the LODO source training YAML config.")
    parser.add_argument(
        "--enable-cmmn",
        action="store_true",
        help="Enable input-level CMMN using a source-train recording barycenter.",
    )
    parser.add_argument(
        "--cmmn-filter-size",
        type=int,
        default=None,
        help="Override CMMN FIR/Welch filter size (paper default: 128).",
    )
    parser.add_argument(
        "--rebuild-cmmn-artifact",
        action="store_true",
        help="Refit the CMMN artifact even if one already exists.",
    )
    parser.add_argument(
        "--cmmn-artifact-path",
        type=Path,
        default=None,
        help="Override the reusable source-only CMMN artifact path.",
    )
    parser.add_argument(
        "--model-norm",
        choices=("batchnorm", "psdnorm"),
        default=None,
        help="Override the model normalization implementation.",
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Override experiment output directory.")
    parser.add_argument("--experiment-name", default=None, help="Override experiment name.")
    parser.add_argument("--seed", type=int, default=None, help="Override the experiment random seed.")
    parser.add_argument("--epochs", type=int, default=None, help="Override the maximum training epochs.")
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=None,
        help="Override early-stopping patience.",
    )
    return parser


def apply_cli_overrides(cfg: Any, args: argparse.Namespace) -> Any:
    if args.output_dir is not None:
        cfg.experiment.output_dir = str(args.output_dir.resolve())
    if args.experiment_name is not None:
        cfg.experiment.name = str(args.experiment_name)
    if args.seed is not None:
        cfg.experiment.seed = int(args.seed)
    if args.enable_cmmn:
        cfg.cmmn.enabled = True
    if args.cmmn_filter_size is not None:
        cfg.cmmn.filter_size = int(args.cmmn_filter_size)
    if args.rebuild_cmmn_artifact:
        cfg.cmmn.rebuild_artifact = True
    if args.cmmn_artifact_path is not None:
        cfg.cmmn.artifact_path = str(args.cmmn_artifact_path.resolve())
    if args.model_norm is not None:
        cfg.model.norm = str(args.model_norm)
    if args.epochs is not None:
        cfg.train.epochs = int(args.epochs)
    if args.early_stopping_patience is not None:
        cfg.train.early_stopping_patience = int(args.early_stopping_patience)
    return cfg


def canonical_dataset_name(value: str | None) -> str:
    cleaned = "".join(char for char in str(value or "").lower() if char.isalnum())
    if cleaned.startswith("shhs"):
        return "shhs"
    if cleaned.startswith("sleepedf"):
        return "sleepedf"
    if cleaned.startswith("isruc"):
        return "isruc"
    if cleaned.startswith("hmc"):
        return "hmc"
    if cleaned.startswith("psychology"):
        return "psychology"
    return cleaned


def load_manifest_frame(manifest_path: Path) -> pd.DataFrame:
    frame = pd.read_csv(manifest_path)
    if frame.empty:
        raise ValueError(f"Manifest is empty: {manifest_path}")
    return frame


def manifest_dataset_names(manifest_path: Path) -> set[str]:
    frame = load_manifest_frame(manifest_path)
    values: set[str] = set()
    for column in ("dataset", "domain"):
        if column in frame.columns:
            values.update(
                canonical_dataset_name(str(item))
                for item in frame[column].dropna().astype(str).unique().tolist()
                if str(item).strip()
            )
    if values:
        return values
    return {canonical_dataset_name(manifest_path.stem)}


def summarize_manifest(manifest_path: Path, *, num_classes: int) -> dict[str, Any]:
    frame = load_manifest_frame(manifest_path)
    dataset_names = sorted(manifest_dataset_names(manifest_path))
    n_epochs = int(frame["n_epochs"].sum()) if "n_epochs" in frame.columns else None

    label_distribution = {str(idx): 0 for idx in range(num_classes)}
    resolved_paths: list[Path] = []
    for row in frame.itertuples(index=False):
        raw_path = Path(getattr(row, "path"))
        if raw_path.is_absolute():
            resolved_paths.append(raw_path)
        else:
            candidates = [
                (manifest_path.parent / raw_path).resolve(),
                (PROJECT_ROOT / raw_path).resolve(),
            ]
            resolved_paths.append(next((candidate for candidate in candidates if candidate.exists()), candidates[0]))
    for npz_path in resolved_paths:
        with np.load(npz_path, allow_pickle=False) as payload:
            labels = payload["y"].astype(np.int64, copy=False)
        bincount = np.bincount(labels, minlength=num_classes)[:num_classes]
        for idx in range(num_classes):
            label_distribution[str(idx)] += int(bincount[idx])

    return {
        "manifest_path": str(manifest_path),
        "dataset_names": dataset_names,
        "n_rows": int(len(frame)),
        "n_subjects": int(frame["subject_id"].astype(str).nunique()) if "subject_id" in frame.columns else None,
        "n_epochs": n_epochs,
        "label_distribution": label_distribution,
    }


def validate_manifest_paths(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing manifest file(s):\n" + "\n".join(missing))


def validate_lodo_config(cfg) -> dict[str, Any]:
    train_paths = cfg.resolve_paths(cfg.data.train_manifests)
    val_paths = cfg.resolve_paths(cfg.data.val_manifests)
    source_test_paths = cfg.resolve_paths(cfg.data.source_test_manifests)
    target_test_path = cfg.resolve_path(cfg.data.target_test_manifest)

    if not train_paths:
        raise ValueError("Config must contain at least one train manifest.")
    if cfg.train.selection_mode not in {"early_stopping", "fixed_epochs"}:
        raise ValueError("train.selection_mode must be 'early_stopping' or 'fixed_epochs'.")
    if not val_paths and cfg.train.selection_mode != "fixed_epochs":
        raise ValueError("Config without val manifests requires train.selection_mode=fixed_epochs.")
    if cfg.train.selection_mode == "early_stopping" and cfg.train.early_stopping_patience < 1:
        raise ValueError("train.early_stopping_patience must be >= 1.")
    if cfg.train.early_stopping_min_epochs < 0:
        raise ValueError("train.early_stopping_min_epochs must be >= 0.")
    if cfg.train.early_stopping_min_epochs > cfg.train.epochs:
        raise ValueError("train.early_stopping_min_epochs must not exceed train.epochs.")
    if cfg.train.early_stopping_min_delta < 0:
        raise ValueError("train.early_stopping_min_delta must be >= 0.")
    if cfg.cmmn.enabled:
        if cfg.cmmn.domain_unit.lower() != "recording":
            raise ValueError("cmmn.domain_unit currently must be 'recording'.")
        if cfg.cmmn.filter_size < 2:
            raise ValueError("cmmn.filter_size must be >= 2.")
        if not np.isfinite(cfg.cmmn.reg) or cfg.cmmn.reg <= 0:
            raise ValueError("cmmn.reg must be finite and positive.")

    protocol = str(getattr(cfg.experiment, "protocol", "cross_dataset")).lower()
    if protocol not in {"cross_dataset", "within_dataset", "source_only"}:
        raise ValueError(
            "experiment.protocol must be 'cross_dataset', 'within_dataset', or 'source_only'."
        )
    within_dataset = protocol == "within_dataset"
    source_only = protocol == "source_only"

    if source_only:
        if target_test_path is not None:
            raise ValueError("source_only protocol must not define data.target_test_manifest.")
        if cfg.data.target_dataset is not None:
            raise ValueError("source_only protocol must not define data.target_dataset.")
    elif target_test_path is None:
        raise ValueError(f"{protocol} protocol requires data.target_test_manifest.")

    paths_to_validate = train_paths + val_paths + source_test_paths
    if target_test_path is not None:
        paths_to_validate.append(target_test_path)
    validate_manifest_paths(paths_to_validate)

    target_declared = canonical_dataset_name(cfg.data.target_dataset)
    source_declared = {canonical_dataset_name(item) for item in cfg.data.source_datasets}
    if source_only and not source_declared:
        raise ValueError("source_only protocol requires at least one data.source_datasets entry.")
    if not within_dataset and not source_only and target_declared and target_declared in source_declared:
        raise ValueError(
            f"Leakage guard: target_dataset={cfg.data.target_dataset!r} also appears in source_datasets={cfg.data.source_datasets!r}."
        )

    source_paths = train_paths + val_paths + source_test_paths
    if target_test_path is not None and any(
        path.resolve() == target_test_path.resolve() for path in source_paths
    ):
        raise ValueError("Leakage guard: target_test_manifest path is reused in source manifests.")

    target_manifest_names: set[str] = set()
    effective_target: str | None = None
    if target_test_path is not None:
        target_manifest_names = manifest_dataset_names(target_test_path)
        inferred_target = (
            next(iter(sorted(target_manifest_names)))
            if target_manifest_names
            else canonical_dataset_name(target_test_path.stem)
        )
        effective_target = target_declared or inferred_target

        if effective_target and effective_target not in target_manifest_names:
            raise ValueError(
                f"Target manifest dataset mismatch: declared target_dataset={cfg.data.target_dataset!r}, "
                f"but target_test_manifest contains {sorted(target_manifest_names)!r}."
            )

    leakage_hits: list[str] = []
    manifest_registry: list[dict[str, Any]] = []
    for split_name, paths in (
        ("train", train_paths),
        ("val", val_paths),
        ("source_test", source_test_paths),
    ):
        for path in paths:
            names = manifest_dataset_names(path)
            manifest_registry.append(
                {
                    "split": split_name,
                    "manifest_path": str(path),
                    "dataset_names": sorted(names),
                }
            )
            if not within_dataset and not source_only and effective_target in names:
                leakage_hits.append(f"{split_name}: {path}")
            if source_declared and not names.issubset(source_declared):
                raise ValueError(
                    f"Source manifest dataset mismatch for {path}: found {sorted(names)!r}, "
                    f"expected subset of {sorted(source_declared)!r}."
                )
    if leakage_hits:
        raise ValueError(
            "Leakage guard: target dataset was found in source manifests:\n" + "\n".join(leakage_hits)
        )

    if source_only:
        def subject_keys(paths: list[Path]) -> set[tuple[str, str]]:
            result: set[tuple[str, str]] = set()
            for path in paths:
                frame = load_manifest_frame(path)
                subject_column = "subject_id" if "subject_id" in frame else "recording_id"
                if subject_column not in frame:
                    raise ValueError(f"Source-only manifest {path} has no subject identifier.")
                dataset_column = "dataset" if "dataset" in frame else "domain"
                if dataset_column in frame:
                    dataset_values = frame[dataset_column].astype(str)
                else:
                    inferred = next(iter(sorted(manifest_dataset_names(path))))
                    dataset_values = pd.Series([inferred] * len(frame), index=frame.index)
                for dataset_value, subject_value in zip(
                    dataset_values,
                    frame[subject_column].astype(str),
                ):
                    result.add((canonical_dataset_name(dataset_value), subject_value))
            return result

        split_subjects = {
            "train": subject_keys(train_paths),
            "val": subject_keys(val_paths),
            "source_test": subject_keys(source_test_paths),
        }
        split_names = list(split_subjects)
        overlap_messages: list[str] = []
        for left_index, left in enumerate(split_names):
            for right in split_names[left_index + 1 :]:
                overlap = split_subjects[left] & split_subjects[right]
                if overlap:
                    overlap_messages.append(
                        f"{left}/{right}: {len(overlap)} shared subjects, examples={sorted(overlap)[:5]}"
                    )
        if overlap_messages:
            raise ValueError(
                "Source-only subject leakage detected:\n" + "\n".join(overlap_messages)
            )

    if within_dataset:
        assert target_test_path is not None
        expected_dataset = effective_target
        if not expected_dataset:
            raise ValueError("Within-dataset protocol requires a recognizable target_dataset.")
        all_paths = train_paths + val_paths + source_test_paths + [target_test_path]
        for path in all_paths:
            names = manifest_dataset_names(path)
            if names != {expected_dataset}:
                raise ValueError(
                    f"Within-dataset manifest mismatch for {path}: found {sorted(names)!r}, "
                    f"expected only {expected_dataset!r}."
                )

        def subject_ids(paths: list[Path]) -> set[str]:
            result: set[str] = set()
            for path in paths:
                frame = load_manifest_frame(path)
                column = "subject_id" if "subject_id" in frame else "recording_id"
                if column not in frame:
                    raise ValueError(f"Within-dataset manifest {path} has no subject identifier.")
                result.update(frame[column].astype(str).tolist())
            return result

        split_subjects = {
            "train": subject_ids(train_paths),
            "val": subject_ids(val_paths),
            "source_test": subject_ids(source_test_paths),
            "test": subject_ids([target_test_path]),
        }
        split_names = list(split_subjects)
        overlap_messages: list[str] = []
        for left_index, left in enumerate(split_names):
            for right in split_names[left_index + 1 :]:
                overlap = split_subjects[left] & split_subjects[right]
                if overlap:
                    overlap_messages.append(
                        f"{left}/{right}: {len(overlap)} shared subjects, examples={sorted(overlap)[:5]}"
                    )
        if overlap_messages:
            raise ValueError(
                "Within-dataset subject leakage detected:\n" + "\n".join(overlap_messages)
            )

    return {
        "train_paths": train_paths,
        "val_paths": val_paths,
        "source_test_paths": source_test_paths,
        "target_test_path": target_test_path,
        "effective_target_dataset": effective_target,
        "manifest_registry": manifest_registry,
        "protocol": protocol,
    }


def build_split_data_cfg(
    base_cfg,
    *,
    sequence_stride: int | None,
):
    """Clone a data config while overriding sequence stride for one split."""
    if sequence_stride is None:
        return base_cfg
    return replace(base_cfg, sequence_stride=int(sequence_stride))


def main() -> int:
    from tentsleep.cmmn import (
        CMMNArtifact,
        CMMNRecordTransform,
        fit_cmmn_artifact_from_manifests,
    )
    from tentsleep.data import IGNORE_INDEX
    from tentsleep.lodo_config import load_lodo_experiment_config
    from tentsleep.metrics import compute_subject_metrics_from_predictions
    from tentsleep.preprocessing import check_manifest_integrity
    from tentsleep.source_config import SourceDataSection
    from tentsleep.source_pipeline import (
        build_concat_sleep_loader,
        build_confusion_matrix_json,
        build_model_from_section,
        build_optimizer,
        build_prediction_distribution,
        build_scheduler,
        build_sleep_loader,
        collect_label_distribution,
        compute_balanced_class_weights,
        compute_sqrt_balanced_class_weights,
        count_trainable_parameters,
        evaluate_classifier,
        infer_target_dataset_name,
        maybe_value,
        save_checkpoint,
        save_config_copy,
        save_json,
        set_seed,
        summarize_subject_distribution,
        train_one_epoch,
    )
    from tentsleep.train import pick_device

    args = build_parser().parse_args()
    cfg = load_lodo_experiment_config(args.config)
    apply_cli_overrides(cfg, args)
    output_dir = cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    save_config_copy(cfg, output_dir / "config.yaml")

    validation = validate_lodo_config(cfg)
    train_paths = validation["train_paths"]
    val_paths = validation["val_paths"]
    source_test_paths = validation["source_test_paths"]
    target_test_path = validation["target_test_path"]
    effective_target_dataset = validation["effective_target_dataset"]

    source_like_data_cfg = SourceDataSection(
        train_manifest=str(train_paths[0]),
        val_manifest=str(val_paths[0] if val_paths else train_paths[0]),
        test_manifest=str(target_test_path or (val_paths[0] if val_paths else train_paths[0])),
        num_classes=cfg.data.num_classes,
        in_channels=cfg.data.in_channels,
        sampling_rate=cfg.data.sampling_rate,
        epoch_sec=cfg.data.epoch_sec,
        signal_key=cfg.data.signal_key,
        label_key=cfg.data.label_key,
        input_samples=cfg.data.input_samples,
        n_periods=cfg.data.n_periods,
        sequence_stride=cfg.data.sequence_stride,
        signal_scales=cfg.data.signal_scales,
        normalize_mode=cfg.data.normalize_mode,
    )
    train_data_cfg = build_split_data_cfg(
        source_like_data_cfg,
        sequence_stride=cfg.data.train_sequence_stride or cfg.data.sequence_stride,
    )
    val_data_cfg = build_split_data_cfg(
        source_like_data_cfg,
        sequence_stride=cfg.data.val_sequence_stride or cfg.data.sequence_stride,
    )
    test_data_cfg = build_split_data_cfg(
        source_like_data_cfg,
        sequence_stride=cfg.data.test_sequence_stride or cfg.data.sequence_stride,
    )

    manifest_checks: dict[str, Any] = {}
    manifest_groups: list[tuple[str, list[Path]]] = [
        ("source_train", train_paths),
        ("source_val", val_paths),
        ("source_test", source_test_paths),
    ]
    if target_test_path is not None:
        manifest_groups.append(("target_test", [target_test_path]))
    for prefix, paths in manifest_groups:
        split_stride = (
            train_data_cfg.sequence_stride
            if prefix == "source_train"
            else val_data_cfg.sequence_stride
            if prefix == "source_val"
            else test_data_cfg.sequence_stride
        )
        for idx, path in enumerate(paths, start=1):
            summary = check_manifest_integrity(
                path,
                batch_size=min(4, cfg.train.batch_size),
                input_channels=cfg.data.in_channels,
                input_samples=cfg.data.input_samples,
                n_periods=cfg.data.n_periods,
                sequence_stride=split_stride,
            )
            key = f"{prefix}_{idx}_{path.stem}"
            manifest_checks[key] = summary
            save_json(summary, output_dir / "manifest_checks" / f"{key}.json")
            if summary["errors"]:
                raise RuntimeError(f"Manifest integrity check failed for {path}: {summary['errors']}")

    manifest_overview = {
        "protocol": validation["protocol"],
        "source_train": [summarize_manifest(path, num_classes=cfg.data.num_classes) for path in train_paths],
        "source_val": [summarize_manifest(path, num_classes=cfg.data.num_classes) for path in val_paths],
        "source_test": [summarize_manifest(path, num_classes=cfg.data.num_classes) for path in source_test_paths],
        "target_test": (
            summarize_manifest(target_test_path, num_classes=cfg.data.num_classes)
            if target_test_path is not None
            else None
        ),
        "declared_source_datasets": list(cfg.data.source_datasets),
        "declared_target_dataset": cfg.data.target_dataset,
        "effective_target_dataset": effective_target_dataset,
        "channel_setting": cfg.data.channel_setting,
        "montage_setting": cfg.data.montage_setting,
        "signal_scales": cfg.data.signal_scales,
        "manifest_registry": validation["manifest_registry"],
    }
    save_json(manifest_overview, output_dir / "manifest_overview.json")

    record_transform = None
    cmmn_summary: dict[str, Any] = {
        "enabled": bool(cfg.cmmn.enabled),
        "artifact_path": None,
    }
    if cfg.cmmn.enabled:
        configured_artifact = (
            cfg.resolve_path(cfg.cmmn.artifact_path)
            if cfg.cmmn.artifact_path is not None
            else None
        )
        artifact_path = configured_artifact or (output_dir / "cmmn_artifact.npz")
        if artifact_path.exists() and not cfg.cmmn.rebuild_artifact:
            print(f"Loading CMMN source artifact: {artifact_path}", flush=True)
            cmmn_artifact = CMMNArtifact.load(artifact_path)
        else:
            print(
                f"Fitting CMMN source barycenter from {len(train_paths)} train manifest(s); "
                "target data and labels are excluded.",
                flush=True,
            )

            def report_cmmn_progress(index: int, total: int, key: str) -> None:
                if index == 1 or index == total or index % 25 == 0:
                    print(f"CMMN PSD {index}/{total}: {key}", flush=True)

            cmmn_artifact = fit_cmmn_artifact_from_manifests(
                train_paths,
                signal_key=cfg.data.signal_key,
                n_channels=cfg.data.in_channels,
                input_samples=cfg.data.input_samples,
                signal_scales=cfg.data.signal_scales,
                normalize_mode=cfg.data.normalize_mode,
                filter_size=cfg.cmmn.filter_size,
                sampling_rate=cfg.data.sampling_rate,
                reg=cfg.cmmn.reg,
                progress=report_cmmn_progress,
            )
            cmmn_artifact.save(artifact_path)

        expected_manifests = [str(path.resolve()) for path in train_paths]
        artifact_manifests = cmmn_artifact.metadata.get("source_train_manifests")
        if artifact_manifests is not None and list(artifact_manifests) != expected_manifests:
            raise ValueError(
                "CMMN artifact was fitted from different source-train manifests; "
                "set cmmn.rebuild_artifact=true or choose the correct artifact."
            )
        if cmmn_artifact.filter_size != cfg.cmmn.filter_size:
            raise ValueError("CMMN artifact filter_size does not match the config.")
        if not np.isclose(cmmn_artifact.sampling_rate, cfg.data.sampling_rate):
            raise ValueError("CMMN artifact sampling_rate does not match the config.")
        if cmmn_artifact.n_channels != cfg.data.in_channels:
            raise ValueError("CMMN artifact channel count does not match the config.")

        cfg.cmmn.artifact_path = str(artifact_path.resolve())
        save_config_copy(cfg, output_dir / "config.yaml")
        record_transform = CMMNRecordTransform(
            cmmn_artifact,
            n_channels=cfg.data.in_channels,
            input_samples=cfg.data.input_samples,
        )
        cmmn_summary = {
            "enabled": True,
            "artifact_path": str(artifact_path.resolve()),
            "filter_size": cmmn_artifact.filter_size,
            "sampling_rate": cmmn_artifact.sampling_rate,
            "reg": cmmn_artifact.reg,
            "n_source_domains": len(cmmn_artifact.source_domain_keys),
            "domain_unit": cfg.cmmn.domain_unit,
            "source_weighting": cmmn_artifact.metadata.get("source_weighting"),
            "source_train_manifests": expected_manifests,
            "target_labels_used": False,
        }
    save_json(cmmn_summary, output_dir / "cmmn_summary.json")

    set_seed(cfg.experiment.seed)
    device = pick_device(cfg.train.device)

    train_dataset, train_loader, _ = build_concat_sleep_loader(
        train_paths,
        train_data_cfg,
        batch_size=cfg.train.batch_size,
        num_workers=cfg.train.num_workers,
        shuffle=True,
        sampling=cfg.train.source_sampling,
        record_transform=record_transform,
    )
    val_dataset = None
    val_loader = None
    if val_paths:
        val_dataset, val_loader, _ = build_concat_sleep_loader(
            val_paths,
            val_data_cfg,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.train.num_workers,
            shuffle=False,
            record_transform=record_transform,
        )
    target_dataset = None
    target_loader = None
    if target_test_path is not None:
        target_dataset, target_loader = build_sleep_loader(
            target_test_path,
            test_data_cfg,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.train.num_workers,
            shuffle=False,
            record_transform=record_transform,
        )

    val_eval_loaders: list[tuple[str, Any, Any]] = []
    for path in val_paths:
        dataset_name = infer_target_dataset_name(path)
        dataset, loader = build_sleep_loader(
            path,
            val_data_cfg,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.train.num_workers,
            shuffle=False,
            record_transform=record_transform,
        )
        val_eval_loaders.append((dataset_name, dataset, loader))

    model = build_model_from_section(cfg.model, source_like_data_cfg).to(device)
    parameter_count = count_trainable_parameters(model)

    class_weights = None
    if cfg.train.class_weight.lower() == "balanced":
        class_weights = compute_balanced_class_weights(train_dataset, cfg.data.num_classes).to(device)
    elif cfg.train.class_weight.lower() in {"sqrt_balanced", "sqrt-balanced"}:
        class_weights = compute_sqrt_balanced_class_weights(train_dataset, cfg.data.num_classes).to(device)
    elif cfg.train.class_weight.lower() not in {"none", "off", "disabled"}:
        raise ValueError(f"Unsupported class_weight mode: {cfg.train.class_weight}")

    criterion = nn.CrossEntropyLoss(
        weight=class_weights,
        ignore_index=IGNORE_INDEX,
        label_smoothing=float(cfg.train.label_smoothing),
    )
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch=len(train_loader))

    best_score = -float("inf")
    best_epoch = -1
    best_val_metrics = None
    best_source_val_metrics_by_dataset: dict[str, Any] | None = None
    patience_counter = 0
    log_rows: list[dict[str, float | int]] = []

    for epoch_idx in range(cfg.train.epochs):
        train_loss, train_metrics = train_one_epoch(
            model,
            train_loader,
            optimizer,
            device,
            criterion=criterion,
            scheduler=scheduler,
            num_classes=cfg.data.num_classes,
            epoch_idx=epoch_idx,
            epochs=cfg.train.epochs,
            gradient_clip_value=cfg.train.gradient_clip_value,
            gradient_accumulation_steps=cfg.train.gradient_accumulation_steps,
        )
        source_val_metrics_by_dataset: dict[str, Any] = {}
        if val_loader is not None:
            val_metrics, val_loss, _ = evaluate_classifier(
                model,
                val_loader,
                device,
                num_classes=cfg.data.num_classes,
                criterion=criterion,
                desc=f"source val epoch {epoch_idx + 1}/{cfg.train.epochs}",
                aggregation=cfg.eval.aggregation,
            )
            for dataset_name, dataset, loader in val_eval_loaders:
                split_metrics, split_loss, _ = evaluate_classifier(
                    model,
                    loader,
                    device,
                    num_classes=cfg.data.num_classes,
                    criterion=criterion,
                    desc=f"source val {dataset_name} epoch {epoch_idx + 1}/{cfg.train.epochs}",
                    aggregation=cfg.eval.aggregation,
                )
                source_val_metrics_by_dataset[dataset_name] = {
                    "loss": float(split_loss),
                    "n_dataset_epochs": int(len(dataset)),
                    "metrics": split_metrics.to_dict(),
                }
            mean_source_val_macro_f1 = float(
                np.mean(
                    [
                        item["metrics"]["macro_f1"]
                        for item in source_val_metrics_by_dataset.values()
                    ]
                )
            ) if source_val_metrics_by_dataset else float(val_metrics.macro_f1)
            current_score = maybe_value(
                val_metrics,
                cfg.train.monitor,
                extra_values={
                    "mean_source_val_macro_f1": mean_source_val_macro_f1,
                },
            )
        else:
            val_metrics = None
            val_loss = float("nan")
            mean_source_val_macro_f1 = float("nan")
            current_score = float(epoch_idx + 1)

        if cfg.train.selection_mode == "fixed_epochs":
            best_score = current_score
            best_epoch = epoch_idx + 1
            best_val_metrics = None
            best_source_val_metrics_by_dataset = None
            patience_counter = 0
            save_checkpoint(
                model=model,
                path=output_dir / "best.ckpt",
                cfg=cfg,
                epoch=best_epoch,
                best_val_metrics=None,
            )
        else:
            if current_score > best_score + cfg.train.early_stopping_min_delta:
                best_score = current_score
                best_epoch = epoch_idx + 1
                best_val_metrics = val_metrics
                best_source_val_metrics_by_dataset = source_val_metrics_by_dataset
                patience_counter = 0
                save_checkpoint(
                    model=model,
                    path=output_dir / "best.ckpt",
                    cfg=cfg,
                    epoch=best_epoch,
                    best_val_metrics=val_metrics.to_dict(),
                )
            else:
                patience_start_epoch = max(1, cfg.train.early_stopping_min_epochs)
                if epoch_idx + 1 >= patience_start_epoch:
                    patience_counter += 1
                else:
                    patience_counter = 0

        save_checkpoint(
            model=model,
            path=output_dir / "last.ckpt",
            cfg=cfg,
            epoch=epoch_idx + 1,
            best_val_metrics=best_val_metrics.to_dict() if best_val_metrics is not None else None,
        )

        row = {
            "epoch": epoch_idx + 1,
            "train_loss": train_loss,
            "train_accuracy": train_metrics.accuracy,
            "train_macro_f1": train_metrics.macro_f1,
            "val_loss": val_loss,
            "val_accuracy": val_metrics.accuracy if val_metrics is not None else float("nan"),
            "val_macro_f1": val_metrics.macro_f1 if val_metrics is not None else float("nan"),
            "val_balanced_accuracy": val_metrics.balanced_accuracy if val_metrics is not None else float("nan"),
            "val_kappa": val_metrics.cohen_kappa if val_metrics is not None else float("nan"),
            "mean_source_val_macro_f1": mean_source_val_macro_f1,
            "monitor_value": current_score,
            "best_monitor_value_so_far": best_score,
            "patience_counter": patience_counter,
            "early_stopping_active": int(
                epoch_idx + 1 >= max(1, cfg.train.early_stopping_min_epochs)
            ),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        log_rows.append(row)
        pd.DataFrame(log_rows).to_csv(output_dir / "train_log.csv", index=False)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        patience_start_epoch = max(1, cfg.train.early_stopping_min_epochs)
        if (
            cfg.train.selection_mode == "early_stopping"
            and epoch_idx + 1 >= patience_start_epoch
            and patience_counter >= cfg.train.early_stopping_patience
        ):
            break

    pd.DataFrame(log_rows).to_csv(output_dir / "train_log.csv", index=False)
    if best_epoch < 1:
        raise RuntimeError("Training finished without saving a best checkpoint.")

    payload = torch.load(output_dir / "best.ckpt", map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])

    source_test_metrics_by_dataset: dict[str, Any] = {}
    for path in source_test_paths:
        dataset_name = infer_target_dataset_name(path)
        dataset, loader = build_sleep_loader(
            path,
            test_data_cfg,
            batch_size=cfg.train.batch_size,
            num_workers=cfg.train.num_workers,
            shuffle=False,
            record_transform=record_transform,
        )
        metrics, loss, predictions = evaluate_classifier(
            model,
            loader,
            device,
            num_classes=cfg.data.num_classes,
            criterion=criterion,
            desc=f"source test {dataset_name}",
            aggregation=cfg.eval.aggregation,
        )
        source_test_metrics_by_dataset[dataset_name] = {
            "manifest_path": str(path),
            "loss": float(loss),
            "n_predictions": int(len(predictions)),
            "n_dataset_epochs": int(len(dataset)),
            "metrics": metrics.to_dict(),
        }

    target_metrics = None
    subject_summary = summarize_subject_distribution(pd.DataFrame(), missing_value=None)
    per_stage_f1: dict[str, float] = {}
    prediction_distribution: dict[str, Any] = {}
    confusion_matrix_json: dict[str, Any] = {}
    if target_loader is not None:
        target_metrics, _, target_predictions = evaluate_classifier(
            model,
            target_loader,
            device,
            num_classes=cfg.data.num_classes,
            criterion=criterion,
            desc="held-out target source-only",
            aggregation=cfg.eval.aggregation,
        )
        target_predictions.to_csv(output_dir / "target_source_only_predictions.csv", index=False)
        np.save(
            output_dir / "target_source_only_confusion_matrix.npy",
            np.asarray(target_metrics.confusion_matrix, dtype=np.int64),
        )

        target_metrics_by_subject = compute_subject_metrics_from_predictions(
            target_predictions,
            num_classes=cfg.data.num_classes,
        )
        target_metrics_by_subject.insert(0, "target_dataset", effective_target_dataset)
        target_metrics_by_subject.insert(0, "dataset_pair", cfg.experiment.name)
        target_metrics_by_subject.to_csv(
            output_dir / "target_source_only_metrics_by_subject.csv",
            index=False,
        )
        subject_summary = summarize_subject_distribution(
            target_metrics_by_subject,
            missing_value=None,
        )
        per_stage_f1 = dict(target_metrics.per_stage_f1)
        prediction_distribution = build_prediction_distribution(
            target_predictions,
            num_classes=cfg.data.num_classes,
        )
        confusion_matrix_json = build_confusion_matrix_json(
            target_metrics,
            num_classes=cfg.data.num_classes,
        )

    label_distribution = {
        "source_train_merged": collect_label_distribution(train_dataset, cfg.data.num_classes),
        "source_val_merged": (
            collect_label_distribution(val_dataset, cfg.data.num_classes)
            if val_dataset is not None
            else None
        ),
        "target_test": (
            collect_label_distribution(target_dataset, cfg.data.num_classes)
            if target_dataset is not None
            else None
        ),
        "class_weights": (
            [float(value) for value in class_weights.detach().cpu().tolist()]
            if class_weights is not None
            else None
        ),
        "manifests": manifest_overview,
    }
    save_json(label_distribution, output_dir / "label_distribution.json")
    source_val_payload = {
        "experiment": cfg.experiment.name,
        "device": str(device),
        "best_epoch": best_epoch,
        "selection_mode": cfg.train.selection_mode,
        "monitor": cfg.train.monitor,
        "best_monitor_value": best_score,
        "aggregation": cfg.eval.aggregation,
        "evaluated": best_val_metrics is not None,
        "mean_source_val_macro_f1": None,
        "metrics": None,
    }
    if best_val_metrics is not None:
        source_val_payload["mean_source_val_macro_f1"] = (
            float(
                np.mean(
                    [
                        item["metrics"]["macro_f1"]
                        for item in (best_source_val_metrics_by_dataset or {}).values()
                    ]
                )
            )
            if best_source_val_metrics_by_dataset
            else float(best_val_metrics.macro_f1)
        )
        source_val_payload["metrics"] = best_val_metrics.to_dict()
    save_json(source_val_payload, output_dir / "source_val_metrics.json")
    save_json(
        best_source_val_metrics_by_dataset or {},
        output_dir / "source_val_metrics_by_dataset.json",
    )
    save_json(source_test_metrics_by_dataset, output_dir / "source_test_metrics_by_dataset.json")
    if target_metrics is not None:
        save_json(
            {
                "experiment": cfg.experiment.name,
                "protocol": validation["protocol"],
                "device": str(device),
                "best_epoch": best_epoch,
                "target_dataset": effective_target_dataset,
                "aggregation": cfg.eval.aggregation,
                "metrics": target_metrics.to_dict(),
            },
            output_dir / "target_source_only_metrics.json",
        )
        save_json(per_stage_f1, output_dir / "target_source_only_per_stage_f1.json")
        save_json(
            prediction_distribution,
            output_dir / "target_source_only_prediction_distribution.json",
        )
        save_json(
            confusion_matrix_json,
            output_dir / "target_source_only_confusion_matrix.json",
        )
    save_json(
        {
            "model_name": cfg.model.name,
            "model_config": asdict(cfg.model),
            "trainable_parameters": parameter_count,
            "device": str(device),
        },
        output_dir / "model_summary.json",
    )
    save_json(
        {
            "experiment": cfg.experiment.name,
            "protocol": validation["protocol"],
            "completed": True,
            "fold": cfg.experiment.fold,
            "source_datasets": list(cfg.data.source_datasets),
            "target_dataset": effective_target_dataset,
            "channel_setting": cfg.data.channel_setting,
            "montage_setting": cfg.data.montage_setting,
            "aggregation": cfg.eval.aggregation,
            "model_name": cfg.model.name,
            "normalization": cfg.model.norm,
            "cmmn": cmmn_summary,
            "trainable_parameters": parameter_count,
            "best_epoch": best_epoch,
            "last_epoch": len(log_rows),
            "stopped_early": len(log_rows) < cfg.train.epochs,
            "selection_mode": cfg.train.selection_mode,
            "monitor": cfg.train.monitor,
            "best_monitor_value": best_score,
            "source_val_macro_f1": source_val_payload["mean_source_val_macro_f1"],
            "source_sampling": cfg.train.source_sampling,
            "class_weight": cfg.train.class_weight,
            "early_stopping_patience": cfg.train.early_stopping_patience,
            "early_stopping_min_epochs": cfg.train.early_stopping_min_epochs,
            "early_stopping_min_delta": cfg.train.early_stopping_min_delta,
            "target_macro_f1": target_metrics.macro_f1 if target_metrics is not None else None,
            "target_kappa": target_metrics.cohen_kappa if target_metrics is not None else None,
            "target_accuracy": target_metrics.accuracy if target_metrics is not None else None,
            "target_balanced_accuracy": (
                target_metrics.balanced_accuracy if target_metrics is not None else None
            ),
            "target_f1_W": per_stage_f1.get("W"),
            "target_f1_N1": per_stage_f1.get("N1"),
            "target_f1_N2": per_stage_f1.get("N2"),
            "target_f1_N3": per_stage_f1.get("N3"),
            "target_f1_REM": per_stage_f1.get("REM"),
            "worst_subject_macro_f1": subject_summary["worst_subject_macro_f1"],
            "mean_subject_macro_f1": subject_summary["mean_subject_macro_f1"],
            "median_subject_macro_f1": subject_summary["median_subject_macro_f1"],
            "std_subject_macro_f1": subject_summary["std_subject_macro_f1"],
        },
        output_dir / "training_summary.json",
    )

    print(
        json.dumps(
            {
                "output_dir": str(output_dir),
                "best_epoch": best_epoch,
                "trainable_parameters": parameter_count,
                "target_dataset": effective_target_dataset,
                "aggregation": cfg.eval.aggregation,
                "source_val_metrics": best_val_metrics.to_dict() if best_val_metrics is not None else None,
                "source_val_metrics_by_dataset": best_source_val_metrics_by_dataset or {},
                "target_source_only_metrics": (
                    target_metrics.to_dict() if target_metrics is not None else None
                ),
                "subject_summary": subject_summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
