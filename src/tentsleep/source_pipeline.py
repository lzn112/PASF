from __future__ import annotations

import json
import inspect
import math
import random
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from tentsleep.data import IGNORE_INDEX, SleepEpochDataset, SleepSequenceDataset
from tentsleep.metrics import (
    MetricBundle,
    build_confusion_matrix_payload,
    compute_metrics,
    compute_metrics_from_predictions,
    compute_prediction_distribution_from_predictions,
    compute_subject_metrics_from_predictions,
)
from tentsleep.models import build_model
from tentsleep.source_config import SourceDataSection, SourceExperimentConfig, SourceModelSection
from tentsleep.train import pick_device


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_trainable_parameters(model: nn.Module) -> int:
    return int(sum(param.numel() for param in model.parameters() if param.requires_grad))


def build_sleep_dataset(
    manifest_path: Path,
    data_cfg: SourceDataSection,
    record_transform: Callable[..., np.ndarray] | None = None,
) -> SleepEpochDataset | SleepSequenceDataset:
    if int(data_cfg.n_periods) > 1:
        return SleepSequenceDataset(
            manifest_path=manifest_path,
            signal_key=data_cfg.signal_key,
            label_key=data_cfg.label_key,
            input_channels=data_cfg.in_channels,
            input_samples=data_cfg.input_samples,
            n_periods=data_cfg.n_periods,
            sequence_stride=data_cfg.sequence_stride,
            signal_scales=data_cfg.signal_scales,
            normalize_mode=data_cfg.normalize_mode,
            record_transform=record_transform,
        )
    return SleepEpochDataset(
        manifest_path=manifest_path,
        signal_key=data_cfg.signal_key,
        label_key=data_cfg.label_key,
        input_channels=data_cfg.in_channels,
        input_samples=data_cfg.input_samples,
        signal_scales=data_cfg.signal_scales,
        normalize_mode=data_cfg.normalize_mode,
        record_transform=record_transform,
    )


def build_loader_for_dataset(
    dataset: Dataset,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    sampler=None,
) -> DataLoader:
    if sampler is not None and shuffle:
        shuffle = False
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=True,
    )
    return loader


def build_sleep_loader(
    manifest_path: Path,
    data_cfg: SourceDataSection,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    record_transform: Callable[..., np.ndarray] | None = None,
) -> tuple[SleepEpochDataset | SleepSequenceDataset, DataLoader]:
    dataset = build_sleep_dataset(manifest_path, data_cfg, record_transform=record_transform)
    loader = build_loader_for_dataset(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
    )
    return dataset, loader


def build_concat_sleep_loader(
    manifest_paths: list[Path],
    data_cfg: SourceDataSection,
    *,
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    sampling: str = "natural",
    record_transform: Callable[..., np.ndarray] | None = None,
) -> tuple[Dataset, DataLoader, list[SleepEpochDataset | SleepSequenceDataset]]:
    if not manifest_paths:
        raise ValueError("manifest_paths must not be empty for multi-manifest loading.")
    datasets = [
        build_sleep_dataset(path, data_cfg, record_transform=record_transform)
        for path in manifest_paths
    ]
    sampler = None
    if len(datasets) == 1:
        dataset: Dataset = datasets[0]
    else:
        dataset = ConcatDataset(datasets)
        sampling_mode = str(sampling).lower()
        if sampling_mode == "equal_dataset":
            weights = []
            for child in datasets:
                child_len = len(child)
                if child_len < 1:
                    raise ValueError("Cannot apply equal_dataset sampling to an empty source dataset.")
                weights.extend([1.0 / child_len] * child_len)
            sampler = WeightedRandomSampler(
                weights=torch.tensor(weights, dtype=torch.double),
                num_samples=len(weights),
                replacement=True,
            )
        elif sampling_mode not in {"natural", "concat"}:
            raise ValueError(f"Unsupported sampling mode: {sampling}")
    loader = build_loader_for_dataset(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=shuffle,
        sampler=sampler,
    )
    return dataset, loader, datasets


def build_model_from_section(model_cfg: SourceModelSection, data_cfg: SourceDataSection) -> nn.Module:
    return build_model(
        model_cfg,
        in_channels=model_cfg.in_channels,
        input_samples=data_cfg.input_samples,
        n_periods=data_cfg.n_periods,
    )


def iter_sleep_subdatasets(dataset: Dataset) -> list[SleepEpochDataset | SleepSequenceDataset]:
    if isinstance(dataset, (SleepEpochDataset, SleepSequenceDataset)):
        return [dataset]
    if isinstance(dataset, ConcatDataset):
        flattened: list[SleepEpochDataset | SleepSequenceDataset] = []
        for child in dataset.datasets:
            flattened.extend(iter_sleep_subdatasets(child))
        return flattened
    raise TypeError(f"Unsupported dataset type for sleep utilities: {type(dataset)!r}")


def compute_balanced_class_weights(dataset: Dataset, num_classes: int) -> torch.Tensor:
    counts = np.zeros(num_classes, dtype=np.int64)
    for subdataset in iter_sleep_subdatasets(dataset):
        for record_idx in range(len(subdataset.records)):
            _, labels = subdataset._load_record(record_idx)
            bincount = np.bincount(labels.astype(np.int64), minlength=num_classes)
            counts += bincount[:num_classes]
    weights = np.zeros(num_classes, dtype=np.float32)
    nonzero = counts > 0
    if not np.any(nonzero):
        return torch.ones(num_classes, dtype=torch.float32)
    weights[nonzero] = counts.sum() / (num_classes * counts[nonzero])
    weights[~nonzero] = 0.0
    return torch.tensor(weights, dtype=torch.float32)


def compute_sqrt_balanced_class_weights(dataset: Dataset, num_classes: int) -> torch.Tensor:
    """Return a milder square-root inverse-frequency weighting.

    Full inverse-frequency weighting can over-correct rare sleep stages such as
    N3.  Taking the square root retains minority-stage pressure while keeping
    the mean non-zero class weight at one for a stable loss scale.
    """
    weights = compute_balanced_class_weights(dataset, num_classes).sqrt()
    nonzero = weights > 0
    if torch.any(nonzero):
        weights[nonzero] = weights[nonzero] / weights[nonzero].mean()
    return weights


def build_optimizer(model: nn.Module, cfg: SourceExperimentConfig) -> torch.optim.Optimizer:
    name = cfg.train.optimizer.lower()
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.train.lr, weight_decay=cfg.train.weight_decay)
    raise ValueError(f"Unsupported optimizer: {cfg.train.optimizer}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: SourceExperimentConfig, steps_per_epoch: int):
    name = cfg.train.scheduler.lower()
    if name in {"none", "off", "disabled"}:
        return None
    if name == "cosine":
        accumulation = max(1, int(getattr(cfg.train, "gradient_accumulation_steps", 1)))
        optimizer_steps = math.ceil(max(1, steps_per_epoch) / accumulation)
        total_steps = max(1, cfg.train.epochs * optimizer_steps)
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)
    raise ValueError(f"Unsupported scheduler: {cfg.train.scheduler}")


def _flatten_targets_and_predictions(
    logits: torch.Tensor,
    y: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if logits.ndim == 2:
        mask = valid_mask if valid_mask is not None else torch.ones_like(y, dtype=torch.bool)
        return y.reshape(-1), logits.argmax(dim=1).reshape(-1), mask.reshape(-1)
    if logits.ndim == 3:
        mask = valid_mask if valid_mask is not None else (y != IGNORE_INDEX)
        return y.reshape(-1), logits.argmax(dim=-1).reshape(-1), mask.reshape(-1)
    raise ValueError(f"Unsupported logits shape: {tuple(logits.shape)}")


def compute_sequence_loss(logits: torch.Tensor, y: torch.Tensor, criterion: nn.Module) -> torch.Tensor:
    if logits.ndim == 2:
        return criterion(logits, y)
    if logits.ndim == 3:
        return criterion(logits.transpose(1, 2), y)
    raise ValueError(f"Unsupported logits shape: {tuple(logits.shape)}")


def _extract_batch_arrays(logits: torch.Tensor, batch: dict[str, Any], *, num_classes: int) -> pd.DataFrame:
    if logits.ndim == 2:
        probs = torch.softmax(logits, dim=1).detach().cpu().numpy()
        y_true = batch["y"].detach().cpu().numpy().reshape(-1)
        y_pred = probs.argmax(axis=1).reshape(-1)
        epoch_idx = batch["epoch_idx"].detach().cpu().numpy().reshape(-1)
        valid_mask = batch.get("valid_mask")
        if valid_mask is None:
            valid = np.ones_like(y_true, dtype=bool)
        else:
            valid = valid_mask.detach().cpu().numpy().reshape(-1).astype(bool)
        subject_ids = [str(item) for item in batch["subject_id"]]
        recording_ids = [str(item) for item in batch["recording_id"]]
        rows: list[dict[str, Any]] = []
        for idx in range(len(subject_ids)):
            if not valid[idx]:
                continue
            row = {
                "subject_id": subject_ids[idx],
                "recording_id": recording_ids[idx],
                "epoch_idx": int(epoch_idx[idx]),
                "y_true": int(y_true[idx]),
                "y_pred": int(y_pred[idx]),
            }
            for class_idx in range(num_classes):
                row[f"prob_{['W', 'N1', 'N2', 'N3', 'REM'][class_idx] if class_idx < 5 else class_idx}"] = float(
                    probs[idx, class_idx]
                )
            rows.append(row)
        return pd.DataFrame.from_records(rows)

    if logits.ndim != 3:
        raise ValueError(f"Unsupported logits shape: {tuple(logits.shape)}")

    probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
    y_true = batch["y"].detach().cpu().numpy()
    y_pred = probs.argmax(axis=-1)
    epoch_idx = batch["epoch_idx"].detach().cpu().numpy()
    valid_mask = batch["valid_mask"].detach().cpu().numpy().astype(bool)
    subject_ids = [str(item) for item in batch["subject_id"]]
    recording_ids = [str(item) for item in batch["recording_id"]]
    rows: list[dict[str, Any]] = []
    for batch_idx in range(len(subject_ids)):
        for step_idx in range(probs.shape[1]):
            if not valid_mask[batch_idx, step_idx]:
                continue
            row = {
                "subject_id": subject_ids[batch_idx],
                "recording_id": recording_ids[batch_idx],
                "epoch_idx": int(epoch_idx[batch_idx, step_idx]),
                "y_true": int(y_true[batch_idx, step_idx]),
                "y_pred": int(y_pred[batch_idx, step_idx]),
            }
            for class_idx in range(num_classes):
                row[f"prob_{['W', 'N1', 'N2', 'N3', 'REM'][class_idx] if class_idx < 5 else class_idx}"] = float(
                    probs[batch_idx, step_idx, class_idx]
                )
            rows.append(row)
    return pd.DataFrame.from_records(rows)


def extract_batch_predictions(logits: torch.Tensor, batch: dict[str, Any], *, num_classes: int) -> pd.DataFrame:
    """Convert one epoch or sequence batch into the standard prediction table."""
    return _extract_batch_arrays(logits, batch, num_classes=num_classes)


def evaluate_classifier(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    num_classes: int,
    criterion: nn.Module | None = None,
    desc: str = "eval",
    aggregation: str = "pooled",
) -> tuple[MetricBundle, float, pd.DataFrame]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    frames: list[pd.DataFrame] = []

    with torch.no_grad():
        for batch in tqdm(loader, desc=desc, leave=False, disable=not sys.stderr.isatty()):
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            logits = model(x)
            valid_mask = batch.get("valid_mask")
            valid_mask = valid_mask.to(device) if isinstance(valid_mask, torch.Tensor) else None
            if criterion is not None:
                loss = compute_sequence_loss(logits, y, criterion)
                effective_examples = int(valid_mask.sum().item()) if valid_mask is not None else int(y.numel())
                total_loss += float(loss.item()) * effective_examples
            else:
                effective_examples = int(valid_mask.sum().item()) if valid_mask is not None else int(y.numel())
            total_examples += effective_examples
            flat_true, flat_pred, flat_mask = _flatten_targets_and_predictions(logits, y, valid_mask=valid_mask)
            mask_np = flat_mask.detach().cpu().numpy().astype(bool)
            all_true.append(flat_true.detach().cpu().numpy()[mask_np])
            all_pred.append(flat_pred.detach().cpu().numpy()[mask_np])
            frames.append(_extract_batch_arrays(logits, batch, num_classes=num_classes))

    mean_loss = total_loss / max(1, total_examples)
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if predictions.empty:
        y_true = np.concatenate(all_true) if all_true else np.empty(0, dtype=np.int64)
        y_pred = np.concatenate(all_pred) if all_pred else np.empty(0, dtype=np.int64)
        metrics = compute_metrics(y_true, y_pred, num_classes=num_classes)
    else:
        metrics = compute_metrics_from_predictions(
            predictions,
            num_classes=num_classes,
            aggregation=aggregation,
        )
    return metrics, float(mean_loss), predictions


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    *,
    criterion: nn.Module,
    scheduler=None,
    num_classes: int,
    epoch_idx: int,
    epochs: int,
    gradient_clip_value: float = 0.0,
    gradient_accumulation_steps: int = 1,
) -> tuple[float, MetricBundle]:
    model.train()
    total_loss = 0.0
    total_examples = 0
    all_true: list[np.ndarray] = []
    all_pred: list[np.ndarray] = []
    progress = tqdm(
        loader,
        desc=f"train epoch {epoch_idx + 1}/{epochs}",
        leave=False,
        disable=not sys.stderr.isatty(),
    )

    accumulation = max(1, int(gradient_accumulation_steps))
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(progress):
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        valid_mask = batch.get("valid_mask")
        valid_mask = valid_mask.to(device) if isinstance(valid_mask, torch.Tensor) else None

        training_step = getattr(model, "compute_training_loss", None)
        if callable(training_step):
            training_parameters = inspect.signature(training_step).parameters
            if "batch" in training_parameters:
                logits, loss, _training_metrics = training_step(
                    x, y, criterion, batch=batch
                )
            else:
                logits, loss, _training_metrics = training_step(x, y, criterion)
        else:
            logits = model(x)
            loss = compute_sequence_loss(logits, y, criterion)
        (loss / accumulation).backward()
        is_update = (batch_index + 1) % accumulation == 0 or (batch_index + 1) == len(loader)
        if is_update:
            if gradient_clip_value > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip_value)
            optimizer.step()
            post_step = getattr(model, "post_optimizer_step", None)
            if callable(post_step):
                post_step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None:
                scheduler.step()

        effective_examples = int(valid_mask.sum().item()) if valid_mask is not None else int(y.numel())
        total_loss += float(loss.item()) * effective_examples
        total_examples += effective_examples
        flat_true, flat_pred, flat_mask = _flatten_targets_and_predictions(logits, y, valid_mask=valid_mask)
        mask_np = flat_mask.detach().cpu().numpy().astype(bool)
        all_true.append(flat_true.detach().cpu().numpy()[mask_np])
        all_pred.append(flat_pred.detach().cpu().numpy()[mask_np])
        progress.set_postfix(loss=f"{(total_loss / max(1, total_examples)):.4f}")

    y_true = np.concatenate(all_true) if all_true else np.empty(0, dtype=np.int64)
    y_pred = np.concatenate(all_pred) if all_pred else np.empty(0, dtype=np.int64)
    metrics = compute_metrics(y_true, y_pred, num_classes=num_classes)
    mean_loss = total_loss / max(1, total_examples)
    return float(mean_loss), metrics


def save_checkpoint(
    *,
    model: nn.Module,
    path: Path,
    cfg: SourceExperimentConfig,
    epoch: int,
    best_val_metrics: dict[str, Any] | None = None,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state": model.state_dict(),
        "model": asdict(cfg.model),
        "data": asdict(cfg.data),
        "experiment": asdict(cfg.experiment),
        "train": asdict(cfg.train),
        "eval": asdict(cfg.eval),
        "cmmn": asdict(cfg.cmmn) if hasattr(cfg, "cmmn") else None,
        "epoch": int(epoch),
        "best_val_metrics": best_val_metrics,
    }
    torch.save(payload, path)


def load_checkpoint_payload(checkpoint_path: Path, device: torch.device) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location=device)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"Checkpoint {checkpoint_path} is missing training metadata.")
    return payload


def restore_model_from_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    payload = load_checkpoint_payload(checkpoint_path, device)
    model_cfg = SourceModelSection(**payload["model"])
    data_cfg = SourceDataSection(**payload["data"])
    model = build_model_from_section(model_cfg, data_cfg).to(device)
    model.load_state_dict(payload["model_state"])
    return model, payload


def build_subject_metrics(predictions: pd.DataFrame, *, dataset_pair: str, num_classes: int) -> pd.DataFrame:
    metrics_by_subject = compute_subject_metrics_from_predictions(predictions, num_classes=num_classes)
    metrics_by_subject.insert(0, "dataset_pair", dataset_pair)
    return metrics_by_subject


def summarize_subject_distribution(
    metrics_by_subject: pd.DataFrame,
    *,
    missing_value: float | None = 0.0,
) -> dict[str, float | None]:
    if metrics_by_subject.empty:
        return {
            "mean_subject_macro_f1": missing_value,
            "std_subject_macro_f1": missing_value,
            "median_subject_macro_f1": missing_value,
            "worst_subject_macro_f1": missing_value,
        }
    values = metrics_by_subject["macro_f1"].to_numpy(dtype=np.float64)
    return {
        "mean_subject_macro_f1": float(values.mean()),
        "std_subject_macro_f1": float(values.std(ddof=0)),
        "median_subject_macro_f1": float(np.median(values)),
        "worst_subject_macro_f1": float(values.min()),
    }


def collect_label_distribution(dataset: Dataset, num_classes: int) -> dict[str, int]:
    counts = np.zeros(num_classes, dtype=np.int64)
    for subdataset in iter_sleep_subdatasets(dataset):
        for record_idx in range(len(subdataset.records)):
            _, labels = subdataset._load_record(record_idx)
            bincount = np.bincount(labels.astype(np.int64), minlength=num_classes)
            counts += bincount[:num_classes]
    return {str(idx): int(counts[idx]) for idx in range(num_classes)}


def build_prediction_distribution(predictions: pd.DataFrame, *, num_classes: int) -> dict[str, dict[str, float | int]]:
    return compute_prediction_distribution_from_predictions(predictions, num_classes=num_classes)


def build_confusion_matrix_json(metrics: MetricBundle, *, num_classes: int) -> dict[str, Any]:
    return build_confusion_matrix_payload(metrics.confusion_matrix, num_classes=num_classes)


def infer_target_dataset_name(manifest_path: Path) -> str:
    frame = pd.read_csv(manifest_path)
    for key in ("dataset", "domain"):
        if key in frame.columns and not frame.empty:
            return str(frame.iloc[0][key])
    return manifest_path.stem


def save_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def save_config_copy(cfg: SourceExperimentConfig, path: Path) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(cfg.to_dict(), handle, sort_keys=False, allow_unicode=True)


def maybe_value(
    metrics: MetricBundle,
    key: str,
    extra_values: dict[str, float] | None = None,
) -> float:
    if extra_values is not None and key in extra_values:
        return float(extra_values[key])
    if key == "val_macro_f1":
        return float(metrics.macro_f1)
    if key == "val_accuracy":
        return float(metrics.accuracy)
    if key == "val_balanced_accuracy":
        return float(metrics.balanced_accuracy)
    if key == "val_kappa":
        return float(metrics.cohen_kappa)
    raise ValueError(f"Unsupported monitor key: {key}")
