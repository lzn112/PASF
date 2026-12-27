from __future__ import annotations

import json
import random
from collections import OrderedDict, deque
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterator

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from tqdm import tqdm

from tentsleep.adaptation import (
    EATAAdapter,
    SAMOptimizer,
    SARAdapter,
    TentAdapter,
    collect_bn_affine_params,
    collect_psd_target_params,
    collect_tent_params,
    configure_model_for_bn_stats,
    configure_model_for_eata,
    configure_model_for_sar,
    configure_model_for_tent,
    flatten_valid_logits,
    psd_target_diagnostics,
    softmax_entropy,
)
from tentsleep.data import SleepSequenceDataset
from tentsleep.metrics import (
    MetricBundle,
    build_confusion_matrix_payload,
    compute_metrics_from_predictions,
    compute_prediction_distribution_from_predictions,
    compute_subject_metrics_from_predictions,
)
from tentsleep.models import build_model
from tentsleep.source_pipeline import evaluate_classifier, extract_batch_predictions
from tentsleep.spectral_alignment import (
    SpectralAnchorAligner,
    fuse_prediction_logits,
    probability_diagnostics,
)
from tentsleep.tta_config import SpectralAlignmentConfig

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCALAR_METRICS = ("accuracy", "macro_f1", "balanced_accuracy", "cohen_kappa")


class _LabelFreeDatasetView(Dataset):
    """Dataset view used while target adaptation is still in progress."""

    def __init__(self, dataset: SleepSequenceDataset) -> None:
        self.dataset = dataset
        self.index = dataset.index
        self.records = dataset.records

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, item: int) -> dict[str, Any]:
        return self.dataset.get_unlabeled_item(item)


def set_tta_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_checkpoint_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def resolve_checkpoint_data_path(value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def restore_lodo_model(checkpoint_path: Path, device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise ValueError(f"Checkpoint is missing model_state: {checkpoint_path}")
    model_cfg = SimpleNamespace(**payload["model"])
    data_cfg = payload["data"]
    model = build_model(
        model_cfg,
        in_channels=int(data_cfg["in_channels"]),
        input_samples=int(data_cfg["input_samples"]),
        n_periods=int(data_cfg["n_periods"]),
    ).to(device)
    model.load_state_dict(payload["model_state"])
    return model, payload


def build_checkpoint_dataset(payload: dict[str, Any], manifest_path: Path, *, split: str) -> SleepSequenceDataset:
    data = payload["data"]
    if split == "train":
        stride = data.get("train_sequence_stride")
    elif split == "val":
        stride = data.get("val_sequence_stride")
    else:
        stride = data.get("test_sequence_stride")
    stride = stride or data.get("sequence_stride") or data["n_periods"]
    return SleepSequenceDataset(
        manifest_path=manifest_path,
        signal_key=str(data.get("signal_key", "x")),
        label_key=str(data.get("label_key", "y")),
        input_channels=int(data.get("in_channels", 1)),
        input_samples=int(data.get("input_samples", 3000)),
        n_periods=int(data.get("n_periods", 1)),
        sequence_stride=int(stride),
        signal_scales={str(key): float(value) for key, value in data.get("signal_scales", {}).items()},
    )


def build_checkpoint_concat_dataset(
    payload: dict[str, Any],
    manifest_paths: list[Path],
    *,
    split: str,
) -> Dataset:
    datasets = [build_checkpoint_dataset(payload, path, split=split) for path in manifest_paths]
    if not datasets:
        raise ValueError("manifest_paths must not be empty")
    return datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)


def iter_subject_loaders(
    dataset: SleepSequenceDataset,
    *,
    batch_size: int,
    num_workers: int,
) -> Iterator[tuple[str, DataLoader]]:
    grouped: OrderedDict[str, list[int]] = OrderedDict()
    for item_idx, (record_idx, _start_idx) in enumerate(dataset.index):
        subject_id = dataset.records[record_idx].subject_id
        grouped.setdefault(subject_id, []).append(item_idx)
    for subject_id, indices in grouped.items():
        yield subject_id, DataLoader(
            Subset(dataset, indices),
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )


def validate_prediction_temporal_order(predictions: pd.DataFrame) -> dict[str, Any]:
    required = {"subject_id", "recording_id", "epoch_idx"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"Prediction table is missing temporal-order columns: {sorted(missing)}")
    duplicate_count = int(predictions.duplicated(["subject_id", "recording_id", "epoch_idx"]).sum())
    non_monotonic: list[dict[str, str]] = []
    for (subject_id, recording_id), group in predictions.groupby(
        ["subject_id", "recording_id"], sort=False
    ):
        epochs = group["epoch_idx"].to_numpy(dtype=np.int64)
        if len(epochs) > 1 and not np.all(np.diff(epochs) > 0):
            non_monotonic.append(
                {"subject_id": str(subject_id), "recording_id": str(recording_id)}
            )
    result = {
        "rows": int(len(predictions)),
        "subjects": int(predictions["subject_id"].nunique()),
        "recordings": int(predictions["recording_id"].nunique()),
        "duplicate_epoch_rows": duplicate_count,
        "non_monotonic_recordings": non_monotonic,
        "passed": duplicate_count == 0 and not non_monotonic,
    }
    if not result["passed"]:
        raise RuntimeError(f"Temporal-order validation failed: {result}")
    return result


def _metrics_from_predictions(predictions: pd.DataFrame, num_classes: int, aggregation: str) -> MetricBundle:
    return compute_metrics_from_predictions(
        predictions,
        num_classes=num_classes,
        aggregation=aggregation,
    )


def _extract_label_free_batch_predictions(
    logits: torch.Tensor,
    batch: dict[str, Any],
    *,
    num_classes: int,
) -> pd.DataFrame:
    """Build prediction rows without reading ``batch['y']``."""
    probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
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
            row: dict[str, Any] = {
                "subject_id": subject_ids[batch_idx],
                "recording_id": recording_ids[batch_idx],
                "epoch_idx": int(epoch_idx[batch_idx, step_idx]),
                "y_pred": int(y_pred[batch_idx, step_idx]),
            }
            for class_idx in range(num_classes):
                label = ["W", "N1", "N2", "N3", "REM"][class_idx] if class_idx < 5 else class_idx
                row[f"prob_{label}"] = float(probs[batch_idx, step_idx, class_idx])
            rows.append(row)
    return pd.DataFrame.from_records(rows)


def _attach_target_labels_for_final_metrics(
    predictions: pd.DataFrame,
    dataset: SleepSequenceDataset,
    *,
    batch_size: int,
    num_workers: int,
) -> pd.DataFrame:
    """Read target labels after all alignment/adaptation forwards are complete."""
    rows: list[dict[str, Any]] = []
    for _subject_id, loader in iter_subject_loaders(
        dataset, batch_size=batch_size, num_workers=num_workers
    ):
        for batch in loader:
            y_true = batch["y"].detach().cpu().numpy()
            epoch_idx = batch["epoch_idx"].detach().cpu().numpy()
            valid_mask = batch["valid_mask"].detach().cpu().numpy().astype(bool)
            subject_ids = [str(item) for item in batch["subject_id"]]
            recording_ids = [str(item) for item in batch["recording_id"]]
            for batch_idx in range(len(subject_ids)):
                for step_idx in range(y_true.shape[1]):
                    if valid_mask[batch_idx, step_idx]:
                        rows.append(
                            {
                                "subject_id": subject_ids[batch_idx],
                                "recording_id": recording_ids[batch_idx],
                                "epoch_idx": int(epoch_idx[batch_idx, step_idx]),
                                "y_true": int(y_true[batch_idx, step_idx]),
                            }
                        )
    labels = pd.DataFrame.from_records(rows)
    keys = ["subject_id", "recording_id", "epoch_idx"]
    result = predictions.merge(labels, on=keys, how="left", sort=False, validate="one_to_one")
    if result["y_true"].isna().any():
        raise RuntimeError("Final metric pass could not attach every target label.")
    result["y_true"] = result["y_true"].astype(np.int64)
    columns = keys + ["y_true", "y_pred"] + [
        column for column in result.columns if column.startswith("prob_")
    ]
    return result[columns]


def evaluate_source_only_subjectwise(
    model: nn.Module,
    dataset: SleepSequenceDataset,
    device: torch.device,
    *,
    num_classes: int,
    batch_size: int,
    num_workers: int,
    aggregation: str,
    desc: str,
) -> tuple[MetricBundle, pd.DataFrame]:
    model.eval()
    frames: list[pd.DataFrame] = []
    subject_loaders = list(iter_subject_loaders(dataset, batch_size=batch_size, num_workers=num_workers))
    with torch.no_grad():
        for _subject_id, loader in tqdm(subject_loaders, desc=desc, leave=False):
            for batch in loader:
                logits = model(batch["x"].to(device))
                frames.append(extract_batch_predictions(logits, batch, num_classes=num_classes))
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return _metrics_from_predictions(predictions, num_classes, aggregation), predictions


def evaluate_source_only_reference_order(
    model: nn.Module,
    dataset: SleepSequenceDataset,
    device: torch.device,
    *,
    num_classes: int,
    batch_size: int,
    num_workers: int,
    aggregation: str,
    desc: str,
) -> tuple[MetricBundle, pd.DataFrame]:
    """Reproduce training-time source-only evaluation in global manifest order."""
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    metrics, _loss, predictions = evaluate_classifier(
        model,
        loader,
        device,
        num_classes=num_classes,
        criterion=None,
        desc=desc,
        aggregation=aggregation,
    )
    return metrics, predictions


def _resolved_alignment_anchor_path(config: SpectralAlignmentConfig, *, run_name: str) -> Path:
    value = config.anchor_path.format(run=run_name)
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def evaluate_spectral_aligned(
    source_model: nn.Module,
    dataset: SleepSequenceDataset,
    device: torch.device,
    *,
    run_name: str,
    alignment: SpectralAlignmentConfig,
    sampling_rate: float,
    num_classes: int,
    batch_size: int,
    num_workers: int,
    aggregation: str,
    adaptation_scope: str,
    desc: str,
    learning_rate: float,
    steps_per_batch: int,
    weight_decay: float,
    prediction_timing: str = "post_update",
    entropy_margin: float | None = None,
    min_batch_entropy: float | None = None,
    parameter_scope: str = "bn_affine",
    l2sp_weight: float = 0.0,
    gradient_clip_norm: float | None = None,
) -> tuple[MetricBundle, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate an enabled spectral branch before source/BN-stats/Tent.

    The adaptation path receives only signal samples and ``valid_mask``. Labels
    are passed to the existing prediction-table code only after both raw and
    aligned forward passes have completed, solely for downstream metrics.
    """
    if not alignment.enabled:
        raise ValueError("evaluate_spectral_aligned requires spectral_alignment.enabled=true")
    anchor_path = _resolved_alignment_anchor_path(alignment, run_name=run_name)
    aligner = SpectralAnchorAligner.from_npz(
        anchor_path,
        sampling_rate=sampling_rate,
        alpha=alignment.alpha,
        gain_min=alignment.gain_min,
        gain_max=alignment.gain_max,
        gain_smoothing_bins=alignment.gain_smoothing_bins,
        distance_temperature=alignment.distance_temperature,
        target_psd_mode=alignment.target_psd_mode,
        history_window_epochs=alignment.history_window_epochs,
        ema_decay=alignment.ema_decay,
        welch_nperseg=alignment.welch_nperseg,
        welch_overlap=alignment.welch_overlap,
        eps=alignment.eps,
    )
    raw_model = deepcopy(source_model).to(device).eval()
    adapter = None
    if alignment.mode == "align_only":
        aligned_model = deepcopy(source_model).to(device).eval()
        bn_layers = sum(1 for module in aligned_model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm))
        parameter_count = 0
    elif alignment.mode == "align_bn_stats":
        aligned_model = deepcopy(source_model).to(device)
        configure_model_for_bn_stats(aligned_model, affine_trainable=False)
        bn_layers = sum(1 for module in aligned_model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm))
        parameter_count = 0
    elif alignment.mode == "align_tent":
        adapter, bn_layers, parameter_count = build_tent_adapter(
            source_model,
            learning_rate=learning_rate,
            steps_per_batch=steps_per_batch,
            weight_decay=weight_decay,
            device=device,
            prediction_timing=prediction_timing,
            entropy_margin=entropy_margin,
            min_batch_entropy=min_batch_entropy,
            parameter_scope=parameter_scope,
            l2sp_weight=l2sp_weight,
            gradient_clip_norm=gradient_clip_norm,
        )
        aligned_model = adapter.model
        if adaptation_scope == "continuous_subjects":
            adapter.reset()
    else:  # validated by config loader; defensive for direct callers
        raise ValueError(f"Unsupported spectral alignment mode: {alignment.mode}")

    frames: list[pd.DataFrame] = []
    traces: list[dict[str, Any]] = []
    inference_dataset = _LabelFreeDatasetView(dataset)
    subject_loaders = list(
        iter_subject_loaders(inference_dataset, batch_size=batch_size, num_workers=num_workers)
    )
    global_batch_idx = 0
    for subject_id, loader in tqdm(subject_loaders, desc=desc, leave=False):
        reset_alignment = adaptation_scope == "subject_reset" or not alignment.preserve_state_across_subjects
        if reset_alignment:
            aligner.reset()
        if adapter is not None and adaptation_scope == "subject_reset":
            adapter.reset()
        for batch_idx, batch in enumerate(loader):
            valid_mask = batch.get("valid_mask")
            mask_device = valid_mask.to(device) if isinstance(valid_mask, torch.Tensor) else None
            raw_x = batch["x"].to(device)
            aligned_x, alignment_diag = aligner.align(raw_x, valid_mask=mask_device)
            with torch.no_grad():
                raw_logits = raw_model(raw_x)
            if adapter is None:
                with torch.no_grad():
                    aligned_logits = aligned_model(aligned_x)
                updated = False
                reason = "spectral_alignment_only" if alignment.mode == "align_only" else "spectral_alignment_bn_stats"
                steps_completed = 0
                entropy_before_update = float(
                    (-(aligned_logits.softmax(-1) * aligned_logits.log_softmax(-1)).sum(-1).mean()).item()
                )
                update_count = 0
            else:
                aligned_logits = adapter(aligned_x, valid_mask=mask_device)
                state = adapter.last_step
                updated = bool(state.updated)
                reason = state.reason
                steps_completed = int(state.steps_completed)
                entropy_before_update = state.entropy
                update_count = int(adapter.update_count)
            fused_logits = fuse_prediction_logits(
                raw_logits,
                aligned_logits,
                aligned_weight=alignment.aligned_probability_weight,
            )
            prediction_log = probability_diagnostics(
                raw_logits, aligned_logits, valid_mask=mask_device
            )
            frames.append(
                _extract_label_free_batch_predictions(
                    fused_logits, batch, num_classes=num_classes
                )
            )
            valid_examples = int(mask_device.sum().item()) if mask_device is not None else int(raw_x.shape[0])
            traces.append(
                {
                    "global_batch_idx": int(global_batch_idx),
                    "subject_id": str(subject_id),
                    "batch_idx": int(batch_idx),
                    "valid_epochs": valid_examples,
                    "updated": updated,
                    "reason": reason,
                    "steps_completed": steps_completed,
                    "update_count": update_count,
                    "spectral_alignment_mode": alignment.mode,
                    "aligned_probability_weight": alignment.aligned_probability_weight,
                    "alignment_state_reset": bool(reset_alignment and batch_idx == 0),
                    **alignment_diag.to_trace(),
                    **prediction_log,
                }
            )
            global_batch_idx += 1
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    # This second, final pass is the only place this evaluation reads target
    # labels. They cannot affect alignment, branch fusion, BN statistics or Tent.
    predictions = _attach_target_labels_for_final_metrics(
        predictions,
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    trace = pd.DataFrame.from_records(traces)
    metrics = _metrics_from_predictions(predictions, num_classes, aggregation)
    return metrics, predictions, trace, {
        "spectral_alignment_enabled": True,
        "spectral_alignment_mode": alignment.mode,
        "spectral_anchor_path": str(anchor_path),
        "spectral_alignment_uses_target_labels": False,
        "aligned_probability_weight": alignment.aligned_probability_weight,
        "preserve_state_across_subjects": alignment.preserve_state_across_subjects,
        "bn_layers": bn_layers,
        "trainable_parameters": parameter_count,
        "prediction_timing": prediction_timing if adapter is not None else "forward_only",
        "adaptation_scope": adaptation_scope,
    }


def estimate_fisher_from_dataset(
    source_model: nn.Module,
    dataset: Dataset,
    device: torch.device,
    *,
    batch_size: int,
    num_workers: int,
    max_examples: int,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, int]]:
    model = deepcopy(source_model).to(device)
    configure_model_for_eata(model, bn_affine_only=True)
    trainable_names = {
        name
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    if not trainable_names:
        raise RuntimeError("EATA Fisher estimation found no trainable BatchNorm affine parameters.")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    accumulators: dict[str, torch.Tensor] = {}
    processed_batches = 0
    processed_examples = 0
    for batch in loader:
        x = batch["x"].to(device)
        valid_mask = batch.get("valid_mask")
        mask_device = valid_mask.to(device) if isinstance(valid_mask, torch.Tensor) else None
        logits = model(x)
        valid_logits = EATAAdapter._flatten_valid_logits(logits, valid_mask=mask_device)
        valid_examples = int(valid_logits.shape[0])
        if valid_examples == 0:
            model.zero_grad(set_to_none=True)
            continue
        pseudo_targets = valid_logits.detach().argmax(dim=-1)
        loss = F.cross_entropy(valid_logits, pseudo_targets)
        model.zero_grad(set_to_none=True)
        loss.backward()
        processed_batches += 1
        processed_examples += valid_examples
        for name, parameter in model.named_parameters():
            if name not in trainable_names or parameter.grad is None:
                continue
            grad_sq = parameter.grad.detach().clone() ** 2
            accumulators[name] = grad_sq if name not in accumulators else accumulators[name] + grad_sq
        model.zero_grad(set_to_none=True)
        if processed_examples >= max_examples:
            break
    if processed_batches == 0:
        raise RuntimeError("EATA Fisher estimation did not process any valid source examples.")
    fishers = {
        name: (
            accumulator / float(processed_batches),
            parameter.detach().clone(),
        )
        for name, parameter in model.named_parameters()
        if name in accumulators
        for accumulator in [accumulators[name]]
    }
    return fishers, {
        "fisher_batches": int(processed_batches),
        "fisher_examples": int(processed_examples),
        "fisher_parameters": int(sum(tensor[0].numel() for tensor in fishers.values())),
    }


def estimate_fisher_from_checkpoint(
    source_model: nn.Module,
    payload: dict[str, Any],
    device: torch.device,
    *,
    batch_size: int,
    num_workers: int,
    max_examples: int,
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, int]]:
    train_manifests = payload["data"].get("train_manifests", ())
    if not train_manifests:
        raise ValueError("Checkpoint is missing data.train_manifests required for EATA Fisher estimation.")
    manifest_paths = [resolve_checkpoint_data_path(value) for value in train_manifests]
    dataset = build_checkpoint_concat_dataset(payload, manifest_paths, split="train")
    return estimate_fisher_from_dataset(
        source_model,
        dataset,
        device,
        batch_size=batch_size,
        num_workers=num_workers,
        max_examples=max_examples,
    )


def build_tent_adapter(
    source_model: nn.Module,
    *,
    learning_rate: float,
    steps_per_batch: int,
    weight_decay: float,
    device: torch.device,
    prediction_timing: str = "post_update",
    entropy_margin: float | None = None,
    min_batch_entropy: float | None = None,
    epoch_gate_freeze_fraction: float | None = None,
    epoch_gate_history_window: int = 512,
    epoch_gate_min_history: int = 64,
    probe_gate_mode: str = "off",
    probe_acceptance_threshold: float = 0.0,
    probe_gain_threshold: float | None = None,
    probe_acceptance_rule: str = "gain_ratio",
    probe_drift_metric: str = "js",
    probe_buffer_sequences: int = 8,
    probe_min_sequences: int = 4,
    probe_eval_sequences: int = 4,
    probe_samples_per_batch: int = 1,
    sequence_consistency_weight: float = 0.0,
    sequence_consistency_metric: str = "transition",
    sequence_weighting_mode: str = "off",
    sequence_entropy_quantile: float | None = None,
    sequence_js_threshold: float | None = None,
    sequence_soft_entropy_temperature: float = 0.5,
    sequence_soft_js_temperature: float = 0.02,
    sequence_min_selected_examples: int = 1,
    sequence_memory_mode: str = "off",
    sequence_memory_threshold: float | None = None,
    sequence_memory_momentum: float = 0.05,
    sequence_memory_warmup_batches: int = 4,
    sequence_teacher_weight: float = 0.0,
    class_balanced_entropy: bool = False,
    class_balanced_teacher: bool = False,
    parameter_scope: str = "bn_affine",
    bn_stats_mode: str = "target",
    bn_stats_ema_momentum: float = 0.1,
    bn_stats_virtual_batches: int = 2,
    psd_target_learning_rate: float | None = None,
    l2sp_weight: float = 0.0,
    gradient_clip_norm: float | None = None,
) -> tuple[TentAdapter, int, int]:
    model = deepcopy(source_model).to(device)
    configure_model_for_tent(
        model,
        parameter_scope=parameter_scope,
        bn_stats_mode=bn_stats_mode,
        bn_stats_ema_momentum=bn_stats_ema_momentum,
        bn_stats_virtual_batches=bn_stats_virtual_batches,
    )
    optimizer_params: list[nn.Parameter] | list[dict[str, Any]]
    if psd_target_learning_rate is not None and parameter_scope == "psd_target_and_bn_affine":
        psd_params = list(dict.fromkeys(collect_psd_target_params(model)))
        bn_params = list(dict.fromkeys(collect_bn_affine_params(model)))
        optimizer_params = [
            {"params": psd_params, "lr": float(psd_target_learning_rate)},
            {"params": bn_params, "lr": float(learning_rate)},
        ]
        unique_params = list(dict.fromkeys([*psd_params, *bn_params]))
    else:
        params = collect_tent_params(model, parameter_scope=parameter_scope)
        unique_params = list(dict.fromkeys(params))
        optimizer_params = unique_params
    if not unique_params:
        raise RuntimeError(f"Tent found no trainable parameters for scope={parameter_scope!r}.")
    optimizer = torch.optim.Adam(optimizer_params, lr=learning_rate, weight_decay=weight_decay)
    adapter = TentAdapter(
        model,
        optimizer,
        steps_per_batch=steps_per_batch,
        episodic=False,
        prediction_timing=prediction_timing,
        entropy_margin=entropy_margin,
        min_batch_entropy=min_batch_entropy,
        epoch_gate_freeze_fraction=epoch_gate_freeze_fraction,
        epoch_gate_history_window=epoch_gate_history_window,
        epoch_gate_min_history=epoch_gate_min_history,
        probe_gate_mode=probe_gate_mode,
        probe_acceptance_threshold=probe_acceptance_threshold,
        probe_gain_threshold=probe_gain_threshold,
        probe_acceptance_rule=probe_acceptance_rule,
        probe_drift_metric=probe_drift_metric,
        probe_buffer_sequences=probe_buffer_sequences,
        probe_min_sequences=probe_min_sequences,
        probe_eval_sequences=probe_eval_sequences,
        probe_samples_per_batch=probe_samples_per_batch,
        sequence_consistency_weight=sequence_consistency_weight,
        sequence_consistency_metric=sequence_consistency_metric,
        sequence_weighting_mode=sequence_weighting_mode,
        sequence_entropy_quantile=sequence_entropy_quantile,
        sequence_js_threshold=sequence_js_threshold,
        sequence_soft_entropy_temperature=sequence_soft_entropy_temperature,
        sequence_soft_js_temperature=sequence_soft_js_temperature,
        sequence_min_selected_examples=sequence_min_selected_examples,
        sequence_memory_mode=sequence_memory_mode,
        sequence_memory_threshold=sequence_memory_threshold,
        sequence_memory_momentum=sequence_memory_momentum,
        sequence_memory_warmup_batches=sequence_memory_warmup_batches,
        sequence_teacher_weight=sequence_teacher_weight,
        class_balanced_entropy=class_balanced_entropy,
        class_balanced_teacher=class_balanced_teacher,
        l2sp_weight=l2sp_weight,
        gradient_clip_norm=gradient_clip_norm,
    )
    bn_layers = sum(1 for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm))
    parameter_count = int(sum(parameter.numel() for parameter in unique_params))
    return adapter, bn_layers, parameter_count


def build_eata_adapter(
    source_model: nn.Module,
    *,
    learning_rate: float,
    steps_per_batch: int,
    weight_decay: float,
    device: torch.device,
    fishers: dict[str, tuple[torch.Tensor, torch.Tensor]],
    fisher_alpha: float,
    entropy_margin: float | None,
    redundancy_margin: float,
    probs_momentum: float,
    sequence_consistency_weight: float = 0.0,
    sequence_consistency_metric: str = "transition",
    parameter_scope: str = "bn_affine",
    bn_stats_mode: str = "target",
    prediction_timing: str = "post_update",
) -> tuple[EATAAdapter, int, int]:
    model = deepcopy(source_model).to(device)
    configure_model_for_tent(model, parameter_scope=parameter_scope, bn_stats_mode=bn_stats_mode)
    params = collect_tent_params(model, parameter_scope=parameter_scope)
    unique_params = list(dict.fromkeys(params))
    if not unique_params:
        raise RuntimeError(f"EATA found no trainable parameters for scope {parameter_scope!r}.")
    optimizer = torch.optim.Adam(unique_params, lr=learning_rate, weight_decay=weight_decay)
    adapter = EATAAdapter(
        model,
        optimizer,
        fishers=fishers,
        fisher_alpha=fisher_alpha,
        steps_per_batch=steps_per_batch,
        episodic=False,
        entropy_margin=entropy_margin,
        redundancy_margin=redundancy_margin,
        probs_momentum=probs_momentum,
        sequence_consistency_weight=sequence_consistency_weight,
        sequence_consistency_metric=sequence_consistency_metric,
        prediction_timing=prediction_timing,
    )
    bn_layers = sum(1 for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm))
    parameter_count = int(sum(parameter.numel() for parameter in unique_params))
    return adapter, bn_layers, parameter_count


def build_sar_adapter(
    source_model: nn.Module,
    *,
    learning_rate: float,
    steps_per_batch: int,
    weight_decay: float,
    device: torch.device,
    num_classes: int,
    rho: float,
    margin_factor: float | None,
    reset_constant_em: float,
    sequence_consistency_weight: float = 0.0,
    sequence_consistency_metric: str = "transition",
    parameter_scope: str = "bn_affine",
    bn_stats_mode: str = "target",
    prediction_timing: str = "post_update",
) -> tuple[SARAdapter, int, int]:
    model = deepcopy(source_model).to(device)
    configure_model_for_tent(model, parameter_scope=parameter_scope, bn_stats_mode=bn_stats_mode)
    params = collect_tent_params(model, parameter_scope=parameter_scope)
    unique_params = list(dict.fromkeys(params))
    if not unique_params:
        raise RuntimeError(f"SAR found no trainable parameters for scope {parameter_scope!r}.")
    optimizer = SAMOptimizer(
        unique_params,
        torch.optim.Adam,
        lr=learning_rate,
        weight_decay=weight_decay,
        rho=rho,
    )
    adapter = SARAdapter(
        model,
        optimizer,
        margin_e0=(
            None
            if margin_factor is None
            else float(margin_factor) * float(np.log(max(2, num_classes)))
        ),
        reset_constant_em=reset_constant_em,
        steps_per_batch=steps_per_batch,
        episodic=False,
        sequence_consistency_weight=sequence_consistency_weight,
        sequence_consistency_metric=sequence_consistency_metric,
        prediction_timing=prediction_timing,
    )
    bn_layers = sum(1 for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm))
    parameter_count = int(sum(parameter.numel() for parameter in unique_params))
    return adapter, bn_layers, parameter_count


def _gate_trace_fields(
    *,
    valid: int,
    selected: int,
    entropy_margin: float | None,
    batch_entropy_all: float | None = None,
    min_batch_entropy: float | None = None,
    overconfidence_blocked: bool = False,
) -> dict[str, Any]:
    return {
        "gate_enabled": entropy_margin is not None,
        "gate_entropy_margin": entropy_margin,
        "gate_valid_examples": int(valid),
        "gate_selected_examples": int(selected),
        "gate_rejected_examples": int(valid - selected),
        "gate_selection_rate": None if valid == 0 else float(selected / valid),
        "batch_entropy_all": batch_entropy_all,
        "min_batch_entropy": min_batch_entropy,
        "overconfidence_blocked": bool(overconfidence_blocked),
    }


def _gate_info(trace: pd.DataFrame, *, entropy_margin: float | None) -> dict[str, Any]:
    valid = int(trace["gate_valid_examples"].sum()) if not trace.empty else 0
    selected = int(trace["gate_selected_examples"].sum()) if not trace.empty else 0
    return {
        "gate_enabled": entropy_margin is not None,
        "gate_entropy_margin": entropy_margin,
        "gate_valid_examples": valid,
        "gate_selected_examples": selected,
        "gate_rejected_examples": valid - selected,
        "gate_selection_rate": None if valid == 0 else float(selected / valid),
        "min_batch_entropy": (
            None
            if trace.empty or "min_batch_entropy" not in trace or trace["min_batch_entropy"].dropna().empty
            else float(trace["min_batch_entropy"].dropna().iloc[0])
        ),
        "overconfidence_blocked_batches": (
            0
            if trace.empty or "overconfidence_blocked" not in trace
            else int(trace["overconfidence_blocked"].astype(bool).sum())
        ),
    }


def _epoch_gate_trace_fields(state: Any) -> dict[str, Any]:
    return {
        "epoch_gate_frozen_examples": int(state.epoch_gate_frozen_examples),
        "epoch_gate_ready_examples": int(state.epoch_gate_ready_examples),
        "epoch_gate_history_size": int(state.epoch_gate_history_size),
        "epoch_gate_ready_classes": int(state.epoch_gate_ready_classes),
        "epoch_gate_thresholds": json.dumps(state.epoch_gate_thresholds, sort_keys=True),
        "epoch_gate_history_sizes": json.dumps(state.epoch_gate_history_sizes, sort_keys=True),
        "epoch_gate_frozen_counts": json.dumps(state.epoch_gate_frozen_counts, sort_keys=True),
    }


def _attach_epoch_gate_predictions(frame: pd.DataFrame, adapter: TentAdapter) -> pd.DataFrame:
    entropies = adapter.last_epoch_gate_entropies
    if entropies is None:
        return frame
    values = entropies.detach().cpu().numpy()
    if len(frame) != len(values):
        raise RuntimeError(
            f"Epoch gate produced {len(values)} valid decisions for {len(frame)} predictions."
        )
    ready = adapter.last_epoch_gate_ready_mask
    selected = adapter.last_epoch_gate_selected_mask
    classes = adapter.last_epoch_gate_classes
    thresholds = adapter.last_epoch_gate_thresholds
    frame = frame.copy()
    frame["entropy_pre_update"] = values
    frame["predicted_class_pre_update"] = classes.detach().cpu().numpy()
    frame["epoch_gate_ready"] = ready.detach().cpu().numpy()
    frame["epoch_gate_selected_for_update"] = selected.detach().cpu().numpy()
    frame["epoch_gate_frozen"] = (~selected).detach().cpu().numpy()
    frame["epoch_gate_threshold"] = thresholds.detach().cpu().numpy()
    return frame


def _attach_probe_predictions(frame: pd.DataFrame, batch: dict[str, Any], adapter: TentAdapter) -> pd.DataFrame:
    if adapter.probe_gate_mode == "off":
        return frame
    outputs = adapter.last_pre_update_outputs
    if outputs is None:
        return frame
    pre = extract_batch_predictions(outputs, batch, num_classes=len([c for c in frame if c.startswith("prob_")]))
    if len(pre) != len(frame):
        raise RuntimeError(f"Probe pre-update predictions have {len(pre)} rows for {len(frame)} outputs.")
    frame = frame.copy()
    frame["y_pred_pre_update"] = pre["y_pred"].to_numpy()
    return frame


def _probe_trace_fields(state: Any, prediction_frame: pd.DataFrame) -> dict[str, Any]:
    fields = {
        "probe_buffer_size": int(state.probe_buffer_size),
        "probe_ready": bool(state.probe_ready),
        "probe_entropy_pre": state.probe_entropy_pre,
        "probe_entropy_post": state.probe_entropy_post,
        "probe_gain": state.probe_gain,
        "probe_drift": state.probe_drift,
        "probe_ratio": state.probe_ratio,
        "probe_would_accept": state.probe_would_accept,
        "probe_candidate_accepted": state.probe_candidate_accepted,
        "probe_rolled_back": bool(state.probe_rolled_back),
        "sequence_consistency_loss": state.sequence_consistency_loss,
        "sequence_selected_examples": state.sequence_selected_examples,
        "sequence_rejected_examples": state.sequence_rejected_examples,
        "sequence_mean_weight": state.sequence_mean_weight,
        "sequence_memory_ready": state.sequence_memory_ready,
        "sequence_memory_batches": state.sequence_memory_batches,
        "sequence_memory_drift": state.sequence_memory_drift,
        "sequence_teacher_loss": state.sequence_teacher_loss,
        "batch_pre_correct_to_post_wrong": None,
        "batch_pre_wrong_to_post_correct": None,
        "batch_post_minus_pre_correct": None,
    }
    if "y_pred_pre_update" in prediction_frame and not prediction_frame.empty:
        truth = prediction_frame["y_true"].to_numpy()
        pre_correct = prediction_frame["y_pred_pre_update"].to_numpy() == truth
        post_correct = prediction_frame["y_pred"].to_numpy() == truth
        fields["batch_pre_correct_to_post_wrong"] = int((pre_correct & ~post_correct).sum())
        fields["batch_pre_wrong_to_post_correct"] = int((~pre_correct & post_correct).sum())
        fields["batch_post_minus_pre_correct"] = int(post_correct.sum() - pre_correct.sum())
    return fields


def _source_anchor_subject_pass(
    anchor_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    num_classes: int,
) -> tuple[float, list[tuple[pd.DataFrame, int, float]]]:
    """Run a frozen source model over one subject without changing any model state."""
    anchor_model.eval()
    records: list[tuple[pd.DataFrame, int, float]] = []
    entropy_sum = 0.0
    valid_total = 0
    with torch.no_grad():
        for batch in loader:
            logits = anchor_model(batch["x"].to(device))
            valid_mask = batch.get("valid_mask")
            mask_device = valid_mask.to(device) if isinstance(valid_mask, torch.Tensor) else None
            valid_logits = flatten_valid_logits(logits, mask_device)
            valid_examples = int(valid_logits.shape[0])
            batch_entropy = (
                float(softmax_entropy(valid_logits).mean().item())
                if valid_examples > 0
                else float("nan")
            )
            if valid_examples > 0:
                entropy_sum += batch_entropy * valid_examples
                valid_total += valid_examples
            records.append(
                (
                    extract_batch_predictions(logits, batch, num_classes=num_classes),
                    valid_examples,
                    batch_entropy,
                )
            )
    subject_entropy = float("nan") if valid_total == 0 else float(entropy_sum / valid_total)
    return subject_entropy, records


def _current_model_subject_pass(
    current_model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    num_classes: int,
) -> tuple[float, list[tuple[pd.DataFrame, int, float]]]:
    """Score one subject with the current adapter model without updating it."""
    records: list[tuple[pd.DataFrame, int, float]] = []
    entropy_sum = 0.0
    valid_total = 0
    with torch.no_grad():
        for batch in loader:
            logits = current_model(batch["x"].to(device))
            valid_mask = batch.get("valid_mask")
            mask_device = valid_mask.to(device) if isinstance(valid_mask, torch.Tensor) else None
            valid_logits = flatten_valid_logits(logits, mask_device)
            valid_examples = int(valid_logits.shape[0])
            batch_entropy = (
                float(softmax_entropy(valid_logits).mean().item())
                if valid_examples > 0
                else float("nan")
            )
            if valid_examples > 0:
                entropy_sum += batch_entropy * valid_examples
                valid_total += valid_examples
            records.append(
                (
                    extract_batch_predictions(logits, batch, num_classes=num_classes),
                    valid_examples,
                    batch_entropy,
                )
            )
    subject_entropy = float("nan") if valid_total == 0 else float(entropy_sum / valid_total)
    return subject_entropy, records


def _source_subject_gate_info(
    trace: pd.DataFrame,
    *,
    threshold: float | None,
    z_threshold: float | None = None,
    domain_entropy_mean: float | None = None,
    domain_entropy_std: float | None = None,
) -> dict[str, Any]:
    if trace.empty or "source_subject_skipped" not in trace:
        total = 0
        skipped = 0
    else:
        subjects = trace.drop_duplicates("subject_id")
        total = int(len(subjects))
        skipped = int(subjects["source_subject_skipped"].astype(bool).sum())
    return {
        "source_subject_gate_enabled": threshold is not None or z_threshold is not None,
        "source_subject_entropy_threshold": threshold,
        "source_subject_entropy_z_threshold": z_threshold,
        "source_subject_domain_entropy_mean": domain_entropy_mean,
        "source_subject_domain_entropy_std": domain_entropy_std,
        "source_subjects_total": total,
        "source_subjects_skipped": skipped,
        "source_subject_skip_rate": None if total == 0 else float(skipped / total),
    }


def _current_subject_gate_info(
    trace: pd.DataFrame,
    *,
    z_threshold: float | None,
    warmup_subjects: int,
    history_window: int,
) -> dict[str, Any]:
    if trace.empty or "current_subject_skipped" not in trace:
        total = 0
        skipped = 0
    else:
        subjects = trace.drop_duplicates("subject_id")
        total = int(len(subjects))
        skipped = int(subjects["current_subject_skipped"].astype(bool).sum())
    return {
        "current_subject_gate_enabled": z_threshold is not None,
        "current_subject_entropy_z_threshold": z_threshold,
        "current_subject_entropy_z_warmup_subjects": int(warmup_subjects),
        "current_subject_entropy_z_history_window": int(history_window),
        "current_subjects_total": total,
        "current_subjects_skipped": skipped,
        "current_subject_skip_rate": None if total == 0 else float(skipped / total),
    }


def evaluate_bn_stats_subjectwise(
    source_model: nn.Module,
    dataset: SleepSequenceDataset,
    device: torch.device,
    *,
    num_classes: int,
    batch_size: int,
    num_workers: int,
    aggregation: str,
    desc: str,
) -> tuple[MetricBundle, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    model = deepcopy(source_model).to(device)
    configure_model_for_bn_stats(model, affine_trainable=False)
    bn_layers = sum(1 for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm))
    frames: list[pd.DataFrame] = []
    traces: list[dict[str, Any]] = []
    subject_loaders = list(iter_subject_loaders(dataset, batch_size=batch_size, num_workers=num_workers))
    with torch.no_grad():
        for subject_id, loader in tqdm(subject_loaders, desc=desc, leave=False):
            for batch_idx, batch in enumerate(loader):
                logits = model(batch["x"].to(device))
                valid_mask = batch.get("valid_mask")
                valid_examples = int(valid_mask.sum().item()) if isinstance(valid_mask, torch.Tensor) else int(batch["y"].numel())
                frames.append(extract_batch_predictions(logits, batch, num_classes=num_classes))
                traces.append(
                    {
                        "subject_id": subject_id,
                        "batch_idx": int(batch_idx),
                        "valid_epochs": valid_examples,
                        "updated": False,
                        "reason": "batch_stats_only",
                    }
                )
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    trace = pd.DataFrame.from_records(traces)
    metrics = _metrics_from_predictions(predictions, num_classes, aggregation)
    return metrics, predictions, trace, {"bn_layers": bn_layers, "trainable_parameters": 0}


def evaluate_bn_stats_continuous(
    source_model: nn.Module,
    dataset: SleepSequenceDataset,
    device: torch.device,
    *,
    num_classes: int,
    batch_size: int,
    num_workers: int,
    aggregation: str,
    desc: str,
) -> tuple[MetricBundle, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    model = deepcopy(source_model).to(device)
    configure_model_for_bn_stats(model, affine_trainable=False)
    bn_layers = sum(1 for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm))
    frames: list[pd.DataFrame] = []
    traces: list[dict[str, Any]] = []
    subject_loaders = list(iter_subject_loaders(dataset, batch_size=batch_size, num_workers=num_workers))
    global_batch_idx = 0
    with torch.no_grad():
        for subject_id, loader in tqdm(subject_loaders, desc=desc, leave=False):
            for subject_batch_idx, batch in enumerate(loader):
                logits = model(batch["x"].to(device))
                valid_mask = batch.get("valid_mask")
                valid_examples = int(valid_mask.sum().item()) if isinstance(valid_mask, torch.Tensor) else int(batch["y"].numel())
                frames.append(extract_batch_predictions(logits, batch, num_classes=num_classes))
                traces.append(
                    {
                        "global_batch_idx": int(global_batch_idx),
                        "subject_id": subject_id,
                        "batch_idx": int(subject_batch_idx),
                        "subject_batch_idx": int(subject_batch_idx),
                        "valid_epochs": valid_examples,
                        "updated": False,
                        "reason": "batch_stats_only",
                        "global_update_count": 0,
                    }
                )
                global_batch_idx += 1
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    trace = pd.DataFrame.from_records(traces)
    metrics = _metrics_from_predictions(predictions, num_classes, aggregation)
    return metrics, predictions, trace, {
        "bn_layers": bn_layers,
        "trainable_parameters": 0,
        "adaptation_scope": "continuous_subjects",
    }


def evaluate_sar_subjectwise(
    source_model: nn.Module,
    dataset: SleepSequenceDataset,
    device: torch.device,
    *,
    num_classes: int,
    learning_rate: float,
    batch_size: int,
    num_workers: int,
    steps_per_batch: int,
    weight_decay: float,
    aggregation: str,
    desc: str,
    rho: float,
    margin_factor: float | None,
    reset_constant_em: float,
    sequence_consistency_weight: float = 0.0,
    sequence_consistency_metric: str = "transition",
    parameter_scope: str = "bn_affine",
    bn_stats_mode: str = "target",
    prediction_timing: str = "post_update",
) -> tuple[MetricBundle, pd.DataFrame, pd.DataFrame, dict[str, int | float]]:
    adapter, bn_layers, parameter_count = build_sar_adapter(
        source_model,
        learning_rate=learning_rate,
        steps_per_batch=steps_per_batch,
        weight_decay=weight_decay,
        device=device,
        num_classes=num_classes,
        rho=rho,
        margin_factor=margin_factor,
        reset_constant_em=reset_constant_em,
        sequence_consistency_weight=sequence_consistency_weight,
        sequence_consistency_metric=sequence_consistency_metric,
        parameter_scope=parameter_scope,
        bn_stats_mode=bn_stats_mode,
        prediction_timing=prediction_timing,
    )
    frames: list[pd.DataFrame] = []
    traces: list[dict[str, Any]] = []
    subject_loaders = list(iter_subject_loaders(dataset, batch_size=batch_size, num_workers=num_workers))
    margin_e0 = (
        None
        if margin_factor is None
        else float(margin_factor) * float(np.log(max(2, num_classes)))
    )
    for subject_id, loader in tqdm(subject_loaders, desc=desc, leave=False):
        adapter.reset()
        for batch_idx, batch in enumerate(loader):
            valid_mask = batch.get("valid_mask")
            mask_device = valid_mask.to(device) if isinstance(valid_mask, torch.Tensor) else None
            logits = adapter(batch["x"].to(device), valid_mask=mask_device)
            frames.append(extract_batch_predictions(logits, batch, num_classes=num_classes))
            state = adapter.last_step
            traces.append(
                {
                    "subject_id": subject_id,
                    "batch_idx": int(batch_idx),
                    "valid_epochs": int(state.valid_examples),
                    "reliable_epochs_first": int(state.reliable_examples_first),
                    "reliable_epochs_second": int(state.reliable_examples_second),
                    "entropy_before_update": state.entropy_before_update,
                    "entropy_after_first_step": state.entropy_after_first_step,
                    "ema": state.ema,
                    "updated": bool(state.updated),
                    "reason": state.reason,
                    "steps_completed": int(state.steps_completed),
                    "subject_update_count": int(adapter.update_count),
                    "subject_recovery_count": int(adapter.recovery_count),
                    "learning_rate": float(learning_rate),
                    "rho": float(rho),
                    "margin_e0": margin_e0,
                    "recovery_reset": bool(state.recovery_reset),
                    "sequence_consistency_weight": float(sequence_consistency_weight),
                    "sequence_consistency_metric": sequence_consistency_metric,
                    "sequence_consistency_loss_first": state.sequence_consistency_loss_first,
                    "sequence_consistency_loss_second": state.sequence_consistency_loss_second,
                    "parameter_scope": parameter_scope,
                    "bn_stats_mode": bn_stats_mode,
                    "prediction_timing": prediction_timing,
                    **_gate_trace_fields(
                        valid=state.valid_examples,
                        selected=state.reliable_examples_first,
                        entropy_margin=margin_e0,
                    ),
                }
            )
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    trace = pd.DataFrame.from_records(traces)
    metrics = _metrics_from_predictions(predictions, num_classes, aggregation)
    return metrics, predictions, trace, {
        "bn_layers": bn_layers,
        "trainable_parameters": parameter_count,
        "rho": float(rho),
        "margin_e0": margin_e0,
        "reset_constant_em": float(reset_constant_em),
        "sequence_consistency_weight": float(sequence_consistency_weight),
        "sequence_consistency_metric": sequence_consistency_metric,
        "parameter_scope": parameter_scope,
        "bn_stats_mode": bn_stats_mode,
        "prediction_timing": prediction_timing,
        **psd_target_diagnostics(adapter.model),
        **_gate_info(trace, entropy_margin=margin_e0),
    }


def evaluate_eata_subjectwise(
    source_model: nn.Module,
    dataset: SleepSequenceDataset,
    device: torch.device,
    *,
    num_classes: int,
    learning_rate: float,
    batch_size: int,
    num_workers: int,
    steps_per_batch: int,
    weight_decay: float,
    aggregation: str,
    desc: str,
    fishers: dict[str, tuple[torch.Tensor, torch.Tensor]],
    fisher_alpha: float,
    entropy_margin: float | None,
    redundancy_margin: float,
    probs_momentum: float,
    sequence_consistency_weight: float = 0.0,
    sequence_consistency_metric: str = "transition",
    parameter_scope: str = "bn_affine",
    bn_stats_mode: str = "target",
    prediction_timing: str = "post_update",
) -> tuple[MetricBundle, pd.DataFrame, pd.DataFrame, dict[str, int | float | None]]:
    adapter, bn_layers, parameter_count = build_eata_adapter(
        source_model,
        learning_rate=learning_rate,
        steps_per_batch=steps_per_batch,
        weight_decay=weight_decay,
        device=device,
        fishers=fishers,
        fisher_alpha=fisher_alpha,
        entropy_margin=entropy_margin,
        redundancy_margin=redundancy_margin,
        probs_momentum=probs_momentum,
        sequence_consistency_weight=sequence_consistency_weight,
        sequence_consistency_metric=sequence_consistency_metric,
        parameter_scope=parameter_scope,
        bn_stats_mode=bn_stats_mode,
        prediction_timing=prediction_timing,
    )
    frames: list[pd.DataFrame] = []
    traces: list[dict[str, Any]] = []
    subject_loaders = list(iter_subject_loaders(dataset, batch_size=batch_size, num_workers=num_workers))
    resolved_margin = entropy_margin
    for subject_id, loader in tqdm(subject_loaders, desc=desc, leave=False):
        adapter.reset()
        for batch_idx, batch in enumerate(loader):
            valid_mask = batch.get("valid_mask")
            mask_device = valid_mask.to(device) if isinstance(valid_mask, torch.Tensor) else None
            logits = adapter(batch["x"].to(device), valid_mask=mask_device)
            frames.append(extract_batch_predictions(logits, batch, num_classes=num_classes))
            state = adapter.last_step
            traces.append(
                {
                    "subject_id": subject_id,
                    "batch_idx": int(batch_idx),
                    "valid_epochs": int(state.valid_examples),
                    "reliable_epochs": int(state.reliable_examples),
                    "selected_epochs": int(state.selected_examples),
                    "entropy_before_update": state.entropy,
                    "fisher_penalty": float(state.fisher_penalty),
                    "updated": bool(state.updated),
                    "reason": state.reason,
                    "steps_completed": int(state.steps_completed),
                    "subject_update_count": int(adapter.update_count),
                    "subject_reliable_count": int(adapter.reliable_count),
                    "subject_selected_count": int(adapter.selected_count),
                    "learning_rate": float(learning_rate),
                    "fisher_alpha": float(fisher_alpha),
                    "entropy_margin": resolved_margin,
                    "redundancy_margin": float(redundancy_margin),
                    "sequence_consistency_weight": float(sequence_consistency_weight),
                    "sequence_consistency_metric": sequence_consistency_metric,
                    "sequence_consistency_loss": state.sequence_consistency_loss,
                    "parameter_scope": parameter_scope,
                    "bn_stats_mode": bn_stats_mode,
                    "prediction_timing": prediction_timing,
                    **_gate_trace_fields(
                        valid=state.valid_examples,
                        selected=state.reliable_examples,
                        entropy_margin=resolved_margin,
                    ),
                }
            )
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    trace = pd.DataFrame.from_records(traces)
    metrics = _metrics_from_predictions(predictions, num_classes, aggregation)
    return metrics, predictions, trace, {
        "bn_layers": bn_layers,
        "trainable_parameters": parameter_count,
        "fisher_alpha": float(fisher_alpha),
        "entropy_margin": resolved_margin,
        "redundancy_margin": float(redundancy_margin),
        "probs_momentum": float(probs_momentum),
        "sequence_consistency_weight": float(sequence_consistency_weight),
        "sequence_consistency_metric": sequence_consistency_metric,
        "parameter_scope": parameter_scope,
        "bn_stats_mode": bn_stats_mode,
        "prediction_timing": prediction_timing,
        **psd_target_diagnostics(adapter.model),
        **_gate_info(trace, entropy_margin=resolved_margin),
    }


def evaluate_tent_subjectwise(
    source_model: nn.Module,
    dataset: SleepSequenceDataset,
    device: torch.device,
    *,
    num_classes: int,
    learning_rate: float,
    batch_size: int,
    num_workers: int,
    steps_per_batch: int,
    weight_decay: float,
    aggregation: str,
    desc: str,
    prediction_timing: str = "post_update",
    entropy_margin: float | None = None,
    min_batch_entropy: float | None = None,
    source_subject_entropy_threshold: float | None = None,
    source_subject_entropy_z_threshold: float | None = None,
    parameter_scope: str = "bn_affine",
    bn_stats_mode: str = "target",
    bn_stats_ema_momentum: float = 0.1,
    bn_stats_virtual_batches: int = 2,
    psd_target_learning_rate: float | None = None,
    sequence_consistency_weight: float = 0.0,
    sequence_consistency_metric: str = "transition",
    sequence_weighting_mode: str = "off",
    sequence_entropy_quantile: float | None = None,
    sequence_js_threshold: float | None = None,
    sequence_soft_entropy_temperature: float = 0.5,
    sequence_soft_js_temperature: float = 0.02,
    sequence_min_selected_examples: int = 1,
    sequence_memory_mode: str = "off",
    sequence_memory_threshold: float | None = None,
    sequence_memory_momentum: float = 0.05,
    sequence_memory_warmup_batches: int = 4,
    sequence_teacher_weight: float = 0.0,
    class_balanced_entropy: bool = False,
    class_balanced_teacher: bool = False,
    l2sp_weight: float = 0.0,
    gradient_clip_norm: float | None = None,
    max_updates_per_subject: int | None = None,
    min_update_epochs: int | None = None,
) -> tuple[MetricBundle, pd.DataFrame, pd.DataFrame, dict[str, int]]:
    if source_subject_entropy_threshold is not None and source_subject_entropy_z_threshold is not None:
        raise ValueError("Use either an absolute source-subject entropy threshold or a z-score threshold, not both.")
    adapter, bn_layers, parameter_count = build_tent_adapter(
        source_model,
        learning_rate=learning_rate,
        steps_per_batch=steps_per_batch,
        weight_decay=weight_decay,
        device=device,
        prediction_timing=prediction_timing,
        entropy_margin=entropy_margin,
        min_batch_entropy=min_batch_entropy,
        parameter_scope=parameter_scope,
        bn_stats_mode=bn_stats_mode,
        bn_stats_ema_momentum=bn_stats_ema_momentum,
        bn_stats_virtual_batches=bn_stats_virtual_batches,
        psd_target_learning_rate=psd_target_learning_rate,
        sequence_consistency_weight=sequence_consistency_weight,
        sequence_consistency_metric=sequence_consistency_metric,
        sequence_weighting_mode=sequence_weighting_mode,
        sequence_entropy_quantile=sequence_entropy_quantile,
        sequence_js_threshold=sequence_js_threshold,
        sequence_soft_entropy_temperature=sequence_soft_entropy_temperature,
        sequence_soft_js_temperature=sequence_soft_js_temperature,
        sequence_min_selected_examples=sequence_min_selected_examples,
        sequence_memory_mode=sequence_memory_mode,
        sequence_memory_threshold=sequence_memory_threshold,
        sequence_memory_momentum=sequence_memory_momentum,
        sequence_memory_warmup_batches=sequence_memory_warmup_batches,
        sequence_teacher_weight=sequence_teacher_weight,
        class_balanced_entropy=class_balanced_entropy,
        class_balanced_teacher=class_balanced_teacher,
        l2sp_weight=l2sp_weight,
        gradient_clip_norm=gradient_clip_norm,
    )
    frames: list[pd.DataFrame] = []
    traces: list[dict[str, Any]] = []
    source_anchor = deepcopy(source_model).to(device)
    source_anchor.eval()
    subject_loaders = list(iter_subject_loaders(dataset, batch_size=batch_size, num_workers=num_workers))
    anchor_cache: dict[str, tuple[float, list[tuple[pd.DataFrame, int, float]]]] = {}
    if source_subject_entropy_z_threshold is not None:
        for subject_id, loader in subject_loaders:
            anchor_cache[str(subject_id)] = _source_anchor_subject_pass(
                source_anchor, loader, device, num_classes=num_classes
            )
    finite_entropies = np.asarray(
        [value[0] for value in anchor_cache.values() if np.isfinite(value[0])],
        dtype=float,
    )
    domain_entropy_mean = None if finite_entropies.size == 0 else float(finite_entropies.mean())
    domain_entropy_std = None if finite_entropies.size == 0 else float(finite_entropies.std(ddof=0))
    for subject_id, loader in tqdm(subject_loaders, desc=desc, leave=False):
        adapter.reset()
        if str(subject_id) in anchor_cache:
            source_subject_entropy, anchor_records = anchor_cache[str(subject_id)]
        else:
            source_subject_entropy, anchor_records = _source_anchor_subject_pass(
                source_anchor, loader, device, num_classes=num_classes
            )
        source_subject_entropy_z = (
            None
            if domain_entropy_mean is None or domain_entropy_std is None or domain_entropy_std <= 1e-12
            else float((source_subject_entropy - domain_entropy_mean) / domain_entropy_std)
        )
        skip_subject = bool(
            np.isfinite(source_subject_entropy)
            and (
                (
                    source_subject_entropy_threshold is not None
                    and source_subject_entropy < source_subject_entropy_threshold
                )
                or (
                    source_subject_entropy_z_threshold is not None
                    and source_subject_entropy_z is not None
                    and source_subject_entropy_z < source_subject_entropy_z_threshold
                )
            )
        )
        if skip_subject:
            for batch_idx, (anchor_predictions, valid_examples, anchor_batch_entropy) in enumerate(anchor_records):
                frames.append(anchor_predictions)
                traces.append(
                    {
                        "subject_id": subject_id,
                        "batch_idx": int(batch_idx),
                        "valid_epochs": int(valid_examples),
                        "entropy_before_update": anchor_batch_entropy,
                        "updated": False,
                        "reason": "source_subject_entropy_below_threshold",
                        "steps_completed": 0,
                        "subject_update_count": 0,
                        "learning_rate": float(learning_rate),
                        "prediction_timing": "source_anchor",
                        "source_subject_entropy": source_subject_entropy,
                        "source_subject_entropy_threshold": source_subject_entropy_threshold,
                        "source_subject_entropy_z": source_subject_entropy_z,
                        "source_subject_entropy_z_threshold": source_subject_entropy_z_threshold,
                        "source_subject_domain_entropy_mean": domain_entropy_mean,
                        "source_subject_domain_entropy_std": domain_entropy_std,
                        "source_subject_skipped": True,
                        **_gate_trace_fields(
                            valid=valid_examples,
                            selected=0,
                            entropy_margin=entropy_margin,
                            batch_entropy_all=anchor_batch_entropy,
                            min_batch_entropy=min_batch_entropy,
                        ),
                    }
                )
            continue
        for batch_idx, batch in enumerate(loader):
            valid_mask = batch.get("valid_mask")
            mask_device = valid_mask.to(device) if isinstance(valid_mask, torch.Tensor) else None
            valid_examples = (
                int(mask_device.sum().item())
                if mask_device is not None
                else int(batch["y"].numel())
            )
            skip_reason = None
            if min_update_epochs is not None and valid_examples < min_update_epochs:
                skip_reason = "valid_epochs_below_min_update"
            elif (
                max_updates_per_subject is not None
                and int(adapter.update_count) >= max_updates_per_subject
            ):
                skip_reason = "max_subject_updates_reached"
            if skip_reason is None:
                logits = adapter(batch["x"].to(device), valid_mask=mask_device)
                state = adapter.last_step
                updated = bool(state.updated)
                reason = state.reason
                steps_completed = int(state.steps_completed)
                entropy = state.entropy
                gate_selected_examples = state.gate_selected_examples
                batch_entropy_all = state.batch_entropy_all
                overconfidence_blocked = state.overconfidence_blocked
            else:
                with torch.no_grad():
                    logits = adapter.model(batch["x"].to(device))
                valid_logits = flatten_valid_logits(logits, mask_device)
                entropy = (
                    None
                    if valid_logits.shape[0] == 0
                    else float(softmax_entropy(valid_logits).mean().detach().cpu().item())
                )
                updated = False
                reason = skip_reason
                steps_completed = 0
                gate_selected_examples = 0
                batch_entropy_all = entropy
                overconfidence_blocked = False
            frames.append(extract_batch_predictions(logits, batch, num_classes=num_classes))
            traces.append(
                {
                    "subject_id": subject_id,
                    "batch_idx": int(batch_idx),
                    "valid_epochs": int(valid_examples),
                    "entropy_before_update": entropy,
                    "updated": updated,
                    "reason": reason,
                    "steps_completed": steps_completed,
                    "subject_update_count": int(adapter.update_count),
                    "learning_rate": float(learning_rate),
                    "prediction_timing": prediction_timing,
                    "source_subject_entropy": source_subject_entropy,
                    "source_subject_entropy_threshold": source_subject_entropy_threshold,
                    "source_subject_entropy_z": source_subject_entropy_z,
                    "source_subject_entropy_z_threshold": source_subject_entropy_z_threshold,
                    "source_subject_domain_entropy_mean": domain_entropy_mean,
                    "source_subject_domain_entropy_std": domain_entropy_std,
                    "source_subject_skipped": False,
                    **_gate_trace_fields(
                        valid=valid_examples,
                        selected=gate_selected_examples,
                        entropy_margin=entropy_margin,
                        batch_entropy_all=batch_entropy_all,
                        min_batch_entropy=min_batch_entropy,
                        overconfidence_blocked=overconfidence_blocked,
                    ),
                    **psd_target_diagnostics(adapter.model),
                }
            )
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    trace = pd.DataFrame.from_records(traces)
    metrics = _metrics_from_predictions(predictions, num_classes, aggregation)
    return metrics, predictions, trace, {
        "bn_layers": bn_layers,
        "trainable_parameters": parameter_count,
        "prediction_timing": prediction_timing,
        "adaptation_scope": "subject_reset",
        "parameter_scope": parameter_scope,
        "bn_stats_mode": bn_stats_mode,
        "bn_stats_ema_momentum": bn_stats_ema_momentum,
        "bn_stats_virtual_batches": bn_stats_virtual_batches,
        "psd_target_learning_rate": psd_target_learning_rate,
        "l2sp_weight": float(l2sp_weight),
        "gradient_clip_norm": gradient_clip_norm,
        "max_updates_per_subject": max_updates_per_subject,
        "min_update_epochs": min_update_epochs,
        **psd_target_diagnostics(adapter.model),
        **_gate_info(trace, entropy_margin=entropy_margin),
        **_source_subject_gate_info(
            trace,
            threshold=source_subject_entropy_threshold,
            z_threshold=source_subject_entropy_z_threshold,
            domain_entropy_mean=domain_entropy_mean,
            domain_entropy_std=domain_entropy_std,
        ),
    }


def evaluate_tent_continuous(
    source_model: nn.Module,
    dataset: SleepSequenceDataset,
    device: torch.device,
    *,
    num_classes: int,
    learning_rate: float,
    batch_size: int,
    num_workers: int,
    steps_per_batch: int,
    weight_decay: float,
    aggregation: str,
    desc: str,
    prediction_timing: str = "post_update",
    entropy_margin: float | None = None,
    min_batch_entropy: float | None = None,
    source_subject_entropy_threshold: float | None = None,
    source_subject_entropy_z_threshold: float | None = None,
    current_subject_entropy_z_threshold: float | None = None,
    current_subject_entropy_z_warmup_subjects: int = 10,
    current_subject_entropy_z_history_window: int = 32,
    epoch_gate_freeze_fraction: float | None = None,
    epoch_gate_history_window: int = 512,
    epoch_gate_min_history: int = 64,
    probe_gate_mode: str = "off",
    probe_acceptance_threshold: float = 0.0,
    probe_gain_threshold: float | None = None,
    probe_acceptance_rule: str = "gain_ratio",
    probe_drift_metric: str = "js",
    probe_buffer_sequences: int = 8,
    probe_min_sequences: int = 4,
    probe_eval_sequences: int = 4,
    probe_samples_per_batch: int = 1,
    parameter_scope: str = "bn_affine",
    bn_stats_mode: str = "target",
    bn_stats_ema_momentum: float = 0.1,
    bn_stats_virtual_batches: int = 2,
    psd_target_learning_rate: float | None = None,
    sequence_consistency_weight: float = 0.0,
    sequence_consistency_metric: str = "transition",
    sequence_weighting_mode: str = "off",
    sequence_entropy_quantile: float | None = None,
    sequence_js_threshold: float | None = None,
    sequence_soft_entropy_temperature: float = 0.5,
    sequence_soft_js_temperature: float = 0.02,
    sequence_min_selected_examples: int = 1,
    sequence_memory_mode: str = "off",
    sequence_memory_threshold: float | None = None,
    sequence_memory_momentum: float = 0.05,
    sequence_memory_warmup_batches: int = 4,
    sequence_teacher_weight: float = 0.0,
    class_balanced_entropy: bool = False,
    class_balanced_teacher: bool = False,
    l2sp_weight: float = 0.0,
    gradient_clip_norm: float | None = None,
    max_updates_per_subject: int | None = None,
    min_update_epochs: int | None = None,
) -> tuple[MetricBundle, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    if source_subject_entropy_threshold is not None and source_subject_entropy_z_threshold is not None:
        raise ValueError("Use either an absolute source-subject entropy threshold or a z-score threshold, not both.")
    if current_subject_entropy_z_threshold is not None and (
        source_subject_entropy_threshold is not None or source_subject_entropy_z_threshold is not None
    ):
        raise ValueError("Current-model and frozen-source subject gates cannot be enabled together.")
    if current_subject_entropy_z_warmup_subjects < 2:
        raise ValueError("current_subject_entropy_z_warmup_subjects must be at least 2.")
    if current_subject_entropy_z_history_window < current_subject_entropy_z_warmup_subjects:
        raise ValueError(
            "current_subject_entropy_z_history_window must be at least the warmup subject count."
        )
    adapter, bn_layers, parameter_count = build_tent_adapter(
        source_model,
        learning_rate=learning_rate,
        steps_per_batch=steps_per_batch,
        weight_decay=weight_decay,
        device=device,
        prediction_timing=prediction_timing,
        entropy_margin=entropy_margin,
        min_batch_entropy=min_batch_entropy,
        epoch_gate_freeze_fraction=epoch_gate_freeze_fraction,
        epoch_gate_history_window=epoch_gate_history_window,
        epoch_gate_min_history=epoch_gate_min_history,
        probe_gate_mode=probe_gate_mode,
        probe_acceptance_threshold=probe_acceptance_threshold,
        probe_gain_threshold=probe_gain_threshold,
        probe_acceptance_rule=probe_acceptance_rule,
        probe_drift_metric=probe_drift_metric,
        probe_buffer_sequences=probe_buffer_sequences,
        probe_min_sequences=probe_min_sequences,
        probe_eval_sequences=probe_eval_sequences,
        probe_samples_per_batch=probe_samples_per_batch,
        parameter_scope=parameter_scope,
        bn_stats_mode=bn_stats_mode,
        bn_stats_ema_momentum=bn_stats_ema_momentum,
        bn_stats_virtual_batches=bn_stats_virtual_batches,
        psd_target_learning_rate=psd_target_learning_rate,
        sequence_consistency_weight=sequence_consistency_weight,
        sequence_consistency_metric=sequence_consistency_metric,
        sequence_weighting_mode=sequence_weighting_mode,
        sequence_entropy_quantile=sequence_entropy_quantile,
        sequence_js_threshold=sequence_js_threshold,
        sequence_soft_entropy_temperature=sequence_soft_entropy_temperature,
        sequence_soft_js_temperature=sequence_soft_js_temperature,
        sequence_min_selected_examples=sequence_min_selected_examples,
        sequence_memory_mode=sequence_memory_mode,
        sequence_memory_threshold=sequence_memory_threshold,
        sequence_memory_momentum=sequence_memory_momentum,
        sequence_memory_warmup_batches=sequence_memory_warmup_batches,
        sequence_teacher_weight=sequence_teacher_weight,
        class_balanced_entropy=class_balanced_entropy,
        class_balanced_teacher=class_balanced_teacher,
        l2sp_weight=l2sp_weight,
        gradient_clip_norm=gradient_clip_norm,
    )
    adapter.reset()
    frames: list[pd.DataFrame] = []
    traces: list[dict[str, Any]] = []
    source_anchor = deepcopy(source_model).to(device)
    source_anchor.eval()
    subject_loaders = list(iter_subject_loaders(dataset, batch_size=batch_size, num_workers=num_workers))
    current_entropy_history: deque[float] = deque(maxlen=current_subject_entropy_z_history_window)
    anchor_cache: dict[str, tuple[float, list[tuple[pd.DataFrame, int, float]]]] = {}
    if source_subject_entropy_z_threshold is not None:
        for subject_id, loader in subject_loaders:
            anchor_cache[str(subject_id)] = _source_anchor_subject_pass(
                source_anchor, loader, device, num_classes=num_classes
            )
    finite_entropies = np.asarray(
        [value[0] for value in anchor_cache.values() if np.isfinite(value[0])],
        dtype=float,
    )
    domain_entropy_mean = None if finite_entropies.size == 0 else float(finite_entropies.mean())
    domain_entropy_std = None if finite_entropies.size == 0 else float(finite_entropies.std(ddof=0))
    global_batch_idx = 0
    for subject_id, loader in tqdm(subject_loaders, desc=desc, leave=False):
        source_subject_entropy = None
        source_subject_entropy_z = None
        anchor_records: list[tuple[pd.DataFrame, int, float]] = []
        current_subject_entropy = None
        current_subject_entropy_z = None
        current_history_mean = None
        current_history_std = None
        current_history_size = len(current_entropy_history)
        current_records: list[tuple[pd.DataFrame, int, float]] = []
        current_gate_ready = False

        if current_subject_entropy_z_threshold is not None:
            current_subject_entropy, current_records = _current_model_subject_pass(
                adapter.model, loader, device, num_classes=num_classes
            )
            finite_history = np.asarray(
                [value for value in current_entropy_history if np.isfinite(value)], dtype=float
            )
            current_history_size = int(finite_history.size)
            if current_history_size >= current_subject_entropy_z_warmup_subjects:
                current_history_mean = float(finite_history.mean())
                current_history_std = float(finite_history.std(ddof=0))
                if current_history_std > 1e-12 and np.isfinite(current_subject_entropy):
                    current_subject_entropy_z = float(
                        (current_subject_entropy - current_history_mean) / current_history_std
                    )
                    current_gate_ready = True
            skip_subject = bool(
                current_gate_ready
                and current_subject_entropy_z is not None
                and current_subject_entropy_z < current_subject_entropy_z_threshold
            )
            if current_subject_entropy is not None and np.isfinite(current_subject_entropy):
                current_entropy_history.append(float(current_subject_entropy))
            prediction_records = current_records
        else:
            if str(subject_id) in anchor_cache:
                source_subject_entropy, anchor_records = anchor_cache[str(subject_id)]
            else:
                source_subject_entropy, anchor_records = _source_anchor_subject_pass(
                    source_anchor, loader, device, num_classes=num_classes
                )
            source_subject_entropy_z = (
                None
                if domain_entropy_mean is None or domain_entropy_std is None or domain_entropy_std <= 1e-12
                else float((source_subject_entropy - domain_entropy_mean) / domain_entropy_std)
            )
            skip_subject = bool(
                np.isfinite(source_subject_entropy)
                and (
                    (
                        source_subject_entropy_threshold is not None
                        and source_subject_entropy < source_subject_entropy_threshold
                    )
                    or (
                        source_subject_entropy_z_threshold is not None
                        and source_subject_entropy_z is not None
                        and source_subject_entropy_z < source_subject_entropy_z_threshold
                    )
                )
            )
            prediction_records = anchor_records
        if skip_subject:
            for subject_batch_idx, (frozen_predictions, valid_examples, frozen_batch_entropy) in enumerate(
                prediction_records
            ):
                frames.append(frozen_predictions)
                traces.append(
                    {
                        "global_batch_idx": int(global_batch_idx),
                        "subject_id": subject_id,
                        "batch_idx": int(subject_batch_idx),
                        "subject_batch_idx": int(subject_batch_idx),
                        "valid_epochs": int(valid_examples),
                        "entropy_before_update": frozen_batch_entropy,
                        "updated": False,
                        "reason": (
                            "current_subject_entropy_below_online_z_threshold"
                            if current_subject_entropy_z_threshold is not None
                            else "source_subject_entropy_below_threshold"
                        ),
                        "steps_completed": 0,
                        "subject_update_count": int(adapter.update_count),
                        "global_update_count": int(adapter.update_count),
                        "learning_rate": float(learning_rate),
                        "prediction_timing": (
                            "current_model_pre_update"
                            if current_subject_entropy_z_threshold is not None
                            else "source_anchor"
                        ),
                        "source_subject_entropy": source_subject_entropy,
                        "source_subject_entropy_threshold": source_subject_entropy_threshold,
                        "source_subject_entropy_z": source_subject_entropy_z,
                        "source_subject_entropy_z_threshold": source_subject_entropy_z_threshold,
                        "source_subject_domain_entropy_mean": domain_entropy_mean,
                        "source_subject_domain_entropy_std": domain_entropy_std,
                        "source_subject_skipped": current_subject_entropy_z_threshold is None,
                        "current_subject_entropy": current_subject_entropy,
                        "current_subject_entropy_z": current_subject_entropy_z,
                        "current_subject_entropy_z_threshold": current_subject_entropy_z_threshold,
                        "current_subject_entropy_history_mean": current_history_mean,
                        "current_subject_entropy_history_std": current_history_std,
                        "current_subject_entropy_history_size": current_history_size,
                        "current_subject_entropy_gate_ready": current_gate_ready,
                        "current_subject_skipped": current_subject_entropy_z_threshold is not None,
                        **_gate_trace_fields(
                            valid=valid_examples,
                            selected=0,
                            entropy_margin=entropy_margin,
                            batch_entropy_all=frozen_batch_entropy,
                            min_batch_entropy=min_batch_entropy,
                        ),
                    }
                )
                global_batch_idx += 1
            continue
        subject_successful_updates_at_start = int(adapter.update_count)
        for subject_batch_idx, batch in enumerate(loader):
            valid_mask = batch.get("valid_mask")
            mask_device = valid_mask.to(device) if isinstance(valid_mask, torch.Tensor) else None
            valid_examples = (
                int(mask_device.sum().item())
                if mask_device is not None
                else int(batch["y"].numel())
            )
            subject_updates_completed = int(adapter.update_count) - subject_successful_updates_at_start
            skip_reason = None
            if min_update_epochs is not None and valid_examples < min_update_epochs:
                skip_reason = "valid_epochs_below_min_update"
            elif (
                max_updates_per_subject is not None
                and subject_updates_completed >= max_updates_per_subject
            ):
                skip_reason = "max_subject_updates_reached"
            if skip_reason is None:
                logits = adapter(batch["x"].to(device), valid_mask=mask_device)
                state = adapter.last_step
                updated = bool(state.updated)
                reason = state.reason
                steps_completed = int(state.steps_completed)
                entropy = state.entropy
                gate_selected_examples = state.gate_selected_examples
                batch_entropy_all = state.batch_entropy_all
                overconfidence_blocked = state.overconfidence_blocked
                epoch_fields = _epoch_gate_trace_fields(state)
            else:
                with torch.no_grad():
                    logits = adapter.model(batch["x"].to(device))
                valid_logits = flatten_valid_logits(logits, mask_device)
                entropy = (
                    None
                    if valid_logits.shape[0] == 0
                    else float(softmax_entropy(valid_logits).mean().detach().cpu().item())
                )
                updated = False
                reason = skip_reason
                steps_completed = 0
                gate_selected_examples = 0
                batch_entropy_all = entropy
                overconfidence_blocked = False
                epoch_fields = {
                    "epoch_gate_frozen_examples": 0,
                    "epoch_gate_ready_examples": 0,
                    "epoch_gate_history_size": 0,
                    "epoch_gate_ready_classes": 0,
                    "epoch_gate_thresholds": "{}",
                    "epoch_gate_history_sizes": "{}",
                    "epoch_gate_frozen_counts": "{}",
                }
            prediction_frame = extract_batch_predictions(logits, batch, num_classes=num_classes)
            if skip_reason is None:
                prediction_frame = _attach_epoch_gate_predictions(prediction_frame, adapter)
                prediction_frame = _attach_probe_predictions(prediction_frame, batch, adapter)
            frames.append(prediction_frame)
            traces.append(
                {
                    "global_batch_idx": int(global_batch_idx),
                    "subject_id": subject_id,
                    "batch_idx": int(subject_batch_idx),
                    "subject_batch_idx": int(subject_batch_idx),
                    "valid_epochs": int(valid_examples),
                    "entropy_before_update": entropy,
                    "updated": updated,
                    "reason": reason,
                    "steps_completed": steps_completed,
                    "subject_update_count": int(adapter.update_count),
                    "global_update_count": int(adapter.update_count),
                    "learning_rate": float(learning_rate),
                    "prediction_timing": prediction_timing,
                    "source_subject_entropy": source_subject_entropy,
                    "source_subject_entropy_threshold": source_subject_entropy_threshold,
                    "source_subject_entropy_z": source_subject_entropy_z,
                    "source_subject_entropy_z_threshold": source_subject_entropy_z_threshold,
                    "source_subject_domain_entropy_mean": domain_entropy_mean,
                    "source_subject_domain_entropy_std": domain_entropy_std,
                    "source_subject_skipped": False,
                    "current_subject_entropy": current_subject_entropy,
                    "current_subject_entropy_z": current_subject_entropy_z,
                    "current_subject_entropy_z_threshold": current_subject_entropy_z_threshold,
                    "current_subject_entropy_history_mean": current_history_mean,
                    "current_subject_entropy_history_std": current_history_std,
                    "current_subject_entropy_history_size": current_history_size,
                    "current_subject_entropy_gate_ready": current_gate_ready,
                    "current_subject_skipped": False,
                    **_gate_trace_fields(
                        valid=valid_examples,
                        selected=gate_selected_examples,
                        entropy_margin=entropy_margin,
                        batch_entropy_all=batch_entropy_all,
                        min_batch_entropy=min_batch_entropy,
                        overconfidence_blocked=overconfidence_blocked,
                    ),
                    **epoch_fields,
                    **(
                        {
                            "probe_buffer_size": 0,
                            "probe_ready": False,
                            "probe_entropy_pre": None,
                            "probe_entropy_post": None,
                            "probe_gain": None,
                            "probe_drift": None,
                            "probe_ratio": None,
                            "probe_would_accept": None,
                            "probe_candidate_accepted": None,
                            "probe_rolled_back": False,
                            "sequence_consistency_loss": None,
                            "sequence_selected_examples": 0,
                            "sequence_rejected_examples": 0,
                            "sequence_mean_weight": None,
                            "sequence_memory_ready": False,
                            "sequence_memory_batches": 0,
                            "sequence_memory_drift": None,
                            "sequence_teacher_loss": None,
                            "batch_pre_correct_to_post_wrong": None,
                            "batch_pre_wrong_to_post_correct": None,
                            "batch_post_minus_pre_correct": None,
                        }
                        if skip_reason is not None
                        else _probe_trace_fields(state, prediction_frame)
                    ),
                    **psd_target_diagnostics(adapter.model),
                }
            )
            global_batch_idx += 1
    predictions = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    trace = pd.DataFrame.from_records(traces)
    metrics = _metrics_from_predictions(predictions, num_classes, aggregation)
    return metrics, predictions, trace, {
        "bn_layers": bn_layers,
        "trainable_parameters": parameter_count,
        "prediction_timing": prediction_timing,
        "adaptation_scope": "continuous_subjects",
        "parameter_scope": parameter_scope,
        "bn_stats_mode": bn_stats_mode,
        "bn_stats_ema_momentum": bn_stats_ema_momentum,
        "bn_stats_virtual_batches": bn_stats_virtual_batches,
        "psd_target_learning_rate": psd_target_learning_rate,
        "l2sp_weight": float(l2sp_weight),
        "gradient_clip_norm": gradient_clip_norm,
        "max_updates_per_subject": max_updates_per_subject,
        "min_update_epochs": min_update_epochs,
        **psd_target_diagnostics(adapter.model),
        **_gate_info(trace, entropy_margin=entropy_margin),
        **_source_subject_gate_info(
            trace,
            threshold=source_subject_entropy_threshold,
            z_threshold=source_subject_entropy_z_threshold,
            domain_entropy_mean=domain_entropy_mean,
            domain_entropy_std=domain_entropy_std,
        ),
        **_current_subject_gate_info(
            trace,
            z_threshold=current_subject_entropy_z_threshold,
            warmup_subjects=current_subject_entropy_z_warmup_subjects,
            history_window=current_subject_entropy_z_history_window,
        ),
        **adapter.epoch_gate_info(),
        **adapter.probe_gate_info(),
    }


def build_subject_comparison(
    source_predictions: pd.DataFrame,
    adapted_predictions: pd.DataFrame,
    *,
    num_classes: int,
    method_name: str = "tent",
) -> pd.DataFrame:
    source = compute_subject_metrics_from_predictions(source_predictions, num_classes=num_classes)
    adapted = compute_subject_metrics_from_predictions(adapted_predictions, num_classes=num_classes)
    merged = source.merge(
        adapted,
        on="subject_id",
        how="outer",
        suffixes=("_source_only", f"_{method_name}"),
        validate="one_to_one",
    )
    for metric in (*SCALAR_METRICS, "f1_W", "f1_N1", "f1_N2", "f1_N3", "f1_REM"):
        merged[f"{metric}_delta"] = merged[f"{metric}_{method_name}"] - merged[f"{metric}_source_only"]
    return merged


def compare_metric_bundles(actual: MetricBundle, expected: dict[str, Any], *, tolerance: float) -> dict[str, float]:
    deltas: dict[str, float] = {}
    for metric in SCALAR_METRICS:
        delta = abs(float(getattr(actual, metric)) - float(expected[metric]))
        deltas[metric] = delta
        if delta > tolerance:
            raise RuntimeError(
                f"Source-only regression failed for {metric}: actual={getattr(actual, metric):.12f}, "
                f"expected={float(expected[metric]):.12f}, delta={delta:.3e}, tolerance={tolerance:.3e}"
            )
    return deltas


def save_adaptation_evaluation(
    output_dir: Path,
    *,
    adaptation_name: str,
    source_metrics: MetricBundle,
    bn_stats_metrics: MetricBundle,
    adapted_metrics: MetricBundle,
    source_predictions: pd.DataFrame,
    bn_stats_predictions: pd.DataFrame,
    adapted_predictions: pd.DataFrame,
    bn_stats_trace: pd.DataFrame,
    trace: pd.DataFrame,
    subject_comparison: pd.DataFrame,
    bn_stats_subject_comparison: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    source_predictions.to_csv(output_dir / "source_only_predictions.csv", index=False)
    bn_stats_predictions.to_csv(output_dir / "bn_stats_predictions.csv", index=False)
    adapted_predictions.to_csv(output_dir / "predictions.csv", index=False)
    bn_stats_trace.to_csv(output_dir / "bn_stats_trace.csv", index=False)
    trace.to_csv(output_dir / "adaptation_trace.csv", index=False)
    subject_comparison.to_csv(output_dir / "metrics_by_subject.csv", index=False)
    bn_stats_subject_comparison.to_csv(output_dir / "bn_stats_metrics_by_subject.csv", index=False)
    temporal_order = {
        "source_only": validate_prediction_temporal_order(source_predictions),
        "bn_stats": validate_prediction_temporal_order(bn_stats_predictions),
        adaptation_name: validate_prediction_temporal_order(adapted_predictions),
    }
    payload = {
        **metadata,
        "source_only": source_metrics.to_dict(),
        "bn_stats": bn_stats_metrics.to_dict(),
        adaptation_name: adapted_metrics.to_dict(),
        "bn_stats_delta": {
            metric: float(getattr(bn_stats_metrics, metric) - getattr(source_metrics, metric))
            for metric in SCALAR_METRICS
        },
        "delta": {
            metric: float(getattr(adapted_metrics, metric) - getattr(source_metrics, metric))
            for metric in SCALAR_METRICS
        },
        "per_stage_f1_delta": {
            stage: float(adapted_metrics.per_stage_f1[stage] - source_metrics.per_stage_f1[stage])
            for stage in adapted_metrics.per_stage_f1
        },
        "temporal_order_validation": temporal_order,
    }
    (output_dir / "metrics_overall.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "confusion_matrix.json").write_text(
        json.dumps(build_confusion_matrix_payload(adapted_metrics.confusion_matrix), indent=2),
        encoding="utf-8",
    )
    np.save(output_dir / "confusion_matrix.npy", np.asarray(adapted_metrics.confusion_matrix, dtype=np.int64))
    distribution = compute_prediction_distribution_from_predictions(
        adapted_predictions,
        num_classes=len(adapted_metrics.per_stage_f1),
    )
    (output_dir / "prediction_distribution.json").write_text(json.dumps(distribution, indent=2), encoding="utf-8")
    (output_dir / "temporal_order_validation.json").write_text(
        json.dumps(temporal_order, indent=2), encoding="utf-8"
    )


def save_tta_evaluation(
    output_dir: Path,
    *,
    source_metrics: MetricBundle,
    bn_stats_metrics: MetricBundle,
    tent_metrics: MetricBundle,
    source_predictions: pd.DataFrame,
    bn_stats_predictions: pd.DataFrame,
    tent_predictions: pd.DataFrame,
    bn_stats_trace: pd.DataFrame,
    trace: pd.DataFrame,
    subject_comparison: pd.DataFrame,
    bn_stats_subject_comparison: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    save_adaptation_evaluation(
        output_dir,
        adaptation_name="tent",
        source_metrics=source_metrics,
        bn_stats_metrics=bn_stats_metrics,
        adapted_metrics=tent_metrics,
        source_predictions=source_predictions,
        bn_stats_predictions=bn_stats_predictions,
        adapted_predictions=tent_predictions,
        bn_stats_trace=bn_stats_trace,
        trace=trace,
        subject_comparison=subject_comparison,
        bn_stats_subject_comparison=bn_stats_subject_comparison,
        metadata=metadata,
    )


def save_eata_evaluation(
    output_dir: Path,
    *,
    source_metrics: MetricBundle,
    bn_stats_metrics: MetricBundle,
    eata_metrics: MetricBundle,
    source_predictions: pd.DataFrame,
    bn_stats_predictions: pd.DataFrame,
    eata_predictions: pd.DataFrame,
    bn_stats_trace: pd.DataFrame,
    trace: pd.DataFrame,
    subject_comparison: pd.DataFrame,
    bn_stats_subject_comparison: pd.DataFrame,
    metadata: dict[str, Any],
) -> None:
    save_adaptation_evaluation(
        output_dir,
        adaptation_name="eata",
        source_metrics=source_metrics,
        bn_stats_metrics=bn_stats_metrics,
        adapted_metrics=eata_metrics,
        source_predictions=source_predictions,
        bn_stats_predictions=bn_stats_predictions,
        adapted_predictions=eata_predictions,
        bn_stats_trace=bn_stats_trace,
        trace=trace,
        subject_comparison=subject_comparison,
        bn_stats_subject_comparison=bn_stats_subject_comparison,
        metadata=metadata,
    )
