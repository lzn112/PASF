from __future__ import annotations

import warnings
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
)

STAGE_LABELS = ("W", "N1", "N2", "N3", "REM")


@dataclass
class MetricBundle:
    accuracy: float
    macro_f1: float
    balanced_accuracy: float
    cohen_kappa: float
    per_stage_f1: dict[str, float]
    confusion_matrix: list[list[int]]

    def to_dict(self) -> dict:
        return asdict(self)


def stage_labels_for_num_classes(num_classes: int) -> list[str]:
    return [
        STAGE_LABELS[idx] if idx < len(STAGE_LABELS) else str(idx)
        for idx in range(num_classes)
    ]


def _sanitize_metric_value(value: float, default: float = 0.0) -> float:
    numeric = float(value)
    return numeric if np.isfinite(numeric) else float(default)


def _empty_subject_metrics_frame(num_classes: int, subject_col: str) -> pd.DataFrame:
    columns = [
        subject_col,
        "n_epochs",
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "cohen_kappa",
    ]
    columns.extend(f"f1_{label}" for label in stage_labels_for_num_classes(num_classes))
    return pd.DataFrame(columns=columns)


def _require_columns(frame: pd.DataFrame, required: list[str], *, frame_name: str) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{frame_name} is missing required columns: {missing}")


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> MetricBundle:
    labels = list(range(num_classes))
    stage_labels = stage_labels_for_num_classes(num_classes)
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"y_(true|pred) contains classes not in y_(true|pred)",
            category=UserWarning,
        )
        per_stage_values = f1_score(y_true, y_pred, average=None, labels=labels, zero_division=0)
        accuracy = _sanitize_metric_value(accuracy_score(y_true, y_pred))
        macro_f1 = _sanitize_metric_value(f1_score(y_true, y_pred, average="macro", zero_division=0))
        balanced_accuracy = _sanitize_metric_value(balanced_accuracy_score(y_true, y_pred))
        cohen_kappa = _sanitize_metric_value(cohen_kappa_score(y_true, y_pred))
    per_stage_f1 = {
        stage_labels[idx]: float(value)
        for idx, value in enumerate(per_stage_values.tolist())
    }
    return MetricBundle(
        accuracy=accuracy,
        macro_f1=macro_f1,
        balanced_accuracy=balanced_accuracy,
        cohen_kappa=cohen_kappa,
        per_stage_f1=per_stage_f1,
        confusion_matrix=confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    )


def empty_metric_bundle(num_classes: int) -> MetricBundle:
    """Return a zero-filled metric bundle for the requested class count."""
    stage_labels = stage_labels_for_num_classes(num_classes)
    zero_matrix = np.zeros((num_classes, num_classes), dtype=np.int64).tolist()
    return MetricBundle(
        accuracy=0.0,
        macro_f1=0.0,
        balanced_accuracy=0.0,
        cohen_kappa=0.0,
        per_stage_f1={label: 0.0 for label in stage_labels},
        confusion_matrix=zero_matrix,
    )


def compute_subject_metrics_from_predictions(
    predictions: pd.DataFrame,
    num_classes: int = 5,
    subject_col: str = "subject_id",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
) -> pd.DataFrame:
    _require_columns(
        predictions,
        [subject_col, y_true_col, y_pred_col],
        frame_name="predictions",
    )
    if predictions.empty:
        return _empty_subject_metrics_frame(num_classes, subject_col)

    rows: list[dict[str, Any]] = []
    stage_labels = stage_labels_for_num_classes(num_classes)
    for subject_id, group in predictions.groupby(subject_col, sort=True):
        metrics = compute_metrics(
            group[y_true_col].to_numpy(dtype=np.int64),
            group[y_pred_col].to_numpy(dtype=np.int64),
            num_classes=num_classes,
        )
        row: dict[str, Any] = {
            subject_col: str(subject_id),
            "n_epochs": int(len(group)),
            "accuracy": metrics.accuracy,
            "macro_f1": metrics.macro_f1,
            "balanced_accuracy": metrics.balanced_accuracy,
            "cohen_kappa": metrics.cohen_kappa,
        }
        for label in stage_labels:
            row[f"f1_{label}"] = float(metrics.per_stage_f1.get(label, 0.0))
        rows.append(row)
    return pd.DataFrame.from_records(rows)


def aggregate_subject_metrics(
    metrics_by_subject: pd.DataFrame,
    *,
    num_classes: int,
) -> MetricBundle:
    """Average per-subject metrics into one summary bundle."""
    if metrics_by_subject.empty:
        return empty_metric_bundle(num_classes)

    stage_labels = stage_labels_for_num_classes(num_classes)
    per_stage_f1 = {
        label: float(metrics_by_subject[f"f1_{label}"].mean())
        for label in stage_labels
    }
    return MetricBundle(
        accuracy=float(metrics_by_subject["accuracy"].mean()),
        macro_f1=float(metrics_by_subject["macro_f1"].mean()),
        balanced_accuracy=float(metrics_by_subject["balanced_accuracy"].mean()),
        cohen_kappa=float(metrics_by_subject["cohen_kappa"].mean()),
        per_stage_f1=per_stage_f1,
        confusion_matrix=np.zeros((num_classes, num_classes), dtype=np.int64).tolist(),
    )


def compute_metrics_from_predictions(
    predictions: pd.DataFrame,
    *,
    num_classes: int,
    aggregation: str = "pooled",
    subject_col: str = "subject_id",
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
) -> MetricBundle:
    """Compute pooled or subject-mean metrics from a predictions frame."""
    _require_columns(predictions, [y_true_col, y_pred_col], frame_name="predictions")
    if predictions.empty:
        return empty_metric_bundle(num_classes)

    aggregation_mode = str(aggregation).lower()
    if aggregation_mode == "pooled":
        return compute_metrics(
            predictions[y_true_col].to_numpy(dtype=np.int64),
            predictions[y_pred_col].to_numpy(dtype=np.int64),
            num_classes=num_classes,
        )
    if aggregation_mode == "subject_mean":
        metrics_by_subject = compute_subject_metrics_from_predictions(
            predictions,
            num_classes=num_classes,
            subject_col=subject_col,
            y_true_col=y_true_col,
            y_pred_col=y_pred_col,
        )
        bundle = aggregate_subject_metrics(metrics_by_subject, num_classes=num_classes)
        # Keep a pooled confusion matrix for diagnostics, even when scalar metrics are subject-mean.
        pooled = compute_metrics(
            predictions[y_true_col].to_numpy(dtype=np.int64),
            predictions[y_pred_col].to_numpy(dtype=np.int64),
            num_classes=num_classes,
        )
        bundle.confusion_matrix = pooled.confusion_matrix
        return bundle
    raise ValueError(f"Unsupported aggregation mode: {aggregation}")


def compute_prediction_distribution_from_predictions(
    predictions: pd.DataFrame,
    num_classes: int = 5,
    y_true_col: str = "y_true",
    y_pred_col: str = "y_pred",
) -> dict[str, dict[str, float | int]]:
    _require_columns(predictions, [y_true_col, y_pred_col], frame_name="predictions")

    y_true = predictions[y_true_col].to_numpy(dtype=np.int64)
    y_pred = predictions[y_pred_col].to_numpy(dtype=np.int64)
    true_counts = np.bincount(y_true, minlength=num_classes)[:num_classes]
    pred_counts = np.bincount(y_pred, minlength=num_classes)[:num_classes]
    total_true = max(1, int(true_counts.sum()))
    total_pred = max(1, int(pred_counts.sum()))
    stage_labels = stage_labels_for_num_classes(num_classes)

    return {
        "true_label_distribution": {
            stage_labels[idx]: int(true_counts[idx]) for idx in range(num_classes)
        },
        "pred_label_distribution": {
            stage_labels[idx]: int(pred_counts[idx]) for idx in range(num_classes)
        },
        "true_label_ratio": {
            stage_labels[idx]: float(true_counts[idx] / total_true) for idx in range(num_classes)
        },
        "pred_label_ratio": {
            stage_labels[idx]: float(pred_counts[idx] / total_pred) for idx in range(num_classes)
        },
    }


def build_confusion_matrix_payload(
    matrix: np.ndarray | list[list[int]],
    num_classes: int | None = None,
) -> dict[str, Any]:
    arr = np.asarray(matrix, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[0] != arr.shape[1]:
        raise ValueError("Confusion matrix must be a square 2D array.")
    class_count = int(num_classes) if num_classes is not None else int(arr.shape[0])
    if arr.shape != (class_count, class_count):
        raise ValueError(
            f"Confusion matrix shape {arr.shape} does not match num_classes={class_count}."
        )
    return {
        "labels": stage_labels_for_num_classes(class_count),
        "matrix": arr.tolist(),
        "rows": "true labels",
        "columns": "predicted labels",
    }
