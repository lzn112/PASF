from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
SCRIPT_DIR = Path(__file__).resolve().parent
for path in (SRC_DIR, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_stage_conditioned_spectral_pilot import (  # noqa: E402
    clear_record_cache,
    entropy_from_probabilities,
    normalized_record_signal,
    predict_record_probabilities,
)
from tentsleep.metrics import (  # noqa: E402
    compute_metrics_from_predictions,
    compute_subject_metrics_from_predictions,
)
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    StageConditionedSpectralArtifact,
    apply_log_psd_correction,
    compute_log_psd,
    cosine_template_weights,
    infer_recording_nuisance,
    log_power_to_db,
    nuisance_to_dict,
    source_mixture_stage_templates,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


STAGE_NAMES = ("W", "N1", "N2", "N3", "REM")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Exact multi-strength/multi-iteration PASF target grid using one frozen model."
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--strengths", default="0,0.25,0.5,0.75,1.0")
    parser.add_argument("--target-iterations", type=int, default=1)
    parser.add_argument("--max-correction-db", type=float, default=6.0)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--coefficient-prior-weight", type=float, default=0.0)
    parser.add_argument("--stage-equal", action="store_true")
    parser.add_argument("--stage-probability-power", type=float, default=2.0)
    parser.add_argument("--entropy-reliability-weight", type=float, default=2.0)
    parser.add_argument("--min-stage-effective-size", type=float, default=10.0)
    parser.add_argument("--min-stage-weight-mass", type=float, default=3.0)
    parser.add_argument("--min-valid-stages", type=int, default=3)
    parser.add_argument("--required-stage-index", type=int, default=2)
    parser.add_argument("--stage-consistency-weight", type=float, default=0.0)
    parser.add_argument("--stage-consistency-floor", type=float, default=0.0)
    parser.add_argument(
        "--stage-consistency-mode",
        choices=("amplitude", "fit_weight"),
        default="amplitude",
    )
    parser.add_argument("--physiology-protection-weight", type=float, default=0.0)
    parser.add_argument("--physiology-protection-floor", type=float, default=0.25)
    parser.add_argument("--physiology-zero-weight", type=float, default=1.0)
    parser.add_argument(
        "--pasf-physiology-weight",
        choices=(
            "probability",
            "hard_balanced_probability",
            "hard_template_probability",
            "cosine",
            "feature_cosine",
            "uniform",
            "none",
        ),
        default="uniform",
        help="Primary PASF uses uniform (the class-balanced source anchor); other choices are extensions.",
    )
    parser.add_argument("--cosine-temperature", type=float, default=0.1)
    parser.add_argument(
        "--feature-cosine-layer",
        choices=("dense", "prelogit"),
        default="dense",
        help="Feature layer used for feature_cosine physiology weights.",
    )
    parser.add_argument(
        "--feature-prototype-max-source-records-per-manifest",
        type=int,
        default=32,
        help="Source records sampled per train manifest to estimate feature prototypes.",
    )
    parser.add_argument(
        "--feature-prototype-max-epochs-per-stage-record",
        type=int,
        default=24,
        help="Source epochs sampled per stage and source record when estimating feature prototypes.",
    )
    parser.add_argument(
        "--pasf-template-mode",
        choices=("global", "source_mixture"),
        default="global",
    )
    parser.add_argument("--source-mixture-temperature", type=float, default=0.5)
    parser.add_argument("--welch-nperseg", type=int, default=512)
    parser.add_argument("--max-target-records", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def resolve_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def parse_strengths(value: str) -> np.ndarray:
    strengths = np.asarray([float(item.strip()) for item in value.split(",") if item.strip()])
    if strengths.size == 0 or np.any(~np.isfinite(strengths)):
        raise ValueError("--strengths must contain finite comma-separated values")
    if np.any((strengths < 0) | (strengths > 1)):
        raise ValueError("Every PASF strength must be in [0, 1]")
    strengths = np.unique(np.round(strengths, 8))
    if not np.any(np.isclose(strengths, 0.0)):
        strengths = np.insert(strengths, 0, 0.0)
    return strengths.astype(np.float64)


def selected_indices(total: int, maximum: int, seed: int) -> np.ndarray:
    if maximum <= 0 or maximum >= total:
        return np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(total, size=maximum, replace=False).astype(np.int64))


def selected_record_indices_rng(
    total: int,
    maximum: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if total < 1:
        return np.empty(0, dtype=np.int64)
    if maximum <= 0 or maximum >= total:
        return np.arange(total, dtype=np.int64)
    return np.sort(rng.choice(total, size=maximum, replace=False).astype(np.int64))


def checkpoint_manifest_paths(payload: dict[str, Any], key: str) -> list[Path]:
    raw = payload["data"].get(key, [])
    values = raw if isinstance(raw, (list, tuple)) else [raw]
    return [resolve_path(value) for value in values if str(value).strip()]


class FeatureCosineCapture:
    """Capture one feature vector per U-Sleep epoch."""

    def __init__(self, model: torch.nn.Module, *, layer: str = "dense") -> None:
        self.model = model
        self.layer = str(layer).lower()
        self.value: torch.Tensor | None = None
        if self.layer == "dense":
            module = getattr(model, "dense_classifier", None)
        elif self.layer == "prelogit":
            module = getattr(model, "sequence_activation", None)
        else:
            raise ValueError("feature cosine layer must be 'dense' or 'prelogit'")
        if module is None:
            raise TypeError(f"Model has no feature layer for feature_cosine: {self.layer}")
        self.handle = module.register_forward_hook(self._hook)

    def _hook(
        self,
        _module: torch.nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        if output.ndim != 3:
            raise RuntimeError(f"Expected feature hook output shape (B,C,T/P), got {tuple(output.shape)}")
        if self.layer == "dense":
            input_samples = int(getattr(self.model, "input_samples"))
            pooled = F.avg_pool1d(output, kernel_size=input_samples, stride=input_samples)
            self.value = pooled.transpose(1, 2).contiguous().detach()
        else:
            self.value = output.transpose(1, 2).contiguous().detach()

    def pop(self) -> torch.Tensor:
        if self.value is None:
            raise RuntimeError("Feature-cosine hook did not observe a model forward pass")
        value = self.value
        self.value = None
        return value

    def close(self) -> None:
        self.handle.remove()


def extract_record_features(
    model: torch.nn.Module,
    signal: np.ndarray,
    device: torch.device,
    *,
    n_periods: int,
    sequence_stride: int,
    batch_size: int,
    layer: str,
) -> np.ndarray:
    """Extract overlap-averaged feature vectors for every epoch in one record."""

    if signal.ndim != 3 or signal.shape[0] < 1:
        raise ValueError("signal must contain at least one (channels, samples) epoch")
    starts = list(range(0, signal.shape[0], sequence_stride))
    feature_sum: np.ndarray | None = None
    feature_count = np.zeros(signal.shape[0], dtype=np.int64)
    capture = FeatureCosineCapture(model, layer=layer)
    model.eval()
    try:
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
                _ = model(torch.from_numpy(sequences).to(device))
                features = capture.pop().float().detach().cpu().numpy()
                if feature_sum is None:
                    feature_sum = np.zeros((signal.shape[0], features.shape[-1]), dtype=np.float64)
                for batch_idx, (start, length) in enumerate(zip(batch_starts, lengths)):
                    feature_sum[start : start + length] += features[batch_idx, :length]
                    feature_count[start : start + length] += 1
    finally:
        capture.close()
    if feature_sum is None or np.any(feature_count == 0):
        missing = np.flatnonzero(feature_count == 0)
        raise RuntimeError(f"Feature extraction did not cover epochs: {missing[:10].tolist()}")
    return feature_sum / feature_count[:, None]


def _standardize_rows(values: np.ndarray, *, epsilon: float = 1e-8) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    mean = np.nanmean(array, axis=1, keepdims=True)
    std = np.nanstd(array, axis=1, keepdims=True)
    standardized = (array - mean) / np.maximum(std, epsilon)
    standardized = np.nan_to_num(standardized, nan=0.0, posinf=0.0, neginf=0.0)
    norm = np.linalg.norm(standardized, axis=1, keepdims=True)
    return standardized / np.maximum(norm, epsilon)


def feature_cosine_weights(
    features: np.ndarray,
    prototypes: np.ndarray,
    *,
    temperature: float,
    epsilon: float = 1e-8,
) -> np.ndarray:
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ValueError("feature cosine temperature must be finite and positive")
    z_features = _standardize_rows(features, epsilon=epsilon)
    z_prototypes = _standardize_rows(prototypes, epsilon=epsilon)
    similarity = z_features @ z_prototypes.T
    logits = similarity / float(temperature)
    logits = logits - np.max(logits, axis=1, keepdims=True)
    weights = np.exp(logits)
    normalizer = weights.sum(axis=1, keepdims=True)
    fallback = np.full_like(weights, 1.0 / float(weights.shape[1]))
    weights = np.where(np.isfinite(normalizer) & (normalizer > 0.0), weights / np.maximum(normalizer, epsilon), fallback)
    weights = np.nan_to_num(
        weights,
        nan=1.0 / float(weights.shape[1]),
        posinf=1.0 / float(weights.shape[1]),
        neginf=1.0 / float(weights.shape[1]),
    )
    weights /= np.maximum(weights.sum(axis=1, keepdims=True), epsilon)
    return weights.astype(np.float64, copy=False)


def estimate_source_feature_prototypes(
    payload: dict[str, Any],
    model: torch.nn.Module,
    device: torch.device,
    *,
    n_periods: int,
    sequence_stride: int,
    batch_size: int,
    num_classes: int,
    layer: str,
    max_records_per_manifest: int,
    max_epochs_per_stage_record: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    sums: list[np.ndarray | None] = [None for _ in range(num_classes)]
    counts = np.zeros(num_classes, dtype=np.int64)
    manifests = checkpoint_manifest_paths(payload, "train_manifests")
    if not manifests:
        raise RuntimeError("Checkpoint payload has no train_manifests for feature prototypes")
    provenance: list[dict[str, Any]] = []
    feature_dim: int | None = None
    for manifest in manifests:
        dataset = build_checkpoint_dataset(payload, manifest, split="train")
        record_indices = selected_record_indices_rng(
            len(dataset.records),
            max_records_per_manifest,
            rng,
        )
        manifest_counts = np.zeros(num_classes, dtype=np.int64)
        for record_idx in tqdm(record_indices, desc=f"source feature prototypes {manifest.stem}", leave=False):
            signal, labels = normalized_record_signal(dataset, int(record_idx), load_labels=True)
            assert labels is not None
            features = extract_record_features(
                model,
                signal,
                device,
                n_periods=n_periods,
                sequence_stride=sequence_stride,
                batch_size=batch_size,
                layer=layer,
            )
            if feature_dim is None:
                feature_dim = int(features.shape[1])
            for class_idx in range(num_classes):
                candidates = np.flatnonzero(labels == class_idx)
                if max_epochs_per_stage_record > 0 and candidates.size > max_epochs_per_stage_record:
                    candidates = np.sort(
                        rng.choice(candidates, size=max_epochs_per_stage_record, replace=False)
                    )
                if candidates.size == 0:
                    continue
                class_sum = features[candidates].sum(axis=0, dtype=np.float64)
                if sums[class_idx] is None:
                    sums[class_idx] = np.zeros_like(class_sum, dtype=np.float64)
                sums[class_idx] = sums[class_idx] + class_sum
                counts[class_idx] += int(candidates.size)
                manifest_counts[class_idx] += int(candidates.size)
            clear_record_cache(dataset, int(record_idx))
        provenance.append(
            {
                "manifest": str(manifest),
                "sampled_records": int(record_indices.size),
                "sampled_epoch_counts_by_stage": {
                    STAGE_NAMES[index] if index < len(STAGE_NAMES) else str(index): int(manifest_counts[index])
                    for index in range(num_classes)
                },
            }
        )
    if feature_dim is None or np.any(counts == 0):
        raise RuntimeError(f"Cannot estimate feature prototypes; per-stage counts={counts.tolist()}")
    prototypes = np.zeros((num_classes, feature_dim), dtype=np.float64)
    for class_idx in range(num_classes):
        assert sums[class_idx] is not None
        prototypes[class_idx] = sums[class_idx] / float(counts[class_idx])
    metadata = {
        "feature_layer": layer,
        "feature_dim": int(feature_dim),
        "source_epoch_counts_by_stage": {
            STAGE_NAMES[index] if index < len(STAGE_NAMES) else str(index): int(counts[index])
            for index in range(num_classes)
        },
        "source_manifests": provenance,
        "max_source_records_per_manifest": int(max_records_per_manifest),
        "max_epochs_per_stage_record": int(max_epochs_per_stage_record),
    }
    return prototypes, metadata


def probability_frame(
    probabilities: np.ndarray,
    *,
    labels: np.ndarray,
    subject_ids: np.ndarray,
    recording_ids: np.ndarray,
    epoch_indices: np.ndarray,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "subject_id": subject_ids,
            "recording_id": recording_ids,
            "epoch_idx": epoch_indices,
            "y_true": labels,
            "y_pred": probabilities.argmax(axis=1).astype(np.int64),
        }
    )
    for class_idx in range(probabilities.shape[1]):
        label = STAGE_NAMES[class_idx] if class_idx < len(STAGE_NAMES) else str(class_idx)
        frame[f"prob_{label}"] = probabilities[:, class_idx]
    return frame


def _curve_rms_db(values: np.ndarray) -> float:
    curve_db = np.asarray(log_power_to_db(values), dtype=np.float64)
    return float(np.sqrt(np.mean(np.square(curve_db))))


def main() -> None:
    args = build_parser().parse_args()
    strengths = parse_strengths(args.strengths)
    if args.target_iterations < 1:
        raise ValueError("--target-iterations must be >= 1")
    checkpoint = resolve_path(args.checkpoint)
    artifact_path = resolve_path(args.artifact)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device(args.device)
    model, payload = restore_lodo_model(checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    artifact = StageConditionedSpectralArtifact.load(artifact_path)
    data_cfg = payload["data"]
    target_manifest = (
        resolve_path(args.target_manifest)
        if args.target_manifest is not None
        else resolve_path(data_cfg["target_test_manifest"])
    )
    dataset = build_checkpoint_dataset(payload, target_manifest, split="test")
    indices = selected_indices(len(dataset.records), args.max_target_records, args.seed + 1)
    sampling_rate = float(data_cfg.get("sampling_rate", 100.0))
    n_periods = int(data_cfg.get("n_periods", 1))
    sequence_stride = int(
        data_cfg.get("test_sequence_stride")
        or data_cfg.get("sequence_stride")
        or n_periods
    )
    num_classes = int(data_cfg.get("num_classes", payload["model"]["num_classes"]))
    aggregation = str(payload.get("eval", {}).get("aggregation", "subject_mean"))
    feature_prototypes: np.ndarray | None = None
    feature_prototype_metadata: dict[str, Any] | None = None
    if args.pasf_physiology_weight == "feature_cosine":
        feature_prototypes, feature_prototype_metadata = estimate_source_feature_prototypes(
            payload,
            model,
            device,
            n_periods=n_periods,
            sequence_stride=sequence_stride,
            batch_size=args.batch_size,
            num_classes=num_classes,
            layer=args.feature_cosine_layer,
            max_records_per_manifest=args.feature_prototype_max_source_records_per_manifest,
            max_epochs_per_stage_record=args.feature_prototype_max_epochs_per_stage_record,
            seed=args.seed,
        )
        (output_dir / "feature_cosine_prototypes.json").write_text(
            json.dumps(feature_prototype_metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    candidate_parts: list[list[list[np.ndarray]]] = [
        [[] for _ in range(args.target_iterations)] for _ in strengths
    ]
    label_parts: list[np.ndarray] = []
    subject_ids: list[str] = []
    recording_ids: list[str] = []
    record_offsets = [0]
    diagnostic_rows: list[dict[str, Any]] = []
    physiology_weight_parts: list[np.ndarray] = []

    # No target label member is accessed until every candidate forward pass is complete.
    for selected_position, record_idx in enumerate(tqdm(indices, desc="PASF strength grid")):
        signal, _ = normalized_record_signal(dataset, int(record_idx), load_labels=False)
        record = dataset.records[int(record_idx)]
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
        physiology_weights_for_pasf: np.ndarray | None = None
        if args.pasf_physiology_weight == "cosine":
            diagnostic_templates = artifact.stage_log_psd
            if args.pasf_template_mode == "source_mixture":
                diagnostic_templates, _ = source_mixture_stage_templates(
                    target_log_psd,
                    artifact,
                    temperature=args.source_mixture_temperature,
                )
            physiology_weights_for_pasf = cosine_template_weights(
                target_log_psd,
                diagnostic_templates,
                temperature=args.cosine_temperature,
            ).astype(np.float64)
            physiology_weight_parts.append(physiology_weights_for_pasf.astype(np.float32))
        elif args.pasf_physiology_weight == "feature_cosine":
            if feature_prototypes is None:
                raise RuntimeError("feature_cosine prototypes were not initialized")
            target_features = extract_record_features(
                model,
                signal,
                device,
                n_periods=n_periods,
                sequence_stride=sequence_stride,
                batch_size=args.batch_size,
                layer=args.feature_cosine_layer,
            )
            physiology_weights_for_pasf = feature_cosine_weights(
                target_features,
                feature_prototypes,
                temperature=args.cosine_temperature,
            )
            physiology_weight_parts.append(physiology_weights_for_pasf.astype(np.float32))
        epochs = int(signal.shape[0])
        subject_ids.append(str(record.subject_id))
        recording_ids.append(str(record.recording_id))
        record_offsets.append(record_offsets[-1] + epochs)

        for strength_idx, strength in enumerate(strengths):
            if np.isclose(strength, 0.0):
                zero_estimate = infer_recording_nuisance(
                    target_log_psd,
                    (
                        None
                        if args.pasf_physiology_weight in {"cosine", "uniform", "none"}
                        else (
                            physiology_weights_for_pasf
                            if args.pasf_physiology_weight == "feature_cosine"
                            else raw_probabilities
                        )
                    ),
                    artifact,
                    ridge=args.ridge,
                    smoothness=args.smoothness,
                    max_correction_db=args.max_correction_db,
                    coefficient_prior_weight=args.coefficient_prior_weight,
                    stage_equal=args.stage_equal,
                    stage_probability_power=args.stage_probability_power,
                    entropy_reliability_weight=args.entropy_reliability_weight,
                    min_stage_effective_size=args.min_stage_effective_size,
                    min_stage_weight_mass=args.min_stage_weight_mass,
                    min_valid_stages=args.min_valid_stages,
                    required_stage_index=(
                        None if args.required_stage_index < 0 else args.required_stage_index
                    ),
                    stage_consistency_weight=args.stage_consistency_weight,
                    stage_consistency_floor=args.stage_consistency_floor,
                    stage_consistency_mode=args.stage_consistency_mode,
                    physiology_protection_weight=args.physiology_protection_weight,
                    physiology_protection_floor=args.physiology_protection_floor,
                    physiology_zero_weight=args.physiology_zero_weight,
                    physiology_weight=args.pasf_physiology_weight,
                    cosine_temperature=args.cosine_temperature,
                    template_mode=args.pasf_template_mode,
                    source_mixture_temperature=args.source_mixture_temperature,
                )
                zero_residual_rms_db = _curve_rms_db(zero_estimate.residual_median)
                for iteration_idx in range(args.target_iterations):
                    candidate_parts[strength_idx][iteration_idx].append(
                        raw_probabilities.astype(np.float32, copy=False)
                    )
                    diagnostic_rows.append(
                        {
                            "selected_position": int(selected_position),
                            "record_idx": int(record_idx),
                            "subject_id": str(record.subject_id),
                            "recording_id": str(record.recording_id),
                            "strength": float(strength),
                            "iteration": int(iteration_idx + 1),
                            "epochs": epochs,
                            "entropy": entropy_from_probabilities(raw_probabilities),
                            "entropy_delta_from_raw": 0.0,
                            "prediction_disagreement_rate": 0.0,
                            "curve_change_rms_db": 0.0,
                            "post_residual_rms_db": zero_residual_rms_db,
                            "residual_rms_db": zero_residual_rms_db,
                            "applied_curve_rms_db": 0.0,
                            "clipped_fraction": 0.0,
                            "rms_db": 0.0,
                            "max_abs_db": 0.0,
                            "coefficient_z_norm": 0.0,
                        }
                    )
                continue

            probabilities = raw_probabilities
            previous_curve: np.ndarray | None = None
            raw_entropy = entropy_from_probabilities(raw_probabilities)
            for iteration_idx in range(args.target_iterations):
                estimate = infer_recording_nuisance(
                    target_log_psd,
                    (
                        None
                        if args.pasf_physiology_weight in {"cosine", "uniform", "none"}
                        else (
                            physiology_weights_for_pasf
                            if args.pasf_physiology_weight == "feature_cosine"
                            else probabilities
                        )
                    ),
                    artifact,
                    ridge=args.ridge,
                    smoothness=args.smoothness,
                    max_correction_db=args.max_correction_db,
                    coefficient_prior_weight=args.coefficient_prior_weight,
                    stage_equal=args.stage_equal,
                    stage_probability_power=args.stage_probability_power,
                    entropy_reliability_weight=args.entropy_reliability_weight,
                    min_stage_effective_size=args.min_stage_effective_size,
                    min_stage_weight_mass=args.min_stage_weight_mass,
                    min_valid_stages=args.min_valid_stages,
                    required_stage_index=(
                        None if args.required_stage_index < 0 else args.required_stage_index
                    ),
                    stage_consistency_weight=args.stage_consistency_weight,
                    stage_consistency_floor=args.stage_consistency_floor,
                    stage_consistency_mode=args.stage_consistency_mode,
                    physiology_protection_weight=args.physiology_protection_weight,
                    physiology_protection_floor=args.physiology_protection_floor,
                    physiology_zero_weight=args.physiology_zero_weight,
                    physiology_weight=args.pasf_physiology_weight,
                    cosine_temperature=args.cosine_temperature,
                    template_mode=args.pasf_template_mode,
                    source_mixture_temperature=args.source_mixture_temperature,
                )
                curve_change_rms_db = 0.0
                if previous_curve is not None:
                    curve_change_rms_db = float(
                        np.sqrt(
                            np.mean(
                                np.square(
                                    np.asarray(
                                        log_power_to_db(
                                            estimate.curve_log_power - previous_curve
                                        )
                                    )
                                )
                            )
                        )
                    )
                corrected_signal = apply_log_psd_correction(
                    signal,
                    sampling_rate=sampling_rate,
                    frequency_hz=artifact.frequency_hz,
                    nuisance_log_power=estimate.curve_log_power,
                    strength=float(strength),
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
                candidate_parts[strength_idx][iteration_idx].append(
                    probabilities.astype(np.float32, copy=False)
                )
                diagnostic_rows.append(
                    {
                        "selected_position": int(selected_position),
                        "record_idx": int(record_idx),
                        "subject_id": str(record.subject_id),
                        "recording_id": str(record.recording_id),
                        "strength": float(strength),
                        "iteration": int(iteration_idx + 1),
                        "epochs": epochs,
                        "entropy": entropy_from_probabilities(probabilities),
                        "entropy_delta_from_raw": (
                            entropy_from_probabilities(probabilities) - raw_entropy
                        ),
                        "prediction_disagreement_rate": float(
                            np.mean(
                                probabilities.argmax(axis=1)
                                != raw_probabilities.argmax(axis=1)
                            )
                        ),
                        "curve_change_rms_db": curve_change_rms_db,
                        "post_residual_rms_db": _curve_rms_db(
                            estimate.residual_median - float(strength) * estimate.curve_log_power
                        ),
                        "residual_rms_db": _curve_rms_db(estimate.residual_median),
                        "applied_curve_rms_db": _curve_rms_db(
                            float(strength) * estimate.curve_log_power
                        ),
                        **nuisance_to_dict(estimate),
                    }
                )
                previous_curve = estimate.curve_log_power.copy()
        clear_record_cache(dataset, int(record_idx))

    # Target labels become accessible only after all raw/corrected candidate forwards.
    for record_idx in indices:
        _signal, labels = dataset._load_record(int(record_idx))
        label_parts.append(np.asarray(labels, dtype=np.int64))
        clear_record_cache(dataset, int(record_idx))
    labels = np.concatenate(label_parts)
    total_epochs = int(labels.size)
    epoch_subject_ids = np.empty(total_epochs, dtype=object)
    epoch_recording_ids = np.empty(total_epochs, dtype=object)
    epoch_indices = np.empty(total_epochs, dtype=np.int64)
    for position, (subject_id, recording_id) in enumerate(zip(subject_ids, recording_ids)):
        start, stop = record_offsets[position : position + 2]
        epoch_subject_ids[start:stop] = subject_id
        epoch_recording_ids[start:stop] = recording_id
        epoch_indices[start:stop] = np.arange(stop - start, dtype=np.int64)

    cosine_summary: dict[str, Any] | None = None
    if args.pasf_physiology_weight in {"cosine", "feature_cosine"}:
        cosine_weights = np.concatenate(physiology_weight_parts, axis=0).astype(np.float64)
        if cosine_weights.shape != (total_epochs, num_classes):
            raise RuntimeError(
                f"{args.pasf_physiology_weight} weight shape mismatch: {cosine_weights.shape} != "
                f"{(total_epochs, num_classes)}"
            )
        if not np.all(np.isfinite(cosine_weights)) or not np.allclose(
            cosine_weights.sum(axis=1), 1.0, atol=1e-6
        ):
            raise RuntimeError(f"{args.pasf_physiology_weight} weights are non-finite or do not sum to one")
        cosine_predictions = cosine_weights.argmax(axis=1).astype(np.int64)
        cosine_entropy = -np.sum(
            cosine_weights * np.log(np.maximum(cosine_weights, np.finfo(np.float64).tiny)),
            axis=1,
        )
        counts = np.bincount(cosine_predictions, minlength=num_classes)
        recording_rows: list[dict[str, Any]] = []
        for position, (subject_id, recording_id) in enumerate(zip(subject_ids, recording_ids)):
            start, stop = record_offsets[position : position + 2]
            record_predictions = cosine_predictions[start:stop]
            record_labels = labels[start:stop]
            row: dict[str, Any] = {
                "subject_id": subject_id,
                "recording_id": recording_id,
                "epochs": int(stop - start),
                "cosine_entropy_mean": float(np.mean(cosine_entropy[start:stop])),
                "cosine_entropy_normalized_mean": float(
                    np.mean(cosine_entropy[start:stop]) / np.log(float(num_classes))
                ),
                "offline_accuracy": float(np.mean(record_predictions == record_labels)),
                "offline_macro_f1": float(
                    f1_score(
                        record_labels,
                        record_predictions,
                        labels=np.arange(num_classes),
                        average="macro",
                        zero_division=0,
                    )
                ),
            }
            for class_idx in range(num_classes):
                stage = STAGE_NAMES[class_idx] if class_idx < len(STAGE_NAMES) else str(class_idx)
                stage_count = int(np.sum(record_predictions == class_idx))
                row[f"argmax_{stage}_count"] = stage_count
                row[f"argmax_{stage}_fraction"] = stage_count / float(stop - start)
            recording_rows.append(row)
        pd.DataFrame.from_records(recording_rows).to_csv(
            output_dir / f"{args.pasf_physiology_weight}_weight_recording_diagnostics.csv", index=False
        )
        cosine_frame = probability_frame(
            cosine_weights,
            labels=labels,
            subject_ids=epoch_subject_ids,
            recording_ids=epoch_recording_ids,
            epoch_indices=epoch_indices,
        )
        cosine_metrics = compute_metrics_from_predictions(
            cosine_frame, num_classes=num_classes, aggregation=aggregation
        )
        cosine_summary = {
            "temperature": float(args.cosine_temperature),
            "mode": args.pasf_physiology_weight,
            "weights_use_raw_target_log_psd_only": args.pasf_physiology_weight == "cosine",
            "weights_use_frozen_model_probabilities": False,
            "feature_prototype_metadata": feature_prototype_metadata,
            "mean_entropy": float(np.mean(cosine_entropy)),
            "normalized_mean_entropy": float(np.mean(cosine_entropy) / np.log(float(num_classes))),
            "argmax_counts": {
                (STAGE_NAMES[index] if index < len(STAGE_NAMES) else str(index)): int(counts[index])
                for index in range(num_classes)
            },
            "argmax_fractions": {
                (STAGE_NAMES[index] if index < len(STAGE_NAMES) else str(index)): float(
                    counts[index] / total_epochs
                )
                for index in range(num_classes)
            },
            "offline_epoch_accuracy": float(np.mean(cosine_predictions == labels)),
            "offline_epoch_macro_f1": float(
                f1_score(
                    labels,
                    cosine_predictions,
                    labels=np.arange(num_classes),
                    average="macro",
                    zero_division=0,
                )
            ),
            "offline_subject_aggregated_metrics": cosine_metrics.to_dict(),
        }
        (output_dir / f"{args.pasf_physiology_weight}_weight_summary.json").write_text(
            json.dumps(cosine_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    probabilities = np.empty(
        (len(strengths), args.target_iterations, total_epochs, num_classes),
        dtype=np.float32,
    )
    metric_rows: list[dict[str, Any]] = []
    subject_frames: list[pd.DataFrame] = []
    for strength_idx, strength in enumerate(strengths):
        for iteration_idx in range(args.target_iterations):
            values = np.concatenate(candidate_parts[strength_idx][iteration_idx], axis=0)
            if values.shape != (total_epochs, num_classes):
                raise RuntimeError(
                    f"Candidate shape mismatch for strength={strength}, iteration={iteration_idx + 1}: "
                    f"{values.shape}"
                )
            probabilities[strength_idx, iteration_idx] = values
            frame = probability_frame(
                values,
                labels=labels,
                subject_ids=epoch_subject_ids,
                recording_ids=epoch_recording_ids,
                epoch_indices=epoch_indices,
            )
            metrics = compute_metrics_from_predictions(
                frame, num_classes=num_classes, aggregation=aggregation
            )
            metric_rows.append(
                {
                    "strength": float(strength),
                    "iteration": int(iteration_idx + 1),
                    **{
                        key: float(getattr(metrics, key))
                        for key in (
                            "accuracy",
                            "macro_f1",
                            "balanced_accuracy",
                            "cohen_kappa",
                        )
                    },
                    **{
                        f"f1_{stage}": float(metrics.per_stage_f1[stage])
                        for stage in metrics.per_stage_f1
                    },
                }
            )
            subject_metrics = compute_subject_metrics_from_predictions(
                frame, num_classes=num_classes
            )
            subject_metrics.insert(0, "iteration", int(iteration_idx + 1))
            subject_metrics.insert(0, "strength", float(strength))
            subject_frames.append(subject_metrics)

    metrics_frame = pd.DataFrame.from_records(metric_rows)
    metrics_frame.to_csv(output_dir / "strength_grid_metrics.csv", index=False)
    pd.concat(subject_frames, ignore_index=True).to_csv(
        output_dir / "strength_grid_metrics_by_subject.csv", index=False
    )
    pd.DataFrame.from_records(diagnostic_rows).to_csv(
        output_dir / "strength_grid_recording_diagnostics.csv", index=False
    )
    np.savez_compressed(
        output_dir / "strength_grid_candidates.npz",
        strengths=strengths,
        iterations=np.arange(1, args.target_iterations + 1, dtype=np.int64),
        probabilities=probabilities,
        labels=labels,
        record_offsets=np.asarray(record_offsets, dtype=np.int64),
        subject_ids=np.asarray(subject_ids, dtype=str),
        recording_ids=np.asarray(recording_ids, dtype=str),
    )
    best = metrics_frame.loc[metrics_frame["macro_f1"].idxmax()].to_dict()
    summary = {
        "checkpoint": str(checkpoint),
        "artifact": str(artifact_path),
        "target_manifest": str(target_manifest),
        "target_inference_uses_labels": False,
        "labels_attached_after_all_candidate_forwards": True,
        "strengths": strengths.tolist(),
        "target_iterations": int(args.target_iterations),
        "max_correction_db": float(args.max_correction_db),
        "ridge": float(args.ridge),
        "smoothness": float(args.smoothness),
        "coefficient_prior_weight": float(args.coefficient_prior_weight),
        "stage_equal": bool(args.stage_equal),
        "stage_probability_power": float(args.stage_probability_power),
        "entropy_reliability_weight": float(args.entropy_reliability_weight),
        "min_stage_effective_size": float(args.min_stage_effective_size),
        "min_stage_weight_mass": float(args.min_stage_weight_mass),
        "min_valid_stages": int(args.min_valid_stages),
        "required_stage_index": (
            None if args.required_stage_index < 0 else int(args.required_stage_index)
        ),
        "stage_consistency_weight": float(args.stage_consistency_weight),
        "stage_consistency_floor": float(args.stage_consistency_floor),
        "stage_consistency_mode": args.stage_consistency_mode,
        "physiology_protection_weight": float(args.physiology_protection_weight),
        "physiology_protection_floor": float(args.physiology_protection_floor),
        "physiology_zero_weight": float(args.physiology_zero_weight),
        "pasf_physiology_weight": args.pasf_physiology_weight,
        "cosine_temperature": float(args.cosine_temperature),
        "pasf_template_mode": args.pasf_template_mode,
        "source_mixture_temperature": float(args.source_mixture_temperature),
        "cosine_weight_diagnostics": cosine_summary,
        "records": int(len(indices)),
        "subjects": int(len(set(subject_ids))),
        "epochs": total_epochs,
        "aggregation": aggregation,
        "best_target_observed_configuration_for_diagnostic_ceiling_only": best,
    }
    (output_dir / "strength_grid_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
