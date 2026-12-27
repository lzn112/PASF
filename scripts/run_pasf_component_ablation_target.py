from __future__ import annotations

"""Evaluate the four non-full rows in the PASF component ablation.

The full PASF row is reused from the locked Shared-energy PASF run.  For a
single seed/target pair this runner evaluates, from the same frozen source
probabilities and source artifact:

* marginal: no state-conditioned residuals; smooth marginal alignment; s=1;
* shared_only: equal-state shared residual; smooth; s=1;
* prevalence_weighted: state residuals aggregated by pseudo-state prevalence;
* no_smoothing: equal-state residual and adaptive gamma without the spline.

Target labels are loaded only through the already exported prediction CSV and
are never passed to any curve estimator or strength rule.
"""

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

from materialize_pasf_shared_energy_curves import (  # noqa: E402
    _load_source_predictions,
    _record_key,
    _validate_candidate_alignment,
    resolve_path,
)
from run_pasf_shared_energy_strength_downstream import (  # noqa: E402
    weighted_frequency_median,
)
from run_pasf_strength_grid_target import probability_frame  # noqa: E402
from run_stage_conditioned_spectral_pilot import (  # noqa: E402
    clear_record_cache,
    normalized_record_signal,
)
from tentsleep.mechanism_analysis import (  # noqa: E402
    apply_smooth_projection,
    smooth_projection_matrix,
)
from tentsleep.metrics import compute_metrics_from_predictions  # noqa: E402
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    StageConditionedSpectralArtifact,
    apply_log_psd_correction,
    compute_log_psd,
    log_power_to_db,
)
from tentsleep.train import pick_device  # noqa: E402
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model  # noqa: E402


VARIANTS = (
    "marginal",
    "shared_only",
    "prevalence_weighted",
    "no_smoothing",
)
STAGE_NAMES = ("W", "N1", "N2", "N3", "REM")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--target-manifest", type=Path, required=True)
    parser.add_argument("--source-predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--welch-nperseg", type=int, default=512)
    parser.add_argument("--seed", type=int, required=True)
    return parser


def normalize_probabilities(probabilities: np.ndarray) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    values = np.clip(np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    mass = values.sum(axis=1, keepdims=True)
    if values.ndim != 2 or np.any(mass <= 0.0):
        raise ValueError("probabilities must be a positive epoch-by-state matrix")
    return values / mass


def adaptive_strength(
    stage_curves: np.ndarray,
    state_weights: np.ndarray,
) -> tuple[np.ndarray, float, float, float]:
    curves = np.asarray(stage_curves, dtype=np.float64)
    weights = np.asarray(state_weights, dtype=np.float64).reshape(-1)
    weights = weights / weights.sum()
    shared = np.sum(weights[:, None] * curves, axis=0)
    deviations = curves - shared[None, :]
    e_shared = float(np.mean(np.square(shared)))
    e_state = float(np.sum(weights * np.mean(np.square(deviations), axis=1)))
    gamma = e_shared / (e_shared + e_state + np.finfo(np.float64).eps)
    return shared, float(np.clip(gamma, 0.0, 1.0)), e_shared, e_state


def clip_curve(curve: np.ndarray, max_correction_db: float) -> tuple[np.ndarray, float]:
    values = np.asarray(curve, dtype=np.float64)
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    return np.clip(values, -limit, limit), float(np.mean(np.abs(values) > limit))


def estimate_variants(
    spectra: np.ndarray,
    probabilities: np.ndarray,
    stage_templates: np.ndarray,
    projection: np.ndarray,
    *,
    max_correction_db: float,
) -> dict[str, dict[str, Any]]:
    """Estimate all ablation curves without consulting target labels."""

    log_psd = np.asarray(spectra, dtype=np.float64)
    probs = normalize_probabilities(probabilities)
    templates = np.asarray(stage_templates, dtype=np.float64)
    if log_psd.shape[0] != probs.shape[0] or templates.shape[0] != probs.shape[1]:
        raise ValueError("spectra, probabilities, and templates are misaligned")

    prevalence = probs.sum(axis=0)
    prevalence /= prevalence.sum()
    equal = np.full(templates.shape[0], 1.0 / templates.shape[0], dtype=np.float64)

    raw_stage = np.empty_like(templates)
    for state in range(templates.shape[0]):
        raw_stage[state] = weighted_frequency_median(
            log_psd - templates[state][None, :], probs[:, state]
        )
    smooth_stage = apply_smooth_projection(raw_stage, projection)

    equal_shared, gamma, e_shared, e_state = adaptive_strength(smooth_stage, equal)
    prevalence_shared, prevalence_gamma, prevalence_e_shared, prevalence_e_state = (
        adaptive_strength(smooth_stage, prevalence)
    )
    raw_shared, raw_gamma, raw_e_shared, raw_e_state = adaptive_strength(raw_stage, equal)

    # Marginal alignment deliberately removes state conditioning.  The target
    # marginal is a robust recording median and the source marginal is matched
    # to the recording's label-free pseudo-state prevalence.  It is then fully
    # corrected, so this row has no gamma score.
    target_marginal = np.median(log_psd, axis=0)
    source_marginal = np.sum(prevalence[:, None] * templates, axis=0)
    marginal_raw = target_marginal - source_marginal
    marginal_curve = apply_smooth_projection(marginal_raw[None, :], projection)[0]

    specifications = {
        "marginal": (marginal_curve, 1.0, np.nan, np.nan),
        "shared_only": (equal_shared, 1.0, e_shared, e_state),
        "prevalence_weighted": (
            prevalence_shared,
            prevalence_gamma,
            prevalence_e_shared,
            prevalence_e_state,
        ),
        "no_smoothing": (raw_shared, raw_gamma, raw_e_shared, raw_e_state),
    }
    estimates: dict[str, dict[str, Any]] = {}
    for variant, (curve, strength, shared_energy, state_energy) in specifications.items():
        clipped, clipped_fraction = clip_curve(curve, max_correction_db)
        estimates[variant] = {
            "curve": clipped,
            "strength": float(strength),
            "e_shared": float(shared_energy),
            "e_state": float(state_energy),
            "clipped_fraction": clipped_fraction,
            "prevalence": prevalence.copy(),
        }
    return estimates


def predict_variant_probabilities(
    model: torch.nn.Module,
    signals: dict[str, np.ndarray],
    device: torch.device,
    *,
    n_periods: int,
    sequence_stride: int,
    batch_size: int,
    num_classes: int,
) -> dict[str, np.ndarray]:
    """Predict several corrected views together while preserving record boundaries."""

    if tuple(signals) != VARIANTS:
        raise ValueError("signals must follow the locked component-ablation order")
    example = next(iter(signals.values()))
    if example.ndim != 3 or example.shape[0] < 1:
        raise ValueError("signals must contain epoch-by-channel-by-sample arrays")
    if any(value.shape != example.shape for value in signals.values()):
        raise ValueError("all corrected views must have identical shapes")
    starts = list(range(0, example.shape[0], sequence_stride))
    work = [(variant, start) for variant in VARIANTS for start in starts]
    sums = {
        variant: np.zeros((example.shape[0], num_classes), dtype=np.float64)
        for variant in VARIANTS
    }
    counts = {
        variant: np.zeros(example.shape[0], dtype=np.int64) for variant in VARIANTS
    }
    model.eval()
    with torch.no_grad():
        for offset in range(0, len(work), batch_size):
            batch_work = work[offset : offset + batch_size]
            sequences = np.zeros(
                (len(batch_work), n_periods, example.shape[1], example.shape[2]),
                dtype=np.float32,
            )
            lengths: list[int] = []
            for batch_index, (variant, start) in enumerate(batch_work):
                length = min(n_periods, example.shape[0] - start)
                sequences[batch_index, :length] = signals[variant][start : start + length]
                lengths.append(length)
            probabilities = (
                model(torch.from_numpy(sequences).to(device))
                .softmax(dim=-1)
                .detach()
                .cpu()
                .numpy()
            )
            for batch_index, ((variant, start), length) in enumerate(zip(batch_work, lengths)):
                sums[variant][start : start + length] += probabilities[batch_index, :length]
                counts[variant][start : start + length] += 1
    for variant in VARIANTS:
        if np.any(counts[variant] == 0):
            raise RuntimeError(f"model prediction missed epochs for {variant}")
        sums[variant] /= counts[variant][:, None]
    return sums


def main() -> None:
    args = build_parser().parse_args()
    checkpoint = resolve_path(args.checkpoint)
    artifact_path = resolve_path(args.artifact)
    target_manifest = resolve_path(args.target_manifest)
    source_predictions_path = resolve_path(args.source_predictions)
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
    cache = _load_source_predictions(source_predictions_path)
    dataset = build_checkpoint_dataset(checkpoint_payload, target_manifest, split="test")
    dataset_keys = [_record_key(record) for record in dataset.records]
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
    projection = smooth_projection_matrix(
        artifact.smooth_basis,
        ridge=args.ridge,
        smoothness=args.smoothness,
    )

    probability_parts: dict[str, list[np.ndarray]] = {variant: [] for variant in VARIANTS}
    diagnostics: list[dict[str, Any]] = []
    for position, record_idx in enumerate(
        tqdm(range(len(dataset.records)), desc="PASF component ablations")
    ):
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
        estimates = estimate_variants(
            log_psd,
            raw_probabilities,
            artifact.stage_log_psd,
            projection,
            max_correction_db=args.max_correction_db,
        )
        signals = {
            variant: apply_log_psd_correction(
                signal,
                sampling_rate=sampling_rate,
                frequency_hz=artifact.frequency_hz,
                nuisance_log_power=np.asarray(estimates[variant]["curve"]),
                strength=float(estimates[variant]["strength"]),
            )
            for variant in VARIANTS
        }
        predictions = predict_variant_probabilities(
            model,
            signals,
            device,
            n_periods=n_periods,
            sequence_stride=sequence_stride,
            batch_size=args.batch_size,
            num_classes=num_classes,
        )
        for variant in VARIANTS:
            predicted = predictions[variant]
            if predicted.shape != raw_probabilities.shape:
                raise RuntimeError(f"prediction shape mismatch for {variant}/{key}")
            probability_parts[variant].append(predicted.astype(np.float32))
            estimate = estimates[variant]
            curve_db = np.asarray(log_power_to_db(estimate["curve"]), dtype=np.float64)
            applied_db = float(estimate["strength"]) * curve_db
            row: dict[str, Any] = {
                "variant": variant,
                "record_idx": record_idx,
                "subject_id": key[0],
                "recording_id": key[1],
                "strength": float(estimate["strength"]),
                "e_shared": float(estimate["e_shared"]),
                "e_state": float(estimate["e_state"]),
                "clipped_fraction": float(estimate["clipped_fraction"]),
                "applied_curve_rms_db": float(np.sqrt(np.mean(np.square(applied_db)))),
                "max_abs_applied_db": float(np.max(np.abs(applied_db))),
            }
            for state, value in zip(STAGE_NAMES, estimate["prevalence"]):
                row[f"pseudo_prevalence_{state}"] = float(value)
            diagnostics.append(row)
        clear_record_cache(dataset, record_idx)

    labels = np.asarray(cache["labels"], dtype=np.int64)
    total_epochs = int(labels.size)
    epoch_subjects = np.empty(total_epochs, dtype=object)
    epoch_recordings = np.empty(total_epochs, dtype=object)
    epoch_indices = np.empty(total_epochs, dtype=np.int64)
    for record_index, key in enumerate(dataset_keys):
        start, stop = cache["record_offsets"][record_index : record_index + 2]
        epoch_subjects[start:stop] = key[0]
        epoch_recordings[start:stop] = key[1]
        epoch_indices[start:stop] = np.arange(stop - start, dtype=np.int64)

    metric_payload: dict[str, Any] = {}
    prediction_dir = output_dir / "predictions"
    prediction_dir.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        probabilities = np.concatenate(probability_parts[variant], axis=0)
        frame = probability_frame(
            probabilities,
            labels=labels,
            subject_ids=epoch_subjects,
            recording_ids=epoch_recordings,
            epoch_indices=epoch_indices,
        )
        metrics = compute_metrics_from_predictions(
            frame,
            num_classes=num_classes,
            aggregation=aggregation,
        )
        metric_payload[variant] = metrics.to_dict()
        frame.to_csv(prediction_dir / f"{variant}.csv.gz", index=False, compression="gzip")

    pd.DataFrame.from_records(diagnostics).to_csv(
        output_dir / "recording_diagnostics.csv.gz", index=False, compression="gzip"
    )
    summary = {
        "experiment": "pasf_component_ablation_v1",
        "seed": int(args.seed),
        "checkpoint": str(checkpoint),
        "artifact": str(artifact_path),
        "target_manifest": str(target_manifest),
        "source_predictions": str(source_predictions_path),
        "target_labels_used_for_estimation": False,
        "aggregation": aggregation,
        "records": len(dataset.records),
        "variants": {
            "marginal": {
                "state_conditioned": False,
                "equal_state": None,
                "gamma": False,
                "smooth": True,
                "definition": "median target log-PSD minus pseudo-prevalence-matched source marginal; full correction",
            },
            "shared_only": {
                "state_conditioned": True,
                "equal_state": True,
                "gamma": 1.0,
                "smooth": True,
            },
            "prevalence_weighted": {
                "state_conditioned": True,
                "equal_state": False,
                "gamma": "adaptive",
                "smooth": True,
            },
            "no_smoothing": {
                "state_conditioned": True,
                "equal_state": True,
                "gamma": "adaptive",
                "smooth": False,
            },
        },
        "metrics": metric_payload,
    }
    (output_dir / "metrics_overall.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
