from __future__ import annotations

"""Materialize label-free frequency-resolved PASF mechanism curves.

This reuses the frozen source-only probabilities and the exact no-smoothing
component-ablation estimator. Target labels are never loaded or used.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch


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
from run_pasf_component_ablation_target import (  # noqa: E402
    STAGE_NAMES,
    adaptive_strength,
    clip_curve,
    normalize_probabilities,
)
from run_pasf_shared_energy_strength_downstream import (  # noqa: E402
    weighted_frequency_median,
)
from run_stage_conditioned_spectral_pilot import (  # noqa: E402
    clear_record_cache,
    normalized_record_signal,
)
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    StageConditionedSpectralArtifact,
    compute_log_psd,
    log_power_to_db,
)
from tentsleep.tta_pipeline import build_checkpoint_dataset  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics-json", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--welch-nperseg", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metrics_path = resolve_path(args.metrics_json)
    artifact_path = resolve_path(args.artifact)
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    curves_path = output_dir / "no_spline_mechanism_curves.csv.gz"
    diagnostics_path = output_dir / "no_spline_mechanism_diagnostics.csv"
    metadata_path = output_dir / "no_spline_mechanism_metadata.json"
    for path in (curves_path, diagnostics_path, metadata_path):
        if path.exists() and path.stat().st_size > 0 and not args.overwrite:
            raise FileExistsError(f"refusing to overwrite existing output: {path}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    checkpoint = resolve_path(Path(metrics["checkpoint"]))
    target_manifest = resolve_path(Path(metrics["target_manifest"]))
    source_predictions = resolve_path(Path(metrics["source_predictions"]))
    checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    artifact = StageConditionedSpectralArtifact.load(artifact_path)
    cache = _load_source_predictions(source_predictions)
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

    sampling_rate = float(checkpoint_payload["data"].get("sampling_rate", 100.0))
    equal_stage_weights = np.full(len(STAGE_NAMES), 1.0 / len(STAGE_NAMES))
    curve_rows: list[dict[str, float | int | str]] = []
    diagnostic_rows: list[dict[str, float | int | str]] = []

    for position, record_idx in enumerate(range(len(dataset.records))):
        record = dataset.records[record_idx]
        subject_id, recording_id = _record_key(record)
        start, stop = cache["record_offsets"][position : position + 2]
        probabilities = normalize_probabilities(
            np.asarray(cache["probabilities"][start:stop], dtype=np.float64)
        )
        signal, _ = normalized_record_signal(dataset, record_idx, load_labels=False)
        _, log_psd = compute_log_psd(
            signal,
            sampling_rate=sampling_rate,
            nperseg=args.welch_nperseg,
            frequency_hz=artifact.frequency_hz,
        )

        raw_stage = np.empty_like(artifact.stage_log_psd, dtype=np.float64)
        for state_index in range(len(STAGE_NAMES)):
            raw_stage[state_index] = weighted_frequency_median(
                log_psd - artifact.stage_log_psd[state_index][None, :],
                probabilities[:, state_index],
            )
        shared_raw, gamma, e_shared, e_state = adaptive_strength(
            raw_stage, equal_stage_weights
        )
        shared_clipped, clipped_fraction = clip_curve(
            shared_raw, args.max_correction_db
        )
        stage_db = np.asarray(log_power_to_db(raw_stage), dtype=np.float64)
        shared_raw_db = np.asarray(log_power_to_db(shared_raw), dtype=np.float64)
        shared_db = np.asarray(log_power_to_db(shared_clipped), dtype=np.float64)
        retained_db = stage_db - shared_db[None, :]
        applied_correction_db = -float(gamma) * shared_db
        corrected_stage_db = stage_db + applied_correction_db[None, :]
        prevalence = probabilities.sum(axis=0)
        prevalence /= prevalence.sum()

        diagnostic_row: dict[str, float | int | str] = {
            "record_idx": int(record_idx),
            "subject_id": str(subject_id),
            "recording_id": str(recording_id),
            "epochs": int(stop - start),
            "gamma": float(gamma),
            "e_shared": float(e_shared),
            "e_state": float(e_state),
            "clipped_fraction": float(clipped_fraction),
            "shared_curve_rms_db": float(np.sqrt(np.mean(np.square(shared_db)))),
            "applied_curve_rms_db": float(
                np.sqrt(np.mean(np.square(applied_correction_db)))
            ),
            "max_abs_applied_db": float(np.max(np.abs(applied_correction_db))),
        }
        for stage, value in zip(STAGE_NAMES, prevalence):
            diagnostic_row[f"pseudo_prevalence_{stage}"] = float(value)
        diagnostic_rows.append(diagnostic_row)

        for state_index, stage in enumerate(STAGE_NAMES):
            for frequency_index, frequency_hz in enumerate(artifact.frequency_hz):
                curve_rows.append(
                    {
                        "subject_id": str(subject_id),
                        "recording_id": str(recording_id),
                        "stage": stage,
                        "stage_index": int(state_index),
                        "frequency_hz": float(frequency_hz),
                        "stage_residual_db": float(stage_db[state_index, frequency_index]),
                        "shared_raw_db": float(shared_raw_db[frequency_index]),
                        "shared_clipped_db": float(shared_db[frequency_index]),
                        "retained_stage_specific_db": float(
                            retained_db[state_index, frequency_index]
                        ),
                        "gamma": float(gamma),
                        "applied_correction_db": float(
                            applied_correction_db[frequency_index]
                        ),
                        "corrected_stage_residual_db": float(
                            corrected_stage_db[state_index, frequency_index]
                        ),
                    }
                )
        clear_record_cache(dataset, record_idx)
        if (position + 1) % 10 == 0 or position + 1 == len(dataset.records):
            print(f"materialized {position + 1}/{len(dataset.records)} recordings", flush=True)

    curves = pd.DataFrame.from_records(curve_rows)
    diagnostics = pd.DataFrame.from_records(diagnostic_rows)
    curves.to_csv(curves_path, index=False, compression="gzip")
    diagnostics.to_csv(diagnostics_path, index=False)
    metadata = {
        "method": "frequency_resolved_equal_stage_shared_residual_v1",
        "b_spline_used": False,
        "basis_type": "identity_frequency_bins",
        "state_conditioning": "source-only probability weighted medians",
        "shared_aggregation": "equal stage",
        "gamma": "adaptive shared-energy ratio",
        "target_labels_used": False,
        "max_correction_db": float(args.max_correction_db),
        "recordings": int(len(diagnostics)),
        "frequency_points": int(artifact.frequency_hz.size),
        "checkpoint": str(checkpoint),
        "artifact": str(artifact_path),
        "target_manifest": str(target_manifest),
        "source_predictions": str(source_predictions),
        "curves_csv": str(curves_path),
        "diagnostics_csv": str(diagnostics_path),
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(curves_path)
    print(diagnostics_path)
    print(metadata_path)


if __name__ == "__main__":
    main()
