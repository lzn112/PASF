from __future__ import annotations

"""Recompute composition-only frequency leakage for final Shared-energy PASF.

The protocol is deliberately identical to the clean Base -> N3-heavy cells in
``run_pasf_shared_energy_mechanism_2x2.py``: four target domains, seed 42,
50 coupled exact-composition resamples, and the final Shared-energy estimator
without a coefficient prior.  No acquisition response is injected and no
classifier correction is performed.

This focused rerun persists the frequency-resolved composition difference that
the original 2x2 audit only reduced to recording-level scalar metrics.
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
SCRIPT_DIR = PROJECT_ROOT / "scripts"
for path in (SRC_DIR, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from run_pasf_controlled_corruption import (  # noqa: E402
    TARGET_SPECS as CHECKPOINT_SPECS,
    resolve_path,
)
from run_pasf_physiology_only_shift import (  # noqa: E402
    BASE_PROPORTIONS,
    BANDS_HZ,
    N3_HEAVY_PROPORTIONS,
    TARGET_SPECS,
    load_frozen_probability_cache,
    stable_rng,
)
from run_pasf_shared_energy_strength_downstream import (  # noqa: E402
    estimate_shared_energy_curve,
)
from run_stage_conditioned_spectral_pilot import (  # noqa: E402
    clear_record_cache,
    normalized_record_signal,
)
from tentsleep.controlled_corruption import stable_seed  # noqa: E402
from tentsleep.mechanism_analysis import (  # noqa: E402
    maximum_exact_context_size,
    sample_coupled_base_n3_heavy,
    smooth_projection_matrix,
)
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    StageConditionedSpectralArtifact,
    compute_log_psd,
)
from tentsleep.tta_pipeline import build_checkpoint_dataset  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("runs/lodo4_full_pasf_cosine_tau05_20260808"),
    )
    parser.add_argument(
        "--probability-cache-root",
        type=Path,
        default=Path("runs/lodo4_full_seed42_pasf_ablation_20260811/probability"),
    )
    parser.add_argument("--dataset", action="append", choices=tuple(x.key for x in TARGET_SPECS))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resamples", type=int, default=50)
    parser.add_argument("--minimum-context-size", type=int, default=100)
    parser.add_argument("--maximum-context-size", type=int, default=200)
    parser.add_argument("--context-quantum", type=int, default=20)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--max-records-per-dataset", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    return parser


def record_cache_path(root: Path, dataset: str, index: int, recording_id: str) -> Path:
    safe = "".join(character if character.isalnum() else "_" for character in recording_id)[:80]
    return root / "cache" / dataset / f"{index:04d}_{safe}.npz"


def domain_stratified_curve_bootstrap(
    frame: pd.DataFrame,
    *,
    value_column: str,
    frequency_column: str,
    samples: int,
    seed: int,
) -> pd.DataFrame:
    frequencies = np.sort(frame[frequency_column].unique().astype(float))
    domain_matrices: list[np.ndarray] = []
    for _, group in frame.groupby("dataset", sort=True):
        matrix = group.pivot(
            index="recording_id", columns=frequency_column, values=value_column
        ).reindex(columns=frequencies)
        if matrix.isna().any().any():
            raise RuntimeError("frequency table is incomplete within a domain")
        domain_matrices.append(matrix.to_numpy(float))
    point = np.mean([matrix.mean(axis=0) for matrix in domain_matrices], axis=0)
    rng = np.random.default_rng(seed)
    draws = np.zeros((samples, frequencies.size), dtype=np.float64)
    for matrix in domain_matrices:
        indices = rng.integers(0, matrix.shape[0], size=(samples, matrix.shape[0]))
        draws += matrix[indices].mean(axis=1) / len(domain_matrices)
    low, high = np.quantile(draws, (0.025, 0.975), axis=0)
    return pd.DataFrame(
        {
            "frequency_hz": frequencies,
            "mean_delta_db": point,
            "ci95_low": low,
            "ci95_high": high,
        }
    )


def domain_stratified_scalar_bootstrap(
    frame: pd.DataFrame, value: str, *, samples: int, seed: int
) -> tuple[float, float, float]:
    groups = [part[value].to_numpy(float) for _, part in frame.groupby("dataset", sort=True)]
    point = float(np.mean([values.mean() for values in groups]))
    rng = np.random.default_rng(seed)
    draws = np.zeros(samples, dtype=np.float64)
    for values in groups:
        indices = rng.integers(0, values.size, size=(samples, values.size))
        draws += values[indices].mean(axis=1) / len(groups)
    low, high = np.quantile(draws, (0.025, 0.975))
    return point, float(low), float(high)


def main() -> None:
    args = build_parser().parse_args()
    output_dir = resolve_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = resolve_path(args.artifact_root)
    probability_root = resolve_path(args.probability_cache_root)
    selected = set(args.dataset or [spec.key for spec in TARGET_SPECS])
    checkpoint_by_key = {spec.key: spec for spec in CHECKPOINT_SPECS}
    frequency_rows: list[pd.DataFrame] = []
    band_rows: list[dict[str, Any]] = []
    scalar_rows: list[dict[str, Any]] = []
    eligibility_rows: list[dict[str, Any]] = []
    scale = 10.0 / np.log(10.0)

    for spec in [item for item in TARGET_SPECS if item.key in selected]:
        checkpoint_spec = checkpoint_by_key[spec.key]
        artifact = StageConditionedSpectralArtifact.load(
            artifact_root / spec.artifact_subdir / "stage_spectral_artifact.npz"
        )
        clean_probability_map, _ = load_frozen_probability_cache(
            probability_root / spec.artifact_subdir / "grid" / "strength_grid_candidates.npz"
        )
        checkpoint = torch.load(
            resolve_path(checkpoint_spec.checkpoint), map_location="cpu", weights_only=False
        )
        dataset = build_checkpoint_dataset(
            checkpoint, resolve_path(checkpoint_spec.manifest), split="test"
        )
        del checkpoint
        projection = smooth_projection_matrix(
            artifact.smooth_basis, ridge=args.ridge, smoothness=args.smoothness
        )
        included = 0
        for record_index, record in enumerate(
            tqdm(dataset.records, desc=f"shared-energy composition curves {spec.key}")
        ):
            if args.max_records_per_dataset > 0 and included >= args.max_records_per_dataset:
                continue
            cache = record_cache_path(output_dir, spec.key, record_index, record.recording_id)
            context_size: int
            if cache.exists() and not args.no_cache:
                with np.load(cache, allow_pickle=False) as payload:
                    frequency_hz = np.asarray(payload["frequency_hz"], dtype=np.float64)
                    composition_curves_db = np.asarray(
                        payload["composition_curves_db"], dtype=np.float64
                    )
                    context_size = int(np.asarray(payload["context_size"]).item())
            else:
                signal, labels = normalized_record_signal(dataset, record_index, load_labels=True)
                assert labels is not None
                stage_counts = np.bincount(labels, minlength=len(STAGE_NAMES))
                context_size = maximum_exact_context_size(
                    stage_counts,
                    (BASE_PROPORTIONS, N3_HEAVY_PROPORTIONS),
                    maximum=args.maximum_context_size,
                    minimum=args.minimum_context_size,
                    quantum=args.context_quantum,
                )
                if context_size < args.minimum_context_size:
                    eligibility_rows.append(
                        {
                            "dataset": spec.key,
                            "subject_id": record.subject_id,
                            "recording_id": record.recording_id,
                            "included": False,
                            "reason": "no_exact_context_at_minimum_size",
                        }
                    )
                    clear_record_cache(dataset, record_index)
                    continue
                rng = stable_rng(args.seed, spec.key, record.recording_id, "coupled_contexts")
                draws = [
                    sample_coupled_base_n3_heavy(
                        labels,
                        context_size=context_size,
                        base_proportions=BASE_PROPORTIONS,
                        heavy_proportions=N3_HEAVY_PROPORTIONS,
                        rng=rng,
                    )
                    for _ in range(args.resamples)
                ]
                all_indices = np.unique(
                    np.concatenate(
                        [np.concatenate([draw.base_a, draw.n3_heavy]) for draw in draws]
                    )
                )
                sampling_rate = float(artifact.metadata.get("sampling_rate", 100.0))
                frequency_hz, spectra = compute_log_psd(
                    signal[all_indices],
                    sampling_rate=sampling_rate,
                    nperseg=int(artifact.metadata.get("welch_nperseg", 512)),
                    frequency_hz=artifact.frequency_hz,
                )
                lookup = np.full(labels.size, -1, dtype=np.int64)
                lookup[all_indices] = np.arange(all_indices.size)
                probabilities = clean_probability_map.get(str(record.recording_id))
                if probabilities is None or probabilities.shape[0] != labels.size:
                    raise RuntimeError(
                        f"clean probability cache mismatch: {spec.key}/{record.recording_id}"
                    )
                probabilities = np.asarray(probabilities, dtype=np.float64)
                composition_curves: list[np.ndarray] = []
                for draw in draws:
                    base = estimate_shared_energy_curve(
                        spectra[lookup[draw.base_a]],
                        probabilities[draw.base_a],
                        artifact.stage_log_psd,
                        projection,
                        max_correction_db=args.max_correction_db,
                    )["curve"]
                    heavy = estimate_shared_energy_curve(
                        spectra[lookup[draw.n3_heavy]],
                        probabilities[draw.n3_heavy],
                        artifact.stage_log_psd,
                        projection,
                        max_correction_db=args.max_correction_db,
                    )["curve"]
                    composition_curves.append((np.asarray(heavy) - np.asarray(base)) * scale)
                composition_curves_db = np.stack(composition_curves, axis=0)
                cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cache,
                    frequency_hz=np.asarray(frequency_hz, dtype=np.float32),
                    composition_curves_db=composition_curves_db.astype(np.float32),
                    context_size=np.asarray(context_size, dtype=np.int64),
                )
                clear_record_cache(dataset, record_index)

            mean_curve = composition_curves_db.mean(axis=0)
            median_curve = np.median(composition_curves_db, axis=0)
            rms_curve = np.sqrt(np.mean(np.square(composition_curves_db), axis=0))
            mean_abs_curve = np.mean(np.abs(composition_curves_db), axis=0)
            frequency_rows.append(
                pd.DataFrame(
                    {
                        "dataset": spec.key,
                        "subject_id": record.subject_id,
                        "recording_id": record.recording_id,
                        "frequency_hz": frequency_hz,
                        "mean_delta_db": mean_curve,
                        "median_delta_db": median_curve,
                        "rms_delta_db": rms_curve,
                        "mean_absolute_delta_db": mean_abs_curve,
                    }
                )
            )
            scalar_rows.append(
                {
                    "dataset": spec.key,
                    "subject_id": record.subject_id,
                    "recording_id": record.recording_id,
                    "context_size": context_size,
                    "retained_resamples": composition_curves_db.shape[0],
                    "e_comp_db": float(
                        np.mean(np.sqrt(np.mean(np.square(composition_curves_db), axis=1)))
                    ),
                }
            )
            for band, low_hz, high_hz in BANDS_HZ:
                mask = (frequency_hz >= low_hz) & (frequency_hz < high_hz)
                values = composition_curves_db[:, mask]
                band_rows.append(
                    {
                        "dataset": spec.key,
                        "subject_id": record.subject_id,
                        "recording_id": record.recording_id,
                        "band": str(band),
                        "signed_mean_db": float(values.mean()),
                        "rms_db": float(np.sqrt(np.mean(np.square(values)))),
                        "mean_absolute_db": float(np.mean(np.abs(values))),
                    }
                )
            included += 1
            eligibility_rows.append(
                {
                    "dataset": spec.key,
                    "subject_id": record.subject_id,
                    "recording_id": record.recording_id,
                    "included": True,
                    "reason": None,
                }
            )

    frequency_by_recording = pd.concat(frequency_rows, ignore_index=True)
    band_by_recording = pd.DataFrame(band_rows)
    scalar_by_recording = pd.DataFrame(scalar_rows)
    eligibility = pd.DataFrame(eligibility_rows)
    frequency_summary = domain_stratified_curve_bootstrap(
        frequency_by_recording,
        value_column="mean_delta_db",
        frequency_column="frequency_hz",
        samples=args.bootstrap_samples,
        seed=stable_seed(args.seed, "shared_energy_composition_frequency"),
    )
    band_summary_rows: list[dict[str, Any]] = []
    for band_index, (band, _, _) in enumerate(BANDS_HZ):
        selected_band = band_by_recording.loc[band_by_recording["band"].eq(band)]
        point, low, high = domain_stratified_scalar_bootstrap(
            selected_band,
            "signed_mean_db",
            samples=args.bootstrap_samples,
            seed=stable_seed(args.seed, "shared_energy_composition_band", band_index),
        )
        rms_point, rms_low, rms_high = domain_stratified_scalar_bootstrap(
            selected_band,
            "rms_db",
            samples=args.bootstrap_samples,
            seed=stable_seed(args.seed, "shared_energy_composition_band_rms", band_index),
        )
        band_summary_rows.append(
            {
                "band": band,
                "mean_delta_db": point,
                "ci95_low": low,
                "ci95_high": high,
                "rms_db": rms_point,
                "rms_ci95_low": rms_low,
                "rms_ci95_high": rms_high,
            }
        )
    band_summary = pd.DataFrame(band_summary_rows)

    frequency_by_recording.to_csv(
        output_dir / "composition_frequency_by_recording.csv.gz", index=False, compression="gzip"
    )
    frequency_summary.to_csv(output_dir / "composition_frequency_summary.csv", index=False)
    band_by_recording.to_csv(output_dir / "composition_band_by_recording.csv", index=False)
    band_summary.to_csv(output_dir / "composition_band_summary.csv", index=False)
    scalar_by_recording.to_csv(output_dir / "composition_scalar_by_recording.csv", index=False)
    eligibility.to_csv(output_dir / "eligibility_by_recording.csv", index=False)

    reference_path = (
        PROJECT_ROOT
        / "runs"
        / "pasf_shared_energy_mechanism_2x2_20260814"
        / "shared_energy_mechanism_by_recording.csv"
    )
    audit: dict[str, Any] = {}
    if reference_path.exists():
        reference = pd.read_csv(reference_path)
        reference = reference.loc[reference["method"].eq("shared_energy")]
        merged = scalar_by_recording.merge(
            reference[["dataset", "recording_id", "e_comp_db"]],
            on=["dataset", "recording_id"],
            suffixes=("_rerun", "_reference"),
            validate="one_to_one",
        )
        differences = merged["e_comp_db_rerun"] - merged["e_comp_db_reference"]
        audit = {
            "matched_recordings": int(len(merged)),
            "maximum_absolute_e_comp_difference_db": float(np.abs(differences).max()),
            "mean_absolute_e_comp_difference_db": float(np.abs(differences).mean()),
        }
    protocol = {
        "experiment": "shared_energy_composition_frequency_rerun",
        "estimator": "final_shared_energy_without_coefficient_prior",
        "base_proportions": BASE_PROPORTIONS.tolist(),
        "n3_heavy_proportions": N3_HEAVY_PROPORTIONS.tolist(),
        "seed": args.seed,
        "resamples": args.resamples,
        "minimum_context_size": args.minimum_context_size,
        "maximum_context_size": args.maximum_context_size,
        "context_quantum": args.context_quantum,
        "ridge": args.ridge,
        "smoothness": args.smoothness,
        "max_correction_db": args.max_correction_db,
        "acquisition_corruption": None,
        "classifier_correction": False,
        "target_labels_used_for_composition_sampling_only": True,
        "statistical_unit": "recording",
        "domain_weighting": "equal_four_domain_macro",
        "eligible_recordings": int(eligibility["included"].sum()),
        "consistency_audit": audit,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({"output_dir": str(output_dir), **protocol}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
