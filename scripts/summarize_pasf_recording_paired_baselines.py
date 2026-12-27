from __future__ import annotations

"""Summarize recording-level PASF paired differences against input baselines.

The independent unit is a target recording. Metrics are first computed for each
seed/recording pair, paired within that seed, and then averaged across available
training seeds for the same recording. Confidence intervals resample recordings
within each target domain and give the four target domains equal weight.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from tentsleep.metrics import compute_metrics


SEEDS = (7, 17, 23, 42, 1337)
TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa")
KEY_COLUMNS = ("subject_id", "recording_id", "epoch_idx")


def prediction_metrics(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    required = {*KEY_COLUMNS, "y_true", "y_pred"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    if frame.duplicated(list(KEY_COLUMNS)).any():
        raise ValueError(f"{path} contains duplicate epoch keys")

    rows: list[dict[str, object]] = []
    for (subject_id, recording_id), part in frame.groupby(
        ["subject_id", "recording_id"], sort=True
    ):
        bundle = compute_metrics(
            part["y_true"].to_numpy(dtype=np.int64),
            part["y_pred"].to_numpy(dtype=np.int64),
            num_classes=5,
        )
        rows.append(
            {
                "subject_id": str(subject_id),
                "recording_id": str(recording_id),
                "n_epochs": int(len(part)),
                **{metric: float(getattr(bundle, metric)) for metric in METRICS},
            }
        )
    return pd.DataFrame.from_records(rows)


def verify_epoch_pair(corrected_path: Path, baseline_path: Path) -> None:
    corrected = pd.read_csv(
        corrected_path, usecols=[*KEY_COLUMNS, "y_true"]
    ).sort_values(list(KEY_COLUMNS), ignore_index=True)
    baseline = pd.read_csv(
        baseline_path, usecols=[*KEY_COLUMNS, "y_true"]
    ).sort_values(list(KEY_COLUMNS), ignore_index=True)
    if len(corrected) != len(baseline):
        raise ValueError(
            f"Epoch count mismatch: {corrected_path} ({len(corrected)}) vs "
            f"{baseline_path} ({len(baseline)})"
        )
    if not corrected[list(KEY_COLUMNS)].equals(baseline[list(KEY_COLUMNS)]):
        raise ValueError(f"Epoch keys do not align: {corrected_path} vs {baseline_path}")
    if not np.array_equal(
        corrected["y_true"].to_numpy(), baseline["y_true"].to_numpy()
    ):
        raise ValueError(f"Ground-truth labels do not align: {corrected_path} vs {baseline_path}")


def paired_recording_rows(
    *,
    pasf_root: Path,
    baseline_roots: dict[str, Path],
    allow_incomplete: bool,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    rows: list[pd.DataFrame] = []
    missing_jobs: list[dict[str, object]] = []
    for seed in SEEDS:
        for target in TARGETS:
            run_dir = pasf_root / f"seed{seed}" / target
            corrected_path = run_dir / "corrected_predictions.csv"
            if not corrected_path.is_file():
                raise FileNotFoundError(corrected_path)
            corrected = prediction_metrics(corrected_path)

            method_paths = {
                "source_only": run_dir / "source_only_predictions.csv",
                **{
                    method: root
                    / f"seed{seed}"
                    / target
                    / "target_source_only_predictions.csv"
                    for method, root in baseline_roots.items()
                },
            }
            for baseline, baseline_path in method_paths.items():
                if not baseline_path.is_file():
                    missing_jobs.append(
                        {
                            "seed": seed,
                            "target": target,
                            "baseline": baseline,
                            "path": str(baseline_path),
                        }
                    )
                    if allow_incomplete:
                        continue
                    raise FileNotFoundError(baseline_path)

                verify_epoch_pair(corrected_path, baseline_path)
                reference = prediction_metrics(baseline_path)
                paired = corrected.merge(
                    reference,
                    on=["subject_id", "recording_id", "n_epochs"],
                    how="inner",
                    suffixes=("_pasf", "_baseline"),
                    validate="one_to_one",
                )
                if len(paired) != len(corrected) or len(paired) != len(reference):
                    raise ValueError(
                        f"Recording keys do not align for seed={seed}, target={target}, "
                        f"baseline={baseline}"
                    )
                paired.insert(0, "baseline", baseline)
                paired.insert(0, "target", target)
                paired.insert(0, "seed", seed)
                for metric in METRICS:
                    paired[f"delta_{metric}"] = (
                        paired[f"{metric}_pasf"] - paired[f"{metric}_baseline"]
                    )
                rows.append(paired)

    if not rows:
        raise RuntimeError("No complete paired prediction sets were found")
    return pd.concat(rows, ignore_index=True), missing_jobs


def collapse_across_seeds(per_seed: pd.DataFrame) -> pd.DataFrame:
    value_columns = [
        column
        for column in per_seed.columns
        if column.endswith("_pasf")
        or column.endswith("_baseline")
        or column.startswith("delta_")
    ]
    collapsed = (
        per_seed.groupby(
            ["target", "baseline", "subject_id", "recording_id"], sort=True
        )[value_columns]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    collapsed.columns = [
        "_".join(str(value) for value in column if str(value))
        if isinstance(column, tuple)
        else str(column)
        for column in collapsed.columns
    ]
    return collapsed


def _domain_equal_bootstrap(
    parts: Iterable[np.ndarray], *, samples: int, rng: np.random.Generator
) -> np.ndarray:
    arrays = [np.asarray(part, dtype=np.float64) for part in parts]
    if any(len(part) == 0 for part in arrays):
        raise ValueError("Every target domain must contain at least one recording")
    draws = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        draws[index] = float(
            np.mean(
                [
                    np.mean(rng.choice(part, size=len(part), replace=True))
                    for part in arrays
                ]
            )
        )
    return draws


def summarize_collapsed(
    collapsed: pd.DataFrame, *, samples: int, seed: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for baseline, baseline_frame in collapsed.groupby("baseline", sort=True):
        for metric in METRICS:
            column = f"delta_{metric}_mean"
            for target, target_frame in baseline_frame.groupby("target", sort=True):
                values = target_frame[column].to_numpy(dtype=np.float64)
                rng = np.random.default_rng(seed + sum(ord(x) for x in f"{baseline}{metric}{target}"))
                draws = np.asarray(
                    [
                        np.mean(rng.choice(values, size=len(values), replace=True))
                        for _ in range(samples)
                    ],
                    dtype=np.float64,
                )
                low, high = np.quantile(draws, (0.025, 0.975))
                rows.append(
                    {
                        "scope": target,
                        "baseline": baseline,
                        "metric": metric,
                        "recordings": int(len(values)),
                        "mean_delta": float(np.mean(values)),
                        "ci95_low": float(low),
                        "ci95_high": float(high),
                        "negative_transfer_fraction": float(np.mean(values < 0.0)),
                    }
                )

            parts = [
                part[column].to_numpy(dtype=np.float64)
                for _, part in baseline_frame.groupby("target", sort=True)
            ]
            rng = np.random.default_rng(seed + sum(ord(x) for x in f"{baseline}{metric}overall"))
            draws = _domain_equal_bootstrap(parts, samples=samples, rng=rng)
            low, high = np.quantile(draws, (0.025, 0.975))
            estimate = float(np.mean([np.mean(part) for part in parts]))
            rows.append(
                {
                    "scope": "four_domain_macro",
                    "baseline": baseline,
                    "metric": metric,
                    "recordings": int(sum(len(part) for part in parts)),
                    "mean_delta": estimate,
                    "ci95_low": float(low),
                    "ci95_high": float(high),
                    "negative_transfer_fraction": float(
                        np.mean(np.concatenate(parts) < 0.0)
                    ),
                }
            )
    return pd.DataFrame.from_records(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pasf-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "cnn_transformer_pasf_shared_energy_multiseed",
    )
    parser.add_argument(
        "--psdnorm-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "cnn_transformer_psdnorm_lodo4_multiseed",
    )
    parser.add_argument(
        "--cmmn-root",
        type=Path,
        default=PROJECT_ROOT / "runs" / "cnn_transformer_cmmn_lodo4_multiseed",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "runs" / "cnn_transformer_pasf_paired_recording_stats",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260824)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.bootstrap_samples < 100:
        raise ValueError("--bootstrap-samples must be at least 100")
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    per_seed, missing_jobs = paired_recording_rows(
        pasf_root=args.pasf_root.resolve(),
        baseline_roots={
            "psdnorm": args.psdnorm_root.resolve(),
            "cmmn": args.cmmn_root.resolve(),
        },
        allow_incomplete=bool(args.allow_incomplete),
    )
    collapsed = collapse_across_seeds(per_seed)
    summary = summarize_collapsed(
        collapsed,
        samples=int(args.bootstrap_samples),
        seed=int(args.bootstrap_seed),
    )

    per_seed.to_csv(output_dir / "paired_metrics_by_seed_recording.csv", index=False)
    collapsed.to_csv(output_dir / "paired_metrics_by_recording.csv", index=False)
    summary.to_csv(output_dir / "paired_recording_summary.csv", index=False)
    protocol = {
        "experiment": "pasf_recording_paired_baselines",
        "pasf_method": "pasf_shared_energy_adaptive_strength_v1",
        "seeds": list(SEEDS),
        "targets": list(TARGETS),
        "metrics": list(METRICS),
        "pairing": "within seed and recording; then mean across available seeds",
        "statistical_unit": "recording",
        "confidence_interval": "recording bootstrap stratified by target domain",
        "domain_weighting": "equal four-domain macro",
        "bootstrap_samples": int(args.bootstrap_samples),
        "bootstrap_seed": int(args.bootstrap_seed),
        "allow_incomplete": bool(args.allow_incomplete),
        "missing_jobs": missing_jobs,
        "roots": {
            "pasf": str(args.pasf_root.resolve()),
            "psdnorm": str(args.psdnorm_root.resolve()),
            "cmmn": str(args.cmmn_root.resolve()),
        },
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    if missing_jobs:
        print(
            f"Wrote provisional results with {len(missing_jobs)} missing baseline job(s).",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
