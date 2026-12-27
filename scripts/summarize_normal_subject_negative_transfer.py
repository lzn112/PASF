from __future__ import annotations

"""Summarize subject-level negative transfer on the unmodified LODO4 targets.

All test-time methods are compared with the ordinary U-Sleep source-only
prediction from the same model seed, target domain, subject, and recording.
PSDNorm and CMMN are full-pipeline comparators, but their predictions are still
paired to the ordinary source-only prediction at the subject level.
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

from tentsleep.metrics import compute_metrics  # noqa: E402


SEEDS = (7, 17, 23, 42, 1337)
TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
METHODS = ("pasf", "bn_stats", "tent", "eata", "sar", "psdnorm", "cmmn")
SCALAR_METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa")
STAGES = ("W", "N1", "N2", "N3", "REM")
ALL_METRICS = (*SCALAR_METRICS, *(f"f1_{stage}" for stage in STAGES))
KEY_COLUMNS = ("subject_id", "recording_id", "epoch_idx")


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_strings(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def recording_metrics(path: Path) -> pd.DataFrame:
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
                **{metric: float(getattr(bundle, metric)) for metric in SCALAR_METRICS},
                **{
                    f"f1_{stage}": float(bundle.per_stage_f1.get(stage, 0.0))
                    for stage in STAGES
                },
            }
        )
    result = pd.DataFrame.from_records(rows)
    if result["subject_id"].duplicated().any():
        raise ValueError(
            f"{path} has multiple recordings for a subject; the current subject-reset "
            "TTA artifacts cannot be paired without a recording-level identifier"
        )
    return result


def verify_epoch_pair(source_path: Path, method_path: Path) -> None:
    columns = [*KEY_COLUMNS, "y_true"]
    source = pd.read_csv(source_path, usecols=columns).sort_values(
        list(KEY_COLUMNS), ignore_index=True
    )
    method = pd.read_csv(method_path, usecols=columns).sort_values(
        list(KEY_COLUMNS), ignore_index=True
    )
    if len(source) != len(method):
        raise ValueError(f"epoch count mismatch: {source_path} vs {method_path}")
    if not source[list(KEY_COLUMNS)].equals(method[list(KEY_COLUMNS)]):
        raise ValueError(f"epoch keys do not align: {source_path} vs {method_path}")
    if not np.array_equal(source["y_true"].to_numpy(), method["y_true"].to_numpy()):
        raise ValueError(f"labels do not align: {source_path} vs {method_path}")


def paired_prediction_method(
    *,
    method: str,
    source_path: Path,
    method_path: Path,
    seed: int,
    target: str,
) -> pd.DataFrame:
    verify_epoch_pair(source_path, method_path)
    source = recording_metrics(source_path)
    adapted = recording_metrics(method_path)
    paired = source.merge(
        adapted,
        on=["subject_id", "recording_id", "n_epochs"],
        suffixes=("_source", "_method"),
        validate="one_to_one",
    )
    if len(paired) != len(source) or len(paired) != len(adapted):
        raise ValueError(f"recording mismatch for seed={seed}, target={target}, method={method}")
    paired.insert(0, "method", method)
    paired.insert(0, "target", target)
    paired.insert(0, "seed", int(seed))
    for metric in ALL_METRICS:
        paired[f"delta_{metric}"] = (
            paired[f"{metric}_method"] - paired[f"{metric}_source"]
        )
    return paired


def paired_tta_method(
    *,
    method: str,
    source_path: Path,
    comparison_path: Path,
    seed: int,
    target: str,
) -> pd.DataFrame:
    source = recording_metrics(source_path)
    comparison = pd.read_csv(comparison_path)
    comparison["subject_id"] = comparison["subject_id"].astype(str)
    if comparison["subject_id"].duplicated().any():
        raise ValueError(f"duplicate subjects in {comparison_path}")
    paired = source.merge(
        comparison,
        on="subject_id",
        how="inner",
        validate="one_to_one",
    )
    if len(paired) != len(source) or len(paired) != len(comparison):
        raise ValueError(f"subject mismatch for seed={seed}, target={target}, method={method}")
    for metric in ALL_METRICS:
        source_column = f"{metric}_source_only"
        method_column = f"{metric}_{method}"
        if source_column not in paired or method_column not in paired:
            raise ValueError(f"missing {metric} columns in {comparison_path}")
        if not np.allclose(
            paired[metric].to_numpy(dtype=float),
            paired[source_column].to_numpy(dtype=float),
            atol=1e-12,
            rtol=1e-12,
        ):
            raise ValueError(
                f"ordinary source-only metrics disagree with {comparison_path} for {metric}"
            )
        paired[f"{metric}_source"] = paired[source_column].astype(float)
        paired[f"{metric}_method"] = paired[method_column].astype(float)
        paired[f"delta_{metric}"] = (
            paired[f"{metric}_method"] - paired[f"{metric}_source"]
        )
    keep = [
        "subject_id",
        "recording_id",
        "n_epochs",
        *(
            column
            for metric in ALL_METRICS
            for column in (
                f"{metric}_source",
                f"{metric}_method",
                f"delta_{metric}",
            )
        ),
    ]
    paired = paired[keep].copy()
    paired.insert(0, "method", method)
    paired.insert(0, "target", target)
    paired.insert(0, "seed", int(seed))
    return paired


def collect_rows(
    *,
    pasf_root: Path,
    tta_root: Path,
    psdnorm_root: Path,
    cmmn_root: Path,
    seeds: Iterable[int],
    targets: Iterable[str],
    allow_incomplete: bool,
) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    rows: list[pd.DataFrame] = []
    missing: list[dict[str, object]] = []
    for seed in seeds:
        for target in targets:
            pasf_dir = pasf_root / f"seed{seed}" / target
            source_path = pasf_dir / "source_only_predictions.csv"
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            prediction_paths = {
                "pasf": pasf_dir / "corrected_predictions.csv",
                "psdnorm": psdnorm_root
                / f"seed{seed}"
                / target
                / "target_source_only_predictions.csv",
                "cmmn": cmmn_root
                / f"seed{seed}"
                / target
                / "target_source_only_predictions.csv",
            }
            for method, method_path in prediction_paths.items():
                if not method_path.is_file():
                    missing.append(
                        {
                            "seed": int(seed),
                            "target": target,
                            "method": method,
                            "path": str(method_path),
                        }
                    )
                    if allow_incomplete:
                        continue
                    raise FileNotFoundError(method_path)
                rows.append(
                    paired_prediction_method(
                        method=method,
                        source_path=source_path,
                        method_path=method_path,
                        seed=int(seed),
                        target=target,
                    )
                )

            for method in ("bn_stats", "tent", "eata", "sar"):
                path = (
                    tta_root
                    / f"seed{seed}"
                    / target
                    / f"{method}_metrics_by_subject.csv"
                )
                if not path.is_file():
                    missing.append(
                        {
                            "seed": int(seed),
                            "target": target,
                            "method": method,
                            "path": str(path),
                        }
                    )
                    if allow_incomplete:
                        continue
                    raise FileNotFoundError(path)
                rows.append(
                    paired_tta_method(
                        method=method,
                        source_path=source_path,
                        comparison_path=path,
                        seed=int(seed),
                        target=target,
                    )
                )
    if not rows:
        raise RuntimeError("no complete method/seed/target rows were found")
    return pd.concat(rows, ignore_index=True), missing


def classify(values: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    array = values.to_numpy(dtype=float)
    tied = np.isclose(array, 0.0, atol=1e-12, rtol=0.0)
    improved = array > 0.0
    negative = array < 0.0
    return (
        pd.Series(improved, index=values.index),
        pd.Series(tied, index=values.index),
        pd.Series(negative, index=values.index),
    )


def per_seed_summary(per_subject: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (seed, target, method), part in per_subject.groupby(
        ["seed", "target", "method"], sort=True
    ):
        for metric in SCALAR_METRICS:
            values = part[f"delta_{metric}"]
            improved, tied, negative = classify(values)
            rows.append(
                {
                    "seed": int(seed),
                    "target": target,
                    "method": method,
                    "metric": metric,
                    "subjects": int(len(part)),
                    "improved": int(improved.sum()),
                    "tied": int(tied.sum()),
                    "negative": int(negative.sum()),
                    "negative_transfer_rate": float(negative.mean()),
                    "mean_delta": float(values.mean()),
                    "mean_negative_severity": float((-values[negative]).mean())
                    if negative.any()
                    else 0.0,
                    "mean_positive_gain": float(values[improved].mean())
                    if improved.any()
                    else 0.0,
                }
            )
    return pd.DataFrame.from_records(rows)


def collapse_across_seeds(per_subject: pd.DataFrame) -> pd.DataFrame:
    value_columns = [
        column
        for column in per_subject.columns
        if column.endswith("_source")
        or column.endswith("_method")
        or column.startswith("delta_")
    ]
    collapsed = (
        per_subject.groupby(
            ["target", "method", "subject_id", "recording_id"], sort=True
        )[value_columns]
        .mean()
        .reset_index()
    )
    counts = (
        per_subject.groupby(
            ["target", "method", "subject_id", "recording_id"], sort=True
        )
        .size()
        .rename("seed_count")
        .reset_index()
    )
    collapsed = collapsed.merge(
        counts,
        on=["target", "method", "subject_id", "recording_id"],
        validate="one_to_one",
    )
    for metric in SCALAR_METRICS:
        negative_counts = (
            per_subject.assign(
                is_negative=per_subject[f"delta_{metric}"].to_numpy(dtype=float) < 0.0
            )
            .groupby(
                ["target", "method", "subject_id", "recording_id"], sort=True
            )["is_negative"]
            .sum()
            .rename(f"negative_seed_count_{metric}")
            .reset_index()
        )
        collapsed = collapsed.merge(
            negative_counts,
            on=["target", "method", "subject_id", "recording_id"],
            validate="one_to_one",
        )
    return collapsed


def bootstrap_rates(
    values: np.ndarray, *, samples: int, rng: np.random.Generator
) -> tuple[float, float]:
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    draws = (values[indices] < 0.0).mean(axis=1)
    return tuple(float(value) for value in np.quantile(draws, (0.025, 0.975)))


def stable_summary(
    collapsed: pd.DataFrame, *, bootstrap_samples: int, bootstrap_seed: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for method, method_frame in collapsed.groupby("method", sort=True):
        domain_rates: list[float] = []
        domain_deltas: list[float] = []
        pooled_values: list[np.ndarray] = []
        for target, part in method_frame.groupby("target", sort=True):
            values = part["delta_macro_f1"].to_numpy(dtype=float)
            negative = values < 0.0
            rng = np.random.default_rng(
                bootstrap_seed + sum(ord(char) for char in f"{method}{target}")
            )
            low, high = bootstrap_rates(
                values, samples=bootstrap_samples, rng=rng
            )
            rows.append(
                {
                    "scope": target,
                    "method": method,
                    "subjects": int(len(part)),
                    "min_seed_count": int(part["seed_count"].min()),
                    "max_seed_count": int(part["seed_count"].max()),
                    "improved": int((values > 0.0).sum()),
                    "tied": int(np.isclose(values, 0.0, atol=1e-12).sum()),
                    "negative": int(negative.sum()),
                    "stable_negative_transfer_rate": float(negative.mean()),
                    "ntr_ci95_low": low,
                    "ntr_ci95_high": high,
                    "mean_delta_macro_f1": float(values.mean()),
                    "mean_negative_severity": float((-values[negative]).mean())
                    if negative.any()
                    else 0.0,
                }
            )
            domain_rates.append(float(negative.mean()))
            domain_deltas.append(float(values.mean()))
            pooled_values.append(values)

        rows.append(
            {
                "scope": "four_domain_macro",
                "method": method,
                "subjects": int(sum(len(values) for values in pooled_values)),
                "min_seed_count": int(method_frame["seed_count"].min()),
                "max_seed_count": int(method_frame["seed_count"].max()),
                "improved": int(sum((values > 0.0).sum() for values in pooled_values)),
                "tied": int(
                    sum(np.isclose(values, 0.0, atol=1e-12).sum() for values in pooled_values)
                ),
                "negative": int(sum((values < 0.0).sum() for values in pooled_values)),
                "stable_negative_transfer_rate": float(np.mean(domain_rates)),
                "ntr_ci95_low": np.nan,
                "ntr_ci95_high": np.nan,
                "mean_delta_macro_f1": float(np.mean(domain_deltas)),
                "mean_negative_severity": float(
                    np.mean(
                        [
                            (-values[values < 0.0]).mean()
                            for values in pooled_values
                            if (values < 0.0).any()
                        ]
                    )
                ),
            }
        )
        pooled = np.concatenate(pooled_values)
        rows.append(
            {
                "scope": "pooled_subjects",
                "method": method,
                "subjects": int(len(pooled)),
                "min_seed_count": int(method_frame["seed_count"].min()),
                "max_seed_count": int(method_frame["seed_count"].max()),
                "improved": int((pooled > 0.0).sum()),
                "tied": int(np.isclose(pooled, 0.0, atol=1e-12).sum()),
                "negative": int((pooled < 0.0).sum()),
                "stable_negative_transfer_rate": float((pooled < 0.0).mean()),
                "ntr_ci95_low": np.nan,
                "ntr_ci95_high": np.nan,
                "mean_delta_macro_f1": float(pooled.mean()),
                "mean_negative_severity": float((-pooled[pooled < 0.0]).mean())
                if (pooled < 0.0).any()
                else 0.0,
            }
        )
    return pd.DataFrame.from_records(rows)


def negative_seed_histogram(collapsed: pd.DataFrame) -> pd.DataFrame:
    frame = (
        collapsed.groupby(["target", "method", "seed_count", "negative_seed_count_macro_f1"])
        .size()
        .rename("subjects")
        .reset_index()
    )
    totals = frame.groupby(["target", "method"])["subjects"].transform("sum")
    frame["fraction"] = frame["subjects"] / totals
    return frame


def markdown_table(frame: pd.DataFrame) -> str:
    def render(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        return str(value)

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(render(value) for value in row) + " |")
    return "\n".join(lines)


def write_report(
    output_dir: Path,
    per_seed: pd.DataFrame,
    stable: pd.DataFrame,
    histogram: pd.DataFrame,
    missing: list[dict[str, object]],
) -> None:
    macro = stable.loc[
        stable["scope"] == "four_domain_macro",
        [
            "method",
            "subjects",
            "min_seed_count",
            "max_seed_count",
            "stable_negative_transfer_rate",
            "mean_delta_macro_f1",
            "mean_negative_severity",
        ],
    ]
    by_target = stable.loc[
        stable["scope"].isin(TARGETS),
        [
            "scope",
            "method",
            "subjects",
            "negative",
            "stable_negative_transfer_rate",
            "mean_delta_macro_f1",
        ],
    ]
    seed_macro = (
        per_seed.loc[per_seed["metric"] == "macro_f1"]
        .groupby(["method", "seed"], as_index=False)
        .agg(
            four_domain_mean_ntr=("negative_transfer_rate", "mean"),
            four_domain_mean_delta=("mean_delta", "mean"),
        )
    )
    seed_stats = (
        seed_macro.groupby("method", as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            mean_ntr=("four_domain_mean_ntr", "mean"),
            sd_ntr=("four_domain_mean_ntr", "std"),
            mean_delta=("four_domain_mean_delta", "mean"),
            sd_delta=("four_domain_mean_delta", "std"),
        )
    )
    pasf_hist = histogram.loc[
        histogram["method"] == "pasf",
        ["target", "seed_count", "negative_seed_count_macro_f1", "subjects", "fraction"],
    ]
    lines = [
        "# Normal-condition subject-level negative transfer",
        "",
        "Negative transfer is defined as subject Macro-F1(method) < "
        "Macro-F1(ordinary source-only) for the same seed and target input.",
        "",
        "## Stable cross-seed negative transfer",
        "",
        "A subject is stable-negative when its mean paired Macro-F1 delta across "
        "available model seeds is below zero. The four-domain row gives every "
        "target domain equal weight.",
        "",
        markdown_table(macro),
        "",
        "## Target-domain stable negative transfer",
        "",
        markdown_table(by_target),
        "",
        "## Mean per-seed negative-transfer rate",
        "",
        markdown_table(seed_stats),
        "",
        "## PASF negative-seed count distribution",
        "",
        markdown_table(pasf_hist),
        "",
        "## Completeness",
        "",
        f"Missing method/seed/target jobs at summary time: {len(missing)}.",
    ]
    if missing:
        lines.extend(["", "```json", json.dumps(missing, indent=2), "```"])
    (output_dir / "normal_subject_negative_transfer_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pasf-root", type=Path, default=Path("runs/pasf_shared_energy_multiseed")
    )
    parser.add_argument(
        "--tta-root", type=Path, default=Path("runs/lodo4_tta_baselines_multiseed")
    )
    parser.add_argument(
        "--psdnorm-root", type=Path, default=Path("runs/usleep_psdnorm_lodo4_multiseed")
    )
    parser.add_argument(
        "--cmmn-root", type=Path, default=Path("runs/usleep_cmmn_lodo4_multiseed")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path("runs/normal_subject_negative_transfer")
    )
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--targets", default=",".join(TARGETS))
    parser.add_argument("--bootstrap-samples", type=int, default=5000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260826)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser


def resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> int:
    args = build_parser().parse_args()
    if args.bootstrap_samples < 100:
        raise ValueError("--bootstrap-samples must be at least 100")
    seeds = parse_ints(args.seeds)
    targets = parse_strings(args.targets)
    output_dir = resolve(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    per_subject, missing = collect_rows(
        pasf_root=resolve(args.pasf_root),
        tta_root=resolve(args.tta_root),
        psdnorm_root=resolve(args.psdnorm_root),
        cmmn_root=resolve(args.cmmn_root),
        seeds=seeds,
        targets=targets,
        allow_incomplete=bool(args.allow_incomplete),
    )
    per_seed = per_seed_summary(per_subject)
    collapsed = collapse_across_seeds(per_subject)
    stable = stable_summary(
        collapsed,
        bootstrap_samples=int(args.bootstrap_samples),
        bootstrap_seed=int(args.bootstrap_seed),
    )
    histogram = negative_seed_histogram(collapsed)

    per_subject.to_csv(output_dir / "metrics_by_seed_subject.csv", index=False)
    per_seed.to_csv(output_dir / "negative_transfer_by_seed_target.csv", index=False)
    collapsed.to_csv(output_dir / "metrics_by_subject_across_seeds.csv", index=False)
    stable.to_csv(output_dir / "stable_negative_transfer_summary.csv", index=False)
    histogram.to_csv(output_dir / "negative_seed_count_distribution.csv", index=False)
    protocol = {
        "experiment": "normal_subject_negative_transfer",
        "input_condition": "original_unmodified_target_recordings",
        "reference": "ordinary_source_only_same_seed_target_subject",
        "primary_metric": "macro_f1",
        "negative_transfer_definition": "paired_delta_macro_f1 < 0",
        "stable_negative_definition": "mean paired delta across available seeds < 0",
        "seeds": list(seeds),
        "targets": list(targets),
        "methods": list(METHODS),
        "domain_macro_weighting": "equal target-domain weight",
        "bootstrap_samples": int(args.bootstrap_samples),
        "bootstrap_seed": int(args.bootstrap_seed),
        "allow_incomplete": bool(args.allow_incomplete),
        "missing_jobs": missing,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    write_report(output_dir, per_seed, stable, histogram, missing)
    print(stable.loc[stable["scope"] == "four_domain_macro"].to_string(index=False))
    if missing:
        print(f"provisional summary: {len(missing)} missing jobs", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
