from __future__ import annotations

"""Summarize five-seed real-channel evaluation and subject-level transfer."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from summarize_normal_subject_negative_transfer import (  # noqa: E402
    ALL_METRICS,
    SCALAR_METRICS,
    paired_prediction_method,
    paired_tta_method,
    recording_metrics,
)


SEEDS = (7, 17, 23, 42, 1337)
SETTINGS = {
    "hmc_c4_matched": {
        "target": "hmc",
        "channel": "C4-like matched",
        "role": "reference",
    },
    "hmc_f4": {"target": "hmc", "channel": "F4-like", "role": "alternative"},
    "hmc_o2": {"target": "hmc", "channel": "O2-like", "role": "alternative"},
    "isruc_c4_matched": {
        "target": "isruc",
        "channel": "C4-like matched",
        "role": "reference",
    },
    "isruc_f4": {
        "target": "isruc",
        "channel": "F4-like",
        "role": "alternative",
    },
    "shhs_c4": {
        "target": "shhs_ahi_lt5",
        "channel": "EEG(sec) C4-like",
        "role": "reference",
    },
    "shhs_c3": {
        "target": "shhs_ahi_lt5",
        "channel": "EEG C3-like",
        "role": "alternative",
    },
    "sleepedf_fpzcz": {
        "target": "sleepedf",
        "channel": "Fpz-Cz",
        "role": "reference",
    },
    "sleepedf_pzoz": {
        "target": "sleepedf",
        "channel": "Pz-Oz",
        "role": "alternative",
    },
}
PAIRS = (
    ("hmc_c4_matched", "hmc_f4"),
    ("hmc_c4_matched", "hmc_o2"),
    ("isruc_c4_matched", "isruc_f4"),
    ("shhs_c4", "shhs_c3"),
    ("sleepedf_fpzcz", "sleepedf_pzoz"),
)
METHODS = ("source_only", "pasf", "bn_stats", "tent", "eata", "sar", "psdnorm", "cmmn")


def resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def source_rows(source_path: Path, *, seed: int, setting: str) -> pd.DataFrame:
    frame = recording_metrics(source_path)
    frame.insert(0, "method", "source_only")
    frame.insert(0, "setting", setting)
    frame.insert(0, "seed", int(seed))
    for metric in ALL_METRICS:
        frame[f"{metric}_source"] = frame[metric]
        frame[f"{metric}_method"] = frame[metric]
        frame[f"delta_{metric}"] = 0.0
    keep = [
        "seed",
        "setting",
        "method",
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
    return frame[keep]


def collect(run_root: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for seed in SEEDS:
        for setting, metadata in SETTINGS.items():
            job_dir = run_root / f"seed{seed}" / setting
            source_path = job_dir / "source" / "source_only_predictions.csv"
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            rows.append(source_rows(source_path, seed=seed, setting=setting))

            prediction_methods = {
                "pasf": job_dir / "pasf" / "corrected_predictions.csv",
                "psdnorm": job_dir / "psdnorm" / "source_only_predictions.csv",
                "cmmn": job_dir / "cmmn" / "source_only_predictions.csv",
            }
            for method, path in prediction_methods.items():
                paired = paired_prediction_method(
                    method=method,
                    source_path=source_path,
                    method_path=path,
                    seed=seed,
                    target=str(metadata["target"]),
                )
                paired = paired.rename(columns={"target": "setting_target"})
                paired.insert(1, "setting", setting)
                rows.append(paired.drop(columns="setting_target"))

            for method in ("bn_stats", "tent", "eata", "sar"):
                path = job_dir / "tta" / f"{method}_metrics_by_subject.csv"
                paired = paired_tta_method(
                    method=method,
                    source_path=source_path,
                    comparison_path=path,
                    seed=seed,
                    target=str(metadata["target"]),
                )
                paired = paired.rename(columns={"target": "setting_target"})
                paired.insert(1, "setting", setting)
                rows.append(paired.drop(columns="setting_target"))

    frame = pd.concat(rows, ignore_index=True)
    frame["target"] = frame["setting"].map(lambda value: SETTINGS[str(value)]["target"])
    frame["channel"] = frame["setting"].map(lambda value: SETTINGS[str(value)]["channel"])
    frame["channel_role"] = frame["setting"].map(lambda value: SETTINGS[str(value)]["role"])
    return frame


def per_seed_channel_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (seed, setting, target, channel, role, method), part in frame.groupby(
        ["seed", "setting", "target", "channel", "channel_role", "method"], sort=True
    ):
        for metric in SCALAR_METRICS:
            delta = part[f"delta_{metric}"].to_numpy(dtype=float)
            rows.append(
                {
                    "seed": int(seed),
                    "setting": setting,
                    "target": target,
                    "channel": channel,
                    "channel_role": role,
                    "method": method,
                    "metric": metric,
                    "subjects": int(len(part)),
                    "mean_performance": float(part[f"{metric}_method"].mean()),
                    "mean_delta_from_source": float(delta.mean()),
                    "negative_subjects": int((delta < 0.0).sum()),
                    "negative_transfer_rate": float((delta < 0.0).mean())
                    if method != "source_only"
                    else 0.0,
                }
            )
    return pd.DataFrame.from_records(rows)


def stable_channel_summary(frame: pd.DataFrame) -> pd.DataFrame:
    value_columns = [
        column
        for column in frame.columns
        if column.endswith("_method") or column.startswith("delta_")
    ]
    collapsed = (
        frame.groupby(
            [
                "setting",
                "target",
                "channel",
                "channel_role",
                "method",
                "subject_id",
                "recording_id",
            ],
            sort=True,
        )[value_columns]
        .mean()
        .reset_index()
    )
    rows: list[dict[str, object]] = []
    for keys, part in collapsed.groupby(
        ["setting", "target", "channel", "channel_role", "method"], sort=True
    ):
        setting, target, channel, role, method = keys
        for metric in SCALAR_METRICS:
            delta = part[f"delta_{metric}"].to_numpy(dtype=float)
            rows.append(
                {
                    "setting": setting,
                    "target": target,
                    "channel": channel,
                    "channel_role": role,
                    "method": method,
                    "metric": metric,
                    "subjects": int(len(part)),
                    "mean_performance": float(part[f"{metric}_method"].mean()),
                    "mean_delta_from_source": float(delta.mean()),
                    "stable_negative_subjects": int((delta < 0.0).sum()),
                    "stable_negative_transfer_rate": float((delta < 0.0).mean())
                    if method != "source_only"
                    else 0.0,
                }
            )
    return pd.DataFrame.from_records(rows)


def paired_channel_rows(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    keys = ["seed", "method", "subject_id", "recording_id"]
    for reference, alternative in PAIRS:
        ref = frame.loc[frame["setting"] == reference].copy()
        alt = frame.loc[frame["setting"] == alternative].copy()
        ref = ref.rename(
            columns={
                column: f"{column}_reference"
                for column in ref.columns
                if column not in keys
            }
        )
        alt = alt.rename(
            columns={
                column: f"{column}_alternative"
                for column in alt.columns
                if column not in keys
            }
        )
        paired = ref.merge(alt, on=keys, validate="one_to_one")
        if len(paired) != len(ref) or len(paired) != len(alt):
            raise ValueError(f"channel pair does not align: {reference} vs {alternative}")
        paired.insert(1, "reference_setting", reference)
        paired.insert(2, "alternative_setting", alternative)
        for metric in ALL_METRICS:
            paired[f"channel_delta_{metric}"] = (
                paired[f"{metric}_method_alternative"]
                - paired[f"{metric}_method_reference"]
            )
            paired[f"did_{metric}"] = (
                paired[f"delta_{metric}_alternative"]
                - paired[f"delta_{metric}_reference"]
            )
        rows.append(paired)
    return pd.concat(rows, ignore_index=True)


def paired_channel_summary(paired: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    group_columns = ["reference_setting", "alternative_setting", "method"]
    collapsed = (
        paired.groupby(
            [*group_columns, "subject_id", "recording_id"], sort=True
        )[
            [
                *(f"channel_delta_{metric}" for metric in SCALAR_METRICS),
                *(f"did_{metric}" for metric in SCALAR_METRICS),
                *(f"delta_{metric}_reference" for metric in SCALAR_METRICS),
                *(f"delta_{metric}_alternative" for metric in SCALAR_METRICS),
            ]
        ]
        .mean()
        .reset_index()
    )
    for keys, part in collapsed.groupby(group_columns, sort=True):
        reference, alternative, method = keys
        for metric in SCALAR_METRICS:
            channel_delta = part[f"channel_delta_{metric}"].to_numpy(dtype=float)
            ref_transfer = part[f"delta_{metric}_reference"].to_numpy(dtype=float)
            alt_transfer = part[f"delta_{metric}_alternative"].to_numpy(dtype=float)
            rows.append(
                {
                    "reference_setting": reference,
                    "alternative_setting": alternative,
                    "method": method,
                    "metric": metric,
                    "subjects": int(len(part)),
                    "mean_channel_delta": float(channel_delta.mean()),
                    "channel_decrease_subjects": int((channel_delta < 0.0).sum()),
                    "channel_decrease_rate": float((channel_delta < 0.0).mean()),
                    "reference_negative_transfer_rate": float((ref_transfer < 0.0).mean())
                    if method != "source_only"
                    else 0.0,
                    "alternative_negative_transfer_rate": float((alt_transfer < 0.0).mean())
                    if method != "source_only"
                    else 0.0,
                    "mean_difference_in_differences": float(part[f"did_{metric}"].mean()),
                }
            )
    return pd.DataFrame.from_records(rows)


def markdown_table(frame: pd.DataFrame) -> str:
    def render(value: object) -> str:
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/shared_energy_cross_channel_multiseed"),
    )
    args = parser.parse_args()
    run_root = resolve(args.run_root)
    output_dir = run_root / "summary"
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = collect(run_root)
    per_seed = per_seed_channel_summary(frame)
    stable = stable_channel_summary(frame)
    paired = paired_channel_rows(frame)
    paired_summary = paired_channel_summary(paired)

    frame.to_csv(output_dir / "metrics_by_seed_subject_channel.csv", index=False)
    per_seed.to_csv(output_dir / "metrics_by_seed_channel.csv", index=False)
    stable.to_csv(output_dir / "stable_metrics_by_channel.csv", index=False)
    paired.to_csv(output_dir / "paired_channel_metrics_by_seed_subject.csv", index=False)
    paired_summary.to_csv(output_dir / "paired_channel_summary.csv", index=False)

    main = stable.loc[
        stable["metric"] == "macro_f1",
        [
            "setting",
            "target",
            "channel",
            "method",
            "subjects",
            "mean_performance",
            "mean_delta_from_source",
            "stable_negative_transfer_rate",
        ],
    ]
    paired_main = paired_summary.loc[
        paired_summary["metric"] == "macro_f1",
        [
            "reference_setting",
            "alternative_setting",
            "method",
            "subjects",
            "mean_channel_delta",
            "channel_decrease_rate",
            "reference_negative_transfer_rate",
            "alternative_negative_transfer_rate",
            "mean_difference_in_differences",
        ],
    ]
    report = [
        "# Shared-energy PASF five-seed real cross-channel results",
        "",
        "All values use real paired target channels with no synthetic corruption. "
        "Subject-level effects are averaged across the five model seeds before the "
        "stable negative-transfer and channel-pair summaries are computed.",
        "",
        "## Macro-F1 by channel",
        "",
        markdown_table(main),
        "",
        "## Paired channel change and negative transfer",
        "",
        markdown_table(paired_main),
        "",
    ]
    (output_dir / "cross_channel_report.md").write_text(
        "\n".join(report), encoding="utf-8"
    )
    protocol = {
        "experiment": "shared_energy_cross_channel_multiseed",
        "seeds": list(SEEDS),
        "settings": SETTINGS,
        "pairs": list(PAIRS),
        "methods": list(METHODS),
        "pasf": "shared_energy_adaptive_gamma_no_coefficient_prior_batch32",
        "synthetic_corruption": False,
        "statistical_unit": "subject",
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(paired_main.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
