from __future__ import annotations

"""Summarize five-seed U-Sleep PSDNorm, CMMN, and SF-UIDA-style BAcc results."""

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd


TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
SEEDS = (7, 17, 23, 42, 1337)
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa")


def load_training_family(root: Path, method: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for target in TARGETS:
            path = root / f"seed{seed}" / target / "target_source_only_metrics.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            values = payload["metrics"]
            rows.append(
                {
                    "seed": seed,
                    "target": target,
                    "method": method,
                    **{metric: float(values[metric]) for metric in METRICS},
                }
            )
    return rows


def load_sf_uida_family(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        for target in TARGETS:
            path = root / f"seed{seed}" / target / "metrics_overall.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            values = payload["shot"]
            rows.append(
                {
                    "seed": seed,
                    "target": target,
                    "method": "SF-UIDA-style",
                    **{metric: float(values[metric]) for metric in METRICS},
                }
            )
    return rows


def summarize(raw: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    raw.to_csv(output_dir / "seed_target_metrics.csv", index=False)
    target_rows: list[dict[str, Any]] = []
    for (method, target), frame in raw.groupby(["method", "target"], sort=False):
        row: dict[str, Any] = {"method": method, "target": target, "n_seeds": int(len(frame))}
        for metric in METRICS:
            row[f"{metric}_mean"] = float(frame[metric].mean())
            row[f"{metric}_sd"] = float(frame[metric].std(ddof=1))
        target_rows.append(row)
    target_summary = pd.DataFrame.from_records(target_rows)
    target_summary.to_csv(output_dir / "target_summary.csv", index=False)

    per_seed = raw.groupby(["method", "seed"], as_index=False)[list(METRICS)].mean()
    per_seed.to_csv(output_dir / "seed_four_domain_metrics.csv", index=False)
    overall_rows: list[dict[str, Any]] = []
    for method, frame in per_seed.groupby("method", sort=False):
        row = {"method": method, "n_seeds": int(len(frame))}
        for metric in METRICS:
            row[f"{metric}_mean"] = float(frame[metric].mean())
            row[f"{metric}_sd"] = float(frame[metric].std(ddof=1))
        overall_rows.append(row)
    overall = pd.DataFrame.from_records(overall_rows)
    overall.to_csv(output_dir / "overall_summary.csv", index=False)

    lines = [
        "# U-Sleep missing baseline five-seed summary",
        "",
        "All values are mean ± sample SD across model seeds; four-domain means are computed per seed first.",
        "",
        "| Method | HMC BAcc | ISRUC BAcc | SHHS BAcc | Sleep-EDF BAcc | Four-domain BAcc |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in raw["method"].drop_duplicates():
        values: dict[str, str] = {}
        for target in TARGETS:
            row = target_summary[(target_summary.method == method) & (target_summary.target == target)].iloc[0]
            values[target] = f"{100 * row.balanced_accuracy_mean:.2f} ± {100 * row.balanced_accuracy_sd:.2f}"
        row = overall[overall.method == method].iloc[0]
        four_domain = f"{100 * row.balanced_accuracy_mean:.2f} ± {100 * row.balanced_accuracy_sd:.2f}"
        lines.append(
            f"| {method} | {values['hmc']} | {values['isruc']} | {values['shhs_ahi_lt5']} | "
            f"{values['sleepedf']} | {four_domain} |"
        )
    (output_dir / "bacc_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--psdnorm-root", type=Path, default=project_root / "runs" / "usleep_psdnorm_lodo4_multiseed")
    parser.add_argument("--cmmn-root", type=Path, default=project_root / "runs" / "usleep_cmmn_lodo4_multiseed")
    parser.add_argument("--sf-uida-root", type=Path, default=project_root / "runs" / "usleep_sf_uida_style_multiseed")
    parser.add_argument("--output-dir", type=Path, default=project_root / "runs" / "usleep_missing_baselines_summary")
    args = parser.parse_args()
    rows = [
        *load_training_family(args.psdnorm_root.resolve(), "PSDNorm"),
        *load_training_family(args.cmmn_root.resolve(), "CMMN"),
        *load_sf_uida_family(args.sf_uida_root.resolve()),
    ]
    summarize(pd.DataFrame.from_records(rows), args.output_dir.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
