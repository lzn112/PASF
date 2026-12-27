from __future__ import annotations

"""Combine five-seed generic TTA baselines with Shared-energy PASF."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEEDS = (7, 17, 23, 42, 1337)
TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
METHOD_KEYS = (
    ("source_only", "Source-only"),
    ("bn_stats", "BN Stats"),
    ("tent", "Tent"),
    ("eata", "EATA"),
    ("sar", "SAR"),
)
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa")


def stats(values: pd.Series) -> dict[str, float | int]:
    array = values.to_numpy(dtype=np.float64)
    mean = float(array.mean())
    std = float(array.std(ddof=1))
    half = 2.7764451051977987 * std / math.sqrt(len(array))
    return {"n": len(array), "mean": mean, "std": std, "ci95_low": mean-half, "ci95_high": mean+half}


def load_rows(baseline_root: Path, pasf_root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for seed in SEEDS:
        for target in TARGETS:
            baseline = json.loads((baseline_root / f"seed{seed}" / target / "metrics_overall.json").read_text(encoding="utf-8"))
            pasf = json.loads((pasf_root / f"seed{seed}" / target / "metrics_overall.json").read_text(encoding="utf-8"))
            for key, label in METHOD_KEYS:
                metrics = baseline[key]
                row = {"seed": seed, "target": target, "method": label}
                row.update({metric: float(metrics[metric]) for metric in METRICS})
                rows.append(row)
            if abs(float(baseline["source_only"]["macro_f1"]) - float(pasf["source_only"]["macro_f1"])) > 1e-12:
                raise RuntimeError(f"Source-only mismatch for seed{seed}/{target}")
            metrics = pasf["corrected"]
            row = {"seed": seed, "target": target, "method": "Shared-energy PASF"}
            row.update({metric: float(metrics[metric]) for metric in METRICS})
            rows.append(row)
    return pd.DataFrame.from_records(rows)


def summarize(baseline_root: Path, pasf_root: Path) -> None:
    frame = load_rows(baseline_root, pasf_root)
    frame.to_csv(baseline_root / "all_methods_by_seed_domain.csv", index=False)
    seed_macro = frame.groupby(["seed", "method"], as_index=False)[list(METRICS)].mean()
    seed_macro.to_csv(baseline_root / "all_methods_by_seed.csv", index=False)

    summary_rows = []
    for method, subset in seed_macro.groupby("method"):
        for metric in METRICS:
            summary_rows.append({"method": method, "metric": metric, **stats(subset[metric])})
    summary = pd.DataFrame.from_records(summary_rows)
    summary.to_csv(baseline_root / "all_methods_summary.csv", index=False)

    source = seed_macro[seed_macro.method == "Source-only"].set_index("seed")
    delta_rows = []
    for method in seed_macro.method.unique():
        if method == "Source-only":
            continue
        values = seed_macro[seed_macro.method == method].set_index("seed")
        for metric in METRICS:
            delta_rows.append({"method": method, "metric": metric, **stats(values[metric] - source[metric])})
    delta = pd.DataFrame.from_records(delta_rows)
    delta.to_csv(baseline_root / "all_methods_delta_summary.csv", index=False)

    domain_rows = []
    for (target, method), subset in frame.groupby(["target", "method"]):
        for metric in METRICS:
            domain_rows.append({"target": target, "method": method, "metric": metric, **stats(subset[metric])})
    pd.DataFrame.from_records(domain_rows).to_csv(baseline_root / "all_methods_by_domain_summary.csv", index=False)

    def cell(method: str, metric: str) -> str:
        row = summary[(summary.method == method) & (summary.metric == metric)].iloc[0]
        return f"{row['mean']:.4f} ± {row['std']:.4f}"

    order = ("Source-only", "BN Stats", "Tent", "EATA", "SAR", "Shared-energy PASF")
    lines = [
        "# Five-seed LODO4 baseline comparison",
        "",
        "Protocol: subject reset, strict post-update for gradient-based TTA, batch size 32, subject-mean metrics. Source-validation-selected LRs are Tent 1e-3, EATA 1e-4, and SAR 1e-3.",
        "",
        "## Four-domain mean (mean ± sample SD across five seeds)",
        "",
        "| Method | Acc | BAcc | Macro-F1 | Kappa |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in order:
        lines.append(f"| {method} | {cell(method, 'accuracy')} | {cell(method, 'balanced_accuracy')} | {cell(method, 'macro_f1')} | {cell(method, 'cohen_kappa')} |")
    lines += ["", "## Paired Macro-F1 delta from Source-only", "", "| Method | Mean delta | SD | 95% t CI |", "|---|---:|---:|---:|"]
    for method in order[1:]:
        row = delta[(delta.method == method) & (delta.metric == "macro_f1")].iloc[0]
        lines.append(f"| {method} | {row['mean']:+.4f} | {row['std']:.4f} | [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}] |")
    lines += ["", "## Target-domain Macro-F1 mean across seeds", "", "| Target | " + " | ".join(order) + " |", "|---|" + "---:|" * len(order)]
    for target in TARGETS:
        values = []
        for method in order:
            values.append(f"{frame[(frame.target == target) & (frame.method == method)].macro_f1.mean():.4f}")
        lines.append(f"| {target} | " + " | ".join(values) + " |")
    (baseline_root / "five_seed_baseline_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, default=Path("runs/lodo4_tta_baselines_multiseed"))
    parser.add_argument("--pasf-root", type=Path, default=Path("runs/pasf_shared_energy_multiseed"))
    args = parser.parse_args()
    baseline_root = args.baseline_root.resolve() if args.baseline_root.is_absolute() else (PROJECT_ROOT / args.baseline_root).resolve()
    pasf_root = args.pasf_root.resolve() if args.pasf_root.is_absolute() else (PROJECT_ROOT / args.pasf_root).resolve()
    summarize(baseline_root, pasf_root)
    print(f"wrote {baseline_root / 'five_seed_baseline_report.md'}")


if __name__ == "__main__":
    main()
