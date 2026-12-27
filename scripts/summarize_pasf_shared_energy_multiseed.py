from __future__ import annotations

"""Summarize the five-seed Shared-energy PASF LODO experiment."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = (7, 17, 23, 42, 1337)
DEFAULT_TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa")
STAGES = ("W", "N1", "N2", "N3", "REM")


def parse_csv_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_csv_strings(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def mean_std_ci(values: pd.Series) -> dict[str, float | int]:
    array = values.to_numpy(dtype=np.float64)
    count = int(array.size)
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if count > 1 else 0.0
    # The formal experiment is locked to five seeds; t(4, .975).
    critical = 2.7764451051977987 if count == 5 else 1.96
    half_width = critical * std / math.sqrt(count) if count > 1 else 0.0
    return {
        "n_seeds": count,
        "mean": mean,
        "std": std,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def load_rows(run_root: Path, seeds: tuple[int, ...], targets: tuple[str, ...]) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for seed in seeds:
        for target in targets:
            path = run_root / f"seed{seed}" / target / "metrics_overall.json"
            if not path.is_file():
                raise FileNotFoundError(f"missing result: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            if payload.get("method") != "pasf_shared_energy_adaptive_strength_v1":
                raise RuntimeError(f"wrong method in {path}")
            if int(payload.get("seed", -1)) != seed:
                raise RuntimeError(f"wrong seed in {path}")
            if bool(payload.get("source_prior")):
                raise RuntimeError(f"source prior unexpectedly enabled in {path}")
            for method, key in (("Source-only", "source_only"), ("Shared-energy PASF", "corrected")):
                metrics = payload[key]
                row: dict[str, object] = {
                    "seed": seed,
                    "target": target,
                    "method": method,
                    "records": int(payload["records"]),
                    "subjects": int(payload["subjects"]),
                }
                for metric in METRICS:
                    row[metric] = float(metrics[metric])
                for stage in STAGES:
                    row[f"f1_{stage}"] = float(metrics["per_stage_f1"][stage])
                rows.append(row)
    frame = pd.DataFrame.from_records(rows)
    expected = len(seeds) * len(targets) * 2
    if len(frame) != expected:
        raise RuntimeError(f"expected {expected} method rows, got {len(frame)}")
    return frame


def render_report(
    run_root: Path,
    frame: pd.DataFrame,
    seed_macro: pd.DataFrame,
    summary: pd.DataFrame,
    delta_summary: pd.DataFrame,
) -> None:
    def formatted(method: str, metric: str) -> str:
        row = summary[(summary.method == method) & (summary.metric == metric)].iloc[0]
        return f"{row['mean']:.4f} ± {row['std']:.4f}"

    lines = [
        "# Five-seed Shared-energy PASF main experiment",
        "",
        "## Locked protocol",
        "",
        "- Seeds: 7, 17, 23, 42, 1337.",
        "- Targets: HMC, ISRUC, SHHS AHI<5, Sleep-EDF.",
        "- Four-domain LODO; domain-macro average is computed within each seed.",
        "- Main method: Shared-energy PASF with recording-adaptive sharedness coefficient gamma.",
        "- No coefficient prior and no Tent update.",
        "- Frozen probabilities come from the matching checkpoint's source-only predictions.",
        "- Target labels are used only after inference for evaluation.",
        "",
        "## Main result (mean ± sample SD across five seeds)",
        "",
        "| Method | Acc | BAcc | Macro-F1 | Kappa |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in ("Source-only", "Shared-energy PASF"):
        lines.append(
            f"| {method} | {formatted(method, 'accuracy')} | "
            f"{formatted(method, 'balanced_accuracy')} | {formatted(method, 'macro_f1')} | "
            f"{formatted(method, 'cohen_kappa')} |"
        )

    lines.extend(
        [
            "",
            "## Target-domain Macro-F1 (mean ± sample SD across seeds)",
            "",
            "| Target | Source-only | Shared-energy PASF | Paired mean delta |",
            "|---|---:|---:|---:|",
        ]
    )
    for target in ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf"):
        subset = frame[frame.target == target]
        source_values = (
            subset[subset.method == "Source-only"].sort_values("seed").macro_f1
        )
        pasf_values = (
            subset[subset.method == "Shared-energy PASF"].sort_values("seed").macro_f1
        )
        source_stats = mean_std_ci(source_values)
        pasf_stats = mean_std_ci(pasf_values)
        mean_delta = float((pasf_values.to_numpy() - source_values.to_numpy()).mean())
        lines.append(
            f"| {target} | {source_stats['mean']:.4f} ± {source_stats['std']:.4f} | "
            f"{pasf_stats['mean']:.4f} ± {pasf_stats['std']:.4f} | {mean_delta:+.4f} |"
        )

    lines.extend(
        [
            "",
            "## Paired improvement (PASF − Source-only)",
            "",
            "| Metric | Mean delta | SD | 95% t CI across seeds |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in delta_summary.itertuples(index=False):
        lines.append(
            f"| {row.metric} | {row.mean:+.4f} | {row.std:.4f} | "
            f"[{row.ci95_low:+.4f}, {row.ci95_high:+.4f}] |"
        )

    lines.extend(
        [
            "",
            "## Seed-level four-domain Macro-F1",
            "",
            "| Seed | Source-only | Shared-energy PASF | Delta |",
            "|---:|---:|---:|---:|",
        ]
    )
    pivot = seed_macro.pivot(index="seed", columns="method", values="macro_f1")
    for seed, row in pivot.iterrows():
        source = float(row["Source-only"])
        pasf = float(row["Shared-energy PASF"])
        lines.append(f"| {seed} | {source:.4f} | {pasf:.4f} | {pasf-source:+.4f} |")

    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `metrics_by_seed_domain.csv`: every seed × target × method row.",
            "- `metrics_by_seed.csv`: four-domain macro average within each seed.",
            "- `multiseed_summary.csv`: mean, SD and 95% CI across seeds.",
            "- `paired_delta_by_seed.csv`: paired PASF minus Source-only deltas.",
            "- `paired_delta_summary.csv`: across-seed delta statistics.",
            "",
        ]
    )
    (run_root / "five_seed_main_report.md").write_text("\n".join(lines), encoding="utf-8")


def summarize(run_root: Path, seeds: tuple[int, ...], targets: tuple[str, ...]) -> None:
    frame = load_rows(run_root, seeds, targets)
    frame.to_csv(run_root / "metrics_by_seed_domain.csv", index=False)

    numeric = [*METRICS, *(f"f1_{stage}" for stage in STAGES)]
    seed_macro = frame.groupby(["seed", "method"], as_index=False)[numeric].mean()
    seed_macro.to_csv(run_root / "metrics_by_seed.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    for method in ("Source-only", "Shared-energy PASF"):
        subset = seed_macro[seed_macro.method == method]
        for metric in numeric:
            summary_rows.append(
                {"method": method, "metric": metric, **mean_std_ci(subset[metric])}
            )
    summary = pd.DataFrame.from_records(summary_rows)
    summary.to_csv(run_root / "multiseed_summary.csv", index=False)

    source = seed_macro[seed_macro.method == "Source-only"].set_index("seed")
    corrected = seed_macro[seed_macro.method == "Shared-energy PASF"].set_index("seed")
    delta = corrected[numeric] - source[numeric]
    delta.index.name = "seed"
    delta.reset_index().to_csv(run_root / "paired_delta_by_seed.csv", index=False)
    delta_summary = pd.DataFrame.from_records(
        [{"metric": metric, **mean_std_ci(delta[metric])} for metric in numeric]
    )
    delta_summary.to_csv(run_root / "paired_delta_summary.csv", index=False)

    domain_summary_rows: list[dict[str, object]] = []
    for (target, method), subset in frame.groupby(["target", "method"]):
        for metric in numeric:
            domain_summary_rows.append(
                {
                    "target": target,
                    "method": method,
                    "metric": metric,
                    **mean_std_ci(subset[metric]),
                }
            )
    pd.DataFrame.from_records(domain_summary_rows).to_csv(
        run_root / "metrics_by_domain_summary.csv", index=False
    )
    render_report(run_root, frame, seed_macro, summary, delta_summary)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("runs/pasf_shared_energy_multiseed"),
    )
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run_root = args.run_root.resolve() if args.run_root.is_absolute() else (PROJECT_ROOT / args.run_root).resolve()
    summarize(run_root, parse_csv_ints(args.seeds), parse_csv_strings(args.targets))
    print(f"wrote five-seed summary: {run_root / 'five_seed_main_report.md'}")


if __name__ == "__main__":
    main()
