from __future__ import annotations

"""Summarize the PASF component ablation using domain-macro, then seed-macro BAcc."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import t as student_t


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SEEDS = (7, 17, 23, 42, 1337)
DEFAULT_TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
VARIANT_LABELS = {
    "marginal": "Marginal correction",
    "shared_only": "Shared only",
    "prevalence_weighted": "Prevalence-weighted",
    "no_smoothing": "No smoothing",
    "pasf": "PASF",
}
COMPONENTS = {
    "marginal": ("No", "–", "No", "Yes"),
    "shared_only": ("Yes", "Yes", "1", "Yes"),
    "prevalence_weighted": ("Yes", "No", "Adaptive", "Yes"),
    "no_smoothing": ("Yes", "Yes", "Adaptive", "No"),
    "pasf": ("Yes", "Yes", "Adaptive", "Yes"),
}


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_strings(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--pasf-root", type=Path, required=True)
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--targets", default=",".join(DEFAULT_TARGETS))
    args = parser.parse_args()
    run_root = resolve(args.run_root)
    pasf_root = resolve(args.pasf_root)
    seeds = parse_ints(args.seeds)
    targets = parse_strings(args.targets)

    rows: list[dict[str, object]] = []
    for seed in seeds:
        for target in targets:
            ablation = json.loads(
                (run_root / f"seed{seed}" / target / "metrics_overall.json").read_text(
                    encoding="utf-8"
                )
            )
            for variant, metrics in ablation["metrics"].items():
                rows.append(
                    {
                        "seed": seed,
                        "target": target,
                        "variant": variant,
                        "balanced_accuracy": float(metrics["balanced_accuracy"]),
                        "accuracy": float(metrics["accuracy"]),
                        "macro_f1": float(metrics["macro_f1"]),
                        "cohen_kappa": float(metrics["cohen_kappa"]),
                    }
                )
            pasf = json.loads(
                (pasf_root / f"seed{seed}" / target / "metrics_overall.json").read_text(
                    encoding="utf-8"
                )
            )
            metrics = pasf["corrected"]
            rows.append(
                {
                    "seed": seed,
                    "target": target,
                    "variant": "pasf",
                    "balanced_accuracy": float(metrics["balanced_accuracy"]),
                    "accuracy": float(metrics["accuracy"]),
                    "macro_f1": float(metrics["macro_f1"]),
                    "cohen_kappa": float(metrics["cohen_kappa"]),
                }
            )
    detail = pd.DataFrame.from_records(rows)
    detail.to_csv(run_root / "component_ablation_by_seed_domain.csv", index=False)

    metrics = ("balanced_accuracy", "accuracy", "macro_f1", "cohen_kappa")
    seed_rows: list[dict[str, object]] = []
    for (seed, variant), part in detail.groupby(["seed", "variant"], sort=False):
        row: dict[str, object] = {"seed": seed, "variant": variant}
        for metric in metrics:
            row[metric] = float(part[metric].mean())
        seed_rows.append(row)
    by_seed = pd.DataFrame.from_records(seed_rows)
    by_seed.to_csv(run_root / "component_ablation_by_seed.csv", index=False)

    summary_rows: list[dict[str, object]] = []
    order = ("marginal", "shared_only", "prevalence_weighted", "no_smoothing", "pasf")
    for variant in order:
        part = by_seed.loc[by_seed["variant"].eq(variant)]
        row: dict[str, object] = {
            "variant": variant,
            "label": VARIANT_LABELS[variant],
            "seeds": len(part),
        }
        for metric in metrics:
            values = part[metric].to_numpy(dtype=np.float64)
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if values.size > 1 else 0.0
        summary_rows.append(row)
    summary = pd.DataFrame.from_records(summary_rows)
    summary.to_csv(run_root / "component_ablation_summary.csv", index=False)

    markdown = [
        "# Table 2: Component ablation of PASF",
        "",
        "Protocol: five seeds × four-domain LODO; subject-mean metrics within each target; "
        "unweighted target-domain mean within seed, followed by mean ± sample SD across seeds.",
        "",
        '“Adaptive” denotes the recording-level persistence score in Equation 6. '
        "The final column reports domain-averaged balanced accuracy.",
        "",
        "| Variant | State-cond. | Equal-state | γ | Smooth | BAcc |",
        "|---|:---:|:---:|:---:|:---:|---:|",
    ]
    for row in summary.to_dict(orient="records"):
        variant = str(row["variant"])
        state_conditioned, equal_state, gamma, smooth = COMPONENTS[variant]
        markdown.append(
            f"| {row['label']} | {state_conditioned} | {equal_state} | {gamma} | {smooth} | "
            f"{float(row['balanced_accuracy_mean']):.4f} ± "
            f"{float(row['balanced_accuracy_sd']):.4f} |"
        )

    domain_summary = (
        detail.groupby(["variant", "target"], sort=False)["balanced_accuracy"]
        .mean()
        .unstack("target")
    )
    markdown.extend(
        [
            "",
            "## Domain-level diagnostic (mean across seeds)",
            "",
            "| Variant | HMC | ISRUC | SHHS | SleepEDF |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for variant in order:
        values = domain_summary.loc[variant]
        markdown.append(
            f"| {VARIANT_LABELS[variant]} | {values['hmc']:.4f} | "
            f"{values['isruc']:.4f} | {values['shhs_ahi_lt5']:.4f} | "
            f"{values['sleepedf']:.4f} |"
        )

    seed_pivot = by_seed.pivot(index="seed", columns="variant", values="balanced_accuracy")
    contrasts = (
        ("Shared only − Marginal", "shared_only", "marginal"),
        ("PASF − Shared only", "pasf", "shared_only"),
        ("PASF − Prevalence-weighted", "pasf", "prevalence_weighted"),
        ("No smoothing − PASF", "no_smoothing", "pasf"),
    )
    markdown.extend(
        [
            "",
            "## Paired seed-level component contrasts",
            "",
            "The intervals below are descriptive 95% t intervals over the five paired seed-level four-domain means.",
            "",
            "| Contrast | Mean Δ BAcc | 95% t interval |",
            "|---|---:|---:|",
        ]
    )
    for label, left, right in contrasts:
        delta = (seed_pivot[left] - seed_pivot[right]).to_numpy(dtype=np.float64)
        mean_delta = float(delta.mean())
        sd_delta = float(delta.std(ddof=1))
        half_width = float(
            student_t.ppf(0.975, delta.size - 1) * sd_delta / np.sqrt(delta.size)
        )
        markdown.append(
            f"| {label} | {mean_delta:+.4f} | "
            f"[{mean_delta-half_width:+.4f}, {mean_delta+half_width:+.4f}] |"
        )
    smooth_delta = (
        seed_pivot["no_smoothing"] - seed_pivot["pasf"]
    ).to_numpy(dtype=np.float64)
    smooth_mean = float(smooth_delta.mean())
    smooth_sd = float(smooth_delta.std(ddof=1))
    smooth_half_width = float(
        student_t.ppf(0.975, smooth_delta.size - 1)
        * smooth_sd
        / np.sqrt(smooth_delta.size)
    )
    smooth_low = smooth_mean - smooth_half_width
    smooth_high = smooth_mean + smooth_half_width
    smooth_interval_statement = (
        "excludes zero"
        if smooth_low > 0.0 or smooth_high < 0.0
        else "includes zero"
    )
    markdown.extend(
        [
            "",
            "Definitions:",
            "",
            "- Marginal correction: robust target marginal log-PSD minus the pseudo-prevalence-matched source marginal, followed by smooth full correction.",
            "- Shared only: equal-state shared residual with full correction (γ=1).",
            "- Prevalence-weighted: state residuals and state-deviation energy are weighted by the recording's frozen-model pseudo-state prevalence.",
            "- No smoothing: the equal-state shared residual and adaptive γ are computed on all 203 frequency bins without the B-spline projection.",
            "- PASF: equal-state shared residual, adaptive recording-level γ, and smooth B-spline projection.",
            "- Target labels are excluded from nuisance estimation and γ; they are used only for final evaluation.",
            f"- No smoothing minus PASF is {smooth_mean:+.4f} mean BAcc with a descriptive 95% t interval of [{smooth_low:+.4f}, {smooth_high:+.4f}], which {smooth_interval_statement}; the table does not support a claim that smoothing improves BAcc.",
        ]
    )
    (run_root / "table2_component_ablation.md").write_text(
        "\n".join(markdown) + "\n", encoding="utf-8"
    )
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    print("\n".join(markdown))


if __name__ == "__main__":
    main()
