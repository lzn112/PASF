from __future__ import annotations

"""Source-data-only figures for oracle states and gamma-stratified outcomes."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NAMES = {"usleep": "U-Sleep", "cnn_transformer": "CNN-Transformer"}
TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
DOMAIN = {"hmc": "HMC", "isruc": "ISRUC", "shhs_ahi_lt5": "SHHS", "sleepedf": "Sleep-EDF", "macro_domains": "Four-domain mean"}
COLORS = {"usleep": "#477A9C", "cnn_transformer": "#A97151"}
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": .65, "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False})


def export(fig, output, name):
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"{name}.{extension}", dpi=350, facecolor="white")
    plt.close(fig)


def point_interval(ax, frame, x, column, *, color, label=None, marker="o"):
    mean, low, high = (frame[f"{column}_{suffix}"].to_numpy(float) * 100 for suffix in ("mean", "low", "high"))
    # NaN bins are gaps, never encoded as zero.
    ax.errorbar(x, mean, yerr=np.array([mean-low, high-mean]), color=color,
                marker=marker, ms=3.8, lw=1.2, capsize=2.2, elinewidth=.85, label=label)


def gamma_main(bins, corr, output):
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 4.9), layout="constrained")
    for row, backbone in enumerate(NAMES):
        subset = bins.loc[bins.backbone.eq(backbone) & bins.scope.eq("pooled_recordings")].sort_values("bin")
        x = np.arange(5)
        for col, metric in enumerate(("delta_f1", "negative")):
            ax = axes[row, col]
            point_interval(ax, subset, x, metric, color=COLORS[backbone])
            ax.set_xticks(x, ["0–.2", ".2–.4", ".4–.6", ".6–.8", ".8–1"])
            ax.set_xlabel(r"Recording $\gamma$ (mean across five seeds)")
            ax.set_ylabel("Δ Macro-F1 (percentage points)" if col == 0 else "Negative transfer rate (%)")
            ax.set_title(f"{chr(97+row*2+col)}   {NAMES[backbone]}", loc="left", fontweight="bold")
            ax.grid(axis="y", color=".93", lw=.6)
            ax.set_axisbelow(True)
            if col == 0:
                ax.axhline(0, color=".5", lw=.7, ls="--")
                for j, n in enumerate(subset.n_recordings):
                    ax.text(j, .97, f"n={n}", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=6)
                ax.set_ylim(-1.8, 9.4)
            else:
                ax.set_ylim(0, 100)
            outcome = "delta_f1" if col == 0 else "negative"
            selected = corr.loc[corr.backbone.eq(backbone) & corr.outcome.eq(outcome)].set_index("scope")
            ax.text(.03, .80 if col == 0 else .08, f"Pooled ρ = {selected.loc['pooled_recordings', 'rho']:+.3f}\n"
                    f"Domain-adjusted ρ = {selected.loc['domain_adjusted', 'rho']:+.3f}",
                    transform=ax.transAxes, fontsize=6.5, va="top" if col == 0 else "bottom")
    fig.get_layout_engine().set(h_pad=.07, w_pad=.07)
    export(fig, output, "gamma_reliability")


def oracle_forest(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2), layout="constrained", sharex=True)
    order = [*TARGETS, "macro_domains"]
    for j, (backbone, title) in enumerate(NAMES.items()):
        frame = summary.loc[summary.backbone.eq(backbone) & summary.min_state_epochs.eq(1)
                            & summary.scope.isin(order)].set_index("scope").loc[order]
        ax = axes[j]
        y = np.arange(len(order))
        for column, offset, marker, color, label in (
            ("gap", -.13, "o", COLORS[backbone], "Oracle curve + oracle γ"),
            ("gap_fixed_gamma", .13, "s", "#7F858A", "Oracle curve + predicted γ"),
        ):
            mean, low, high = (frame[f"{column}_{suffix}"].to_numpy(float)*100 for suffix in ("mean", "low", "high"))
            ax.errorbar(mean, y+offset, xerr=np.array([mean-low, high-mean]), color=color,
                        marker=marker, ms=4.2, lw=0, elinewidth=1.1, capsize=2, label=label)
        ax.axvline(0, color=".5", lw=.8, ls="--")
        ax.set_yticks(y, [f"{DOMAIN[t]} (n={int(frame.loc[t, 'n_recordings'])})" for t in order])
        ax.invert_yaxis()
        ax.set_xlabel("Oracle − predicted state Macro-F1\n(percentage points; paired 95% CI)")
        ax.set_title(f"{chr(97+j)}   {title} · seed 42", loc="left", fontweight="bold")
        ax.grid(axis="x", color=".93", lw=.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncol=2, fontsize=6.5)
    export(fig, output, "oracle_state_comparison")


def domain_panels(bins, corr, output, metric):
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 4.6), layout="constrained", sharey=True)
    for row, (backbone, title) in enumerate(NAMES.items()):
        for col, target in enumerate(TARGETS):
            ax = axes[row, col]
            frame = bins.loc[bins.backbone.eq(backbone) & bins.scope.eq(target)].sort_values("bin")
            point_interval(ax, frame, np.arange(5), metric, color=COLORS[backbone])
            ax.set_xticks(np.arange(5), [f"{mid}\nn={n}" for mid, n in zip(
                [".1", ".3", ".5", ".7", ".9"], frame.n_recordings)])
            ax.tick_params(axis="x", labelbottom=True, labelsize=5.5)
            ax.set_xlabel("γ bin midpoint")
            if col == 0:
                ax.set_ylabel(f"{title}\n" + ("Δ Macro-F1 (pp)" if metric == "delta_f1" else "NTR (%)"))
            if metric == "delta_f1":
                ax.axhline(0, color=".5", lw=.6, ls="--")
            else:
                ax.set_ylim(0, 105)
            outcome = "delta_f1" if metric == "delta_f1" else "negative"
            correlation = corr.loc[corr.backbone.eq(backbone) & corr.scope.eq(target) & corr.outcome.eq(outcome)].iloc[0]
            ax.set_title(f"{chr(97+row*4+col)}  {DOMAIN[target]}   ρ = {correlation.rho:+.2f}",
                         loc="left", fontweight="bold", fontsize=7)
            ax.grid(axis="y", color=".93", lw=.6)
    export(fig, output, "gamma_by_domain_" + metric)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/pasf_oracle_reliability_20260830")
    parser.add_argument("--output", type=Path, default=ROOT / "figures/pasf_oracle_reliability_20260830")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    bins = pd.read_csv(args.data / "gamma_bins.csv")
    corr = pd.read_csv(args.data / "gamma_correlations.csv")
    gamma_main(bins, corr, args.output)
    domain_panels(bins, corr, args.output, "delta_f1")
    domain_panels(bins, corr, args.output, "negative")
    oracle_forest(pd.read_csv(args.data / "oracle_summary.csv"), args.output)
    (args.output / "figure_contract.md").write_text(
        "# Figure contract and captions\n\n"
        "Backend: Python/Matplotlib exclusively. Quantitative grids; 183 mm width; editable SVG/PDF text plus 350 dpi PNG.\n\n"
        "## Oracle state\n\n"
        "Question: how much downstream performance changes when true states replace predicted state probabilities. "
        "Frozen checkpoint, source templates, recording, smoother and clipping are matched. Seed 42; the primary cohort "
        "contains all five true stages. Both methods use exactly the same cohort. Circles recompute oracle gamma; squares "
        "retain predicted gamma. Points are paired recording-mean gaps, with 10,000-sample stratified recording bootstrap "
        "95% CIs. Four-domain mean gives domains equal weight. Labels are an estimator diagnostic, not a deployable method "
        "or a guaranteed upper bound. Source: oracle_summary.csv and oracle_by_seed_recording.csv.\n\n"
        "## Gamma-stratified downstream outcomes\n\n"
        "Gamma is the estimated state-shared residual energy fraction, not estimator confidence or a reliability coefficient. "
        "PASF targets this shared component for correction under its decomposition assumption. "
        "Question: is higher gamma associated with higher benefit and lower negative transfer? Each backbone has 740 unique "
        "recordings, each evaluated under five training seeds. Gamma and paired recording Delta F1 are averaged across "
        "seeds before binning. NTR is the fraction with this mean Delta F1 below -1e-12. Interior boundaries belong to the "
        "bin to their right; gamma=1 is included. Points are bin means; CIs use 10,000 recording bootstrap samples "
        "stratified by target, retaining observed bin composition. Empty bins remain gaps. Low-gamma bins have small n. "
        "All correlations use unbinned recordings. Domain-adjusted correlations residualize global ranks on domain "
        "indicators; 20,000 within-domain permutations yield two-sided p-values. Holm adjustment includes all 24 "
        "backbone/scope/outcome tests in gamma_correlations.csv. Domain-specific panels test whether pooled trends "
        "generalize across datasets. These associations neither directly validate nor invalidate gamma's energy-fraction "
        "interpretation: downstream benefit also depends on absolute shift energy, spectral location, estimation error and "
        "classifier sensitivity. Historical output filenames are retained for compatibility. "
        "Source: gamma_bins.csv, gamma_correlations.csv and reliability_by_recording.csv.\n",
        encoding="utf-8")
    print(f"Figures written to {args.output}")


if __name__ == "__main__":
    main()
