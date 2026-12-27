from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.summarize_pasf_recording_paired_baselines import (
    collapse_across_seeds,
    summarize_collapsed,
)


def test_collapse_across_seeds_preserves_recording_as_unit() -> None:
    rows = []
    for seed, delta in ((7, 0.1), (17, 0.3)):
        rows.append(
            {
                "seed": seed,
                "target": "hmc",
                "baseline": "source_only",
                "subject_id": "s1",
                "recording_id": "r1",
                "n_epochs": 10,
                "accuracy_pasf": 0.8,
                "accuracy_baseline": 0.8 - delta,
                "delta_accuracy": delta,
            }
        )
    collapsed = collapse_across_seeds(pd.DataFrame(rows))
    assert len(collapsed) == 1
    assert np.isclose(collapsed.loc[0, "delta_accuracy_mean"], 0.2)
    assert collapsed.loc[0, "delta_accuracy_count"] == 2


def test_summary_uses_equal_domain_macro() -> None:
    rows = []
    for target, values in (("hmc", (0.1, 0.1)), ("sleepedf", (0.3,))):
        for index, value in enumerate(values):
            row = {
                "target": target,
                "baseline": "source_only",
                "subject_id": f"s{index}",
                "recording_id": f"r{index}",
            }
            for metric in ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa"):
                row[f"delta_{metric}_mean"] = value
            rows.append(row)
    summary = summarize_collapsed(pd.DataFrame(rows), samples=200, seed=1)
    selected = summary[
        (summary["scope"] == "four_domain_macro")
        & (summary["metric"] == "macro_f1")
    ].iloc[0]
    assert np.isclose(selected["mean_delta"], 0.2)
