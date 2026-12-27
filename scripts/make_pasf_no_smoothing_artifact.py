from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tentsleep.stage_conditioned_spectral import StageConditionedSpectralArtifact  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a PASF source artifact to a true no-smoothing artifact: "
            "one free coefficient per frequency bin and no B-spline projection."
        )
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = StageConditionedSpectralArtifact.load(args.input)
    frequency_count = int(source.frequency_hz.size)
    identity_basis = np.eye(frequency_count, dtype=np.float64)

    # Preserve the source nuisance curves exactly, only changing their
    # parameterization from 10 B-spline coefficients to one coefficient per
    # frequency bin.  The prior is not used in the no-smoothing experiment,
    # but valid statistics keep the derived artifact self-contained.
    source_curves = np.asarray(source.source_nuisance_coefficients) @ np.asarray(
        source.smooth_basis
    ).T
    coefficient_mean = np.mean(source_curves, axis=0)
    coefficient_std = np.maximum(np.std(source_curves, axis=0), 1e-4)
    metadata = dict(source.metadata)
    metadata.update(
        {
            "derived_ablation": "no_smoothing_identity_frequency_basis",
            "derived_from": str(args.input.resolve()),
            "num_basis": frequency_count,
            "basis_type": "identity_frequency_bins",
            "b_spline_used": False,
        }
    )
    converted = StageConditionedSpectralArtifact(
        frequency_hz=np.asarray(source.frequency_hz),
        stage_log_psd=np.asarray(source.stage_log_psd),
        stage_counts=np.asarray(source.stage_counts),
        smooth_basis=identity_basis,
        source_nuisance_coefficients=source_curves,
        coefficient_mean=coefficient_mean,
        coefficient_std=coefficient_std,
        metadata=metadata,
        domain_names=source.domain_names,
        domain_stage_log_psd=(
            None
            if source.domain_stage_log_psd is None
            else np.asarray(source.domain_stage_log_psd)
        ),
        domain_stage_counts=(
            None
            if source.domain_stage_counts is None
            else np.asarray(source.domain_stage_counts)
        ),
    )
    converted.validate()
    output = converted.save(args.output)
    print(output)


if __name__ == "__main__":
    main()
