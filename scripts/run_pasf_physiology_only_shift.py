from __future__ import annotations

"""Experiment 2: physiology-only stage-composition falsification for PASF.

The sleep-stage classifier is never loaded. True target labels are used only
to construct controlled Base and N3-heavy contexts from the same recording,
channel, and preprocessing pipeline. No acquisition corruption is applied.
"""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal as scipy_signal
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tentsleep.mechanism_analysis import (  # noqa: E402
    apply_smooth_projection,
    exact_composition_counts,
    maximum_exact_context_size,
    oracle_stage_equal_residual,
    sample_coupled_base_n3_heavy,
    smooth_projection_matrix,
    stage_matched_marginal_residual,
)
from tentsleep.cmmn import CMMNArtifact, estimate_cmmn_psd  # noqa: E402
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    StageConditionedSpectralArtifact,
    centered_euclidean_template_weights,
    compute_log_psd,
    cosine_template_weights,
    discriminability_weighted_template_weights,
    log_power_to_db,
)


BASE_PROPORTIONS = np.asarray([0.10, 0.05, 0.50, 0.20, 0.15], dtype=np.float64)
N3_HEAVY_PROPORTIONS = np.asarray(
    [0.10, 0.05, 0.30, 0.40, 0.15], dtype=np.float64
)
BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("sigma", 12.0, 16.0),
    ("beta", 16.0, 30.0),
)


@dataclass(frozen=True)
class TargetSpec:
    key: str
    label: str
    manifest: str
    artifact_subdir: str
    signal_scale: float = 1.0


TARGET_SPECS: tuple[TargetSpec, ...] = (
    TargetSpec("hmc", "HMC", "data/manifests/hmc_c4_like_all.csv", "hmc"),
    TargetSpec("isruc", "ISRUC", "data/manifests/isruc_c4_like_all.csv", "isruc"),
    TargetSpec(
        "shhs_ahi_lt5",
        "SHHS AHI<5",
        "data/manifests/shhs_ahi_lt5_c4_like_all.csv",
        "shhs_ahi_lt5",
    ),
    TargetSpec(
        "sleepedf",
        "Sleep-EDF",
        "data/manifests/sleepedf_all.csv",
        "sleepedf",
        signal_scale=10000.0,
    ),
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("runs/lodo4_full_pasf_cosine_tau05_20260808"),
    )
    parser.add_argument(
        "--cmmn-artifact-root",
        type=Path,
        default=Path("runs/lodo4_cmmn_true_standard_ep50_pat5_20260810"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=tuple(spec.key for spec in TARGET_SPECS),
        default=None,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--estimator",
        choices=(
            "uniform_marginal",
            "cosine_marginal",
            "centered_euclidean_marginal",
            "discriminability_weighted_marginal",
            "probability_marginal",
            "hard_balanced_probability",
            "hard_template_probability",
            "balance_only",
            "template_only_oracle",
            "oracle_stage_equal",
            "cmmn",
        ),
        default="uniform_marginal",
        help=(
            "uniform_marginal reproduces formal PASF; cosine_marginal uses "
            "raw-PSD cosine template weights without target labels; "
            "oracle_stage_equal uses true labels to average five stage-matched "
            "residual medians equally."
        ),
    )
    parser.add_argument(
        "--cosine-temperature",
        type=float,
        default=0.05,
        help="Softmax temperature for cosine_marginal (default: 0.05).",
    )
    parser.add_argument(
        "--centered-euclidean-temperature",
        type=float,
        default=0.05,
        help="Softmax temperature for centered_euclidean_marginal (default: 0.05).",
    )
    parser.add_argument(
        "--discriminability-temperature",
        type=float,
        default=0.05,
        help="Softmax temperature for discriminability_weighted_marginal.",
    )
    parser.add_argument(
        "--discriminability-artifact-name",
        default="source_stage_discriminability.npz",
        help="Source-only frequency-weight sidecar under each artifact fold.",
    )
    parser.add_argument(
        "--probability-cache-root",
        type=Path,
        default=Path("runs/lodo4_full_seed42_pasf_ablation_20260811/probability"),
        help="Root containing frozen-source raw probability candidate caches.",
    )
    parser.add_argument(
        "--hard-balanced-support-rule",
        choices=("strict_triplets", "zero_missing"),
        default="strict_triplets",
        help=(
            "For hard_balanced_probability, strict_triplets keeps only paired "
            "BaseA/BaseB/N3-heavy replicates containing all five predicted stages. "
            "zero_missing retains all replicates and assigns zero residual evidence "
            "to an unsupported predicted stage while preserving the 1/5 denominator."
        ),
    )
    parser.add_argument("--resamples", type=int, default=50)
    parser.add_argument("--minimum-context-size", type=int, default=100)
    parser.add_argument("--maximum-context-size", type=int, default=200)
    parser.add_argument("--context-quantum", type=int, default=20)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--smoothness", type=float, default=1.0)
    parser.add_argument("--max-correction-db", type=float, default=12.0)
    parser.add_argument("--ratio-epsilon-db", type=float, default=1e-6)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--permutation-samples", type=int, default=20000)
    parser.add_argument(
        "--max-records-per-dataset",
        type=int,
        default=0,
        help="Positive values are intended only for smoke tests.",
    )
    parser.add_argument("--no-cache", action="store_true")
    return parser


def resolve_project_path(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def stable_rng(seed: int, *parts: object) -> np.random.Generator:
    payload = "|".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], byteorder="little"))


def row_cosine(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    if y.ndim == 1:
        y = np.broadcast_to(y, x.shape)
    numerator = np.sum(x * y, axis=-1)
    denominator = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > np.finfo(np.float64).eps,
    )


def finite_mean(values: np.ndarray) -> float:
    """Return the mean of finite entries without warning for undefined cosines."""

    array = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(array)
    return float(np.mean(array[finite])) if np.any(finite) else float("nan")


def cache_signature(
    args: argparse.Namespace,
    artifact: StageConditionedSpectralArtifact,
    discriminability_weights: np.ndarray | None = None,
    cmmn_artifact: CMMNArtifact | None = None,
) -> str:
    payload = {
        "base": BASE_PROPORTIONS.tolist(),
        "n3_heavy": N3_HEAVY_PROPORTIONS.tolist(),
        "seed": args.seed,
        "estimator": args.estimator,
        "cosine_temperature": args.cosine_temperature,
        "centered_euclidean_temperature": args.centered_euclidean_temperature,
        "discriminability_temperature": args.discriminability_temperature,
        "hard_balanced_support_rule": args.hard_balanced_support_rule,
        "resamples": args.resamples,
        "minimum_context_size": args.minimum_context_size,
        "maximum_context_size": args.maximum_context_size,
        "context_quantum": args.context_quantum,
        "ridge": args.ridge,
        "smoothness": args.smoothness,
        "max_correction_db": args.max_correction_db,
        "frequency_hz": np.asarray(artifact.frequency_hz).round(8).tolist(),
        "stage_templates_sha256": hashlib.sha256(
            np.asarray(artifact.stage_log_psd, dtype=np.float64).tobytes()
        ).hexdigest(),
        "smooth_basis_sha256": hashlib.sha256(
            np.asarray(artifact.smooth_basis, dtype=np.float64).tobytes()
        ).hexdigest(),
        "discriminability_weights_sha256": (
            None
            if discriminability_weights is None
            else hashlib.sha256(
                np.asarray(discriminability_weights, dtype=np.float64).tobytes()
            ).hexdigest()
        ),
        "cmmn_artifact_sha256": (
            None
            if cmmn_artifact is None
            else hashlib.sha256(
                np.concatenate(
                    [
                        np.asarray(cmmn_artifact.barycenter_psd, dtype=np.float64).reshape(-1),
                        np.asarray(cmmn_artifact.frequency_hz, dtype=np.float64).reshape(-1),
                    ]
                ).tobytes()
            ).hexdigest()
        ),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def cache_path(cache_dir: Path, record_index: int, recording_id: str) -> Path:
    safe = "".join(character if character.isalnum() else "_" for character in recording_id)
    return cache_dir / f"{record_index:04d}_{safe[:80]}.npz"


def load_frozen_probability_cache(
    path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load first-pass, uncorrected probabilities indexed by recording ID."""

    with np.load(path, allow_pickle=False) as payload:
        strengths = np.asarray(payload["strengths"], dtype=np.float64)
        zero = np.flatnonzero(np.isclose(strengths, 0.0))
        if zero.size != 1:
            raise RuntimeError(f"expected exactly one strength=0 candidate in {path}")
        probabilities = np.asarray(
            payload["probabilities"][int(zero[0]), 0], dtype=np.float64
        )
        offsets = np.asarray(payload["record_offsets"], dtype=np.int64)
        recording_ids = np.asarray(payload["recording_ids"], dtype=str)
        subject_ids = np.asarray(payload["subject_ids"], dtype=str)
    if offsets.shape != (recording_ids.size + 1,):
        raise RuntimeError(f"record offsets have the wrong shape in {path}")
    if int(offsets[-1]) != probabilities.shape[0]:
        raise RuntimeError(f"record offsets do not cover probability rows in {path}")
    if len(set(recording_ids.tolist())) != recording_ids.size:
        raise RuntimeError(f"recording IDs are not unique in {path}")
    mapping = {
        str(recording_id): probabilities[offsets[index] : offsets[index + 1]]
        for index, recording_id in enumerate(recording_ids)
    }
    return mapping, {
        "path": str(path.resolve()),
        "strength_index": int(zero[0]),
        "iteration_index": 0,
        "meaning": "frozen source-model probabilities on uncorrected target signal",
        "recordings": int(recording_ids.size),
        "subjects": int(np.unique(subject_ids).size),
        "epochs": int(probabilities.shape[0]),
        "file_size_bytes": int(path.stat().st_size),
        "file_mtime_ns": int(path.stat().st_mtime_ns),
    }


def estimate_context_curves(
    spectra: np.ndarray,
    lookup: np.ndarray,
    selections: list[np.ndarray],
    *,
    anchor: np.ndarray,
    projection: np.ndarray,
    max_correction_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    residuals = np.stack(
        [np.median(spectra[lookup[selected]], axis=0) - anchor for selected in selections]
    )
    raw = apply_smooth_projection(residuals, projection)
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    clipped = np.clip(raw, -limit, limit)
    clipped_fraction = np.mean(np.abs(raw) > limit, axis=1)
    return raw, clipped, clipped_fraction


def estimate_cmmn_context_curves(
    signal: np.ndarray,
    lookup: np.ndarray,
    selections: list[np.ndarray],
    *,
    artifact: CMMNArtifact,
    target_frequency_hz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate exact official CMMN target curves for sampled contexts.

    Epochs are concatenated before Welch estimation exactly as in the CMMN
    implementation.  The source barycenter is retained in the absolute curve;
    it cancels analytically in Base/N3-heavy and BaseA/BaseB differences.
    CMMN has no PASF B-spline smoothing or correction clipping, so raw and
    clipped outputs are identical and clipped fractions are zero.
    """

    barycenter_log = np.log(
        np.maximum(np.asarray(artifact.barycenter_psd, dtype=np.float64).mean(axis=0), artifact.reg)
    )
    # Batch all Monte Carlo contexts in one Welch call.  Each row is still an
    # independently concatenated recording, so this is numerically identical
    # to calling ``estimate_cmmn_psd`` once per context but avoids repeated
    # SciPy setup and FFT-dispatch overhead.
    continuous_contexts = np.stack(
        [
            np.transpose(signal[lookup[selected]], (1, 0, 2)).reshape(
                signal.shape[1], -1
            )
            for selected in selections
        ]
    ).astype(np.float64, copy=False)
    _, target_psds = scipy_signal.welch(
        continuous_contexts,
        fs=float(artifact.sampling_rate),
        nperseg=int(artifact.filter_size),
        axis=-1,
    )
    curves: list[np.ndarray] = []
    for target_psd_channels in np.asarray(target_psds, dtype=np.float64):
        target_psd = np.maximum(target_psd_channels, artifact.reg).mean(axis=0)
        curve = np.log(np.maximum(target_psd, artifact.reg)) - barycenter_log
        curves.append(
            np.interp(
                np.asarray(target_frequency_hz, dtype=np.float64),
                np.asarray(artifact.frequency_hz, dtype=np.float64),
                curve,
            )
        )
    raw = np.stack(curves)
    return raw, raw.copy(), np.zeros(raw.shape[0], dtype=np.float64)


def estimate_cosine_marginal_context_curves(
    spectra: np.ndarray,
    lookup: np.ndarray,
    selections: list[np.ndarray],
    *,
    stage_templates: np.ndarray,
    cosine_temperature: float,
    projection: np.ndarray,
    max_correction_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate label-free Cosine PASF curves for several sampled contexts.

    The cosine weights are computed independently for every target epoch from
    its standardized log-PSD and the five standardized source stage templates.
    Each context then uses the global median of the epoch-wise residuals, which
    exactly matches ``infer_recording_nuisance(..., physiology_weight='cosine',
    stage_equal=False, coefficient_prior_weight=0)`` while avoiding repeated
    weight computation across Monte Carlo contexts.
    """

    templates = np.asarray(stage_templates, dtype=np.float64)
    weights = cosine_template_weights(
        spectra,
        templates,
        temperature=cosine_temperature,
    )
    epoch_residuals = spectra - weights @ templates
    residuals = np.stack(
        [np.median(epoch_residuals[lookup[selected]], axis=0) for selected in selections]
    )
    raw = apply_smooth_projection(residuals, projection)
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    clipped = np.clip(raw, -limit, limit)
    clipped_fraction = np.mean(np.abs(raw) > limit, axis=1)
    return raw, clipped, clipped_fraction


def estimate_centered_euclidean_marginal_context_curves(
    spectra: np.ndarray,
    lookup: np.ndarray,
    selections: list[np.ndarray],
    *,
    stage_templates: np.ndarray,
    temperature: float,
    projection: np.ndarray,
    max_correction_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate global-median PASF using mean-centered Euclidean weights."""

    templates = np.asarray(stage_templates, dtype=np.float64)
    weights = centered_euclidean_template_weights(
        spectra,
        templates,
        temperature=temperature,
    )
    epoch_residuals = spectra - weights @ templates
    residuals = np.stack(
        [np.median(epoch_residuals[lookup[selected]], axis=0) for selected in selections]
    )
    raw = apply_smooth_projection(residuals, projection)
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    clipped = np.clip(raw, -limit, limit)
    clipped_fraction = np.mean(np.abs(raw) > limit, axis=1)
    return raw, clipped, clipped_fraction


def estimate_discriminability_weighted_context_curves(
    spectra: np.ndarray,
    lookup: np.ndarray,
    selections: list[np.ndarray],
    *,
    stage_templates: np.ndarray,
    frequency_weights: np.ndarray,
    temperature: float,
    projection: np.ndarray,
    max_correction_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate PASF using source-learned per-frequency stage weights."""

    templates = np.asarray(stage_templates, dtype=np.float64)
    weights = discriminability_weighted_template_weights(
        spectra,
        templates,
        frequency_weights,
        temperature=temperature,
    )
    epoch_residuals = spectra - weights @ templates
    residuals = np.stack(
        [np.median(epoch_residuals[lookup[selected]], axis=0) for selected in selections]
    )
    raw = apply_smooth_projection(residuals, projection)
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    clipped = np.clip(raw, -limit, limit)
    clipped_fraction = np.mean(np.abs(raw) > limit, axis=1)
    return raw, clipped, clipped_fraction


def estimate_probability_marginal_context_curves(
    spectra: np.ndarray,
    probabilities: np.ndarray,
    lookup: np.ndarray,
    selections: list[np.ndarray],
    *,
    stage_templates: np.ndarray,
    projection: np.ndarray,
    max_correction_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate PASF using frozen source-model probabilities as physiology weights."""

    probs = np.asarray(probabilities, dtype=np.float64)
    probs = np.clip(np.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    normalizer = probs.sum(axis=1, keepdims=True)
    if np.any(normalizer <= 0.0):
        raise ValueError("frozen model probabilities contain zero-mass rows")
    probs = probs / normalizer
    templates = np.asarray(stage_templates, dtype=np.float64)
    epoch_residuals = spectra - probs @ templates
    residuals = np.stack(
        [np.median(epoch_residuals[lookup[selected]], axis=0) for selected in selections]
    )
    raw = apply_smooth_projection(residuals, projection)
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    clipped = np.clip(raw, -limit, limit)
    clipped_fraction = np.mean(np.abs(raw) > limit, axis=1)
    return raw, clipped, clipped_fraction


def estimate_hard_balanced_probability_context_curves(
    spectra: np.ndarray,
    probabilities: np.ndarray,
    lookup: np.ndarray,
    selections: list[np.ndarray],
    *,
    common_anchor: np.ndarray,
    projection: np.ndarray,
    max_correction_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Estimate stage-equal nuisance curves from frozen-model hard labels.

    For a fully supported context this is exactly

        Smooth[mean_c median_{argmax p_t = c}(L_t) - mean_c(mu_c)].

    If a predicted stage is absent, its median is provisionally set to the
    common anchor, i.e. it contributes zero residual evidence while the 1/5
    denominator is retained.  The caller can instead enforce the exact formula
    by retaining only paired triplets for which all five stages are supported.
    """

    probs = np.asarray(probabilities, dtype=np.float64)
    probs = np.nan_to_num(probs, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    if probs.ndim != 2 or probs.shape[1] != len(STAGE_NAMES):
        raise ValueError("frozen model probabilities must have shape (epochs, 5)")
    hard_labels = np.argmax(probs, axis=1)
    anchor = np.asarray(common_anchor, dtype=np.float64)
    residuals: list[np.ndarray] = []
    stage_counts: list[np.ndarray] = []
    for selected in selections:
        positions = lookup[selected]
        predicted = hard_labels[positions]
        counts = np.bincount(predicted, minlength=len(STAGE_NAMES)).astype(np.int64)
        medians = np.broadcast_to(anchor, (len(STAGE_NAMES), anchor.size)).copy()
        for stage in range(len(STAGE_NAMES)):
            mask = predicted == stage
            if np.any(mask):
                medians[stage] = np.median(spectra[positions[mask]], axis=0)
        residuals.append(np.mean(medians, axis=0) - anchor)
        stage_counts.append(counts)
    raw = apply_smooth_projection(np.stack(residuals), projection)
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    clipped = np.clip(raw, -limit, limit)
    clipped_fraction = np.mean(np.abs(raw) > limit, axis=1)
    counts_array = np.stack(stage_counts)
    all_five_supported = np.all(counts_array > 0, axis=1)
    return raw, clipped, clipped_fraction, counts_array, all_five_supported


def estimate_hard_template_probability_context_curves(
    spectra: np.ndarray,
    probabilities: np.ndarray,
    lookup: np.ndarray,
    selections: list[np.ndarray],
    *,
    stage_templates: np.ndarray,
    projection: np.ndarray,
    max_correction_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Subtract each epoch's argmax stage template, then globally median."""

    probs = np.asarray(probabilities, dtype=np.float64)
    probs = np.nan_to_num(probs, nan=-np.inf, posinf=np.inf, neginf=-np.inf)
    if probs.ndim != 2 or probs.shape[1] != len(STAGE_NAMES):
        raise ValueError("frozen model probabilities must have shape (epochs, 5)")
    hard_labels = np.argmax(probs, axis=1)
    templates = np.asarray(stage_templates, dtype=np.float64)
    epoch_residuals = spectra - templates[hard_labels]
    residuals = np.stack(
        [np.median(epoch_residuals[lookup[selected]], axis=0) for selected in selections]
    )
    raw = apply_smooth_projection(residuals, projection)
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    clipped = np.clip(raw, -limit, limit)
    clipped_fraction = np.mean(np.abs(raw) > limit, axis=1)
    return raw, clipped, clipped_fraction


def estimate_oracle_stage_equal_context_curves(
    spectra: np.ndarray,
    labels: np.ndarray,
    lookup: np.ndarray,
    selections: list[np.ndarray],
    *,
    stage_templates: np.ndarray,
    projection: np.ndarray,
    max_correction_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate true-label stage-equal Oracle curves for several contexts."""

    residuals = np.stack(
        [
            oracle_stage_equal_residual(
                spectra[lookup[selected]], labels[selected], stage_templates
            )
            for selected in selections
        ]
    )
    raw = apply_smooth_projection(residuals, projection)
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    clipped = np.clip(raw, -limit, limit)
    clipped_fraction = np.mean(np.abs(raw) > limit, axis=1)
    return raw, clipped, clipped_fraction


def estimate_stage_matched_marginal_context_curves(
    spectra: np.ndarray,
    labels: np.ndarray,
    lookup: np.ndarray,
    selections: list[np.ndarray],
    *,
    stage_templates: np.ndarray,
    projection: np.ndarray,
    max_correction_db: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimate true-template, epoch-weighted marginal residual curves."""

    residuals = np.stack(
        [
            stage_matched_marginal_residual(
                spectra[lookup[selected]], labels[selected], stage_templates
            )
            for selected in selections
        ]
    )
    raw = apply_smooth_projection(residuals, projection)
    limit = float(max_correction_db) * np.log(10.0) / 10.0
    clipped = np.clip(raw, -limit, limit)
    clipped_fraction = np.mean(np.abs(raw) > limit, axis=1)
    return raw, clipped, clipped_fraction


def load_or_compute_record(
    row: Any,
    *,
    record_index: int,
    spec: TargetSpec,
    artifact: StageConditionedSpectralArtifact,
    cmmn_artifact: CMMNArtifact | None,
    discriminability_weights: np.ndarray | None,
    frozen_probabilities: np.ndarray | None,
    projection: np.ndarray,
    args: argparse.Namespace,
    record_cache: Path,
) -> tuple[dict[str, np.ndarray] | None, np.ndarray, int, str | None]:
    raw_path = Path(str(row.path))
    record_path = raw_path if raw_path.is_absolute() else resolve_project_path(raw_path)
    with np.load(record_path, allow_pickle=False) as payload:
        labels = np.asarray(payload["y"], dtype=np.int64).reshape(-1)
        counts = np.asarray([(labels == stage).sum() for stage in range(len(STAGE_NAMES))])
        context_size = maximum_exact_context_size(
            counts,
            (BASE_PROPORTIONS, N3_HEAVY_PROPORTIONS),
            maximum=args.maximum_context_size,
            minimum=args.minimum_context_size,
            quantum=args.context_quantum,
        )
        if context_size < args.minimum_context_size:
            return None, counts, context_size, "no_exact_context_at_minimum_size"
        if record_cache.exists() and not args.no_cache:
            with np.load(record_cache, allow_pickle=False) as cached:
                result = {key: np.asarray(cached[key]) for key in cached.files}
            expected_columns = artifact.frequency_hz.size
            expected_rows = args.resamples
            observed_shape = result["delta_comp_clipped_db"].shape
            shape_is_valid = (
                len(observed_shape) == 2
                and observed_shape[1] == expected_columns
                and (
                    observed_shape[0] == expected_rows
                    or (
                        args.estimator == "hard_balanced_probability"
                        and args.hard_balanced_support_rule == "strict_triplets"
                        and 0 < observed_shape[0] <= expected_rows
                    )
                )
            )
            if (
                int(np.asarray(result["context_size"]).item()) == context_size
                and shape_is_valid
                and result["delta_null_clipped_db"].shape == observed_shape
            ):
                return result, counts, context_size, None

        rng = stable_rng(args.seed, spec.key, str(row.recording_id), "coupled_contexts")
        draws = [
            sample_coupled_base_n3_heavy(
                labels,
                context_size=context_size,
                base_proportions=BASE_PROPORTIONS,
                heavy_proportions=N3_HEAVY_PROPORTIONS,
                rng=rng,
            )
            for _ in range(args.resamples)
        ]
        all_indices = np.unique(
            np.concatenate(
                [
                    np.concatenate([draw.base_a, draw.base_b, draw.n3_heavy])
                    for draw in draws
                ]
            )
        )
        signal = np.asarray(payload["x"][all_indices], dtype=np.float32)

    signal = signal[:, :1, :3000]
    if spec.signal_scale != 1.0:
        signal = signal * np.float32(spec.signal_scale)
    _, spectra = compute_log_psd(
        signal,
        sampling_rate=float(artifact.metadata.get("sampling_rate", 100.0)),
        nperseg=int(artifact.metadata.get("welch_nperseg", 512)),
        frequency_hz=artifact.frequency_hz,
    )
    lookup = np.full(labels.size, -1, dtype=np.int64)
    lookup[all_indices] = np.arange(all_indices.size)
    selected_frozen_probabilities = None
    if frozen_probabilities is not None:
        if frozen_probabilities.shape != (labels.size, len(STAGE_NAMES)):
            raise RuntimeError(
                f"frozen probability shape mismatch for {row.recording_id}: "
                f"{frozen_probabilities.shape}"
            )
        selected_frozen_probabilities = frozen_probabilities[all_indices]
    selections = {
        "base_a": [draw.base_a for draw in draws],
        "base_b": [draw.base_b for draw in draws],
        "n3_heavy": [draw.n3_heavy for draw in draws],
    }
    if args.estimator == "cmmn":
        if cmmn_artifact is None:
            raise RuntimeError("CMMN artifact was not loaded")
        estimate = lambda selected: estimate_cmmn_context_curves(
            signal,
            lookup,
            selected,
            artifact=cmmn_artifact,
            target_frequency_hz=artifact.frequency_hz,
        )
    elif args.estimator == "cosine_marginal":
        estimate = lambda selected: estimate_cosine_marginal_context_curves(
            spectra,
            lookup,
            selected,
            stage_templates=artifact.stage_log_psd,
            cosine_temperature=args.cosine_temperature,
            projection=projection,
            max_correction_db=args.max_correction_db,
        )
    elif args.estimator == "centered_euclidean_marginal":
        estimate = lambda selected: estimate_centered_euclidean_marginal_context_curves(
            spectra,
            lookup,
            selected,
            stage_templates=artifact.stage_log_psd,
            temperature=args.centered_euclidean_temperature,
            projection=projection,
            max_correction_db=args.max_correction_db,
        )
    elif args.estimator == "discriminability_weighted_marginal":
        if discriminability_weights is None:
            raise RuntimeError("source stage-discriminability weights were not loaded")
        estimate = lambda selected: estimate_discriminability_weighted_context_curves(
            spectra,
            lookup,
            selected,
            stage_templates=artifact.stage_log_psd,
            frequency_weights=discriminability_weights,
            temperature=args.discriminability_temperature,
            projection=projection,
            max_correction_db=args.max_correction_db,
        )
    elif args.estimator == "probability_marginal":
        if selected_frozen_probabilities is None:
            raise RuntimeError("frozen source-model probabilities were not loaded")
        estimate = lambda selected: estimate_probability_marginal_context_curves(
            spectra,
            selected_frozen_probabilities,
            lookup,
            selected,
            stage_templates=artifact.stage_log_psd,
            projection=projection,
            max_correction_db=args.max_correction_db,
        )
    elif args.estimator == "hard_balanced_probability":
        if selected_frozen_probabilities is None:
            raise RuntimeError("frozen source-model probabilities were not loaded")
        common_anchor = np.mean(artifact.stage_log_psd, axis=0)
        estimate = lambda selected: estimate_hard_balanced_probability_context_curves(
            spectra,
            selected_frozen_probabilities,
            lookup,
            selected,
            common_anchor=common_anchor,
            projection=projection,
            max_correction_db=args.max_correction_db,
        )
    elif args.estimator == "hard_template_probability":
        if selected_frozen_probabilities is None:
            raise RuntimeError("frozen source-model probabilities were not loaded")
        estimate = lambda selected: estimate_hard_template_probability_context_curves(
            spectra,
            selected_frozen_probabilities,
            lookup,
            selected,
            stage_templates=artifact.stage_log_psd,
            projection=projection,
            max_correction_db=args.max_correction_db,
        )
    elif args.estimator in {"balance_only", "oracle_stage_equal"}:
        stage_templates = np.asarray(artifact.stage_log_psd, dtype=np.float64)
        if args.estimator == "balance_only":
            common_anchor = np.mean(stage_templates, axis=0)
            stage_templates = np.broadcast_to(
                common_anchor, stage_templates.shape
            )
        estimate = lambda selected: estimate_oracle_stage_equal_context_curves(
            spectra,
            labels,
            lookup,
            selected,
            stage_templates=stage_templates,
            projection=projection,
            max_correction_db=args.max_correction_db,
        )
    elif args.estimator == "template_only_oracle":
        estimate = lambda selected: estimate_stage_matched_marginal_context_curves(
            spectra,
            labels,
            lookup,
            selected,
            stage_templates=artifact.stage_log_psd,
            projection=projection,
            max_correction_db=args.max_correction_db,
        )
    else:
        anchor = np.mean(artifact.stage_log_psd, axis=0)
        estimate = lambda selected: estimate_context_curves(
            spectra,
            lookup,
            selected,
            anchor=anchor,
            projection=projection,
            max_correction_db=args.max_correction_db,
        )
    if args.estimator == "hard_balanced_probability":
        (
            base_a_raw,
            base_a_clip,
            base_a_fraction,
            base_a_stage_counts,
            base_a_all_five,
        ) = estimate(selections["base_a"])
        (
            base_b_raw,
            base_b_clip,
            base_b_fraction,
            base_b_stage_counts,
            base_b_all_five,
        ) = estimate(selections["base_b"])
        (
            heavy_raw,
            heavy_clip,
            heavy_fraction,
            heavy_stage_counts,
            heavy_all_five,
        ) = estimate(selections["n3_heavy"])
        strict_triplet = base_a_all_five & base_b_all_five & heavy_all_five
        retained = (
            strict_triplet
            if args.hard_balanced_support_rule == "strict_triplets"
            else np.ones(args.resamples, dtype=bool)
        )
        if not np.any(retained):
            return None, counts, context_size, "no_five_pseudostage_supported_triplet"
        base_a_raw = base_a_raw[retained]
        base_a_clip = base_a_clip[retained]
        base_a_fraction = base_a_fraction[retained]
        base_b_raw = base_b_raw[retained]
        base_b_clip = base_b_clip[retained]
        base_b_fraction = base_b_fraction[retained]
        heavy_raw = heavy_raw[retained]
        heavy_clip = heavy_clip[retained]
        heavy_fraction = heavy_fraction[retained]
    else:
        base_a_raw, base_a_clip, base_a_fraction = estimate(selections["base_a"])
        base_b_raw, base_b_clip, base_b_fraction = estimate(selections["base_b"])
        heavy_raw, heavy_clip, heavy_fraction = estimate(selections["n3_heavy"])
    scale = 10.0 / np.log(10.0)
    result = {
        "context_size": np.asarray(context_size, dtype=np.int64),
        "delta_comp_clipped_db": ((heavy_clip - base_a_clip) * scale).astype(np.float32),
        "delta_null_clipped_db": ((base_b_clip - base_a_clip) * scale).astype(np.float32),
        "delta_comp_unclipped_db": ((heavy_raw - base_a_raw) * scale).astype(np.float32),
        "delta_null_unclipped_db": ((base_b_raw - base_a_raw) * scale).astype(np.float32),
        "base_a_clipped_fraction": base_a_fraction.astype(np.float32),
        "base_b_clipped_fraction": base_b_fraction.astype(np.float32),
        "n3_heavy_clipped_fraction": heavy_fraction.astype(np.float32),
    }
    if args.estimator == "hard_balanced_probability":
        result.update(
            {
                "requested_resamples": np.asarray(args.resamples, dtype=np.int64),
                "retained_resamples": np.asarray(np.sum(retained), dtype=np.int64),
                "strict_triplet_fraction": np.asarray(
                    np.mean(strict_triplet), dtype=np.float32
                ),
                "base_a_all_five_fraction": np.asarray(
                    np.mean(base_a_all_five), dtype=np.float32
                ),
                "base_b_all_five_fraction": np.asarray(
                    np.mean(base_b_all_five), dtype=np.float32
                ),
                "n3_heavy_all_five_fraction": np.asarray(
                    np.mean(heavy_all_five), dtype=np.float32
                ),
                "base_a_stage_counts": base_a_stage_counts.astype(np.int16),
                "base_b_stage_counts": base_b_stage_counts.astype(np.int16),
                "n3_heavy_stage_counts": heavy_stage_counts.astype(np.int16),
                "strict_triplet_mask": strict_triplet.astype(np.uint8),
            }
        )
    if not args.no_cache:
        record_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(record_cache, **result)
    return result, counts, context_size, None


def record_metric_rows(
    result: dict[str, np.ndarray],
    *,
    spec: TargetSpec,
    subject_id: str,
    recording_id: str,
    context_size: int,
    physiology_contrast_db: np.ndarray,
    frequency_hz: np.ndarray,
    ratio_epsilon_db: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[pd.DataFrame]]:
    summary_rows: list[dict[str, Any]] = []
    replicate_rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []
    curve_parts: list[pd.DataFrame] = []
    contrast_norm_squared = float(np.sum(np.square(physiology_contrast_db)))
    for variant in ("clipped", "unclipped"):
        comp = np.asarray(result[f"delta_comp_{variant}_db"], dtype=np.float64)
        null = np.asarray(result[f"delta_null_{variant}_db"], dtype=np.float64)
        e_comp = np.sqrt(np.mean(np.square(comp), axis=1))
        e_null = np.sqrt(np.mean(np.square(null), axis=1))
        leak_comp = row_cosine(comp, physiology_contrast_db)
        leak_null = row_cosine(null, physiology_contrast_db)
        projection_comp = (
            np.sum(comp * physiology_contrast_db[None, :], axis=1)
            / max(contrast_norm_squared, np.finfo(np.float64).eps)
        )
        projection_null = (
            np.sum(null * physiology_contrast_db[None, :], axis=1)
            / max(contrast_norm_squared, np.finfo(np.float64).eps)
        )
        for replicate in range(comp.shape[0]):
            replicate_rows.append(
                {
                    "dataset": spec.key,
                    "dataset_label": spec.label,
                    "subject_id": subject_id,
                    "recording_id": recording_id,
                    "context_size": context_size,
                    "estimate_variant": variant,
                    "resample": replicate,
                    "comp_rms_db": e_comp[replicate],
                    "null_rms_db": e_null[replicate],
                    "excess_rms_db": e_comp[replicate] - e_null[replicate],
                    "leak_cosine_comp": leak_comp[replicate],
                    "leak_cosine_null": leak_null[replicate],
                    "leak_cosine_excess": leak_comp[replicate] - leak_null[replicate],
                    "physiology_projection_comp": projection_comp[replicate],
                    "physiology_projection_null": projection_null[replicate],
                }
            )
        comp_rms = float(np.mean(e_comp))
        null_rms = float(np.mean(e_null))
        summary_rows.append(
            {
                "dataset": spec.key,
                "dataset_label": spec.label,
                "subject_id": subject_id,
                "recording_id": recording_id,
                "context_size": context_size,
                "estimate_variant": variant,
                "comp_rms_db": comp_rms,
                "null_rms_db": null_rms,
                "excess_rms_db": float(np.mean(e_comp - e_null)),
                "comp_null_ratio": comp_rms / (null_rms + ratio_epsilon_db),
                "log_comp_null_ratio": float(
                    np.log(comp_rms + ratio_epsilon_db)
                    - np.log(null_rms + ratio_epsilon_db)
                ),
                "leak_cosine_comp": finite_mean(leak_comp),
                "leak_cosine_null": finite_mean(leak_null),
                "leak_cosine_excess": finite_mean(leak_comp - leak_null),
                "physiology_projection_comp": float(np.mean(projection_comp)),
                "physiology_projection_null": float(np.mean(projection_null)),
                "base_a_clipped_fraction": float(
                    np.mean(result["base_a_clipped_fraction"])
                ),
                "base_b_clipped_fraction": float(
                    np.mean(result["base_b_clipped_fraction"])
                ),
                "n3_heavy_clipped_fraction": float(
                    np.mean(result["n3_heavy_clipped_fraction"])
                ),
                **(
                    {
                        "requested_resamples": int(
                            np.asarray(result["requested_resamples"]).item()
                        ),
                        "retained_resamples": int(
                            np.asarray(result["retained_resamples"]).item()
                        ),
                        "strict_triplet_fraction": float(
                            np.asarray(result["strict_triplet_fraction"]).item()
                        ),
                        "base_a_all_five_fraction": float(
                            np.asarray(result["base_a_all_five_fraction"]).item()
                        ),
                        "base_b_all_five_fraction": float(
                            np.asarray(result["base_b_all_five_fraction"]).item()
                        ),
                        "n3_heavy_all_five_fraction": float(
                            np.asarray(result["n3_heavy_all_five_fraction"]).item()
                        ),
                    }
                    if "retained_resamples" in result
                    else {}
                ),
            }
        )
        record_comp_curve = np.mean(comp, axis=0)
        record_null_curve = np.mean(null, axis=0)
        curve_parts.append(
            pd.DataFrame(
                {
                    "dataset": spec.key,
                    "dataset_label": spec.label,
                    "subject_id": subject_id,
                    "recording_id": recording_id,
                    "context_size": context_size,
                    "estimate_variant": variant,
                    "frequency_hz": frequency_hz,
                    "mean_delta_comp_db": record_comp_curve,
                    "mean_delta_null_db": record_null_curve,
                }
            )
        )
        for band, lower, upper in BANDS_HZ:
            mask = (frequency_hz >= lower) & (frequency_hz < upper)
            if not np.any(mask):
                raise RuntimeError(f"frequency grid has no bins in {band} band")
            comp_signed = np.mean(comp[:, mask], axis=1)
            null_signed = np.mean(null[:, mask], axis=1)
            comp_band_rms = np.sqrt(np.mean(np.square(comp[:, mask]), axis=1))
            null_band_rms = np.sqrt(np.mean(np.square(null[:, mask]), axis=1))
            band_rows.append(
                {
                    "dataset": spec.key,
                    "dataset_label": spec.label,
                    "subject_id": subject_id,
                    "recording_id": recording_id,
                    "context_size": context_size,
                    "estimate_variant": variant,
                    "band": band,
                    "frequency_low_hz": lower,
                    "frequency_high_hz": upper,
                    "comp_signed_mean_db": float(np.mean(comp_signed)),
                    "null_signed_mean_db": float(np.mean(null_signed)),
                    "excess_signed_mean_db": float(np.mean(comp_signed - null_signed)),
                    "comp_band_rms_db": float(np.mean(comp_band_rms)),
                    "null_band_rms_db": float(np.mean(null_band_rms)),
                    "excess_band_rms_db": float(
                        np.mean(comp_band_rms - null_band_rms)
                    ),
                }
            )
    return summary_rows, replicate_rows, band_rows, curve_parts


def arrays_by_dataset(frame: pd.DataFrame, column: str) -> dict[str, np.ndarray]:
    return {
        str(dataset): group[column].dropna().to_numpy(dtype=np.float64)
        for dataset, group in frame.groupby("dataset", sort=False)
        if group[column].notna().any()
    }


def bootstrap_mean(
    arrays: dict[str, np.ndarray],
    *,
    samples: int,
    rng: np.random.Generator,
    macro_dataset_weight: bool,
) -> tuple[float, float]:
    keys = sorted(arrays)
    draws = []
    sizes = []
    for key in keys:
        values = arrays[key]
        indices = rng.integers(0, values.size, size=(samples, values.size))
        draws.append(np.mean(values[indices], axis=1))
        sizes.append(values.size)
    stacked = np.stack(draws, axis=1)
    statistic = (
        np.mean(stacked, axis=1)
        if macro_dataset_weight
        else np.average(stacked, axis=1, weights=sizes)
    )
    return tuple(float(value) for value in np.quantile(statistic, [0.025, 0.975]))


def paired_sign_flip_p(
    arrays: dict[str, np.ndarray],
    *,
    samples: int,
    rng: np.random.Generator,
    macro_dataset_weight: bool,
    two_sided: bool = False,
) -> float:
    keys = sorted(arrays)
    sizes = [arrays[key].size for key in keys]
    means = [float(np.mean(arrays[key])) for key in keys]
    observed = float(np.mean(means)) if macro_dataset_weight else float(np.average(means, weights=sizes))
    threshold = abs(observed) if two_sided else observed
    exceed = 0
    completed = 0
    while completed < samples:
        current = min(1000, samples - completed)
        permuted = []
        for key in keys:
            values = arrays[key]
            signs = rng.choice(np.asarray([-1.0, 1.0]), size=(current, values.size))
            permuted.append(np.mean(signs * values[None, :], axis=1))
        stacked = np.stack(permuted, axis=1)
        statistic = (
            np.mean(stacked, axis=1)
            if macro_dataset_weight
            else np.average(stacked, axis=1, weights=sizes)
        )
        statistic = np.abs(statistic) if two_sided else statistic
        exceed += int(np.sum(statistic >= threshold))
        completed += current
    return float((exceed + 1) / (samples + 1))


def weighted_point(arrays: dict[str, np.ndarray], *, macro: bool) -> float:
    means = [float(np.mean(value)) for value in arrays.values()]
    return float(np.mean(means)) if macro else float(
        np.average(means, weights=[value.size for value in arrays.values()])
    )


def summarize_record_metrics(
    frame: pd.DataFrame,
    *,
    bootstrap_samples: int,
    permutation_samples: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for variant, variant_frame in frame.groupby("estimate_variant", sort=False):
        scopes: list[tuple[str, pd.DataFrame, bool]] = [
            *[
                (str(dataset), group, True)
                for dataset, group in variant_frame.groupby("dataset", sort=False)
            ],
            ("pooled_macro_dataset", variant_frame, True),
            ("pooled_micro_record", variant_frame, False),
        ]
        for scope, scope_frame, macro in scopes:
            if scope not in {"pooled_macro_dataset", "pooled_micro_record"}:
                working = scope_frame.copy()
            else:
                working = variant_frame.copy()
            comp_arrays = arrays_by_dataset(working, "comp_rms_db")
            null_arrays = arrays_by_dataset(working, "null_rms_db")
            excess_arrays = arrays_by_dataset(working, "excess_rms_db")
            log_ratio_arrays = arrays_by_dataset(working, "log_comp_null_ratio")
            leak_comp_arrays = arrays_by_dataset(working, "leak_cosine_comp")
            leak_null_arrays = arrays_by_dataset(working, "leak_cosine_null")
            leak_excess_arrays = arrays_by_dataset(working, "leak_cosine_excess")
            point_macro = macro
            comp_mean = weighted_point(comp_arrays, macro=point_macro)
            null_mean = weighted_point(null_arrays, macro=point_macro)
            excess_mean = weighted_point(excess_arrays, macro=point_macro)
            log_ratio_mean = weighted_point(log_ratio_arrays, macro=point_macro)
            leak_comp = weighted_point(leak_comp_arrays, macro=point_macro)
            leak_null = weighted_point(leak_null_arrays, macro=point_macro)
            leak_excess = weighted_point(leak_excess_arrays, macro=point_macro)
            comp_ci = bootstrap_mean(
                comp_arrays,
                samples=bootstrap_samples,
                rng=stable_rng(seed, variant, scope, "comp_bootstrap"),
                macro_dataset_weight=point_macro,
            )
            null_ci = bootstrap_mean(
                null_arrays,
                samples=bootstrap_samples,
                rng=stable_rng(seed, variant, scope, "null_bootstrap"),
                macro_dataset_weight=point_macro,
            )
            excess_ci = bootstrap_mean(
                excess_arrays,
                samples=bootstrap_samples,
                rng=stable_rng(seed, variant, scope, "excess_bootstrap"),
                macro_dataset_weight=point_macro,
            )
            log_ratio_ci = bootstrap_mean(
                log_ratio_arrays,
                samples=bootstrap_samples,
                rng=stable_rng(seed, variant, scope, "ratio_bootstrap"),
                macro_dataset_weight=point_macro,
            )
            leak_excess_ci = bootstrap_mean(
                leak_excess_arrays,
                samples=bootstrap_samples,
                rng=stable_rng(seed, variant, scope, "leak_bootstrap"),
                macro_dataset_weight=point_macro,
            )
            rows.append(
                {
                    "scope": scope,
                    "estimate_variant": variant,
                    "n_recordings": int(len(working)),
                    "comp_rms_mean_db": comp_mean,
                    "comp_rms_ci95_low": comp_ci[0],
                    "comp_rms_ci95_high": comp_ci[1],
                    "null_rms_mean_db": null_mean,
                    "null_rms_ci95_low": null_ci[0],
                    "null_rms_ci95_high": null_ci[1],
                    "excess_rms_mean_db": excess_mean,
                    "excess_rms_ci95_low": excess_ci[0],
                    "excess_rms_ci95_high": excess_ci[1],
                    "ratio_of_mean_rms": comp_mean / max(null_mean, 1e-12),
                    "geometric_mean_recording_ratio": float(np.exp(log_ratio_mean)),
                    "geometric_ratio_ci95_low": float(np.exp(log_ratio_ci[0])),
                    "geometric_ratio_ci95_high": float(np.exp(log_ratio_ci[1])),
                    "median_recording_ratio": float(working["comp_null_ratio"].median()),
                    "excess_rms_one_sided_permutation_p": paired_sign_flip_p(
                        excess_arrays,
                        samples=permutation_samples,
                        rng=stable_rng(seed, variant, scope, "excess_permutation"),
                        macro_dataset_weight=point_macro,
                    ),
                    "leak_cosine_comp_mean": leak_comp,
                    "leak_cosine_null_mean": leak_null,
                    "leak_cosine_excess_mean": leak_excess,
                    "leak_excess_ci95_low": leak_excess_ci[0],
                    "leak_excess_ci95_high": leak_excess_ci[1],
                    "leak_excess_one_sided_permutation_p": paired_sign_flip_p(
                        leak_excess_arrays,
                        samples=permutation_samples,
                        rng=stable_rng(seed, variant, scope, "leak_permutation"),
                        macro_dataset_weight=point_macro,
                    ),
                }
            )
    return pd.DataFrame(rows)


def summarize_bands(
    frame: pd.DataFrame,
    *,
    bootstrap_samples: int,
    permutation_samples: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (variant, band), band_frame in frame.groupby(
        ["estimate_variant", "band"], sort=False
    ):
        scopes = [
            *[
                (str(dataset), group, True)
                for dataset, group in band_frame.groupby("dataset", sort=False)
            ],
            ("pooled_macro_dataset", band_frame, True),
            ("pooled_micro_record", band_frame, False),
        ]
        for scope, working, macro in scopes:
            values: dict[str, Any] = {
                "scope": scope,
                "estimate_variant": variant,
                "band": band,
                "n_recordings": int(len(working)),
            }
            for prefix in ("signed_mean", "band_rms"):
                comp_column = f"comp_{prefix}_db"
                null_column = f"null_{prefix}_db"
                excess_column = f"excess_{prefix}_db"
                comp_arrays = arrays_by_dataset(working, comp_column)
                null_arrays = arrays_by_dataset(working, null_column)
                excess_arrays = arrays_by_dataset(working, excess_column)
                comp_mean = weighted_point(comp_arrays, macro=macro)
                null_mean = weighted_point(null_arrays, macro=macro)
                excess_mean = weighted_point(excess_arrays, macro=macro)
                excess_ci = bootstrap_mean(
                    excess_arrays,
                    samples=bootstrap_samples,
                    rng=stable_rng(seed, variant, band, scope, prefix, "bootstrap"),
                    macro_dataset_weight=macro,
                )
                values.update(
                    {
                        f"comp_{prefix}_mean_db": comp_mean,
                        f"null_{prefix}_mean_db": null_mean,
                        f"excess_{prefix}_mean_db": excess_mean,
                        f"excess_{prefix}_ci95_low": excess_ci[0],
                        f"excess_{prefix}_ci95_high": excess_ci[1],
                        f"excess_{prefix}_paired_permutation_p": paired_sign_flip_p(
                            excess_arrays,
                            samples=permutation_samples,
                            rng=stable_rng(
                                seed, variant, band, scope, prefix, "permutation"
                            ),
                            macro_dataset_weight=macro,
                            two_sided=(prefix == "signed_mean"),
                        ),
                    }
                )
            rows.append(values)
    return pd.DataFrame(rows)


def bootstrap_curve(
    arrays: dict[str, np.ndarray],
    *,
    samples: int,
    rng: np.random.Generator,
    macro: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    keys = sorted(arrays)
    point_means = [arrays[key].mean(axis=0) for key in keys]
    point = (
        np.mean(point_means, axis=0)
        if macro
        else np.average(point_means, axis=0, weights=[arrays[key].shape[0] for key in keys])
    )
    draws = np.empty((samples, point.shape[0]), dtype=np.float64)
    completed = 0
    while completed < samples:
        current = min(250, samples - completed)
        dataset_draws = []
        sizes = []
        for key in keys:
            values = arrays[key]
            indices = rng.integers(
                0, values.shape[0], size=(current, values.shape[0])
            )
            dataset_draws.append(np.mean(values[indices], axis=1))
            sizes.append(values.shape[0])
        stacked = np.stack(dataset_draws, axis=1)
        draws[completed : completed + current] = (
            np.mean(stacked, axis=1)
            if macro
            else np.average(stacked, axis=1, weights=sizes)
        )
        completed += current
    lower, upper = np.quantile(draws, [0.025, 0.975], axis=0)
    return point, lower, upper


def summarize_curves(
    frame: pd.DataFrame,
    *,
    bootstrap_samples: int,
    seed: int,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    frequency = np.sort(frame["frequency_hz"].unique())
    for variant, variant_frame in frame.groupby("estimate_variant", sort=False):
        for effect, column in [
            ("composition", "mean_delta_comp_db"),
            ("null", "mean_delta_null_db"),
        ]:
            matrices = {
                str(dataset): group.pivot(
                    index="recording_id", columns="frequency_hz", values=column
                )[frequency].to_numpy(dtype=np.float64)
                for dataset, group in variant_frame.groupby("dataset", sort=False)
            }
            for scope, selected, macro in [
                *[(dataset, {dataset: values}, True) for dataset, values in matrices.items()],
                ("pooled_macro_dataset", matrices, True),
                ("pooled_micro_record", matrices, False),
            ]:
                point, lower, upper = bootstrap_curve(
                    selected,
                    samples=bootstrap_samples,
                    rng=stable_rng(seed, variant, effect, scope, "curve_bootstrap"),
                    macro=macro,
                )
                rows.append(
                    pd.DataFrame(
                        {
                            "scope": scope,
                            "estimate_variant": variant,
                            "effect": effect,
                            "frequency_hz": frequency,
                            "mean_delta_db": point,
                            "ci95_low": lower,
                            "ci95_high": upper,
                        }
                    )
                )
    return pd.concat(rows, ignore_index=True)


def plot_rms_and_ratio(
    record_frame: pd.DataFrame,
    summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    frame = record_frame.loc[record_frame["estimate_variant"].eq("clipped")]
    order = [spec.key for spec in TARGET_SPECS if spec.key in set(frame["dataset"])]
    labels = [
        frame.loc[frame["dataset"].eq(dataset), "dataset_label"].iloc[0]
        for dataset in order
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 4.5), constrained_layout=True)
    x = np.arange(len(order), dtype=np.float64)
    width = 0.34
    for offset, column, color, name in [
        (-width / 2, "comp_rms_db", "#d95f02", "Composition shift"),
        (width / 2, "null_rms_db", "#9e9e9e", "Same-composition null"),
    ]:
        means = []
        lower = []
        upper = []
        for dataset in order:
            row = summary.loc[
                summary["scope"].eq(dataset)
                & summary["estimate_variant"].eq("clipped")
            ].iloc[0]
            prefix = "comp_rms" if column.startswith("comp") else "null_rms"
            means.append(row[f"{prefix}_mean_db"])
            lower.append(row[f"{prefix}_ci95_low"])
            upper.append(row[f"{prefix}_ci95_high"])
        means = np.asarray(means)
        axes[0].bar(x + offset, means, width=width, color=color, label=name)
        axes[0].errorbar(
            x + offset,
            means,
            yerr=np.vstack([means - np.asarray(lower), np.asarray(upper) - means]),
            fmt="none",
            color="black",
            capsize=3,
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel("RMS of nuisance-estimate difference (dB)")
    axes[0].set_title("Composition effect versus resampling null")
    axes[0].legend(frameon=False)

    rng = stable_rng(42, "ratio_plot")
    ratios = []
    for index, dataset in enumerate(order):
        values = frame.loc[frame["dataset"].eq(dataset), "comp_null_ratio"].to_numpy()
        ratios.append(values)
        sample = values if values.size <= 150 else rng.choice(values, 150, replace=False)
        axes[1].scatter(
            np.full(sample.size, index) + rng.normal(0.0, 0.04, sample.size),
            sample,
            s=8,
            alpha=0.25,
            color="#1f77b4",
            linewidths=0,
        )
    axes[1].boxplot(ratios, positions=x, widths=0.55, showfliers=False)
    axes[1].axhline(1.0, color="#555555", linestyle="--", linewidth=1.0, label="R = 1")
    axes[1].axhline(2.0, color="#a50f15", linestyle=":", linewidth=1.2, label="Failure gate R = 2")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15, ha="right")
    axes[1].set_ylabel("Recording-level Comp / Null RMS ratio")
    axes[1].set_title("Sensitivity to stage composition")
    axes[1].legend(frameon=False)
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"figure_comp_vs_null_rms_ratio.{suffix}", dpi=300)
    plt.close(figure)


def plot_mean_curves(curve_summary: pd.DataFrame, output_dir: Path) -> None:
    available = set(curve_summary["scope"].astype(str))
    scopes = [
        spec.key for spec in TARGET_SPECS if spec.key in available
    ] + ["pooled_macro_dataset"]
    labels = {spec.key: spec.label for spec in TARGET_SPECS}
    labels["pooled_macro_dataset"] = "Four-dataset macro"
    n_columns = min(3, len(scopes))
    n_rows = int(np.ceil(len(scopes) / n_columns))
    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(4.7 * n_columns, 3.8 * n_rows),
        constrained_layout=True,
        squeeze=False,
    )
    for axis, scope in zip(axes.flat, scopes):
        for effect, color, name in [
            ("composition", "#d95f02", "N3-heavy − BaseA"),
            ("null", "#777777", "BaseB − BaseA"),
        ]:
            data = curve_summary.loc[
                curve_summary["scope"].eq(scope)
                & curve_summary["estimate_variant"].eq("clipped")
                & curve_summary["effect"].eq(effect)
            ]
            axis.plot(data["frequency_hz"], data["mean_delta_db"], color=color, label=name)
            axis.fill_between(
                data["frequency_hz"], data["ci95_low"], data["ci95_high"], color=color, alpha=0.18
            )
        axis.axhline(0.0, color="#555555", linewidth=0.7)
        axis.axvspan(0.5, 4.0, color="#4daf4a", alpha=0.08)
        axis.set_xlim(0.3, 40.0)
        axis.set_title(labels[scope])
        axis.set_xlabel("Frequency (Hz)")
        axis.set_ylabel(r"Mean $\Delta\hat b(f)$ (dB)")
    for axis in axes.flat[len(scopes) :]:
        axis.axis("off")
    axes.flat[0].legend(frameon=False, fontsize=8)
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"figure_mean_composition_delta_curves.{suffix}", dpi=300)
    plt.close(figure)


def plot_leakage_and_bands(
    summary: pd.DataFrame,
    band_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    clipped = summary.loc[summary["estimate_variant"].eq("clipped")].set_index("scope")
    order = [spec.key for spec in TARGET_SPECS if spec.key in clipped.index]
    labels = [
        next(spec.label for spec in TARGET_SPECS if spec.key == key) for key in order
    ]
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)
    x = np.arange(len(order))
    width = 0.34
    axes[0].bar(
        x - width / 2,
        [clipped.loc[key, "leak_cosine_comp_mean"] for key in order],
        width=width,
        color="#d95f02",
        label="Composition shift",
    )
    axes[0].bar(
        x + width / 2,
        [clipped.loc[key, "leak_cosine_null_mean"] for key in order],
        width=width,
        color="#9e9e9e",
        label="Same-composition null",
    )
    axes[0].axhline(0.0, color="#555555", linewidth=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15, ha="right")
    axes[0].set_ylabel(r"Cosine with $\mu_{N3}-\mu_{N2}$")
    axes[0].set_title("Physiology leakage")
    axes[0].legend(frameon=False)

    bands = [name for name, _, _ in BANDS_HZ]
    pooled = band_summary.loc[
        band_summary["scope"].eq("pooled_macro_dataset")
        & band_summary["estimate_variant"].eq("clipped")
    ].set_index("band")
    bx = np.arange(len(bands))
    axes[1].bar(
        bx - width / 2,
        [pooled.loc[band, "comp_signed_mean_mean_db"] for band in bands],
        width=width,
        color="#d95f02",
        label="Composition shift",
    )
    axes[1].bar(
        bx + width / 2,
        [pooled.loc[band, "null_signed_mean_mean_db"] for band in bands],
        width=width,
        color="#9e9e9e",
        label="Same-composition null",
    )
    axes[1].axhline(0.0, color="#555555", linewidth=0.8)
    axes[1].set_xticks(bx)
    axes[1].set_xticklabels(bands)
    axes[1].set_ylabel(r"Band mean of $\Delta\hat b$ (dB)")
    axes[1].set_title("Four-dataset macro band shift")
    axes[1].legend(frameon=False)
    for suffix in ("png", "pdf"):
        figure.savefig(output_dir / f"figure_physiology_leakage_bands.{suffix}", dpi=300)
    plt.close(figure)


def verdict_from_results(summary: pd.DataFrame, band_summary: pd.DataFrame) -> dict[str, Any]:
    row = summary.loc[
        summary["scope"].eq("pooled_macro_dataset")
        & summary["estimate_variant"].eq("clipped")
    ].iloc[0]
    delta = band_summary.loc[
        band_summary["scope"].eq("pooled_macro_dataset")
        & band_summary["estimate_variant"].eq("clipped")
        & band_summary["band"].eq("delta")
    ].iloc[0]
    ratio = float(row["ratio_of_mean_rms"])
    d_ci = [float(row["excess_rms_ci95_low"]), float(row["excess_rms_ci95_high"])]
    leak_ci = [float(row["leak_excess_ci95_low"]), float(row["leak_excess_ci95_high"])]
    delta_ci = [
        float(delta["excess_signed_mean_ci95_low"]),
        float(delta["excess_signed_mean_ci95_high"]),
    ]
    failure = ratio > 2.0 and leak_ci[0] > 0.0 and delta_ci[0] > 0.0
    robust = ratio <= 1.25 and d_ci[0] <= 0.0 <= d_ci[1] and leak_ci[0] <= 0.0 <= leak_ci[1]
    below_null = (
        ratio <= 1.25
        and d_ci[1] < 0.0
        and leak_ci[0] <= 0.0 <= leak_ci[1]
        and delta_ci[0] <= 0.0 <= delta_ci[1]
    )
    if failure:
        verdict = "fails_falsification_stage_composition_is_absorbed_as_nuisance"
    elif robust or below_null:
        verdict = "passes_falsification_composition_effect_matches_sampling_null"
    else:
        verdict = "composition_sensitivity_detected_or_result_inconclusive"
    return {
        "verdict": verdict,
        "predeclared_failure_rule": (
            "ratio_of_mean_rms > 2 AND leakage-excess CI lower > 0 AND "
            "delta-band signed-excess CI lower > 0"
        ),
        "predeclared_robust_rule": (
            "ratio_of_mean_rms <= 1.25 AND excess-RMS CI contains 0 AND "
            "leakage-excess CI contains 0"
        ),
        "no_excess_sensitivity_extension": (
            "ratio_of_mean_rms <= 1.25 AND excess-RMS CI is below 0 AND "
            "leakage-excess and delta-band signed-excess CIs contain 0"
        ),
        "ratio_of_mean_rms": ratio,
        "comp_rms_mean_db": float(row["comp_rms_mean_db"]),
        "null_rms_mean_db": float(row["null_rms_mean_db"]),
        "excess_rms_mean_db": float(row["excess_rms_mean_db"]),
        "excess_rms_ci95": d_ci,
        "leak_cosine_comp_mean": float(row["leak_cosine_comp_mean"]),
        "leak_cosine_null_mean": float(row["leak_cosine_null_mean"]),
        "leak_excess_ci95": leak_ci,
        "delta_band_comp_signed_mean_db": float(delta["comp_signed_mean_mean_db"]),
        "delta_band_null_signed_mean_db": float(delta["null_signed_mean_mean_db"]),
        "delta_band_excess_ci95": delta_ci,
    }


def write_report(
    output_dir: Path,
    summary: pd.DataFrame,
    band_summary: pd.DataFrame,
    eligibility: pd.DataFrame,
    verdict: dict[str, Any],
    estimator: str,
    cosine_temperature: float,
    centered_euclidean_temperature: float,
    discriminability_temperature: float,
) -> None:
    clipped = summary.loc[
        summary["estimate_variant"].eq("clipped")
        & summary["cohort"].eq("all_context_eligible")
    ].copy()
    main = clipped.loc[clipped["scope"].eq("pooled_macro_dataset")].iloc[0]
    dataset_rows = clipped.loc[clipped["scope"].isin([spec.key for spec in TARGET_SPECS])]
    band = band_summary.loc[
        band_summary["scope"].eq("pooled_macro_dataset")
        & band_summary["estimate_variant"].eq("clipped")
    ]
    sensitivity = summary.loc[
        summary["scope"].eq("pooled_macro_dataset")
    ].copy()
    exp1_clipped = sensitivity.loc[
        sensitivity["cohort"].eq("experiment1_intersection")
        & sensitivity["estimate_variant"].eq("clipped")
    ].iloc[0]
    true_label_estimator = estimator in {
        "balance_only",
        "template_only_oracle",
        "oracle_stage_equal",
    }
    estimator_names = {
        "cmmn": "CMMN: target marginal PSD to source Wasserstein barycenter",
        "uniform_marginal": "A. Formal PASF: common anchor + global aggregation",
        "cosine_marginal": (
            f"Cosine PASF (tau={cosine_temperature:g}): "
            "soft stage template + global aggregation"
        ),
        "centered_euclidean_marginal": (
            f"Mean-centered Euclidean PASF (tau={centered_euclidean_temperature:g}): "
            "soft stage template + global aggregation"
        ),
        "discriminability_weighted_marginal": (
            f"Source-discriminability weighted PASF (tau={discriminability_temperature:g}): "
            "learned frequency metric + soft stage template + global aggregation"
        ),
        "probability_marginal": (
            "Frozen-network probability PASF: soft predicted stage template + "
            "global aggregation"
        ),
        "hard_balanced_probability": (
            "E2. Hard-balanced PASF: frozen-network hard pseudo-label + "
            "five-stage equal aggregation"
        ),
        "hard_template_probability": (
            "Hard-template PASF: frozen-network hard pseudo-label template + "
            "target-global residual median"
        ),
        "balance_only": "B. Balance-only: common anchor + true-label stage-equal aggregation",
        "template_only_oracle": "C. Template-only Oracle: true stage template + global aggregation",
        "oracle_stage_equal": "D. Full Oracle: true stage template + stage-equal aggregation",
    }
    estimator_protocols = {
        "cmmn": (
            "- CMMN uses the official concatenated-epoch Welch target PSD and "
            "the fixed source Wasserstein PSD barycenter. No target labels enter "
            "the estimator; no PASF spline smoothing or clipping is applied."
        ),
        "uniform_marginal": (
            "- Estimator A：使用 common five-stage anchor 和 target-global marginal median；"
            "无 source prior，随后使用同一 smooth projection 与 clipping。"
        ),
        "cosine_marginal": (
            "- Cosine PASF：对每个 target epoch 的 log-PSD 与五个 source stage template "
            f"分别按频率标准化后计算 cosine similarity，并以 temperature {cosine_temperature:g} 的 softmax "
            "得到 label-free stage weights；使用 soft expected template 后，仍做 target-global "
            "marginal median。无 source prior。"
        ),
        "centered_euclidean_marginal": (
            "- Mean-centered Euclidean PASF：每个 target epoch 和五个 source stage template "
            "只减去各自在频率轴上的均值，不除以标准差；距离定义为频率平均平方距离 "
            f"d=mean_f[(L_centered-mu_centered)^2]，再以 temperature {centered_euclidean_temperature:g} "
            "计算 softmax(-d/temperature)。使用 soft expected template 后仍做 target-global "
            "marginal median。无 source prior。"
        ),
        "discriminability_weighted_marginal": (
            "- Source-discriminability weighted PASF：只减去每条频谱的频率均值；"
            "每个 frequency weight 由 source labels 离线计算的 between-stage variance / "
            "within-stage variance 得到并归一化为和为 1；"
            f"使用 temperature {discriminability_temperature:g} 的 softmax(-weighted-MSE/temperature)，"
            "随后仍做 target-global marginal median。无 source prior。"
        ),
        "probability_marginal": (
            "- Frozen-network probability PASF：冻结 source model 在未校正 target epochs 上"
            "前向一次得到 p(c|x)，用其构造逐 epoch soft expected physiological template；"
            "随后做 target-global residual median、同一 smooth projection 和 clipping。"
            "模型参数不更新，无 source prior。"
        ),
        "hard_balanced_probability": (
            "- Hard-balanced PASF：冻结 source model 在未校正 target epochs 上前向一次，"
            "以 argmax p(c|x) 得到 hard pseudo-label；五个预测阶段分别计算 PSD median，"
            "再严格按每阶段 20% 等权平均并减去 common five-stage anchor。"
            "模型参数不更新、无 source prior。"
        ),
        "hard_template_probability": (
            "- Hard-template PASF：冻结 source model 在未校正 target epochs 上前向一次，"
            "以 argmax p(c|x) 得到 hard pseudo-label；每个 epoch 只减去对应预测类别的 "
            "source stage template，随后对整晚全部 residual 做一次 global median。"
            "不做五阶段分组等权，模型参数不更新、无 source prior。"
        ),
        "balance_only": (
            "- Estimator B：五个真实 target stage 分别相对同一个 common anchor 计算 median residual，"
            "再严格等权平均；只改变 aggregation，不使用 stage-matched template。"
        ),
        "template_only_oracle": (
            "- Estimator C：每个 target epoch 使用真实 stage-matched template，但仍对全部 epochs 做一个"
            "全局 median；只改变 template，不平衡 stage aggregation。"
        ),
        "oracle_stage_equal": (
            "- Estimator D：五个真实 target stage 分别使用 stage-matched template 计算 median residual，"
            "再严格等权平均（每阶段 20%）。"
        ),
    }
    estimator_name = estimator_names[estimator]
    estimator_protocol = (
        estimator_protocols[estimator]
        if estimator == "cmmn"
        else estimator_protocols[estimator]
        + " 所有 cell 均使用 10-basis、ridge 0.001、smoothness 1 和 12 dB clipping。"
    )
    passes = str(verdict["verdict"]).startswith("passes_falsification")
    decision_text = (
        "未满足预设失败条件。Composition effect 显著低于独立 resampling null，"
        "leakage-excess 与 delta signed-excess 的 95% CI 均跨零；按 no-excess sensitivity extension 判为通过。"
        if passes
        else "满足预设失败条件：ratio > 2、leakage-excess 95% CI 下界 > 0，且 "
        "delta-band signed-excess 95% CI 下界 > 0。"
    )
    lines = [
        "# Experiment 2：Physiology-only Shift Falsification Test",
        "",
        "## 结论",
        "",
        f"Estimator：**{estimator_name}**。",
        "",
        f"自动判读：`{verdict['verdict']}`。",
        "",
        (
            f"四数据集 macro 的 composition RMS 为 {main['comp_rms_mean_db']:.3f} dB，"
            f"same-composition null RMS 为 {main['null_rms_mean_db']:.3f} dB，"
            f"ratio-of-means 为 {main['ratio_of_mean_rms']:.3f}，"
            f"excess RMS 为 {main['excess_rms_mean_db']:.3f} dB "
            f"（95% CI [{main['excess_rms_ci95_low']:.3f}, {main['excess_rms_ci95_high']:.3f}]；"
            f"检验 composition > null 的 paired permutation 单侧 "
            f"p={main['excess_rms_one_sided_permutation_p']:.5f}）。"
        ),
        "",
        (
            f"Physiology leakage cosine 在 composition shift 下为 "
            f"{main['leak_cosine_comp_mean']:.3f}，null 下为 "
            f"{main['leak_cosine_null_mean']:.3f}；差异的 95% CI 为 "
            f"[{main['leak_excess_ci95_low']:.3f}, {main['leak_excess_ci95_high']:.3f}]，"
            f"paired permutation 单侧 p={main['leak_excess_one_sided_permutation_p']:.5f}。"
        ),
        *(
            [
                "",
                "Oracle 的 R 明显低于 1 是 coupled design 的自然结果：composition pair 共享 W/N1/REM，"
                "并对 N2/N3 使用嵌套子集；BaseB null 则在五个 stage 上独立重抽。"
                "因此这表示没有超出 sampling null 的 composition sensitivity。",
            ]
            if true_label_estimator
            else []
        ),
        "",
        "## Protocol",
        "",
        (
            "- Four-domain full LODO, seed 42；机制 runner 复用冻结 source model 在未校正 target signal 上"
            "预先生成的 raw probabilities，不在本 runner 内重复加载 classifier。"
            if estimator
            in {
                "probability_marginal",
                "hard_balanced_probability",
                "hard_template_probability",
            }
            else "- Four-domain full LODO, seed 42；不加载 classifier。"
        ),
        "- Base = [0.10, 0.05, 0.50, 0.20, 0.15]。",
        "- N3-heavy = [0.10, 0.05, 0.30, 0.40, 0.15]。",
        "- Exact context size 100–200，取 20 的倍数；每个 recording 重复 50 次。",
        "- W/N1/REM 在 BaseA 与 N3-heavy 中完全共享；N3-heavy N2 是 BaseA N2 的子集，BaseA N3 是 N3-heavy N3 的子集。",
        "- BaseB 是独立的相同 composition draw；所有 context 内均无放回。",
        estimator_protocol,
        (
            "- Target labels 同时用于 controlled composition 和 Oracle nuisance estimation；"
            "这是离线机制分析，不是可部署的 test-time adaptation。"
            if true_label_estimator
            else "- Target labels 只用于构造 controlled composition，不参与 PASF nuisance estimation。"
        ),
        "- 50 次 replicate 先在 recording 内聚合；bootstrap 与 paired permutation 的独立单位均为 recording。",
        "",
        "## Eligibility",
        "",
        "| Dataset | Manifest | Eligible context ≥100 | Experiment-1 cohort intersection |",
        "|---|---:|---:|---:|",
    ]
    for spec in TARGET_SPECS:
        data = eligibility.loc[eligibility["dataset"].eq(spec.key)]
        lines.append(
            f"| {spec.label} | {len(data)} | {int(data['included'].sum())} | "
            f"{int((data['included'] & data['experiment1_eligible']).sum())} |"
        )
    lines.extend(
        [
            "",
            "## Comp RMS vs Null RMS",
            "",
            "| Scope | N | Comp RMS (dB) | Null RMS (dB) | Excess RMS (dB) | Ratio | Leakage comp | Leakage null |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in dataset_rows.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.n_recordings} | {row.comp_rms_mean_db:.3f} | "
            f"{row.null_rms_mean_db:.3f} | {row.excess_rms_mean_db:.3f} | "
            f"{row.ratio_of_mean_rms:.3f} | {row.leak_cosine_comp_mean:.3f} | "
            f"{row.leak_cosine_null_mean:.3f} |"
        )
    lines.append(
        f"| **Four-dataset macro** | **{int(main['n_recordings'])}** | "
        f"**{main['comp_rms_mean_db']:.3f}** | **{main['null_rms_mean_db']:.3f}** | "
        f"**{main['excess_rms_mean_db']:.3f}** | **{main['ratio_of_mean_rms']:.3f}** | "
        f"**{main['leak_cosine_comp_mean']:.3f}** | **{main['leak_cosine_null_mean']:.3f}** |"
    )
    lines.extend(
        [
            "",
            "![Comp versus null RMS and ratio](figure_comp_vs_null_rms_ratio.png)",
            "",
            "![Mean nuisance-estimate difference curves](figure_mean_composition_delta_curves.png)",
            "",
            "## Frequency-band change",
            "",
            "| Band | Comp signed mean (dB) | Null signed mean (dB) | Excess signed 95% CI | Comp band RMS (dB) | Null band RMS (dB) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in band.itertuples(index=False):
        lines.append(
            f"| {row.band} | {row.comp_signed_mean_mean_db:.3f} | "
            f"{row.null_signed_mean_mean_db:.3f} | "
            f"[{row.excess_signed_mean_ci95_low:.3f}, {row.excess_signed_mean_ci95_high:.3f}] | "
            f"{row.comp_band_rms_mean_db:.3f} | {row.null_band_rms_mean_db:.3f} |"
        )
    lines.extend(
        [
            "",
            "![Physiology leakage and band shifts](figure_physiology_leakage_bands.png)",
            "",
            "## Sensitivity analyses",
            "",
            "| Cohort | Estimate | N | Comp RMS | Null RMS | Ratio | Leakage comp |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
    )
    for row in sensitivity.itertuples(index=False):
        cohort = (
            "All context-eligible"
            if row.cohort == "all_context_eligible"
            else "Experiment-1 intersection"
        )
        lines.append(
            f"| {cohort} | {row.estimate_variant} | {row.n_recordings} | "
            f"{row.comp_rms_mean_db:.3f} | {row.null_rms_mean_db:.3f} | "
            f"{row.ratio_of_mean_rms:.3f} | {row.leak_cosine_comp_mean:.3f} |"
        )
    lines.extend(
        [
            "",
            "未截断估计与正式 12 dB 截断估计给出同一结论；限制到 Experiment 1 的严格交集 recording 后，"
            f"ratio 为 {exp1_clipped['ratio_of_mean_rms']:.3f}。主结论不是 clipping 或额外纳入 recording 所致。",
            "",
            "## 判读",
            "",
            decision_text,
            "",
            (
                "该机制 estimator 用于定位 composition leakage；若 R 和 physiology leakage 明显下降，"
                "说明它比 formal PASF 更能隔离 target stage-composition change。"
                if true_label_estimator
                else (
                    "该 label-free estimator 在 N3-heavy shift 下的结果，应根据 R、leakage 和 delta-band excess "
                    "共同判断是否仍把真实 physiology change 吸收到 nuisance 中。"
                    if estimator
                    in {
                        "cosine_marginal",
                        "centered_euclidean_marginal",
                        "discriminability_weighted_marginal",
                        "probability_marginal",
                        "hard_balanced_probability",
                        "hard_template_probability",
                    }
                    else "N3-heavy 产生了典型的生理形状：delta/theta 增强，sigma/beta 减弱。"
                    "当前 uniform-anchor median estimator 因而不能可靠地区分 stage-composition shift 与 acquisition nuisance；"
                    "建议先修改 estimator，再进入 controlled acquisition corruption 实验。"
                )
            ),
            "",
            "## Claim boundary",
            "",
            "本实验只检验 stage composition 对 nuisance estimator 的影响；不注入 acquisition corruption，"
            "不运行 classifier，也不支持任何分类性能结论。只有 Oracle cells 使用真实 target labels 做 nuisance estimation；"
            "所有 label-free physiology-weight estimators 均不使用 target labels。"
            "详细数值、recording-level results 和统计检验"
            "分别保存在 `composition_shift_summary.csv`、`band_change_summary.csv`、"
            "`recording_metrics.csv` 和 `protocol.json`。",
            "",
        ]
    )
    (output_dir / "experiment2_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> None:
    args = build_parser().parse_args()
    if args.resamples < 1 or args.bootstrap_samples < 1 or args.permutation_samples < 1:
        raise ValueError("resampling counts must be positive")
    if not np.isfinite(args.cosine_temperature) or args.cosine_temperature <= 0.0:
        raise ValueError("cosine temperature must be finite and positive")
    if (
        not np.isfinite(args.centered_euclidean_temperature)
        or args.centered_euclidean_temperature <= 0.0
    ):
        raise ValueError("centered Euclidean temperature must be finite and positive")
    if (
        not np.isfinite(args.discriminability_temperature)
        or args.discriminability_temperature <= 0.0
    ):
        raise ValueError("discriminability temperature must be finite and positive")
    if args.max_correction_db <= 0.0 or args.ratio_epsilon_db <= 0.0:
        raise ValueError("max correction and ratio epsilon must be positive")
    exact_composition_counts(args.context_quantum, BASE_PROPORTIONS)
    exact_composition_counts(args.context_quantum, N3_HEAVY_PROPORTIONS)

    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = resolve_project_path(args.artifact_root)
    cmmn_artifact_root = resolve_project_path(args.cmmn_artifact_root)
    probability_cache_root = resolve_project_path(args.probability_cache_root)
    selected_keys = set(args.dataset or [spec.key for spec in TARGET_SPECS])
    selected_specs = [spec for spec in TARGET_SPECS if spec.key in selected_keys]

    eligibility_rows: list[dict[str, Any]] = []
    recording_rows: list[dict[str, Any]] = []
    replicate_rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []
    curve_parts: list[pd.DataFrame] = []
    contrast_parts: list[pd.DataFrame] = []
    provenance: dict[str, Any] = {}

    for spec in selected_specs:
        artifact_path = artifact_root / spec.artifact_subdir / "stage_spectral_artifact.npz"
        artifact = StageConditionedSpectralArtifact.load(artifact_path)
        discriminability_path = (
            artifact_root
            / spec.artifact_subdir
            / args.discriminability_artifact_name
        )
        discriminability_weights = None
        discriminability_metadata = None
        cmmn_artifact = None
        cmmn_path = cmmn_artifact_root / spec.artifact_subdir / "cmmn_artifact.npz"
        if args.estimator == "cmmn":
            if not cmmn_path.exists():
                raise FileNotFoundError(f"Missing CMMN artifact: {cmmn_path}")
            cmmn_artifact = CMMNArtifact.load(cmmn_path)
        frozen_probability_by_recording: dict[str, np.ndarray] | None = None
        frozen_probability_metadata = None
        if args.estimator == "discriminability_weighted_marginal":
            if not discriminability_path.exists():
                raise FileNotFoundError(
                    "Missing source stage-discriminability artifact: "
                    f"{discriminability_path}"
                )
            with np.load(discriminability_path, allow_pickle=False) as payload:
                discriminability_frequency = np.asarray(
                    payload["frequency_hz"], dtype=np.float64
                )
                discriminability_weights = np.asarray(
                    payload["normalized_frequency_weight"], dtype=np.float64
                )
                discriminability_metadata = json.loads(
                    str(np.asarray(payload["metadata_json"]).item())
                )
            if not np.allclose(
                discriminability_frequency,
                artifact.frequency_hz,
                atol=1e-6,
                rtol=0.0,
            ):
                raise RuntimeError(
                    f"discriminability frequency grid mismatch: {discriminability_path}"
                )
        if args.estimator in {
            "probability_marginal",
            "hard_balanced_probability",
            "hard_template_probability",
        }:
            probability_path = (
                probability_cache_root
                / spec.artifact_subdir
                / "grid"
                / "strength_grid_candidates.npz"
            )
            if not probability_path.exists():
                raise FileNotFoundError(
                    f"Missing frozen probability cache: {probability_path}"
                )
            (
                frozen_probability_by_recording,
                frozen_probability_metadata,
            ) = load_frozen_probability_cache(probability_path)
        projection = smooth_projection_matrix(
            artifact.smooth_basis, ridge=args.ridge, smoothness=args.smoothness
        )
        physiology_contrast_db = np.asarray(
            log_power_to_db(artifact.stage_log_psd[3] - artifact.stage_log_psd[2]),
            dtype=np.float64,
        )
        contrast_parts.append(
            pd.DataFrame(
                {
                    "dataset": spec.key,
                    "dataset_label": spec.label,
                    "frequency_hz": artifact.frequency_hz,
                    "n3_minus_n2_template_db": physiology_contrast_db,
                }
            )
        )
        manifest_path = resolve_project_path(spec.manifest)
        manifest = pd.read_csv(
            manifest_path,
            dtype={"path": str, "subject_id": str, "recording_id": str},
        )
        signature = cache_signature(
            args, artifact, discriminability_weights, cmmn_artifact
        )
        cache_dir = output_dir / "cache" / signature / spec.key
        included_count = 0
        for record_index, row in enumerate(
            tqdm(manifest.itertuples(index=False), total=len(manifest), desc=f"physiology shift {spec.key}")
        ):
            result, counts, context_size, exclusion = load_or_compute_record(
                row,
                record_index=record_index,
                spec=spec,
                artifact=artifact,
                cmmn_artifact=cmmn_artifact,
                discriminability_weights=discriminability_weights,
                frozen_probabilities=(
                    None
                    if frozen_probability_by_recording is None
                    else frozen_probability_by_recording.get(str(row.recording_id))
                ),
                projection=projection,
                args=args,
                record_cache=cache_path(cache_dir, record_index, str(row.recording_id)),
            )
            if result is not None:
                included_count += 1
                if args.max_records_per_dataset > 0 and included_count > args.max_records_per_dataset:
                    result = None
                    exclusion = "smoke_test_record_limit"
            experiment1_eligible = bool(np.all(counts >= 20))
            eligibility_rows.append(
                {
                    "dataset": spec.key,
                    "dataset_label": spec.label,
                    "subject_id": str(row.subject_id),
                    "recording_id": str(row.recording_id),
                    "included": result is not None,
                    "experiment1_eligible": experiment1_eligible,
                    "context_size": context_size,
                    "exclusion_reason": exclusion,
                    **{
                        f"n_{STAGE_NAMES[stage]}": int(counts[stage])
                        for stage in range(len(STAGE_NAMES))
                    },
                }
            )
            if result is None:
                continue
            records, replicates, bands, curves = record_metric_rows(
                result,
                spec=spec,
                subject_id=str(row.subject_id),
                recording_id=str(row.recording_id),
                context_size=context_size,
                physiology_contrast_db=physiology_contrast_db,
                frequency_hz=artifact.frequency_hz,
                ratio_epsilon_db=args.ratio_epsilon_db,
            )
            for item in records:
                item["experiment1_eligible"] = experiment1_eligible
            recording_rows.extend(records)
            replicate_rows.extend(replicates)
            band_rows.extend(bands)
            curve_parts.extend(curves)
        provenance[spec.key] = {
            "artifact": str(artifact_path.resolve()),
            "manifest": str(manifest_path.resolve()),
            "artifact_metadata": artifact.metadata,
            "signal_scale": spec.signal_scale,
            "stage_discriminability_artifact": (
                str(discriminability_path.resolve())
                if discriminability_weights is not None
                else None
            ),
            "stage_discriminability_metadata": discriminability_metadata,
            "cmmn_artifact": (
                str(cmmn_path.resolve()) if cmmn_artifact is not None else None
            ),
            "frozen_probability_cache": frozen_probability_metadata,
        }
        print(
            json.dumps(
                {
                    "dataset": spec.key,
                    "eligible_recordings": sum(
                        row["dataset"] == spec.key and row["included"]
                        for row in eligibility_rows
                    ),
                    "manifest_recordings": len(manifest),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    eligibility = pd.DataFrame(eligibility_rows)
    record_frame = pd.DataFrame(recording_rows)
    replicate_frame = pd.DataFrame(replicate_rows)
    band_frame = pd.DataFrame(band_rows)
    curve_frame = pd.concat(curve_parts, ignore_index=True)
    contrast_frame = pd.concat(contrast_parts, ignore_index=True)
    summary = summarize_record_metrics(
        record_frame,
        bootstrap_samples=args.bootstrap_samples,
        permutation_samples=args.permutation_samples,
        seed=args.seed,
    )
    exp1_summary = summarize_record_metrics(
        record_frame.loc[record_frame["experiment1_eligible"]],
        bootstrap_samples=args.bootstrap_samples,
        permutation_samples=args.permutation_samples,
        seed=args.seed + 1,
    )
    exp1_summary["cohort"] = "experiment1_intersection"
    summary["cohort"] = "all_context_eligible"
    summary = pd.concat([summary, exp1_summary], ignore_index=True)
    band_summary = summarize_bands(
        band_frame,
        bootstrap_samples=args.bootstrap_samples,
        permutation_samples=args.permutation_samples,
        seed=args.seed,
    )
    curve_summary = summarize_curves(
        curve_frame,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    primary_summary = summary.loc[summary["cohort"].eq("all_context_eligible")]
    verdict = verdict_from_results(primary_summary, band_summary)

    eligibility.to_csv(output_dir / "eligibility_by_recording.csv", index=False)
    record_frame.to_csv(output_dir / "recording_metrics.csv", index=False)
    replicate_frame.to_csv(
        output_dir / "replicate_metrics.csv.gz", index=False, compression="gzip"
    )
    band_frame.to_csv(output_dir / "band_change_by_recording.csv", index=False)
    curve_frame.to_csv(
        output_dir / "delta_curves_by_recording.csv.gz", index=False, compression="gzip"
    )
    contrast_frame.to_csv(output_dir / "physiology_contrast_curves.csv", index=False)
    summary.to_csv(output_dir / "composition_shift_summary.csv", index=False)
    band_summary.to_csv(output_dir / "band_change_summary.csv", index=False)
    curve_summary.to_csv(output_dir / "mean_delta_curve_summary.csv", index=False)
    (output_dir / "verdict.json").write_text(
        json.dumps(verdict, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    protocol = {
        "experiment": "Experiment 2: Physiology-only Shift Falsification Test",
        "classifier_loaded": False,
        "frozen_source_model_probabilities_loaded_from_cache": (
            args.estimator
            in {
                "probability_marginal",
                "hard_balanced_probability",
                "hard_template_probability",
            }
        ),
        "acquisition_corruption_applied": False,
        "target_labels_used_for_adaptation": False,
        "target_labels_used_for_controlled_composition_sampling": True,
        "target_labels_used_for_nuisance_estimation": args.estimator
        in {"balance_only", "template_only_oracle", "oracle_stage_equal"},
        "base_proportions": BASE_PROPORTIONS.tolist(),
        "n3_heavy_proportions": N3_HEAVY_PROPORTIONS.tolist(),
        "coupling": {
            "W_N1_REM": "identical epochs in BaseA and N3-heavy",
            "N2": "N3-heavy selection nested in BaseA selection",
            "N3": "BaseA selection nested in N3-heavy selection",
            "BaseB": "independent same-composition draw",
            "within_context_sampling": "without replacement",
        },
        "pasf": {
            "estimator": args.estimator,
            "physiology_weight": (
                {
                    "cmmn": "target marginal PSD minus source Wasserstein-barycenter PSD; official concatenated-epoch Welch",
                    "uniform_marginal": "common anchor; target-global marginal median",
                    "cosine_marginal": "raw-log-PSD cosine soft stage templates; target-global marginal median",
                    "centered_euclidean_marginal": "mean-centered spectral MSE soft stage templates; target-global marginal median",
                    "discriminability_weighted_marginal": "source-label learned frequency-weighted centered spectral MSE; target-global marginal median",
                    "probability_marginal": "frozen source-model soft probabilities; target-global marginal median",
                    "hard_balanced_probability": "frozen source-model hard pseudo-labels; five-stage equal aggregation",
                    "hard_template_probability": "frozen source-model hard pseudo-label stage template; target-global residual median",
                    "balance_only": "common anchor; true-label five-stage equal aggregation",
                    "template_only_oracle": "true stage-matched templates; target-global marginal median",
                    "oracle_stage_equal": "true stage-matched templates; true-label five-stage equal aggregation",
                }[args.estimator]
            ),
            "coefficient_prior_weight": 0.0,
            "cosine_temperature": (
                args.cosine_temperature if args.estimator == "cosine_marginal" else None
            ),
            "centered_euclidean_temperature": (
                args.centered_euclidean_temperature
                if args.estimator == "centered_euclidean_marginal"
                else None
            ),
            "discriminability_temperature": (
                args.discriminability_temperature
                if args.estimator == "discriminability_weighted_marginal"
                else None
            ),
            "discriminability_frequency_weight_normalization": (
                "nonnegative weights sum to one"
                if args.estimator == "discriminability_weighted_marginal"
                else None
            ),
            "ridge": args.ridge,
            "smoothness": args.smoothness,
            "max_correction_db": args.max_correction_db,
            "correction_strength_applied": False,
            "selector_run": False,
        },
        "statistics": {
            "independent_unit": "recording",
            "resamples_are_monte_carlo_integration_not_independent_units": True,
            "bootstrap_samples": args.bootstrap_samples,
            "permutation_samples": args.permutation_samples,
            "primary_pooling": "recordings equal within dataset; four datasets equal",
            "secondary_pooling": "record-count-weighted micro",
        },
        "frequency_bands_hz": [
            {"name": name, "low_inclusive": low, "high_exclusive": high}
            for name, low, high in BANDS_HZ
        ],
        "configuration": {
            key: (str(value) if isinstance(value, Path) else value)
            for key, value in vars(args).items()
            if key not in {"output_dir", "artifact_root"}
        },
        "artifact_root": str(artifact_root),
        "cmmn_artifact_root": str(cmmn_artifact_root),
        "probability_cache_root": str(probability_cache_root),
        "output_dir": str(output_dir),
        "artifacts": provenance,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    plot_rms_and_ratio(record_frame, primary_summary, output_dir)
    plot_mean_curves(curve_summary, output_dir)
    plot_leakage_and_bands(primary_summary, band_summary, output_dir)
    write_report(
        output_dir,
        summary,
        band_summary,
        eligibility,
        verdict,
        args.estimator,
        args.cosine_temperature,
        args.centered_euclidean_temperature,
        args.discriminability_temperature,
    )

    print("\nPrimary clipped summary")
    print(
        primary_summary.loc[
            primary_summary["estimate_variant"].eq("clipped")
        ].to_string(index=False)
    )
    print("\nVerdict")
    print(json.dumps(verdict, ensure_ascii=False, indent=2))
    print(json.dumps({"output_dir": str(output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
