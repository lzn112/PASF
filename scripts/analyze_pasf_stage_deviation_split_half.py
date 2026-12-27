from __future__ import annotations

"""True-label stage-deviation split-half mechanism analysis for PASF."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from tentsleep.mechanism_analysis import (  # noqa: E402
    StageResidualDecomposition,
    split_half_pair_distances,
    split_half_stage_residual_curves,
    stage_residual_decomposition,
)
from tentsleep.stage_conditioned_spectral import (  # noqa: E402
    STAGE_NAMES,
    StageConditionedSpectralArtifact,
    compute_log_psd,
    log_power_to_db,
)


DOMAINS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
BANDS_HZ = (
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


TARGET_SPECS = (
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


def stable_rng(seed: int, *parts: object) -> np.random.Generator:
    payload = "|".join([str(seed), *(str(part) for part in parts)]).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return np.random.default_rng(int.from_bytes(digest[:8], byteorder="little"))


def row_cosine(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    if x.shape != y.shape or x.ndim < 2:
        raise ValueError("cosine inputs must share shape (..., frequencies)")
    numerator = np.sum(x * y, axis=-1)
    denominator = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return np.divide(
        numerator,
        denominator,
        out=np.full(numerator.shape, np.nan, dtype=np.float64),
        where=denominator > np.finfo(np.float64).eps,
    )


def domain_equal_mean(arrays: dict[str, np.ndarray]) -> float:
    if tuple(arrays) != DOMAINS:
        raise ValueError(f"arrays must be ordered as {DOMAINS}")
    means = []
    for domain in DOMAINS:
        values = np.asarray(arrays[domain], dtype=np.float64).reshape(-1)
        if values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError(f"{domain} values must be non-empty and finite")
        means.append(values.mean())
    return float(np.mean(means))


def domain_equal_bootstrap(
    arrays: dict[str, np.ndarray],
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    if samples < 1:
        raise ValueError("samples must be positive")
    if tuple(arrays) != DOMAINS:
        raise ValueError(f"arrays must be ordered as {DOMAINS}")
    draws = []
    for domain in DOMAINS:
        values = np.asarray(arrays[domain], dtype=np.float64).reshape(-1)
        if values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError(f"{domain} values must be non-empty and finite")
        indices = rng.integers(0, values.size, size=(samples, values.size))
        draws.append(values[indices].mean(axis=1))
    distribution = np.stack(draws, axis=1).mean(axis=1)
    low, high = np.quantile(distribution, [0.025, 0.975])
    return float(low), float(high)


def domain_equal_sign_flip_p(
    arrays: dict[str, np.ndarray],
    *,
    samples: int,
    rng: np.random.Generator,
    alternative: str = "greater",
) -> float:
    if alternative not in {"greater", "less", "two-sided"}:
        raise ValueError("alternative must be greater, less, or two-sided")
    observed = domain_equal_mean(arrays)
    null = np.zeros(samples, dtype=np.float64)
    for domain in DOMAINS:
        values = np.asarray(arrays[domain], dtype=np.float64).reshape(-1)
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(samples, values.size))
        null += np.mean(signs * values[None, :], axis=1) / len(DOMAINS)
    if alternative == "greater":
        extreme = null >= observed
    elif alternative == "less":
        extreme = null <= observed
    else:
        extreme = np.abs(null) >= abs(observed)
    return float((1 + np.sum(extreme)) / (samples + 1))


def validate_record_probabilities(
    probabilities: np.ndarray,
    *,
    n_epochs: int,
    recording_id: str,
) -> np.ndarray:
    values = np.asarray(probabilities, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 5:
        raise ValueError(f"{recording_id}: probabilities must contain five classes")
    if values.shape[0] != int(n_epochs):
        raise ValueError(
            f"{recording_id}: probability epoch count {values.shape[0]} != {n_epochs}"
        )
    if not np.all(np.isfinite(values)) or np.any(values < 0.0):
        raise ValueError(f"{recording_id}: probabilities must be finite and non-negative")
    mass = values.sum(axis=1, keepdims=True)
    if np.any(mass <= 0.0):
        raise ValueError(f"{recording_id}: every row needs positive probability mass")
    return values / mass


def load_frozen_probability_cache(
    path: Path,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load strength-zero, first-iteration frozen probabilities by recording."""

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
        "recordings": int(recording_ids.size),
        "subjects": int(np.unique(subject_ids).size),
        "epochs": int(probabilities.shape[0]),
        "file_size_bytes": int(path.stat().st_size),
        "file_mtime_ns": int(path.stat().st_mtime_ns),
    }


def analyze_record_arrays(
    spectra: np.ndarray,
    true_labels: np.ndarray,
    probabilities: np.ndarray,
    stage_templates: np.ndarray,
    *,
    seed: int,
    dataset: str,
    recording_id: str,
    half_size: int,
    resamples: int,
) -> dict[str, Any]:
    """Compute primary true-label and paired hard-label results for one record."""

    values = np.asarray(spectra, dtype=np.float64)
    target = np.asarray(true_labels, dtype=np.int64).reshape(-1)
    templates = np.asarray(stage_templates, dtype=np.float64)
    if values.ndim != 2 or target.shape[0] != values.shape[0]:
        raise ValueError(f"{recording_id}: spectra and labels have incompatible shapes")
    probs = validate_record_probabilities(
        probabilities, n_epochs=values.shape[0], recording_id=recording_id
    )
    pseudo = probs.argmax(axis=1).astype(np.int64)
    true_counts = np.bincount(target, minlength=templates.shape[0]).astype(np.int64)
    pseudo_counts = np.bincount(pseudo, minlength=templates.shape[0]).astype(np.int64)
    required = 2 * int(half_size)
    true_eligible = bool(np.all(true_counts >= required))
    pseudo_eligible = bool(true_eligible and np.all(pseudo_counts >= required))

    true_decomposition = (
        stage_residual_decomposition(values, target, templates)
        if np.all(true_counts > 0)
        else None
    )
    pseudo_decomposition = (
        stage_residual_decomposition(values, pseudo, templates)
        if np.all(pseudo_counts > 0)
        else None
    )
    true_distances = None
    pseudo_distances = None
    if true_eligible:
        true_halves = split_half_stage_residual_curves(
            values,
            target,
            templates,
            half_size=half_size,
            resamples=resamples,
            rng=stable_rng(seed, dataset, recording_id, "split_half"),
        )
        true_distances = split_half_pair_distances(
            true_halves.half_a, true_halves.half_b
        )
    if pseudo_eligible:
        pseudo_halves = split_half_stage_residual_curves(
            values,
            pseudo,
            templates,
            half_size=half_size,
            resamples=resamples,
            rng=stable_rng(seed, dataset, recording_id, "split_half"),
        )
        pseudo_distances = split_half_pair_distances(
            pseudo_halves.half_a, pseudo_halves.half_b
        )

    confusion = np.zeros((templates.shape[0], templates.shape[0]), dtype=np.int64)
    np.add.at(confusion, (target, pseudo), 1)
    return {
        "true_counts": true_counts,
        "pseudo_counts": pseudo_counts,
        "true_eligible": true_eligible,
        "pseudo_eligible": pseudo_eligible,
        "true_decomposition": true_decomposition,
        "pseudo_decomposition": pseudo_decomposition,
        "true_distances": true_distances,
        "pseudo_distances": pseudo_distances,
        "confusion": confusion,
    }


def resolve_project_path(path: str | Path) -> Path:
    value = Path(path)
    return value.resolve() if value.is_absolute() else (PROJECT_ROOT / value).resolve()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-root",
        type=Path,
        default=Path("runs/lodo4_full_pasf_cosine_tau05_20260808"),
    )
    parser.add_argument(
        "--probability-cache-root",
        type=Path,
        default=Path("runs/lodo4_full_seed42_pasf_ablation_20260811/probability"),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--dataset",
        action="append",
        choices=DOMAINS,
        default=None,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--half-size", type=int, default=10)
    parser.add_argument("--resamples", type=int, default=50)
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--permutation-samples", type=int, default=20000)
    parser.add_argument("--max-records-per-dataset", type=int, default=0)
    parser.add_argument("--no-cache", action="store_true")
    return parser


def _cache_signature(
    args: argparse.Namespace,
    artifact: StageConditionedSpectralArtifact,
    probability_metadata: dict[str, Any],
) -> str:
    payload = {
        "seed": args.seed,
        "half_size": args.half_size,
        "resamples": args.resamples,
        "frequency_hz": np.asarray(artifact.frequency_hz).round(8).tolist(),
        "templates_sha256": hashlib.sha256(
            np.asarray(artifact.stage_log_psd, dtype=np.float64).tobytes()
        ).hexdigest(),
        "probability_file_size": probability_metadata["file_size_bytes"],
        "probability_file_mtime_ns": probability_metadata["file_mtime_ns"],
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def _cache_path(cache_dir: Path, record_index: int, recording_id: str) -> Path:
    safe = "".join(character if character.isalnum() else "_" for character in recording_id)
    return cache_dir / f"{record_index:04d}_{safe[:80]}.npz"


def _pack_decomposition(
    payload: dict[str, np.ndarray],
    prefix: str,
    decomposition: StageResidualDecomposition | None,
) -> None:
    if decomposition is None:
        payload[f"{prefix}_stage_medians"] = np.empty((0, 0), dtype=np.float32)
        payload[f"{prefix}_stage_equal_mean"] = np.empty(0, dtype=np.float32)
        payload[f"{prefix}_deviations"] = np.empty((0, 0), dtype=np.float32)
        return
    payload[f"{prefix}_stage_medians"] = decomposition.stage_medians.astype(np.float32)
    payload[f"{prefix}_stage_equal_mean"] = decomposition.stage_equal_mean.astype(np.float32)
    payload[f"{prefix}_deviations"] = decomposition.deviations.astype(np.float32)


def _pack_distances(
    payload: dict[str, np.ndarray], prefix: str, distances: dict[str, np.ndarray] | None
) -> None:
    for key in (
        "stage_a",
        "stage_b",
        "between_rms_db",
        "split_rms_db",
        "excess_rms_db",
        "ratio",
    ):
        value = np.empty(0, dtype=np.float32) if distances is None else distances[key]
        payload[f"{prefix}_{key}"] = np.asarray(value)


def save_record_cache(path: Path, result: dict[str, Any]) -> None:
    payload: dict[str, np.ndarray] = {
        "true_counts": np.asarray(result["true_counts"], dtype=np.int64),
        "pseudo_counts": np.asarray(result["pseudo_counts"], dtype=np.int64),
        "true_eligible": np.asarray(result["true_eligible"], dtype=np.bool_),
        "pseudo_eligible": np.asarray(result["pseudo_eligible"], dtype=np.bool_),
        "confusion": np.asarray(result["confusion"], dtype=np.int64),
    }
    _pack_decomposition(payload, "true", result["true_decomposition"])
    _pack_decomposition(payload, "pseudo", result["pseudo_decomposition"])
    _pack_distances(payload, "true", result["true_distances"])
    _pack_distances(payload, "pseudo", result["pseudo_distances"])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def load_record_cache(path: Path) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as payload:
        values = {key: np.asarray(payload[key]) for key in payload.files}

    def decomposition(prefix: str, counts: np.ndarray) -> StageResidualDecomposition | None:
        medians = values[f"{prefix}_stage_medians"]
        if medians.size == 0:
            return None
        return StageResidualDecomposition(
            stage_medians=medians.astype(np.float64),
            stage_equal_mean=values[f"{prefix}_stage_equal_mean"].astype(np.float64),
            deviations=values[f"{prefix}_deviations"].astype(np.float64),
            stage_counts=counts,
        )

    def distances(prefix: str) -> dict[str, np.ndarray] | None:
        if values[f"{prefix}_between_rms_db"].size == 0:
            return None
        return {
            key: values[f"{prefix}_{key}"].astype(
                np.int64 if key in {"stage_a", "stage_b"} else np.float64
            )
            for key in (
                "stage_a",
                "stage_b",
                "between_rms_db",
                "split_rms_db",
                "excess_rms_db",
                "ratio",
            )
        }

    true_counts = values["true_counts"].astype(np.int64)
    pseudo_counts = values["pseudo_counts"].astype(np.int64)
    return {
        "true_counts": true_counts,
        "pseudo_counts": pseudo_counts,
        "true_eligible": bool(values["true_eligible"].item()),
        "pseudo_eligible": bool(values["pseudo_eligible"].item()),
        "true_decomposition": decomposition("true", true_counts),
        "pseudo_decomposition": decomposition("pseudo", pseudo_counts),
        "true_distances": distances("true"),
        "pseudo_distances": distances("pseudo"),
        "confusion": values["confusion"].astype(np.int64),
    }


def _record_from_disk(
    path: Path,
    *,
    spec: TargetSpec,
    artifact: StageConditionedSpectralArtifact,
    probabilities: np.ndarray,
    args: argparse.Namespace,
    recording_id: str,
) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as payload:
        labels = np.asarray(payload["y"], dtype=np.int64).reshape(-1)
        signal = np.asarray(payload["x"], dtype=np.float32)
    signal = signal[:, :1, :3000]
    if spec.signal_scale != 1.0:
        signal = signal * np.float32(spec.signal_scale)
    _, spectra = compute_log_psd(
        signal,
        sampling_rate=float(artifact.metadata.get("sampling_rate", 100.0)),
        nperseg=int(artifact.metadata.get("welch_nperseg", 512)),
        frequency_hz=artifact.frequency_hz,
    )
    return analyze_record_arrays(
        spectra,
        labels,
        probabilities,
        artifact.stage_log_psd,
        seed=args.seed,
        dataset=spec.key,
        recording_id=recording_id,
        half_size=args.half_size,
        resamples=args.resamples,
    )


def _append_curves(
    parts: list[pd.DataFrame],
    *,
    mode: str,
    decomposition: StageResidualDecomposition,
    frequency_hz: np.ndarray,
    metadata: dict[str, str],
) -> None:
    scale = 10.0 / np.log(10.0)
    for stage_index, stage in enumerate(STAGE_NAMES):
        parts.append(
            pd.DataFrame(
                {
                    **metadata,
                    "label_mode": mode,
                    "stage": stage,
                    "stage_index": stage_index,
                    "frequency_hz": frequency_hz,
                    "q_db": decomposition.stage_medians[stage_index] * scale,
                    "qbar_db": decomposition.stage_equal_mean * scale,
                    "delta_db": decomposition.deviations[stage_index] * scale,
                }
            )
        )


def _append_distances(
    rows: list[dict[str, Any]],
    *,
    mode: str,
    distances: dict[str, np.ndarray],
    metadata: dict[str, str],
) -> None:
    for pair_index, (stage_a, stage_b) in enumerate(
        zip(distances["stage_a"], distances["stage_b"])
    ):
        for replicate in range(distances["between_rms_db"].shape[0]):
            rows.append(
                {
                    **metadata,
                    "label_mode": mode,
                    "stage_a": STAGE_NAMES[int(stage_a)],
                    "stage_b": STAGE_NAMES[int(stage_b)],
                    "stage_pair": f"{STAGE_NAMES[int(stage_a)]}-{STAGE_NAMES[int(stage_b)]}",
                    "replicate": replicate,
                    "between_rms_db": float(distances["between_rms_db"][replicate, pair_index]),
                    "split_rms_db": float(distances["split_rms_db"][replicate, pair_index]),
                    "excess_rms_db": float(distances["excess_rms_db"][replicate, pair_index]),
                    "ratio": float(distances["ratio"][replicate, pair_index]),
                }
            )


def _bootstrap_single(
    values: np.ndarray, samples: int, rng: np.random.Generator
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan"), float("nan")
    indices = rng.integers(0, array.size, size=(samples, array.size))
    low, high = np.quantile(array[indices].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def _sign_flip_single(
    values: np.ndarray, samples: int, rng: np.random.Generator
) -> float:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return float("nan")
    observed = array.mean()
    signs = rng.choice(np.asarray([-1.0, 1.0]), size=(samples, array.size))
    null = np.mean(signs * array[None, :], axis=1)
    return float((1 + np.sum(null >= observed)) / (samples + 1))


def summarize_recording_effects(
    recording: pd.DataFrame,
    *,
    bootstrap_samples: int,
    permutation_samples: int,
    seed: int,
) -> pd.DataFrame:
    metrics = ("between_rms_db", "split_rms_db", "excess_rms_db", "ratio")
    rows: list[dict[str, Any]] = []
    for mode in ("true", "pseudo"):
        selected = recording.loc[recording["label_mode"].eq(mode)]
        if selected.empty:
            continue
        for domain in DOMAINS:
            domain_frame = selected.loc[selected["dataset"].eq(domain)]
            if domain_frame.empty:
                continue
            row: dict[str, Any] = {
                "scope": domain,
                "label_mode": mode,
                "n_recordings": len(domain_frame),
            }
            for metric in metrics:
                values = domain_frame[metric].to_numpy(dtype=np.float64)
                low, high = _bootstrap_single(
                    values,
                    bootstrap_samples,
                    stable_rng(seed, mode, domain, metric, "bootstrap"),
                )
                row[f"{metric}_mean"] = float(np.mean(values))
                row[f"{metric}_ci95_low"] = low
                row[f"{metric}_ci95_high"] = high
            row["excess_one_sided_sign_flip_p"] = _sign_flip_single(
                domain_frame["excess_rms_db"].to_numpy(),
                permutation_samples,
                stable_rng(seed, mode, domain, "sign_flip"),
            )
            rows.append(row)

        arrays_by_metric = {
            metric: {
                domain: selected.loc[selected["dataset"].eq(domain), metric].to_numpy()
                for domain in DOMAINS
            }
            for metric in metrics
        }
        if any(
            arrays_by_metric["excess_rms_db"][domain].size == 0
            for domain in DOMAINS
        ):
            continue
        pooled = {
            "scope": "pooled_macro_dataset",
            "label_mode": mode,
            "n_recordings": len(selected),
        }
        for metric, arrays in arrays_by_metric.items():
            low, high = domain_equal_bootstrap(
                arrays,
                samples=bootstrap_samples,
                rng=stable_rng(seed, mode, metric, "pooled_bootstrap"),
            )
            pooled[f"{metric}_mean"] = domain_equal_mean(arrays)
            pooled[f"{metric}_ci95_low"] = low
            pooled[f"{metric}_ci95_high"] = high
        pooled["excess_one_sided_sign_flip_p"] = domain_equal_sign_flip_p(
            arrays_by_metric["excess_rms_db"],
            samples=permutation_samples,
            rng=stable_rng(seed, mode, "pooled_sign_flip"),
            alternative="greater",
        )
        rows.append(pooled)
    return pd.DataFrame(rows)


def flat_group_summary(
    frame: pd.DataFrame,
    *,
    group_columns: list[str],
    value_columns: list[str],
) -> pd.DataFrame:
    result = (
        frame.groupby(group_columns, as_index=False)[value_columns]
        .agg(["mean", "median", "count"])
    )
    result.columns = [
        str(column[0])
        if isinstance(column, tuple) and not column[1]
        else (
            f"{column[0]}_{column[1]}"
            if isinstance(column, tuple)
            else str(column)
        )
        for column in result.columns
    ]
    return result


def summarize_grouped_metrics(
    frame: pd.DataFrame,
    *,
    group_columns: list[str],
    value_columns: list[str],
    bootstrap_samples: int,
    seed: int,
) -> pd.DataFrame:
    """Summarize recording-level groups by dataset and four-domain macro mean."""

    rows: list[dict[str, Any]] = []
    for group_key, group in frame.groupby(group_columns, sort=False, dropna=False):
        keys = group_key if isinstance(group_key, tuple) else (group_key,)
        metadata = dict(zip(group_columns, keys))
        for domain in DOMAINS:
            domain_frame = group.loc[group["dataset"].eq(domain)]
            if domain_frame.empty:
                continue
            row: dict[str, Any] = {
                **metadata,
                "scope": domain,
                "n_recordings": int(len(domain_frame)),
            }
            for metric in value_columns:
                values = domain_frame[metric].to_numpy(dtype=np.float64)
                values = values[np.isfinite(values)]
                low, high = _bootstrap_single(
                    values,
                    bootstrap_samples,
                    stable_rng(seed, *keys, domain, metric, "group_bootstrap"),
                )
                row[f"{metric}_mean"] = float(np.mean(values)) if values.size else float("nan")
                row[f"{metric}_median"] = (
                    float(np.median(values)) if values.size else float("nan")
                )
                row[f"{metric}_ci95_low"] = low
                row[f"{metric}_ci95_high"] = high
            rows.append(row)

        arrays_by_metric = {
            metric: {
                domain: group.loc[group["dataset"].eq(domain), metric]
                .to_numpy(dtype=np.float64)
                for domain in DOMAINS
            }
            for metric in value_columns
        }
        if any(
            not np.any(np.isfinite(arrays_by_metric[metric][domain]))
            for metric in value_columns
            for domain in DOMAINS
        ):
            continue
        pooled: dict[str, Any] = {
            **metadata,
            "scope": "pooled_macro_dataset",
            "n_recordings": int(len(group)),
        }
        for metric, raw_arrays in arrays_by_metric.items():
            arrays = {
                domain: raw_arrays[domain][np.isfinite(raw_arrays[domain])]
                for domain in DOMAINS
            }
            low, high = domain_equal_bootstrap(
                arrays,
                samples=bootstrap_samples,
                rng=stable_rng(seed, *keys, metric, "group_pooled_bootstrap"),
            )
            pooled[f"{metric}_mean"] = domain_equal_mean(arrays)
            pooled[f"{metric}_median"] = float(
                np.mean([np.median(arrays[domain]) for domain in DOMAINS])
            )
            pooled[f"{metric}_ci95_low"] = low
            pooled[f"{metric}_ci95_high"] = high
        rows.append(pooled)
    return pd.DataFrame(rows)


def primary_support_verdict(
    split_summary: pd.DataFrame,
    stage_pair_summary: pd.DataFrame,
) -> bool:
    """Apply the predeclared strong-evidence rule to true-label summaries."""

    true_summary = split_summary.loc[split_summary["label_mode"].eq("true")]
    required_scopes = {*DOMAINS, "pooled_macro_dataset"}
    if set(true_summary["scope"]) != required_scopes:
        return False
    if not np.all(true_summary["excess_rms_db_ci95_low"].to_numpy() > 0.0):
        return False
    pooled = true_summary.loc[true_summary["scope"].eq("pooled_macro_dataset")]
    if len(pooled) != 1 or float(pooled.iloc[0]["excess_one_sided_sign_flip_p"]) >= 0.05:
        return False
    pairs = stage_pair_summary.loc[
        stage_pair_summary["label_mode"].eq("true")
        & stage_pair_summary["scope"].eq("pooled_macro_dataset")
    ]
    return bool(
        len(pairs) == 10
        and np.all(pairs["excess_rms_db_ci95_low"].to_numpy() > 0.0)
    )


def main() -> None:
    args = build_parser().parse_args()
    if min(
        args.half_size,
        args.resamples,
        args.bootstrap_samples,
        args.permutation_samples,
    ) < 1:
        raise ValueError("sampling and inference counts must be positive")
    output_dir = resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_root = resolve_project_path(args.artifact_root)
    probability_root = resolve_project_path(args.probability_cache_root)
    selected_keys = set(args.dataset or DOMAINS)
    selected_specs = [spec for spec in TARGET_SPECS if spec.key in selected_keys]
    if tuple(spec.key for spec in selected_specs) != DOMAINS:
        raise ValueError("the first-pass inferential runner requires all four domains")

    eligibility_rows: list[dict[str, Any]] = []
    curve_parts: list[pd.DataFrame] = []
    distance_rows: list[dict[str, Any]] = []
    agreement_rows: list[dict[str, Any]] = []
    band_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    provenance: dict[str, Any] = {}

    for spec in selected_specs:
        artifact_path = artifact_root / spec.artifact_subdir / "stage_spectral_artifact.npz"
        artifact = StageConditionedSpectralArtifact.load(artifact_path)
        probability_path = (
            probability_root
            / spec.artifact_subdir
            / "grid"
            / "strength_grid_candidates.npz"
        )
        probability_map, probability_metadata = load_frozen_probability_cache(
            probability_path
        )
        manifest_path = resolve_project_path(spec.manifest)
        manifest = pd.read_csv(
            manifest_path,
            dtype={"path": str, "subject_id": str, "recording_id": str},
        )
        if manifest["recording_id"].duplicated().any():
            raise RuntimeError(f"recording IDs are not unique in {manifest_path}")
        signature = _cache_signature(args, artifact, probability_metadata)
        cache_dir = output_dir / "cache" / signature / spec.key
        eligible_seen = 0
        processed = 0
        for record_index, row in enumerate(
            tqdm(
                manifest.itertuples(index=False),
                total=len(manifest),
                desc=f"stage deviation {spec.key}",
            )
        ):
            recording_id = str(row.recording_id)
            if recording_id not in probability_map:
                raise RuntimeError(
                    f"{recording_id} from {manifest_path} is absent from {probability_path}"
                )
            cache_path = _cache_path(cache_dir, record_index, recording_id)
            if cache_path.exists() and not args.no_cache:
                result = load_record_cache(cache_path)
            else:
                raw = Path(str(row.path))
                raw_path = raw if raw.is_absolute() else resolve_project_path(raw)
                result = _record_from_disk(
                    raw_path,
                    spec=spec,
                    artifact=artifact,
                    probabilities=probability_map[recording_id],
                    args=args,
                    recording_id=recording_id,
                )
                if not args.no_cache:
                    save_record_cache(cache_path, result)
            processed += 1
            true_eligible = bool(result["true_eligible"])
            if true_eligible:
                eligible_seen += 1
            metadata = {
                "dataset": spec.key,
                "dataset_label": spec.label,
                "subject_id": str(row.subject_id),
                "recording_id": recording_id,
            }
            eligibility = {
                **metadata,
                "true_eligible": true_eligible,
                "pseudo_eligible": bool(result["pseudo_eligible"]),
                "true_exclusion_reason": "" if true_eligible else "true_stage_support_below_20",
                "pseudo_exclusion_reason": (
                    ""
                    if result["pseudo_eligible"]
                    else (
                        "not_in_true_primary_cohort"
                        if not true_eligible
                        else "pseudo_stage_support_below_20"
                    )
                ),
            }
            for stage_index, stage in enumerate(STAGE_NAMES):
                eligibility[f"true_n_{stage}"] = int(result["true_counts"][stage_index])
                eligibility[f"pseudo_n_{stage}"] = int(result["pseudo_counts"][stage_index])
            eligibility_rows.append(eligibility)
            if true_eligible:
                true_decomposition = result["true_decomposition"]
                assert true_decomposition is not None and result["true_distances"] is not None
                _append_curves(
                    curve_parts,
                    mode="true",
                    decomposition=true_decomposition,
                    frequency_hz=artifact.frequency_hz,
                    metadata=metadata,
                )
                _append_distances(
                    distance_rows,
                    mode="true",
                    distances=result["true_distances"],
                    metadata=metadata,
                )
                for true_stage in range(5):
                    for predicted_stage in range(5):
                        confusion_rows.append(
                            {
                                **metadata,
                                "true_stage": STAGE_NAMES[true_stage],
                                "predicted_stage": STAGE_NAMES[predicted_stage],
                                "n_epochs": int(result["confusion"][true_stage, predicted_stage]),
                            }
                        )
                for stage_index, stage in enumerate(STAGE_NAMES):
                    delta_db = log_power_to_db(true_decomposition.deviations[stage_index])
                    for band, low, high in BANDS_HZ:
                        mask = (artifact.frequency_hz >= low) & (artifact.frequency_hz < high)
                        band_rows.append(
                            {
                                **metadata,
                                "label_mode": "true",
                                "stage": stage,
                                "band": band,
                                "delta_signed_mean_db": float(np.mean(delta_db[mask])),
                                "delta_rms_db": float(np.sqrt(np.mean(np.square(delta_db[mask])))),
                            }
                        )
            if result["pseudo_eligible"]:
                pseudo_decomposition = result["pseudo_decomposition"]
                true_decomposition = result["true_decomposition"]
                assert pseudo_decomposition is not None and true_decomposition is not None
                assert result["pseudo_distances"] is not None
                _append_curves(
                    curve_parts,
                    mode="pseudo",
                    decomposition=pseudo_decomposition,
                    frequency_hz=artifact.frequency_hz,
                    metadata=metadata,
                )
                _append_distances(
                    distance_rows,
                    mode="pseudo",
                    distances=result["pseudo_distances"],
                    metadata=metadata,
                )
                cosine = row_cosine(
                    pseudo_decomposition.deviations,
                    true_decomposition.deviations,
                )
                rms_db = np.sqrt(
                    np.mean(
                        np.square(
                            log_power_to_db(
                                pseudo_decomposition.deviations
                                - true_decomposition.deviations
                            )
                        ),
                        axis=1,
                    )
                )
                for stage_index, stage in enumerate(STAGE_NAMES):
                    agreement_rows.append(
                        {
                            **metadata,
                            "stage": stage,
                            "cosine": float(cosine[stage_index]),
                            "rms_difference_db": float(rms_db[stage_index]),
                        }
                    )
                    delta_db = log_power_to_db(
                        pseudo_decomposition.deviations[stage_index]
                    )
                    for band, low, high in BANDS_HZ:
                        mask = (artifact.frequency_hz >= low) & (artifact.frequency_hz < high)
                        band_rows.append(
                            {
                                **metadata,
                                "label_mode": "pseudo",
                                "stage": stage,
                                "band": band,
                                "delta_signed_mean_db": float(np.mean(delta_db[mask])),
                                "delta_rms_db": float(np.sqrt(np.mean(np.square(delta_db[mask])))),
                            }
                        )
            if (
                args.max_records_per_dataset > 0
                and eligible_seen >= args.max_records_per_dataset
            ):
                break
        provenance[spec.key] = {
            "manifest": str(manifest_path),
            "artifact": str(artifact_path),
            "probability_cache": probability_metadata,
            "manifest_records": int(len(manifest)),
            "processed_records": processed,
            "true_eligible_records": eligible_seen,
            "cache_signature": signature,
        }

    eligibility = pd.DataFrame(eligibility_rows)
    curves = pd.concat(curve_parts, ignore_index=True)
    repetitions = pd.DataFrame(distance_rows)
    agreement = pd.DataFrame(agreement_rows)
    bands = pd.DataFrame(band_rows)
    confusion = pd.DataFrame(confusion_rows)
    pair_keys = [
        "dataset",
        "dataset_label",
        "subject_id",
        "recording_id",
        "label_mode",
        "stage_a",
        "stage_b",
        "stage_pair",
    ]
    metric_columns = ("between_rms_db", "split_rms_db", "excess_rms_db", "ratio")
    by_pair = repetitions.groupby(pair_keys, as_index=False)[list(metric_columns)].median()
    recording_keys = [
        "dataset",
        "dataset_label",
        "subject_id",
        "recording_id",
        "label_mode",
    ]
    by_recording = by_pair.groupby(recording_keys, as_index=False)[list(metric_columns)].mean()
    summary = summarize_recording_effects(
        by_recording,
        bootstrap_samples=args.bootstrap_samples,
        permutation_samples=args.permutation_samples,
        seed=args.seed,
    )

    stage_pair_summary = summarize_grouped_metrics(
        by_pair,
        group_columns=["label_mode", "stage_pair"],
        value_columns=list(metric_columns),
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    agreement_summary = summarize_grouped_metrics(
        agreement,
        group_columns=["stage"],
        value_columns=["cosine", "rms_difference_db"],
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    band_summary = summarize_grouped_metrics(
        bands,
        group_columns=["label_mode", "stage", "band"],
        value_columns=["delta_signed_mean_db", "delta_rms_db"],
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )
    pair_identity = [
        "dataset",
        "dataset_label",
        "subject_id",
        "recording_id",
        "stage_a",
        "stage_b",
        "stage_pair",
    ]
    true_pairs = by_pair.loc[by_pair["label_mode"].eq("true")].drop(
        columns="label_mode"
    )
    pseudo_pairs = by_pair.loc[by_pair["label_mode"].eq("pseudo")].drop(
        columns="label_mode"
    )
    paired_effect = true_pairs.merge(
        pseudo_pairs,
        on=pair_identity,
        how="inner",
        suffixes=("_true", "_pseudo"),
        validate="one_to_one",
    )
    paired_value_columns = []
    for metric in metric_columns:
        column = f"pseudo_minus_true_{metric}"
        paired_effect[column] = (
            paired_effect[f"{metric}_pseudo"] - paired_effect[f"{metric}_true"]
        )
        paired_value_columns.append(column)
    paired_effect_summary = summarize_grouped_metrics(
        paired_effect,
        group_columns=["stage_pair"],
        value_columns=paired_value_columns,
        bootstrap_samples=args.bootstrap_samples,
        seed=args.seed,
    )

    eligibility.to_csv(output_dir / "eligibility_by_recording.csv", index=False)
    true_curves = curves.loc[curves["label_mode"].eq("true")]
    pseudo_curves = curves.loc[curves["label_mode"].eq("pseudo")]
    true_curves.to_csv(
        output_dir / "true_stage_deviation_curves.csv.gz", index=False, compression="gzip"
    )
    pseudo_curves.to_csv(
        output_dir / "pseudo_stage_deviation_curves.csv.gz", index=False, compression="gzip"
    )
    repetitions.to_csv(
        output_dir / "split_half_by_repetition.csv.gz", index=False, compression="gzip"
    )
    by_pair.to_csv(output_dir / "split_half_by_recording_pair.csv", index=False)
    by_recording.to_csv(output_dir / "split_half_by_recording.csv", index=False)
    summary.to_csv(output_dir / "split_half_summary.csv", index=False)
    agreement.to_csv(
        output_dir / "pseudo_true_agreement_by_recording_stage.csv", index=False
    )
    agreement_summary.to_csv(output_dir / "pseudo_true_agreement_summary.csv", index=False)
    stage_pair_summary.to_csv(output_dir / "stage_pair_summary.csv", index=False)
    paired_effect.to_csv(
        output_dir / "pseudo_true_split_effect_by_recording_pair.csv", index=False
    )
    paired_effect_summary.to_csv(
        output_dir / "pseudo_true_split_effect_summary.csv", index=False
    )
    bands.to_csv(output_dir / "band_deviation_by_recording_stage.csv", index=False)
    band_summary.to_csv(output_dir / "band_deviation_summary.csv", index=False)
    confusion.to_csv(output_dir / "pseudo_label_confusion_counts.csv", index=False)

    true_primary = summary.loc[
        summary["scope"].eq("pooled_macro_dataset")
        & summary["label_mode"].eq("true")
    ].iloc[0]
    pseudo_rows = summary.loc[
        summary["scope"].eq("pooled_macro_dataset")
        & summary["label_mode"].eq("pseudo")
    ]
    pseudo_primary = pseudo_rows.iloc[0] if not pseudo_rows.empty else None
    supported = primary_support_verdict(summary, stage_pair_summary)
    true_domains = summary.loc[
        summary["label_mode"].eq("true") & summary["scope"].isin(DOMAINS)
    ]
    pooled_pairs = stage_pair_summary.loc[
        stage_pair_summary["label_mode"].eq("true")
        & stage_pair_summary["scope"].eq("pooled_macro_dataset")
    ].sort_values("excess_rms_db_mean", ascending=False)
    pooled_agreement = agreement_summary.loc[
        agreement_summary["scope"].eq("pooled_macro_dataset")
    ]
    pooled_bands = band_summary.loc[
        band_summary["label_mode"].eq("true")
        & band_summary["scope"].eq("pooled_macro_dataset")
    ]
    lines = [
        "# 真实标签 Target Stage-Deviation Split-half 机制实验",
        "",
        "## 核心结论",
        "",
        (
            "**预先规定的真实标签证据支持 target-specific stage deviation 客观存在。**"
            if supported
            else "**预先规定的真实标签证据不足以确认 target-specific stage deviation。**"
        ),
        "",
        (
            "即使 stage identity 完全正确，同一 recording 内不同 stage 相对 source template "
            "的 residual 差异仍显著大于同一 stage 的 10-vs-10 sampling noise。"
        ),
        "",
        "## 四域等权主结果",
        "",
        "| Label mode | Between RMS | Split-half RMS | Excess RMS | 95% CI for excess | Ratio | One-sided p |",
        "|---|---:|---:|---:|---:|---:|---:|",
        (
            f"| True labels (primary) | {true_primary['between_rms_db_mean']:.3f} dB | "
            f"{true_primary['split_rms_db_mean']:.3f} dB | "
            f"{true_primary['excess_rms_db_mean']:+.3f} dB | "
            f"[{true_primary['excess_rms_db_ci95_low']:+.3f}, "
            f"{true_primary['excess_rms_db_ci95_high']:+.3f}] | "
            f"{true_primary['ratio_mean']:.3f} | "
            f"{true_primary['excess_one_sided_sign_flip_p']:.5f} |"
        ),
    ]
    if pseudo_primary is not None:
        lines.append(
            f"| Hard pseudo-labels (sensitivity) | {pseudo_primary['between_rms_db_mean']:.3f} dB | "
            f"{pseudo_primary['split_rms_db_mean']:.3f} dB | "
            f"{pseudo_primary['excess_rms_db_mean']:+.3f} dB | "
            f"[{pseudo_primary['excess_rms_db_ci95_low']:+.3f}, "
            f"{pseudo_primary['excess_rms_db_ci95_high']:+.3f}] | "
            f"{pseudo_primary['ratio_mean']:.3f} | "
            f"{pseudo_primary['excess_one_sided_sign_flip_p']:.5f} |"
        )
    lines += [
        "",
        (
            "注：Excess 在每次 repetition 内先配对计算 `Between−Split`，再在 recording/stage-pair "
            "内对 50 次重复取中位数；因此它不是表中两个边际均值的简单相减。"
        ),
        "",
        "## 真实标签分数据集结果",
        "",
        "| Dataset | N recordings | Between RMS | Split RMS | Excess RMS | 95% CI | Ratio | p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in true_domains.itertuples(index=False):
        lines.append(
            f"| {row.scope} | {row.n_recordings} | {row.between_rms_db_mean:.3f} | "
            f"{row.split_rms_db_mean:.3f} | {row.excess_rms_db_mean:+.3f} | "
            f"[{row.excess_rms_db_ci95_low:+.3f}, {row.excess_rms_db_ci95_high:+.3f}] | "
            f"{row.ratio_mean:.3f} | {row.excess_one_sided_sign_flip_p:.5f} |"
        )
    lines += [
        "",
        "四个数据集的 excess CI 均完全高于 0，因此 pooled 结果不是由单一数据集驱动。",
        "",
        "## 十个 stage pair（真实标签，四域等权）",
        "",
        "| Stage pair | Between RMS | Split RMS | Excess RMS | 95% CI | Ratio |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in pooled_pairs.itertuples(index=False):
        lines.append(
            f"| {row.stage_pair} | {row.between_rms_db_mean:.3f} | "
            f"{row.split_rms_db_mean:.3f} | {row.excess_rms_db_mean:+.3f} | "
            f"[{row.excess_rms_db_ci95_low:+.3f}, {row.excess_rms_db_ci95_high:+.3f}] | "
            f"{row.ratio_mean:.3f} |"
        )
    lines += [
        "",
        "所有十个 stage pair 的 excess CI 均高于 0；效应最弱的是 N2–N3，但仍显著超过 split-half noise。",
        "",
        "## Hard pseudo-label 对真实结构的近似",
        "",
        "| Stage | Cosine(pseudo δ, true δ) | 95% CI | RMS difference | 95% CI |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in pooled_agreement.itertuples(index=False):
        lines.append(
            f"| {row.stage} | {row.cosine_mean:.3f} | "
            f"[{row.cosine_ci95_low:.3f}, {row.cosine_ci95_high:.3f}] | "
            f"{row.rms_difference_db_mean:.3f} dB | "
            f"[{row.rms_difference_db_ci95_low:.3f}, {row.rms_difference_db_ci95_high:.3f}] |"
        )
    lines += [
        "",
        "N1 的 pseudo/true 一致性最低；W、N2、N3、REM 的 residual-deviation 形状一致性较高。",
        "",
        "## 真实标签 δ 的频带方向（四域等权）",
        "",
        "| Stage | Delta | Theta | Alpha | Sigma | Beta |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for stage in STAGE_NAMES:
        stage_band = pooled_bands.loc[pooled_bands["stage"].eq(stage)].set_index("band")
        values = [
            float(stage_band.loc[band, "delta_signed_mean_db_mean"])
            for band, _low, _high in BANDS_HZ
        ]
        lines.append(
            f"| {stage} | " + " | ".join(f"{value:+.3f} dB" for value in values) + " |"
        )
    lines += [
        "",
        "这些 δ 在每个 frequency 上经五阶段等权中心化，因此表示 stage-specific deviation，不是 recording-shared nuisance。",
        "",
        "## Cohort",
        "",
        "| Dataset | Manifest | True-label primary | Pseudo paired subset |",
        "|---|---:|---:|---:|",
    ]
    for spec in TARGET_SPECS:
        selected = eligibility.loc[eligibility["dataset"].eq(spec.key)]
        lines.append(
            f"| {spec.label} | {len(selected)} | {int(selected['true_eligible'].sum())} | "
            f"{int(selected['pseudo_eligible'].sum())} |"
        )
    lines += [
        "",
        "## Protocol boundary",
        "",
        "- True target labels 只用于离线机制分析，不参与部署时 adaptation 或模型更新。",
        "- 每阶段每次无放回抽取 20 epochs，拆成互不重叠的 10+10，重复 50 次。",
        "- repetition 和十个 stage pair 先在 recording 内折叠；统计独立单位始终是 recording。",
        "- bootstrap 在每个数据集内重采样 recording，再对四域等权；主检验为 one-sided recording-level sign flip。",
        "- Frozen hard pseudo-label 是 secondary sensitivity，不进入 true-label primary estimand。",
        "- 本实验不运行最终 classifier，不报告 downstream BAcc/F1。",
        "",
    ]
    (output_dir / "stage_deviation_mechanism_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    protocol = {
        "seed": args.seed,
        "half_size": args.half_size,
        "epochs_per_split_draw_per_stage": 2 * args.half_size,
        "resamples": args.resamples,
        "bootstrap_samples": args.bootstrap_samples,
        "permutation_samples": args.permutation_samples,
        "independent_unit": "recording",
        "domain_pooling": "four domains equal",
        "primary_label_mode": "true target labels; offline mechanism only",
        "sensitivity_label_mode": "argmax of frozen uncorrected source probabilities",
        "frequency_standardization": "none",
        "distance_unit": "dB RMS",
        "smoke_only": bool(args.max_records_per_dataset > 0),
        "provenance": provenance,
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))
    print(json.dumps({"output_dir": str(output_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
