from __future__ import annotations

"""Matched oracle-state diagnostic; never a deployable target-label-free method.

Only the weights passed to the existing shared-energy estimator change. The
five-state oracle is undefined when any true stage is absent: those recordings
remain in the reliability analysis but are excluded from BOTH oracle arms.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT / "src", ROOT / "scripts"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from materialize_pasf_shared_energy_curves import (
    _load_source_predictions, _record_key, _validate_candidate_alignment,
)
from run_pasf_shared_energy_strength_downstream import estimate_shared_energy_curve
from run_stage_conditioned_spectral_pilot import (
    clear_record_cache, normalized_record_signal, predict_record_probabilities,
)
from tentsleep.mechanism_analysis import smooth_projection_matrix
from tentsleep.stage_conditioned_spectral import (
    StageConditionedSpectralArtifact, apply_log_psd_correction, compute_log_psd,
)
from tentsleep.tta_pipeline import build_checkpoint_dataset, restore_lodo_model

ROOTS = {
    "usleep": ROOT / "runs/pasf_shared_energy_multiseed",
    "cnn_transformer": ROOT / "runs/cnn_transformer_pasf_shared_energy_multiseed",
}
TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
STAGES = ("W", "N1", "N2", "N3", "REM")
VERSION = "oracle_state_v1"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(".tmp.json")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def oracle_weights(labels: np.ndarray, n_states: int = 5) -> np.ndarray | None:
    labels = np.asarray(labels)
    if labels.ndim != 1 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Oracle labels must be a one-dimensional integer array")
    if labels.size == 0 or np.any((labels < 0) | (labels >= n_states)):
        raise ValueError("Oracle labels out of range or empty")
    if np.any(np.bincount(labels, minlength=n_states) == 0):
        return None
    return np.eye(n_states, dtype=np.float64)[labels]


def f1_values(labels: np.ndarray, predictions: np.ndarray) -> dict:
    return {
        "f1": float(f1_score(labels, predictions, average="macro", zero_division=0)),
        "f1_fixed5": float(f1_score(labels, predictions, labels=range(5),
                                    average="macro", zero_division=0)),
    }


def run_job(args, backbone: str, seed: int, target: str) -> None:
    started = time.time()
    reference = ROOTS[backbone] / f"seed{seed}" / target
    output = args.output_root / backbone / f"seed{seed}" / target
    output.mkdir(parents=True, exist_ok=True)
    meta = json.loads((reference / "metrics_overall.json").read_text(encoding="utf-8"))
    if meta["method"] != "pasf_shared_energy_adaptive_strength_v1" or meta["source_prior"]:
        raise ValueError("Expected the locked shared-energy PASF without source prior")
    paths = {name: Path(meta[name]) for name in ("checkpoint", "artifact", "target_manifest")}
    paths.update(source=reference / "source_only_predictions.csv",
                 predicted=reference / "corrected_predictions.csv",
                 diagnostics=reference / "recording_diagnostics.csv",
                 curves=reference / "nuisance_curves.csv")
    protocol = {
        "version": VERSION, "backbone": backbone, "seed": seed, "target": target,
        "reference": str(reference), "input_sha256": {k: digest(p) for k, p in paths.items()},
        "max_correction_db": meta["max_correction_db"], "ridge": meta["ridge"],
        "smoothness": meta["smoothness"], "welch_nperseg": 512,
        "batch_size": args.batch_size, "device": args.device,
        "max_records": args.max_records,
        "oracle_target_labels_used": True, "predicted_target_labels_used": False,
        "missing_state_policy": "exclude from both paired oracle arms; no imputation",
        "oracle_adaptive": "replace soft probabilities with true one-hot; recompute curve and gamma",
        "oracle_fixed_gamma": "oracle curve with original predicted gamma",
    }
    fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol["fingerprint"] = fingerprint
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        previous = json.loads(protocol_path.read_text())
        if previous["fingerprint"] != fingerprint:
            raise ValueError(f"Refusing to mix incompatible runs in {output}")
    atomic_json(protocol_path, protocol)
    if (output / "complete.json").exists():
        print(f"SKIP {backbone}/seed{seed}/{target}", flush=True)
        return
    torch.manual_seed(seed)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    model, checkpoint = restore_lodo_model(paths["checkpoint"], device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    dataset = build_checkpoint_dataset(checkpoint, paths["target_manifest"], split="test")
    artifact = StageConditionedSpectralArtifact.load(paths["artifact"])
    cache = _load_source_predictions(paths["source"])
    keys = [_record_key(record) for record in dataset.records]
    _validate_candidate_alignment(dataset_keys=keys, cache_subject_ids=cache["subject_ids"],
        cache_recording_ids=cache["recording_ids"], offsets=cache["record_offsets"],
        probabilities=cache["probabilities"], labels=cache["labels"])
    columns = ["subject_id", "recording_id", "epoch_idx", "y_true"]
    raw = pd.read_csv(paths["source"])
    predicted = pd.read_csv(paths["predicted"])
    if raw.duplicated(columns[:3]).any() or not raw[columns].equals(predicted[columns]):
        raise ValueError("Raw/predicted epoch keys or labels do not match exactly")
    diagnostics = pd.read_csv(paths["diagnostics"])
    for col in ("subject_id", "recording_id"):
        diagnostics[col] = diagnostics[col].astype(str)
    diagnostics = diagnostics.set_index(["subject_id", "recording_id"], verify_integrity=True)
    curves = pd.read_csv(paths["curves"])
    for col in ("subject_id", "recording_id"):
        curves[col] = curves[col].astype(str)
    curve_groups = dict(tuple(curves.groupby(["subject_id", "recording_id"], sort=False)))
    projection = smooth_projection_matrix(artifact.smooth_basis,
        ridge=meta["ridge"], smoothness=meta["smoothness"])
    data = checkpoint["data"]
    sr = float(data.get("sampling_rate", 100))
    periods = int(data.get("n_periods", 1))
    stride = int(data.get("test_sequence_stride") or data.get("sequence_stride") or periods)
    predict_kw = dict(n_periods=periods, sequence_stride=stride,
                      batch_size=args.batch_size, num_classes=5)
    record_dir = output / "records"
    record_dir.mkdir(exist_ok=True)
    rows = []
    replay_done = False
    total = min(args.max_records or len(keys), len(keys))
    for i in range(total):
        record_path = record_dir / f"{i:04d}.json"
        if record_path.exists():
            row = json.loads(record_path.read_text())
            if row["fingerprint"] != fingerprint:
                raise ValueError("Stale recording cache")
            rows.append(row)
            replay_done |= "replay_max_probability_error" in row
            continue
        key = keys[i]
        start, stop = cache["record_offsets"][i:i + 2]
        labels = cache["labels"][start:stop]
        probs = cache["probabilities"][start:stop]
        pred_probs = predicted.iloc[start:stop][[f"prob_{s}" for s in STAGES]].to_numpy()
        if not np.array_equal(pred_probs.argmax(1), predicted.iloc[start:stop].y_pred):
            raise ValueError("Predicted CSV argmax mismatch")
        weights = oracle_weights(labels)
        counts = np.bincount(labels, minlength=5)
        row = dict(fingerprint=fingerprint, backbone=backbone, seed=seed, target=target,
                   subject_id=key[0], recording_id=key[1], n_epochs=len(labels),
                   oracle_eligible=weights is not None, min_true_state_epochs=int(counts.min()),
                   gamma_predicted=float(diagnostics.loc[key, "selected_strength"]))
        row.update({f"n_{s}": int(counts[j]) for j, s in enumerate(STAGES)})
        for method, prediction in (("source", probs.argmax(1)), ("predicted", pred_probs.argmax(1))):
            row.update({f"{metric}_{method}": value for metric, value in f1_values(labels, prediction).items()})
        row["state_accuracy"] = float(np.mean(probs.argmax(1) == labels))
        if weights is not None:
            signal, signal_labels = normalized_record_signal(dataset, i, load_labels=True)
            if not np.array_equal(signal_labels, labels):
                raise ValueError(f"NPZ and exported labels differ at {key}")
            _, spectra = compute_log_psd(signal, sampling_rate=sr, nperseg=512,
                                        frequency_hz=artifact.frequency_hz)
            est_args = dict(max_correction_db=meta["max_correction_db"])
            pred_est = estimate_shared_energy_curve(spectra, probs, artifact.stage_log_psd,
                                                     projection, **est_args)
            archived_curve = curve_groups[key].sort_values("frequency_hz")
            np.testing.assert_allclose(archived_curve.frequency_hz, artifact.frequency_hz, atol=1e-8)
            np.testing.assert_allclose(pred_est["curve"] * 10 / np.log(10),
                archived_curve.nuisance_log_power_db, atol=2e-6, rtol=2e-6)
            np.testing.assert_allclose(pred_est["strength"], row["gamma_predicted"], atol=2e-7, rtol=2e-7)
            oracle_est = estimate_shared_energy_curve(spectra, weights, artifact.stage_log_psd,
                                                       projection, **est_args)
            row["gamma_oracle"] = float(oracle_est["strength"])
            row["curve_predicted_oracle_rmse_db"] = float(np.sqrt(np.mean(
                (pred_est["curve"] - oracle_est["curve"]) ** 2)) * 10 / np.log(10))
            outputs = {}
            views = {"oracle": (oracle_est, row["gamma_oracle"]),
                     "oracle_fixed_gamma": (oracle_est, row["gamma_predicted"])}
            if not replay_done:
                views["predicted_replay"] = (pred_est, row["gamma_predicted"])
            for method, (estimate, gamma) in views.items():
                corrected = apply_log_psd_correction(signal, sampling_rate=sr,
                    frequency_hz=artifact.frequency_hz, nuisance_log_power=estimate["curve"], strength=gamma)
                values = predict_record_probabilities(model, corrected, device, **predict_kw)
                if method == "predicted_replay":
                    row["replay_max_probability_error"] = float(np.max(np.abs(values - pred_probs)))
                    row["replay_prediction_disagreements"] = int(np.sum(values.argmax(1) != pred_probs.argmax(1)))
                    if row["replay_prediction_disagreements"]:
                        raise ValueError("Frozen predicted replay changes labels; investigate before comparison")
                    replay_done = True
                else:
                    outputs[f"probabilities_{method}"] = values.astype(np.float32)
                    row.update({f"{metric}_{method}": value for metric, value in f1_values(labels, values.argmax(1)).items()})
            np.savez_compressed(record_dir / f"{i:04d}.npz", labels=labels,
                frequency_hz=artifact.frequency_hz, predicted_curve=pred_est["curve"],
                oracle_curve=oracle_est["curve"], **outputs)
            clear_record_cache(dataset, i)
        atomic_json(record_path, row)
        rows.append(row)
        if (i + 1) % 20 == 0 or i == total - 1:
            print(f"{backbone}/seed{seed}/{target}: {i+1}/{total}, {time.time()-started:.1f}s", flush=True)
    pd.DataFrame(rows).to_csv(output / "recording_metrics.csv", index=False)
    atomic_json(output / "complete.json", {"fingerprint": fingerprint, "records": total,
        "eligible": sum(r["oracle_eligible"] for r in rows), "seconds": time.time()-started})
    print(f"DONE {backbone}/seed{seed}/{target}: eligible={sum(r['oracle_eligible'] for r in rows)}/{total}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs/pasf_oracle_state_20260830")
    parser.add_argument("--backbones", nargs="+", choices=tuple(ROOTS), default=list(ROOTS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--targets", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-records", type=int, default=0, help="Smoke only; use a separate output directory")
    args = parser.parse_args()
    for backbone in args.backbones:
        for seed in args.seeds:
            for target in args.targets:
                run_job(args, backbone, seed, target)


if __name__ == "__main__":
    main()
