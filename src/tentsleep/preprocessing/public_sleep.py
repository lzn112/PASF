from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyedflib
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TARGET_FS = 100
DEFAULT_EPOCH_SECONDS = 30
DEFAULT_BANDPASS_LOW = 0.3
DEFAULT_BANDPASS_HIGH = 40.0
DEFAULT_NOTCH_HZ = 50.0
DEFAULT_NOTCH_Q = 30.0
DEFAULT_NORMALIZE_MODE = "none"
VALID_NORMALIZE_MODES = {"none", "per_epoch_zscore", "per_record_zscore"}
EPS = 1e-8

AASM_STAGE_MAP = {
    "W": 0,
    "WAKE": 0,
    "N1": 1,
    "N2": 2,
    "N3": 3,
    "N4": 3,
    "R": 4,
    "REM": 4,
    "U": -1,
}

ISRUC_DIGIT_STAGE_MAP = {
    "0": 0,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 3,
    "5": 4,
}

REF_ALIASES = {
    "A1": ("A1", "M1"),
    "A2": ("A2", "M2"),
    "M1": ("M1", "A1"),
    "M2": ("M2", "A2"),
}


@dataclass(frozen=True)
class ChannelTarget:
    standard_name: str
    signal_name: str
    ref_name: str


@dataclass
class RecordDescriptor:
    dataset: str
    subject_id: str
    recording_id: str
    source_path: Path
    label_paths: list[Path]
    container_path: Path
    subgroup: str | None = None


@dataclass
class LoadedLabels:
    labels: np.ndarray
    label_source: str
    epoch_seconds: int
    raw_distribution: dict[str, int]
    filtered_distribution: dict[str, int]
    dropped_epochs: int
    warnings: list[str]


@dataclass
class ResolvedChannel:
    target: ChannelTarget
    epochs: np.ndarray
    original_names: list[str]
    original_sampling_rate: float


CHANNEL_SET_SPECS: dict[str, dict[str, tuple[ChannelTarget, ...]]] = {
    "hmc": {
        "c4_like": (ChannelTarget("c4_like", "C4", "M1"),),
        "c3_like": (ChannelTarget("c3_like", "C3", "M2"),),
        "f4_like": (ChannelTarget("f4_like", "F4", "M1"),),
        "o2_like": (ChannelTarget("o2_like", "O2", "M1"),),
        "4ch_c3_c4_f4_o2": (
            ChannelTarget("c3_like", "C3", "M2"),
            ChannelTarget("c4_like", "C4", "M1"),
            ChannelTarget("f4_like", "F4", "M1"),
            ChannelTarget("o2_like", "O2", "M1"),
        ),
    },
    "isruc": {
        "c4_like": (ChannelTarget("c4_like", "C4", "A1"),),
        "c3_like": (ChannelTarget("c3_like", "C3", "A2"),),
        "f4_like": (ChannelTarget("f4_like", "F4", "A1"),),
        "o2_like": (ChannelTarget("o2_like", "O2", "A1"),),
        "4ch_c3_c4_f4_o2": (
            ChannelTarget("c3_like", "C3", "A2"),
            ChannelTarget("c4_like", "C4", "A1"),
            ChannelTarget("f4_like", "F4", "A1"),
            ChannelTarget("o2_like", "O2", "A1"),
        ),
    },
}


def normalize_channel_label(label: str) -> str:
    return "".join(char for char in str(label).upper() if char.isalnum())


def find_project_relative_path(path: Path) -> str:
    return path.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()


def counter_to_sorted_dict(counter: Counter | dict[str, int]) -> dict[str, int]:
    return {str(key): int(counter[key]) for key in sorted(counter)}


def labels_to_distribution(labels: np.ndarray) -> dict[str, int]:
    counter = Counter(int(value) for value in labels.tolist())
    return {str(key): int(counter[key]) for key in sorted(counter)}


def canonical_stage_label(value: str) -> int:
    cleaned = str(value).strip().upper().replace("SLEEP STAGE", "").replace(" ", "")
    return AASM_STAGE_MAP.get(cleaned, -1)


def resolve_resample_ratio(orig_fs: float, target_fs: int) -> tuple[int, int]:
    ratio = Fraction(target_fs / float(orig_fs)).limit_denominator(1000)
    return int(ratio.numerator), int(ratio.denominator)


def resample_signal(channel: np.ndarray, orig_fs: float, target_fs: int) -> np.ndarray:
    if int(round(orig_fs)) == int(target_fs) and abs(orig_fs - target_fs) < 1e-6:
        return channel.astype(np.float32, copy=False)
    up, down = resolve_resample_ratio(orig_fs, target_fs)
    resampled = signal.resample_poly(channel.astype(np.float32, copy=False), up=up, down=down)
    return np.asarray(resampled, dtype=np.float32)


def apply_bandpass(channel: np.ndarray, sample_rate: int, low_hz: float, high_hz: float) -> np.ndarray:
    if low_hz <= 0 or high_hz <= 0 or high_hz <= low_hz:
        return channel
    sos = signal.butter(4, [low_hz, high_hz], btype="bandpass", fs=sample_rate, output="sos")
    return np.asarray(signal.sosfiltfilt(sos, channel), dtype=np.float32)


def apply_notch(channel: np.ndarray, sample_rate: int, notch_hz: float, notch_q: float) -> np.ndarray:
    if notch_hz <= 0:
        return channel
    b, a = signal.iirnotch(w0=notch_hz, Q=notch_q, fs=sample_rate)
    return np.asarray(signal.filtfilt(b, a, channel), dtype=np.float32)


def normalize_epochs(epochs: np.ndarray, mode: str) -> np.ndarray:
    if mode not in VALID_NORMALIZE_MODES:
        raise ValueError(f"Unsupported normalize mode: {mode}")
    if mode == "none":
        return epochs.astype(np.float32, copy=False)
    if mode == "per_record_zscore":
        mean = float(epochs.mean())
        std = float(epochs.std())
        if std < EPS:
            std = 1.0
        return ((epochs - mean) / std).astype(np.float32)
    mean = epochs.mean(axis=(1, 2), keepdims=True)
    std = epochs.std(axis=(1, 2), keepdims=True)
    std = np.where(std < EPS, 1.0, std)
    return ((epochs - mean) / std).astype(np.float32)


def compute_x2(raw_epochs: np.ndarray, sample_rate: int) -> np.ndarray:
    target_frames = 29
    target_bins = 128
    spectrogram_data = np.zeros((raw_epochs.shape[0], target_frames, target_bins), dtype=np.float32)
    window_samples = 2 * sample_rate
    overlap_samples = 1 * sample_rate
    nfft = 2 ** int(math.ceil(math.log2(window_samples)))
    for idx, epoch in enumerate(raw_epochs):
        epoch_1d = epoch[0]
        _, _, sxx = signal.spectrogram(
            epoch_1d,
            fs=sample_rate,
            window="hamming",
            nperseg=window_samples,
            noverlap=overlap_samples,
            nfft=nfft,
            detrend=False,
            scaling="density",
            mode="magnitude",
        )
        sxx_log = 20.0 * np.log10(np.abs(sxx) + EPS)
        time_major = sxx_log.T.astype(np.float32)
        frames = min(target_frames, time_major.shape[0])
        bins = min(target_bins, time_major.shape[1])
        spectrogram_data[idx, :frames, :bins] = time_major[:frames, :bins]
    return spectrogram_data


def build_preprocessing_metadata(
    *,
    target_fs: int,
    epoch_seconds: int,
    bandpass_low: float,
    bandpass_high: float,
    notch_hz: float,
    notch_q: float,
    normalize_mode: str,
    generate_x2: bool,
) -> dict[str, Any]:
    return {
        "target_sampling_rate_hz": int(target_fs),
        "epoch_seconds": int(epoch_seconds),
        "bandpass_hz": [float(bandpass_low), float(bandpass_high)],
        "notch_hz": float(notch_hz),
        "notch_q": float(notch_q),
        "normalize_mode": normalize_mode,
        "generate_x2": bool(generate_x2),
    }


def load_edf_signals(path: Path) -> tuple[pyedflib.EdfReader, list[str], dict[str, list[int]], dict[int, float]]:
    reader = pyedflib.EdfReader(str(path))
    labels = [str(label).strip() for label in reader.getSignalLabels()]
    label_map: dict[str, list[int]] = {}
    sample_rates: dict[int, float] = {}
    for idx, label in enumerate(labels):
        normalized = normalize_channel_label(label)
        label_map.setdefault(normalized, []).append(idx)
        sample_rates[idx] = float(reader.getSampleFrequency(idx))
    return reader, labels, label_map, sample_rates


def candidate_ref_names(name: str) -> tuple[str, ...]:
    return REF_ALIASES.get(name.upper(), (name.upper(),))


def find_component_index(label_map: dict[str, list[int]], name: str) -> int | None:
    for alias in candidate_ref_names(name):
        for candidate in (alias, f"EEG {alias}"):
            normalized = normalize_channel_label(candidate)
            if normalized in label_map:
                return label_map[normalized][0]
    return None


def find_direct_channel(label_map: dict[str, list[int]], target: ChannelTarget) -> int | None:
    for ref_name in candidate_ref_names(target.ref_name):
        candidates = (
            f"{target.signal_name}-{ref_name}",
            f"{target.signal_name}/{ref_name}",
            f"{target.signal_name}_{ref_name}",
            f"EEG {target.signal_name}-{ref_name}",
            f"EEG {target.signal_name}/{ref_name}",
            f"EEG {target.signal_name}_{ref_name}",
        )
        for candidate in candidates:
            normalized = normalize_channel_label(candidate)
            if normalized in label_map:
                return label_map[normalized][0]
    return None


def resolve_target_signal(
    reader: pyedflib.EdfReader,
    raw_labels: list[str],
    label_map: dict[str, list[int]],
    sample_rates: dict[int, float],
    target: ChannelTarget,
) -> tuple[np.ndarray, float, list[str]]:
    direct_idx = find_direct_channel(label_map, target)
    if direct_idx is not None:
        signal_data = np.asarray(reader.readSignal(direct_idx), dtype=np.float32)
        return signal_data, sample_rates[direct_idx], [raw_labels[direct_idx]]

    signal_idx = find_component_index(label_map, target.signal_name)
    ref_idx = find_component_index(label_map, target.ref_name)
    if signal_idx is None or ref_idx is None:
        missing = []
        if signal_idx is None:
            missing.append(target.signal_name)
        if ref_idx is None:
            missing.append(target.ref_name)
        raise ValueError("Missing channels: " + ", ".join(missing))

    signal_fs = sample_rates[signal_idx]
    ref_fs = sample_rates[ref_idx]
    if abs(signal_fs - ref_fs) > 1e-6:
        raise ValueError(f"Sample rate mismatch for {target.standard_name}: {signal_fs} vs {ref_fs}")

    signal_data = np.asarray(reader.readSignal(signal_idx), dtype=np.float32)
    ref_data = np.asarray(reader.readSignal(ref_idx), dtype=np.float32)
    usable = min(signal_data.shape[0], ref_data.shape[0])
    combined = signal_data[:usable] - ref_data[:usable]
    return combined.astype(np.float32), signal_fs, [raw_labels[signal_idx], raw_labels[ref_idx]]


def parse_hmc_labels(path: Path) -> LoadedLabels:
    raw_stage_distribution = Counter()
    stage_rows: list[tuple[float, float, int]] = []
    lights_off: float | None = None
    lights_on: float | None = None
    with path.open("r", encoding="utf-8", errors="ignore", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            normalized = {str(key).strip().lower(): value for key, value in row.items()}
            annotation = str(normalized.get("annotation", "")).strip()
            onset_text = str(normalized.get("recording onset", "")).strip()
            duration_text = str(normalized.get("duration", "")).strip()
            try:
                onset = float(onset_text) if onset_text else 0.0
            except ValueError:
                onset = 0.0
            try:
                duration = float(duration_text) if duration_text else float(DEFAULT_EPOCH_SECONDS)
            except ValueError:
                duration = float(DEFAULT_EPOCH_SECONDS)

            lowered = annotation.lower()
            if lowered.startswith("lights off"):
                lights_off = onset
                continue
            if lowered.startswith("lights on"):
                lights_on = onset
                continue
            if not lowered.startswith("sleep stage"):
                continue

            stage_token = annotation.replace("Sleep stage", "", 1).strip()
            raw_stage_distribution[stage_token] += 1
            label = canonical_stage_label(stage_token)
            midpoint = onset + (duration / 2.0)
            if lights_off is not None and midpoint < lights_off:
                label = -1
            if lights_on is not None and midpoint >= lights_on:
                label = -1
            stage_rows.append((onset, duration, label))

    labels = np.asarray([label for _, _, label in stage_rows], dtype=np.int32)
    kept = labels[labels >= 0]
    return LoadedLabels(
        labels=labels,
        label_source="txt",
        epoch_seconds=DEFAULT_EPOCH_SECONDS,
        raw_distribution=counter_to_sorted_dict(raw_stage_distribution),
        filtered_distribution=labels_to_distribution(kept),
        dropped_epochs=int(labels.shape[0] - kept.shape[0]),
        warnings=[],
    )


def parse_isruc_txt_labels(path: Path) -> tuple[np.ndarray, Counter]:
    raw_values = [line.strip() for line in path.read_text(encoding="utf-8", errors="ignore").splitlines() if line.strip()]
    labels = [ISRUC_DIGIT_STAGE_MAP.get(value, -1) for value in raw_values]
    return np.asarray(labels, dtype=np.int32), Counter(raw_values)


def read_excel_flex(path: Path) -> pd.DataFrame:
    frame = pd.read_excel(path)
    if "Stage" in frame.columns:
        return frame
    raw = pd.read_excel(path, header=None)
    header_row = None
    for idx in range(min(len(raw), 5)):
        if any(str(value).strip() == "Stage" for value in raw.iloc[idx].tolist()):
            header_row = idx
            break
    if header_row is None:
        return frame
    header = [str(value).strip() for value in raw.iloc[header_row].tolist()]
    body = raw.iloc[header_row + 1 :].copy()
    body.columns = header
    return body


def parse_isruc_xlsx_labels(path: Path) -> tuple[np.ndarray, Counter]:
    frame = read_excel_flex(path)
    if "Stage" not in frame.columns:
        raise ValueError(f"Missing 'Stage' column in {path}")
    stage_values = [str(value).strip() for value in frame["Stage"].tolist() if str(value).strip() and str(value).strip().lower() != "nan"]
    labels = [canonical_stage_label(value) for value in stage_values]
    return np.asarray(labels, dtype=np.int32), Counter(stage_values)


def load_isruc_labels(label_paths: list[Path]) -> LoadedLabels:
    warnings: list[str] = []
    candidates = (
        ("xlsx_2", [path for path in label_paths if path.suffix.lower() == ".xlsx" and path.stem.endswith("_2")]),
        ("xlsx_1", [path for path in label_paths if path.suffix.lower() == ".xlsx" and path.stem.endswith("_1")]),
        ("txt_2", [path for path in label_paths if path.suffix.lower() == ".txt" and path.stem.endswith("_2")]),
        ("txt_1", [path for path in label_paths if path.suffix.lower() == ".txt" and path.stem.endswith("_1")]),
    )
    for label_source, paths in candidates:
        for path in sorted(paths):
            try:
                if path.suffix.lower() == ".xlsx":
                    labels, raw_distribution = parse_isruc_xlsx_labels(path)
                else:
                    labels, raw_distribution = parse_isruc_txt_labels(path)
                kept = labels[labels >= 0]
                return LoadedLabels(
                    labels=labels,
                    label_source=label_source,
                    epoch_seconds=DEFAULT_EPOCH_SECONDS,
                    raw_distribution=counter_to_sorted_dict(raw_distribution),
                    filtered_distribution=labels_to_distribution(kept),
                    dropped_epochs=int(labels.shape[0] - kept.shape[0]),
                    warnings=warnings,
                )
            except Exception as exc:
                warnings.append(f"{path.name}: {exc}")
    raise ValueError("No usable label file found.")


def discover_hmc_records(root: Path) -> list[RecordDescriptor]:
    recordings_root = root / "recordings" if (root / "recordings").exists() else root
    descriptors: list[RecordDescriptor] = []
    for edf_path in sorted(recordings_root.glob("*.edf")):
        if edf_path.stem.endswith("_sleepscoring"):
            continue
        label_path = edf_path.with_name(f"{edf_path.stem}_sleepscoring.txt")
        descriptors.append(
            RecordDescriptor(
                dataset="hmc",
                subject_id=edf_path.stem,
                recording_id=edf_path.stem,
                source_path=edf_path,
                label_paths=[label_path] if label_path.exists() else [],
                container_path=edf_path,
            )
        )
    return descriptors


def iter_isruc_records(root: Path):
    for archive_path in sorted(root.rglob("*.rar")):
        subgroup = archive_path.parent.name
        temp_dir = Path(tempfile.mkdtemp(prefix="tent_isruc_stream_"))
        try:
            proc = subprocess.run(
                ["tar", "-xf", str(archive_path), "-C", str(temp_dir)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                yield None, {
                    "archive": str(archive_path),
                    "reason": (proc.stderr or proc.stdout or "tar extraction failed").strip(),
                }
                continue
            for rec_path in sorted(temp_dir.rglob("*.rec")):
                stem = rec_path.stem
                label_paths = sorted(rec_path.parent.glob(f"{stem}_*.txt")) + sorted(rec_path.parent.glob(f"{stem}_*.xlsx"))
                yield RecordDescriptor(
                    dataset="isruc",
                    subject_id=f"{subgroup}_{stem}",
                    recording_id=f"{subgroup}_{stem}",
                    source_path=rec_path,
                    label_paths=label_paths,
                    container_path=archive_path,
                    subgroup=subgroup,
                ), None
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


def inspect_record_channels(record: RecordDescriptor) -> dict[str, Any]:
    reader = pyedflib.EdfReader(str(record.source_path))
    try:
        labels = [str(label).strip() for label in reader.getSignalLabels()]
        sample_rates = {str(label).strip(): float(reader.getSampleFrequency(idx)) for idx, label in enumerate(labels)}
        return {
            "available_channels": labels,
            "available_channel_count": len(labels),
            "sampling_rates": sample_rates,
            "duration_sec": float(reader.getFileDuration()),
        }
    finally:
        reader.close()


def load_labels_for_record(record: RecordDescriptor) -> LoadedLabels:
    if record.dataset == "hmc":
        if not record.label_paths:
            raise FileNotFoundError(f"Missing HMC label file for {record.recording_id}")
        return parse_hmc_labels(record.label_paths[0])
    return load_isruc_labels(record.label_paths)


def inspect_public_dataset(dataset: str, root: Path) -> dict[str, Any]:
    dataset = dataset.lower()
    root = Path(root).resolve()
    if dataset == "hmc":
        descriptors = discover_hmc_records(root)
        failures: list[dict[str, str]] = []
        iterator = ((descriptor, None) for descriptor in descriptors)
    elif dataset == "isruc":
        descriptors = []
        failures = []
        iterator = iter_isruc_records(root)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    channel_counter: Counter[str] = Counter()
    sampling_rate_counter: Counter[str] = Counter()
    label_counter: Counter[str] = Counter()
    warnings: list[str] = []
    records: list[dict[str, Any]] = []
    missing_label_records: list[str] = []

    for record, failure in iterator:
        if failure is not None:
            failures.append(failure)
            continue
        descriptors.append(record)
        try:
            channel_summary = inspect_record_channels(record)
        except Exception as exc:
            warnings.append(f"{record.recording_id}: channel inspection failed: {exc}")
            records.append(
                {
                    "subject_id": record.subject_id,
                    "recording_id": record.recording_id,
                    "container_path": str(record.container_path),
                    "source_path": str(record.source_path),
                    "subgroup": record.subgroup,
                    "channel_summary_error": str(exc),
                }
            )
            continue
        for channel_name in channel_summary["available_channels"]:
            channel_counter[channel_name] += 1
        for sampling_rate in channel_summary["sampling_rates"].values():
            sampling_rate_counter[str(sampling_rate)] += 1
        try:
            labels = load_labels_for_record(record)
            label_counter.update(labels.raw_distribution)
            warnings.extend(labels.warnings)
            label_summary = {
                "label_source": labels.label_source,
                "n_labels": int(labels.labels.shape[0]),
                "raw_distribution": labels.raw_distribution,
                "filtered_distribution": labels.filtered_distribution,
                "dropped_epochs": int(labels.dropped_epochs),
            }
        except Exception as exc:
            missing_label_records.append(record.recording_id)
            label_summary = {"error": str(exc)}
        records.append(
            {
                "subject_id": record.subject_id,
                "recording_id": record.recording_id,
                "container_path": str(record.container_path),
                "source_path": str(record.source_path),
                "subgroup": record.subgroup,
                **channel_summary,
                "label_summary": label_summary,
            }
        )

    return {
        "dataset": dataset,
        "root": str(root),
        "n_subjects_found": len({record.subject_id for record in descriptors}),
        "n_records_found": len(descriptors),
        "available_channels": counter_to_sorted_dict(channel_counter),
        "sampling_rates": counter_to_sorted_dict(sampling_rate_counter),
        "label_distribution": counter_to_sorted_dict(label_counter),
        "missing_label_records": missing_label_records,
        "failed_archives": failures,
        "warnings": warnings,
        "records": records,
    }


def unique_targets_for_channel_sets(dataset: str, channel_sets: Iterable[str]) -> list[ChannelTarget]:
    seen: dict[str, ChannelTarget] = {}
    for channel_set in channel_sets:
        for target in CHANNEL_SET_SPECS[dataset][channel_set]:
            seen.setdefault(target.standard_name, target)
    return list(seen.values())


def preprocess_target_epochs(
    reader: pyedflib.EdfReader,
    raw_labels: list[str],
    label_map: dict[str, list[int]],
    sample_rates: dict[int, float],
    target: ChannelTarget,
    *,
    target_fs: int,
    epoch_seconds: int,
    bandpass_low: float,
    bandpass_high: float,
    notch_hz: float,
    notch_q: float,
) -> ResolvedChannel:
    channel_data, original_sampling_rate, original_names = resolve_target_signal(reader, raw_labels, label_map, sample_rates, target)
    processed = resample_signal(channel_data, original_sampling_rate, target_fs)
    processed = apply_bandpass(processed, target_fs, bandpass_low, bandpass_high)
    processed = apply_notch(processed, target_fs, notch_hz, notch_q)
    epoch_samples = int(target_fs * epoch_seconds)
    usable_epochs = processed.shape[0] // epoch_samples
    epochs = processed[: usable_epochs * epoch_samples].reshape(usable_epochs, epoch_samples).astype(np.float32)
    return ResolvedChannel(
        target=target,
        epochs=epochs,
        original_names=original_names,
        original_sampling_rate=float(original_sampling_rate),
    )


def make_npz_payload(
    x: np.ndarray,
    y: np.ndarray,
    *,
    metadata: dict[str, Any],
    target_fs: int,
    channel_names: list[str],
    generate_x2: bool,
) -> dict[str, Any]:
    raw_fs_value = metadata["original_sampling_rate"]
    if isinstance(raw_fs_value, dict):
        raw_fs = 0.0
    else:
        raw_fs = float(raw_fs_value)
    payload: dict[str, Any] = {
        "x": x.astype(np.float32),
        "y": y.astype(np.int32),
        "fs": np.array(target_fs, dtype=np.int32),
        "raw_fs": np.array(raw_fs, dtype=np.float32),
        "ch_label": np.asarray(channel_names),
        "dataset": np.array(metadata["dataset"]),
        "subject_id": np.array(metadata["subject_id"]),
        "metadata_json": np.array(json.dumps(metadata, ensure_ascii=False)),
    }
    if generate_x2 and x.shape[1] == 1:
        payload["x2"] = compute_x2(x, sample_rate=target_fs).astype(np.float32)
    return payload


def convert_public_dataset(
    *,
    dataset: str,
    root: Path,
    output_root: Path,
    channel_sets: Iterable[str],
    target_fs: int = DEFAULT_TARGET_FS,
    epoch_seconds: int = DEFAULT_EPOCH_SECONDS,
    bandpass_low: float = DEFAULT_BANDPASS_LOW,
    bandpass_high: float = DEFAULT_BANDPASS_HIGH,
    notch_hz: float = DEFAULT_NOTCH_HZ,
    notch_q: float = DEFAULT_NOTCH_Q,
    normalize_mode: str = DEFAULT_NORMALIZE_MODE,
    generate_x2: bool = False,
    overwrite: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    dataset = dataset.lower()
    root = Path(root).resolve()
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    requested_channel_sets = list(channel_sets)
    invalid = [name for name in requested_channel_sets if name not in CHANNEL_SET_SPECS.get(dataset, {})]
    if invalid:
        raise ValueError(f"Unsupported channel sets for {dataset}: {invalid}")
    if normalize_mode not in VALID_NORMALIZE_MODES:
        raise ValueError(f"Unsupported normalize mode: {normalize_mode}")

    if dataset == "hmc":
        descriptors = discover_hmc_records(root)
        extraction_failures: list[dict[str, str]] = []
        iterator = ((descriptor, None) for descriptor in descriptors)
    elif dataset == "isruc":
        descriptors = []
        extraction_failures = []
        iterator = iter_isruc_records(root)
    else:
        raise ValueError(f"Unsupported dataset: {dataset}")

    exported_label_counter: Counter[int] = Counter()
    per_subject_epoch_count: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    per_channel_file_count: dict[str, int] = defaultdict(int)
    failed_records: list[dict[str, Any]] = list(extraction_failures)
    skipped_channel_sets: list[dict[str, str]] = []
    warnings: list[str] = []
    n_npz_exported = 0

    for descriptor, failure in iterator:
        if failure is not None:
            extraction_failures.append(failure)
            continue
        descriptors.append(descriptor)
        try:
            loaded_labels = load_labels_for_record(descriptor)
        except Exception as exc:
            failed_records.append(
                {
                    "recording_id": descriptor.recording_id,
                    "source_path": str(descriptor.source_path),
                    "reason": f"label_load_failed: {exc}",
                }
            )
            continue

        try:
            reader, raw_channel_labels, label_map, sample_rates = load_edf_signals(descriptor.source_path)
        except Exception as exc:
            failed_records.append(
                {
                    "recording_id": descriptor.recording_id,
                    "source_path": str(descriptor.source_path),
                    "reason": f"signal_load_failed: {exc}",
                }
            )
            continue

        try:
            resolved_targets: dict[str, ResolvedChannel] = {}
            for target in unique_targets_for_channel_sets(dataset, requested_channel_sets):
                try:
                    resolved_targets[target.standard_name] = preprocess_target_epochs(
                        reader,
                        raw_channel_labels,
                        label_map,
                        sample_rates,
                        target,
                        target_fs=target_fs,
                        epoch_seconds=epoch_seconds,
                        bandpass_low=bandpass_low,
                        bandpass_high=bandpass_high,
                        notch_hz=notch_hz,
                        notch_q=notch_q,
                    )
                except Exception as exc:
                    skipped_channel_sets.append(
                        {
                            "recording_id": descriptor.recording_id,
                            "channel_target": target.standard_name,
                            "reason": str(exc),
                        }
                    )

            for channel_set in requested_channel_sets:
                targets = CHANNEL_SET_SPECS[dataset][channel_set]
                if any(target.standard_name not in resolved_targets for target in targets):
                    skipped_channel_sets.append(
                        {
                            "recording_id": descriptor.recording_id,
                            "channel_set": channel_set,
                            "reason": "missing required channels",
                        }
                    )
                    continue

                channel_epochs = [resolved_targets[target.standard_name].epochs for target in targets]
                usable_epochs = min(int(loaded_labels.labels.shape[0]), *(epochs.shape[0] for epochs in channel_epochs))
                if usable_epochs <= 0:
                    skipped_channel_sets.append(
                        {
                            "recording_id": descriptor.recording_id,
                            "channel_set": channel_set,
                            "reason": "no overlapping epochs after alignment",
                        }
                    )
                    continue

                x = np.stack([epochs[:usable_epochs] for epochs in channel_epochs], axis=1).astype(np.float32)
                y = loaded_labels.labels[:usable_epochs].astype(np.int32)
                valid_mask = y >= 0
                x = x[valid_mask]
                y = y[valid_mask]
                if x.shape[0] == 0:
                    skipped_channel_sets.append(
                        {
                            "recording_id": descriptor.recording_id,
                            "channel_set": channel_set,
                            "reason": "all epochs filtered after invalid label removal",
                        }
                    )
                    continue

                x = normalize_epochs(x, normalize_mode)
                metadata = {
                    "dataset": dataset,
                    "subject_id": descriptor.subject_id,
                    "recording_id": descriptor.recording_id,
                    "source_path": str(descriptor.source_path),
                    "source_container_path": str(descriptor.container_path),
                    "subgroup": descriptor.subgroup,
                    "original_sampling_rate": (
                        {
                            target.standard_name: resolved_targets[target.standard_name].original_sampling_rate
                            for target in targets
                        }
                        if len(targets) > 1
                        else resolved_targets[targets[0].standard_name].original_sampling_rate
                    ),
                    "target_sampling_rate": int(target_fs),
                    "epoch_sec": int(epoch_seconds),
                    "channel_original_names": [
                        name for target in targets for name in resolved_targets[target.standard_name].original_names
                    ],
                    "channel_standard_names": [target.standard_name for target in targets],
                    "n_epochs": int(x.shape[0]),
                    "label_distribution": labels_to_distribution(y),
                    "raw_label_distribution": loaded_labels.raw_distribution,
                    "preprocessing": build_preprocessing_metadata(
                        target_fs=target_fs,
                        epoch_seconds=epoch_seconds,
                        bandpass_low=bandpass_low,
                        bandpass_high=bandpass_high,
                        notch_hz=notch_hz,
                        notch_q=notch_q,
                        normalize_mode=normalize_mode,
                        generate_x2=generate_x2,
                    ),
                    "label_source": loaded_labels.label_source,
                    "split": None,
                }

                output_path = output_root / channel_set / f"{descriptor.recording_id}.npz"
                output_path.parent.mkdir(parents=True, exist_ok=True)
                if output_path.exists() and not overwrite:
                    skipped_channel_sets.append(
                        {
                            "recording_id": descriptor.recording_id,
                            "channel_set": channel_set,
                            "reason": "output exists and overwrite is disabled",
                        }
                    )
                    continue

                if not dry_run:
                    np.savez_compressed(
                        output_path,
                        **make_npz_payload(
                            x,
                            y,
                            metadata=metadata,
                            target_fs=target_fs,
                            channel_names=metadata["channel_standard_names"],
                            generate_x2=generate_x2,
                        ),
                    )

                n_npz_exported += 1
                per_channel_file_count[channel_set] += 1
                per_subject_epoch_count[channel_set][descriptor.subject_id] += int(x.shape[0])
                exported_label_counter.update(int(value) for value in y.tolist())
                warnings.extend(loaded_labels.warnings)
        finally:
            try:
                reader.close()
            except Exception:
                pass

    all_exported_labels = np.asarray(list(exported_label_counter.elements()), dtype=np.int32)
    summary = {
        "dataset": dataset,
        "root": str(root),
        "output_root": str(output_root),
        "dry_run": bool(dry_run),
        "n_subjects_found": len({descriptor.subject_id for descriptor in descriptors}),
        "n_records_found": len(descriptors),
        "n_npz_exported": int(n_npz_exported),
        "channel_sets_exported": requested_channel_sets,
        "failed_records": failed_records,
        "skipped_channel_sets": skipped_channel_sets,
        "label_distribution": labels_to_distribution(all_exported_labels) if all_exported_labels.size else {},
        "per_subject_epoch_count": {key: dict(value) for key, value in per_subject_epoch_count.items()},
        "per_channel_file_count": dict(per_channel_file_count),
        "warnings": warnings,
    }
    summary_path = output_root / "conversion_summary.json"
    if not dry_run:
        with summary_path.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def build_subject_split(subject_ids: list[str], seed: int) -> dict[str, list[str]]:
    unique_subjects = sorted(set(subject_ids))
    rng = np.random.default_rng(seed)
    shuffled = list(unique_subjects)
    rng.shuffle(shuffled)
    n_subjects = len(shuffled)
    n_val = int(math.floor(n_subjects * 0.15))
    n_test = int(math.floor(n_subjects * 0.15))
    n_train = n_subjects - n_val - n_test
    return {
        "train": sorted(shuffled[:n_train]),
        "val": sorted(shuffled[n_train : n_train + n_val]),
        "test": sorted(shuffled[n_train + n_val :]),
    }


def build_train_test_split(
    subject_ids: list[str],
    *,
    seed: int,
    test_ratio: float = 0.2,
) -> dict[str, list[str]]:
    unique_subjects = sorted(set(subject_ids))
    if not unique_subjects:
        return {"train": [], "test": []}
    if not 0.0 < float(test_ratio) < 1.0:
        raise ValueError(f"test_ratio must be in (0, 1), got {test_ratio}")

    rng = np.random.default_rng(seed)
    shuffled = list(unique_subjects)
    rng.shuffle(shuffled)
    n_subjects = len(shuffled)
    n_test = max(1, int(round(n_subjects * float(test_ratio))))
    n_test = min(n_subjects - 1, n_test) if n_subjects > 1 else n_test
    n_train = n_subjects - n_test
    return {
        "train": sorted(shuffled[:n_train]),
        "test": sorted(shuffled[n_train:]),
    }


def build_subject_folds(
    subject_ids: list[str],
    *,
    seed: int,
    n_folds: int = 5,
) -> list[dict[str, list[str]]]:
    unique_subjects = sorted(set(subject_ids))
    if not unique_subjects:
        return []
    if int(n_folds) < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")
    if len(unique_subjects) < int(n_folds):
        raise ValueError(
            f"Need at least {n_folds} subjects for {n_folds}-fold CV, got {len(unique_subjects)}."
        )

    rng = np.random.default_rng(seed)
    shuffled = list(unique_subjects)
    rng.shuffle(shuffled)
    fold_bins = np.array_split(np.asarray(shuffled, dtype=object), int(n_folds))
    folds: list[dict[str, list[str]]] = []
    for fold_idx in range(int(n_folds)):
        val_subjects = sorted(str(item) for item in fold_bins[fold_idx].tolist())
        train_subjects = sorted(
            str(item)
            for bin_idx, fold_bin in enumerate(fold_bins)
            if bin_idx != fold_idx
            for item in fold_bin.tolist()
        )
        folds.append(
            {
                "fold": fold_idx + 1,
                "train": train_subjects,
                "val": val_subjects,
            }
        )
    return folds


def load_npz_metadata(npz_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    with load_npz_archive(npz_path, allow_pickle=True) as payload:
        metadata = json.loads(str(payload["metadata_json"])) if "metadata_json" in payload else {}
        x = payload["x"]
        y = payload["y"]
        fs = int(payload["fs"]) if "fs" in payload else DEFAULT_TARGET_FS
    metadata.setdefault("n_epochs", int(x.shape[0]))
    metadata.setdefault("label_distribution", labels_to_distribution(y))
    metadata.setdefault("target_sampling_rate", int(fs))
    return metadata, {"x_shape": tuple(x.shape), "y_shape": tuple(y.shape)}


def manifest_row_for_npz(npz_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata, shape_info = load_npz_metadata(npz_path)
    channel_set = npz_path.parent.name
    row = {
        "path": find_project_relative_path(npz_path),
        "subject_id": metadata.get("subject_id", npz_path.stem),
        "recording_id": metadata.get("recording_id", npz_path.stem),
        "dataset": metadata.get("dataset", npz_path.parents[1].name),
        "domain": metadata.get("dataset", npz_path.parents[1].name),
        "channel_set": channel_set,
        "n_epochs": int(metadata.get("n_epochs", 0)),
        "sampling_rate": int(metadata.get("target_sampling_rate", DEFAULT_TARGET_FS)),
        "epoch_sec": int(metadata.get("epoch_sec", DEFAULT_EPOCH_SECONDS)),
    }
    return row, metadata


def load_npz_archive(path: Path, *, allow_pickle: bool, retries: int = 3, delay_sec: float = 0.2):
    last_error = None
    for attempt in range(retries):
        try:
            return np.load(path, allow_pickle=allow_pickle)
        except Exception as exc:  # pragma: no cover - defensive IO retry
            last_error = exc
            if attempt + 1 >= retries:
                raise
            time.sleep(delay_sec)
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to load NPZ archive: {path}")


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["path", "subject_id", "recording_id", "dataset", "domain", "channel_set", "n_epochs", "sampling_rate", "epoch_sec"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def build_public_manifests(
    *,
    dataset: str,
    npz_root: Path,
    manifest_dir: Path,
    seed: int = 42,
    test_ratio: float = 0.2,
    n_folds: int = 5,
) -> dict[str, Any]:
    dataset = dataset.lower()
    npz_root = Path(npz_root).resolve()
    manifest_dir = Path(manifest_dir).resolve()
    channel_dirs = sorted(path for path in npz_root.iterdir() if path.is_dir())
    rows_by_channel_set: dict[str, list[dict[str, Any]]] = {}
    subjects: set[str] = set()
    label_counter: Counter[str] = Counter()
    per_subject_epoch_count: dict[str, int] = defaultdict(int)
    warnings: list[str] = []

    for channel_dir in channel_dirs:
        rows: list[dict[str, Any]] = []
        for npz_path in sorted(channel_dir.glob("*.npz")):
            try:
                row, metadata = manifest_row_for_npz(npz_path)
                rows.append(row)
                subjects.add(str(row["subject_id"]))
                per_subject_epoch_count[str(row["subject_id"])] += int(row["n_epochs"])
                for label, count in metadata.get("label_distribution", {}).items():
                    label_counter[str(label)] += int(count)
            except Exception as exc:
                warnings.append(f"{npz_path}: {exc}")
        rows_by_channel_set[channel_dir.name] = rows

    split = build_train_test_split(sorted(subjects), seed=seed, test_ratio=test_ratio)
    folds = build_subject_folds(split["train"], seed=seed, n_folds=n_folds)

    split_dir = manifest_dir / "splits"
    split_dir.mkdir(parents=True, exist_ok=True)
    split_path = split_dir / f"{dataset}_train_test_split_seed{seed}.json"
    with split_path.open("w", encoding="utf-8") as handle:
        json.dump(split, handle, ensure_ascii=False, indent=2)
    fold_path = split_dir / f"{dataset}_{n_folds}fold_train_split_seed{seed}.json"
    with fold_path.open("w", encoding="utf-8") as handle:
        json.dump(folds, handle, ensure_ascii=False, indent=2)

    split_summary: dict[str, dict[str, Any]] = {}
    for channel_set, rows in rows_by_channel_set.items():
        write_manifest(manifest_dir / f"{dataset}_{channel_set}_all.csv", rows)
        legacy_val_path = manifest_dir / f"{dataset}_{channel_set}_val.csv"
        if legacy_val_path.exists():
            legacy_val_path.unlink()
        split_summary[channel_set] = {
            "train": 0,
            "test": 0,
            "folds": {},
        }
        for split_name, split_subjects in split.items():
            subset_rows = [row for row in rows if str(row["subject_id"]) in split_subjects]
            write_manifest(manifest_dir / f"{dataset}_{channel_set}_{split_name}.csv", subset_rows)
            split_summary[channel_set][split_name] = len(subset_rows)
        for fold_spec in folds:
            fold_idx = int(fold_spec["fold"])
            fold_train_rows = [row for row in rows if str(row["subject_id"]) in fold_spec["train"]]
            fold_val_rows = [row for row in rows if str(row["subject_id"]) in fold_spec["val"]]
            write_manifest(manifest_dir / f"{dataset}_{channel_set}_fold{fold_idx}_train.csv", fold_train_rows)
            write_manifest(manifest_dir / f"{dataset}_{channel_set}_fold{fold_idx}_val.csv", fold_val_rows)
            split_summary[channel_set]["folds"][f"fold{fold_idx}"] = {
                "train": len(fold_train_rows),
                "val": len(fold_val_rows),
            }

    summary = {
        "dataset": dataset,
        "npz_root": str(npz_root),
        "manifest_dir": str(manifest_dir),
        "split_strategy": {
            "train_test_ratio": [1.0 - float(test_ratio), float(test_ratio)],
            "n_folds_within_train": int(n_folds),
            "subject_level": True,
        },
        "n_subjects_found": len(subjects),
        "n_records_found": int(sum(len(rows) for rows in rows_by_channel_set.values())),
        "n_npz_exported": int(sum(len(rows) for rows in rows_by_channel_set.values())),
        "channel_sets_exported": sorted(rows_by_channel_set),
        "failed_records": [],
        "skipped_channel_sets": [],
        "label_distribution": counter_to_sorted_dict(label_counter),
        "per_subject_epoch_count": dict(per_subject_epoch_count),
        "per_channel_file_count": {channel_set: len(rows) for channel_set, rows in rows_by_channel_set.items()},
        "split_summary": split_summary,
        "train_test_split_json": str(split_path),
        "train_cv_split_json": str(fold_path),
        "warnings": warnings,
    }
    summary_path = manifest_dir / f"{dataset}_manifest_summary.json"
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    return summary


def check_manifest_integrity(
    manifest_path: Path,
    *,
    batch_size: int = 4,
    input_channels: int = 1,
    input_samples: int = 3000,
    n_periods: int = 1,
    sequence_stride: int | None = None,
) -> dict[str, Any]:
    from torch.utils.data import DataLoader

    from tentsleep.data import SleepEpochDataset, SleepSequenceDataset

    manifest_path = Path(manifest_path).resolve()
    frame = pd.read_csv(manifest_path)
    errors: list[str] = []
    warnings: list[str] = []
    label_counter: Counter[int] = Counter()
    sample_shapes: list[list[int]] = []
    nan_record_count = 0
    all_zero_record_count = 0

    for row in frame.itertuples(index=False):
        raw_path = Path(getattr(row, "path"))
        if raw_path.is_absolute():
            npz_path = raw_path
        else:
            candidates = [
                (manifest_path.parent / raw_path).resolve(),
                (PROJECT_ROOT / raw_path).resolve(),
            ]
            npz_path = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
        try:
            with load_npz_archive(npz_path, allow_pickle=False) as payload:
                x = payload["x"]
                y = payload["y"]
                sample_shapes.append(list(x.shape))
                if x.ndim != 3:
                    errors.append(f"{npz_path}: x.ndim={x.ndim}")
                if y.ndim != 1:
                    errors.append(f"{npz_path}: y.ndim={y.ndim}")
                if x.shape[0] != y.shape[0]:
                    errors.append(f"{npz_path}: x/y mismatch {x.shape[0]} vs {y.shape[0]}")
                unique = np.unique(y)
                if np.any((unique < 0) | (unique > 4)):
                    errors.append(f"{npz_path}: labels outside 0..4 -> {unique.tolist()}")
                if np.isnan(x).any():
                    nan_record_count += 1
                    errors.append(f"{npz_path}: contains NaN")
                if np.allclose(x, 0.0):
                    all_zero_record_count += 1
                    warnings.append(f"{npz_path}: all-zero signal")
                label_counter.update(int(value) for value in y.tolist())
        except Exception as exc:
            errors.append(f"{npz_path}: {exc}")

    if int(n_periods) > 1:
        dataset = SleepSequenceDataset(
            manifest_path=manifest_path,
            input_channels=input_channels,
            input_samples=input_samples,
            n_periods=n_periods,
            sequence_stride=sequence_stride,
        )
    else:
        dataset = SleepEpochDataset(
            manifest_path=manifest_path,
            input_channels=input_channels,
            input_samples=input_samples,
        )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    batch = next(iter(loader))
    all_labels = np.asarray(list(label_counter.elements()), dtype=np.int32)
    return {
        "manifest_path": str(manifest_path),
        "n_rows": int(len(frame)),
        "n_dataset_epochs": int(len(dataset)),
        "sample_npz_shapes": sample_shapes[:10],
        "label_distribution": labels_to_distribution(all_labels) if all_labels.size else {},
        "batch_shape": list(batch["x"].shape),
        "batch_label_shape": list(batch["y"].shape),
        "nan_record_count": int(nan_record_count),
        "all_zero_record_count": int(all_zero_record_count),
        "errors": errors,
        "warnings": warnings,
    }
