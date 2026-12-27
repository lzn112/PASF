from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import mne
import numpy as np
from scipy.signal import spectrogram
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
STAGE_MAP = {
    "Sleep stage W": 0,
    "Sleep stage 1": 1,
    "Sleep stage 2": 2,
    "Sleep stage 3": 3,
    "Sleep stage 4": 3,
    "Sleep stage R": 4,
    "Sleep stage ?": 5,
    "Movement time": 5,
}
UNKNOWN = 5
EPOCH_SECONDS = 30


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert one SleepEDF EEG channel into Tent-ready NPZ records.")
    parser.add_argument("--edf-dir", type=Path, default=Path(r"data/raw/sleepedf"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--channel-label", default="EEG Pz-Oz")
    parser.add_argument("--channel-standard-name", default="pz_oz")
    parser.add_argument("--target-fs", type=int, default=100)
    parser.add_argument("--max-records", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def pair_files(edf_dir: Path) -> list[tuple[Path, Path]]:
    psg = sorted(edf_dir.glob("*PSG.edf"))
    hyp = sorted(edf_dir.glob("*Hypnogram.edf"))
    if len(psg) != len(hyp):
        raise ValueError(f"PSG/Hypnogram count mismatch: {len(psg)} != {len(hyp)}")
    pairs = list(zip(psg, hyp))
    for signal_path, annotation_path in pairs:
        if signal_path.name[:6] != annotation_path.name[:6]:
            raise ValueError(f"SleepEDF pair mismatch: {signal_path.name} vs {annotation_path.name}")
    return pairs


def compute_legacy_x2(x: np.ndarray, fs: int) -> np.ndarray:
    nfft = 2 ** int(np.ceil(np.log2(2 * fs)))
    result = np.zeros((x.shape[0], 29, nfft // 2), dtype=np.float32)
    for index, epoch in enumerate(x):
        _, _, sxx = spectrogram(
            epoch,
            fs,
            window="hamming",
            nperseg=2 * fs,
            noverlap=fs,
            nfft=nfft,
        )
        result[index] = (20.0 * np.log10(np.abs(sxx[:, :128]) + 1e-8)).T.squeeze().astype(np.float32)
    return result


def convert_one(
    signal_path: Path,
    annotation_path: Path,
    output_path: Path,
    *,
    channel_label: str,
    channel_standard_name: str,
    target_fs: int,
) -> dict[str, Any]:
    raw = mne.io.read_raw_edf(signal_path, preload=True, stim_channel=None, verbose="ERROR")
    if channel_label not in raw.ch_names:
        raise ValueError(f"Missing {channel_label!r}; available channels: {raw.ch_names}")
    raw.resample(target_fs, npad="auto", verbose="ERROR")
    raw.filter(l_freq=0.3, h_freq=40.0, picks=[channel_label], verbose="ERROR")
    sampling_rate = int(round(float(raw.info["sfreq"])))
    signal = raw.to_data_frame(picks=[channel_label], scalings=100.0)[channel_label].to_numpy(dtype=np.float32)

    annotations = mne.read_annotations(annotation_path)
    remove_indices: list[np.ndarray] = []
    label_indices: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    raw_counter: Counter[str] = Counter()
    for onset, duration, description in zip(
        annotations.onset, annotations.duration, annotations.description
    ):
        description = str(description)
        if description not in STAGE_MAP:
            raise ValueError(f"Unsupported SleepEDF annotation: {description!r}")
        label = STAGE_MAP[description]
        raw_counter[description] += 1
        duration_samples = int(round(float(duration) * sampling_rate))
        indices = int(round(float(onset) * sampling_rate)) + np.arange(duration_samples, dtype=np.int64)
        if label == UNKNOWN:
            remove_indices.append(indices)
            continue
        duration_epochs = float(duration) / EPOCH_SECONDS
        if not math.isclose(duration_epochs, round(duration_epochs), abs_tol=1e-8):
            raise ValueError(f"Annotation duration is not a multiple of 30 s: {duration}")
        labels.append(np.full(int(round(duration_epochs)), label, dtype=np.int32))
        label_indices.append(indices)

    y = np.hstack(labels)
    selected = np.arange(signal.shape[0], dtype=np.int64)
    if remove_indices:
        selected = np.setdiff1d(selected, np.hstack(remove_indices))
    all_label_indices = np.hstack(label_indices)
    selected = np.intersect1d(selected, all_label_indices)
    if all_label_indices.size > selected.size:
        extra = np.setdiff1d(all_label_indices, selected)
        if extra.size and np.all(extra > selected[-1]):
            trim = int(math.ceil(extra.size / (EPOCH_SECONDS * sampling_rate)))
            if trim:
                y = y[:-trim]

    selected_signal = signal[selected, None]
    epoch_samples = EPOCH_SECONDS * sampling_rate
    if selected_signal.shape[0] % epoch_samples:
        raise ValueError("Selected signal cannot be split into complete 30-s epochs")
    x = np.asarray(np.split(selected_signal, selected_signal.shape[0] // epoch_samples), dtype=np.float32)
    x = x.transpose(0, 2, 1)
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"Signal/label epoch mismatch: {x.shape[0]} != {y.shape[0]}")

    nonwake = np.flatnonzero(y != 0)
    if nonwake.size == 0:
        raise ValueError("Recording has no scored sleep epochs")
    start = max(0, int(nonwake[0]) - 60)
    end = min(y.shape[0] - 1, int(nonwake[-1]) + 60)
    x = x[start : end + 1]
    y = y[start : end + 1]
    x2 = compute_legacy_x2(x, sampling_rate)

    recording_id = signal_path.name.replace("-PSG.edf", "")
    metadata = {
        "dataset": "sleepedf",
        "subject_id": recording_id,
        "recording_id": recording_id,
        "source_edf": str(signal_path),
        "source_hypnogram": str(annotation_path),
        "target_sampling_rate": sampling_rate,
        "epoch_sec": EPOCH_SECONDS,
        "channel_original_names": [channel_label],
        "channel_standard_names": [channel_standard_name],
        "n_epochs": int(y.shape[0]),
        "label_distribution": {str(k): int(v) for k, v in sorted(Counter(y.tolist()).items())},
        "raw_annotation_distribution": dict(sorted(raw_counter.items())),
        "preprocessing": {
            "resample_hz": sampling_rate,
            "bandpass_hz": [0.3, 40.0],
            "wake_margin_minutes": 30,
            "legacy_sleepedf_compatible": True,
        },
    }
    np.savez_compressed(
        output_path,
        x=x.astype(np.float32, copy=False),
        x2=x2,
        y=y.astype(np.int32, copy=False),
        fs=np.asarray(sampling_rate),
        raw_fs=np.asarray(sampling_rate),
        ch_label=np.asarray([channel_standard_name]),
        dataset=np.asarray("sleepedf"),
        subject_id=np.asarray(recording_id),
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    return {"recording_id": recording_id, "n_epochs": int(y.shape[0]), "label_distribution": metadata["label_distribution"]}


def main() -> int:
    args = build_parser().parse_args()
    edf_dir = args.edf_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    pairs = pair_files(edf_dir)
    if args.max_records > 0:
        pairs = pairs[: args.max_records]
    rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    for signal_path, annotation_path in tqdm(pairs, desc=f"convert {args.channel_standard_name}", unit="file"):
        output_path = output_dir / signal_path.name.replace("-PSG.edf", ".npz")
        if output_path.exists() and not args.overwrite:
            continue
        try:
            rows.append(
                convert_one(
                    signal_path,
                    annotation_path,
                    output_path,
                    channel_label=args.channel_label,
                    channel_standard_name=args.channel_standard_name,
                    target_fs=args.target_fs,
                )
            )
        except Exception as exc:
            failures.append({"recording_id": signal_path.stem, "reason": str(exc)})
    summary = {
        "edf_dir": str(edf_dir),
        "output_dir": str(output_dir),
        "channel_label": args.channel_label,
        "channel_standard_name": args.channel_standard_name,
        "records_requested": len(pairs),
        "records_written": len(rows),
        "failures": failures,
    }
    (output_dir / "conversion_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
