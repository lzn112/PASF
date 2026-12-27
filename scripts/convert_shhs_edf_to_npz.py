from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pyedflib
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


STAGE_MAP = {
    "wake": 0,
    "stage 1 sleep": 1,
    "stage 2 sleep": 2,
    "stage 3 sleep": 3,
    "stage 4 sleep": 3,
    "rem sleep": 4,
    "movement time": -1,
    "unscored": -1,
    "unknown": -1,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert SHHS EDF + NSRR XML files into Tent-ready single-channel NPZ files.")
    parser.add_argument(
        "--edf-dir",
        type=Path,
        default=Path(r"data/raw/shhs"),
        help="Directory containing SHHS .edf files and matching -nsrr.xml annotations.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "shhs_ahi_lt5_c4_like",
        help="Directory to write converted NPZ files.",
    )
    parser.add_argument(
        "--channel-label",
        default="EEG(sec)",
        help="EDF channel label to extract. Default uses the SHHS C4-like channel.",
    )
    parser.add_argument("--target-fs", type=int, default=100, help="Target sampling rate in Hz.")
    parser.add_argument("--epoch-seconds", type=int, default=30, help="Epoch length in seconds.")
    parser.add_argument("--bandpass-low", type=float, default=0.3, help="Bandpass low cutoff in Hz.")
    parser.add_argument("--bandpass-high", type=float, default=40.0, help="Bandpass high cutoff in Hz.")
    parser.add_argument("--notch-hz", type=float, default=50.0, help="Notch filter center frequency in Hz.")
    parser.add_argument("--notch-q", type=float, default=30.0, help="Notch filter Q factor.")
    parser.add_argument(
        "--dataset-name",
        default="shhs_ahi_lt5",
        help="Dataset name written into metadata. Default matches this project's SHHS subset naming.",
    )
    parser.add_argument(
        "--channel-standard-name",
        default="c4_like",
        help="Channel tag written into metadata and NPZ channel labels.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing NPZ files.")
    return parser


def normalize_channel_label(value: str) -> str:
    return "".join(char for char in str(value).upper() if char.isalnum())


def parse_stage_labels(xml_path: Path, *, epoch_seconds: int) -> tuple[np.ndarray, dict[str, int]]:
    root = ET.parse(xml_path).getroot()
    scored_events = root.find("ScoredEvents")
    if scored_events is None:
        raise ValueError(f"Missing <ScoredEvents> in {xml_path}")

    labels: dict[int, int] = {}
    raw_counter: Counter[str] = Counter()
    max_epoch = 0
    for event in scored_events.findall("ScoredEvent"):
        event_type = (event.findtext("EventType") or "").strip()
        if event_type != "Stages|Stages":
            continue
        concept_text = (event.findtext("EventConcept") or "").strip()
        concept_name = concept_text.split("|", 1)[0].strip().lower()
        raw_counter[concept_name] += 1
        mapped = STAGE_MAP.get(concept_name)
        if mapped is None:
            raise ValueError(f"Unsupported SHHS stage concept {concept_text!r} in {xml_path}")
        start = float(event.findtext("Start") or 0.0)
        duration = float(event.findtext("Duration") or 0.0)
        epoch_start = int(round(start / epoch_seconds))
        epoch_count = int(round(duration / epoch_seconds))
        if epoch_count <= 0:
            continue
        for epoch_idx in range(epoch_start, epoch_start + epoch_count):
            labels[epoch_idx] = mapped
        max_epoch = max(max_epoch, epoch_start + epoch_count)

    if max_epoch <= 0:
        raise ValueError(f"No stage events found in {xml_path}")

    y = np.full(max_epoch, fill_value=-1, dtype=np.int32)
    for epoch_idx, label in labels.items():
        if 0 <= epoch_idx < max_epoch:
            y[epoch_idx] = int(label)
    return y, {key: int(value) for key, value in sorted(raw_counter.items())}


def resolve_channel_index(reader: pyedflib.EdfReader, channel_label: str) -> int:
    labels = [str(label).strip() for label in reader.getSignalLabels()]
    normalized_target = normalize_channel_label(channel_label)
    alias_map = {
        normalize_channel_label("EEG(sec)"): {
            normalize_channel_label("EEG(sec)"),
            normalize_channel_label("EEG2"),
            normalize_channel_label("EEG 2"),
            normalize_channel_label("EEG(SEC)"),
            normalize_channel_label("EEG sec"),
        }
    }
    accepted = alias_map.get(normalized_target, {normalized_target})
    for idx, label in enumerate(labels):
        if normalize_channel_label(label) in accepted:
            return idx
    raise ValueError(f"Channel {channel_label!r} not found. Available: {labels}")


def convert_one_record(
    *,
    edf_path: Path,
    xml_path: Path,
    output_path: Path,
    channel_label: str,
    channel_standard_name: str,
    dataset_name: str,
    target_fs: int,
    epoch_seconds: int,
    bandpass_low: float,
    bandpass_high: float,
    notch_hz: float,
    notch_q: float,
) -> dict[str, Any]:
    from tentsleep.preprocessing.public_sleep import (
        apply_bandpass,
        apply_notch,
        build_preprocessing_metadata,
        compute_x2,
        labels_to_distribution,
        make_npz_payload,
        normalize_epochs,
        resample_signal,
    )

    subject_id = edf_path.stem
    reader = pyedflib.EdfReader(str(edf_path))
    try:
        channel_idx = resolve_channel_index(reader, channel_label)
        signal = np.asarray(reader.readSignal(channel_idx), dtype=np.float32)
        raw_fs = float(reader.getSampleFrequency(channel_idx))
    finally:
        reader.close()

    y_full, raw_label_distribution = parse_stage_labels(xml_path, epoch_seconds=epoch_seconds)
    processed = resample_signal(signal, raw_fs, target_fs)
    processed = apply_bandpass(processed, target_fs, bandpass_low, bandpass_high)
    processed = apply_notch(processed, target_fs, notch_hz, notch_q)

    epoch_samples = int(target_fs * epoch_seconds)
    usable_signal_epochs = processed.shape[0] // epoch_samples
    usable_epochs = min(int(y_full.shape[0]), int(usable_signal_epochs))
    if usable_epochs <= 0:
        raise ValueError("No overlapping epochs between signal and labels.")

    x = processed[: usable_epochs * epoch_samples].reshape(usable_epochs, epoch_samples)
    y = y_full[:usable_epochs].astype(np.int32, copy=False)
    valid_mask = y >= 0
    x = x[valid_mask]
    y = y[valid_mask]
    if x.shape[0] == 0:
        raise ValueError("All epochs became invalid after label filtering.")

    x = x[:, None, :].astype(np.float32, copy=False)
    x = normalize_epochs(x, "none")
    metadata = {
        "dataset": dataset_name,
        "subject_id": subject_id,
        "recording_id": subject_id,
        "source_edf": str(edf_path),
        "source_annotation_xml": str(xml_path),
        "original_sampling_rate": float(raw_fs),
        "target_sampling_rate": int(target_fs),
        "epoch_sec": int(epoch_seconds),
        "channel_original_names": [channel_label],
        "channel_standard_names": [channel_standard_name],
        "n_epochs": int(x.shape[0]),
        "label_distribution": labels_to_distribution(y),
        "raw_label_distribution": raw_label_distribution,
        "preprocessing": build_preprocessing_metadata(
            target_fs=target_fs,
            epoch_seconds=epoch_seconds,
            bandpass_low=bandpass_low,
            bandpass_high=bandpass_high,
            notch_hz=notch_hz,
            notch_q=notch_q,
            normalize_mode="none",
            generate_x2=True,
        ),
        "label_source": "nsrr_xml",
        "channel_mapping_note": (
            "SHHS EEG(sec) is used as the project's C4-like channel."
            if normalize_channel_label(channel_label) == normalize_channel_label("EEG(sec)")
            else f"SHHS raw channel {channel_label} is used as the alternative EEG target channel."
        ),
        "subset_assumption": "The provided EDF directory is treated as this project's SHHS target subset.",
    }
    payload = make_npz_payload(
        x,
        y,
        metadata=metadata,
        target_fs=target_fs,
        channel_names=[channel_standard_name],
        generate_x2=True,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **payload)
    return {
        "subject_id": subject_id,
        "output_path": str(output_path),
        "n_epochs": int(x.shape[0]),
        "label_distribution": metadata["label_distribution"],
        "x_shape": list(x.shape),
    }


def main() -> int:
    args = build_parser().parse_args()
    edf_dir = args.edf_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    edf_paths = sorted(edf_dir.glob("*.edf"))
    if not edf_paths:
        raise FileNotFoundError(f"No .edf files found in {edf_dir}")

    summary_rows: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    skipped: list[str] = []
    label_counter: Counter[int] = Counter()

    for edf_path in tqdm(edf_paths, desc="convert shhs", unit="file"):
        xml_path = edf_dir / f"{edf_path.stem}-nsrr.xml"
        output_path = output_dir / f"{edf_path.stem}.npz"
        if not xml_path.exists():
            failures.append({"recording_id": edf_path.stem, "reason": f"missing annotation xml: {xml_path.name}"})
            continue
        if output_path.exists() and not args.overwrite:
            skipped.append(edf_path.stem)
            continue
        try:
            row = convert_one_record(
                edf_path=edf_path,
                xml_path=xml_path,
                output_path=output_path,
                channel_label=args.channel_label,
                channel_standard_name=args.channel_standard_name,
                dataset_name=args.dataset_name,
                target_fs=args.target_fs,
                epoch_seconds=args.epoch_seconds,
                bandpass_low=args.bandpass_low,
                bandpass_high=args.bandpass_high,
                notch_hz=args.notch_hz,
                notch_q=args.notch_q,
            )
            summary_rows.append(row)
            for key, value in row["label_distribution"].items():
                label_counter[int(key)] += int(value)
        except Exception as exc:
            failures.append({"recording_id": edf_path.stem, "reason": str(exc)})

    summary = {
        "edf_dir": str(edf_dir),
        "output_dir": str(output_dir),
        "dataset_name": args.dataset_name,
        "channel_label": args.channel_label,
        "channel_standard_name": args.channel_standard_name,
        "target_fs": int(args.target_fs),
        "epoch_seconds": int(args.epoch_seconds),
        "n_edf_found": len(edf_paths),
        "n_npz_written": len(summary_rows),
        "n_skipped_existing": len(skipped),
        "skipped_existing": skipped,
        "failures": failures,
        "label_distribution": {str(key): int(value) for key, value in sorted(label_counter.items())},
        "records": summary_rows[:10],
    }
    summary_path = output_dir / "conversion_summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
