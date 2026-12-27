from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Convert HMC or ISRUC public sleep data into Tent-ready NPZ files.")
    parser.add_argument("--dataset", choices=["hmc", "isruc"], required=True, help="Dataset name.")
    parser.add_argument("--root", type=Path, required=True, help="Raw dataset root.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed",
        help="Base output directory. Converted files are written under output-root/dataset/.",
    )
    parser.add_argument(
        "--channel-set",
        nargs="+",
        default=["c4_like"],
        choices=["c4_like", "c3_like", "f4_like", "o2_like", "4ch_c3_c4_f4_o2"],
        help="One or more channel-set variants to export.",
    )
    parser.add_argument("--target-fs", type=int, default=100, help="Target sampling rate.")
    parser.add_argument("--epoch-seconds", type=int, default=30, help="Epoch length in seconds.")
    parser.add_argument("--bandpass-low", type=float, default=0.3, help="Bandpass low cutoff in Hz.")
    parser.add_argument("--bandpass-high", type=float, default=40.0, help="Bandpass high cutoff in Hz.")
    parser.add_argument("--notch-hz", type=float, default=50.0, help="Notch filter center frequency in Hz.")
    parser.add_argument("--notch-q", type=float, default=30.0, help="Notch filter Q factor.")
    parser.add_argument(
        "--normalize-mode",
        choices=["none", "per_epoch_zscore", "per_record_zscore"],
        default="none",
        help="Optional normalization mode after filtering and epoching.",
    )
    parser.add_argument("--generate-x2", action="store_true", help="Also export x2 spectrogram views for single-channel outputs.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing NPZ files.")
    parser.add_argument("--dry-run", action="store_true", help="Plan conversion without writing NPZ files.")
    return parser


def main() -> int:
    from tentsleep.preprocessing import convert_public_dataset

    args = build_parser().parse_args()
    summary = convert_public_dataset(
        dataset=args.dataset,
        root=args.root,
        output_root=args.output_root / args.dataset,
        channel_sets=args.channel_set,
        target_fs=args.target_fs,
        epoch_seconds=args.epoch_seconds,
        bandpass_low=args.bandpass_low,
        bandpass_high=args.bandpass_high,
        notch_hz=args.notch_hz,
        notch_q=args.notch_q,
        normalize_mode=args.normalize_mode,
        generate_x2=args.generate_x2,
        overwrite=args.overwrite,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
