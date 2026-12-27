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
    parser = argparse.ArgumentParser(description="Validate manifest files and the NPZ records they reference.")
    parser.add_argument("--manifest", type=Path, required=True, help="Manifest CSV to validate.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for the loader smoke test.")
    parser.add_argument("--input-channels", type=int, default=1, help="Input channel count for loader smoke test.")
    parser.add_argument("--input-samples", type=int, default=3000, help="Input sample count for loader smoke test.")
    parser.add_argument("--n-periods", type=int, default=1, help="Sequence length for U-Sleep-style loader smoke test.")
    parser.add_argument("--sequence-stride", type=int, default=None, help="Stride between sequence windows.")
    return parser


def main() -> int:
    from tentsleep.preprocessing import check_manifest_integrity

    args = build_parser().parse_args()
    summary = check_manifest_integrity(
        args.manifest,
        batch_size=args.batch_size,
        input_channels=args.input_channels,
        input_samples=args.input_samples,
        n_periods=args.n_periods,
        sequence_stride=args.sequence_stride,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
