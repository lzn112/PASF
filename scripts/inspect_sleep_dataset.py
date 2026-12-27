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
    parser = argparse.ArgumentParser(description="Inspect HMC or ISRUC raw sleep dataset layout and labels.")
    parser.add_argument("--dataset", choices=["hmc", "isruc"], required=True, help="Dataset name.")
    parser.add_argument("--root", type=Path, required=True, help="Dataset root directory.")
    return parser


def main() -> int:
    from tentsleep.preprocessing import inspect_public_dataset

    args = build_parser().parse_args()
    summary = inspect_public_dataset(args.dataset, args.root)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
