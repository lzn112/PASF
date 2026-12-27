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
    parser = argparse.ArgumentParser(description="Build train/val/test/all manifests from converted NPZ files.")
    parser.add_argument("--dataset", choices=["hmc", "isruc"], required=True, help="Dataset name.")
    parser.add_argument("--npz-root", type=Path, required=True, help="Dataset-specific NPZ root, e.g. data/processed/hmc.")
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "manifests",
        help="Directory to write manifest CSVs and split JSON.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for subject-level split.")
    parser.add_argument("--test-ratio", type=float, default=0.2, help="Subject-level test split ratio.")
    parser.add_argument("--n-folds", type=int, default=5, help="Number of folds to create inside the training split.")
    return parser


def main() -> int:
    from tentsleep.preprocessing import build_public_manifests

    args = build_parser().parse_args()
    summary = build_public_manifests(
        dataset=args.dataset,
        npz_root=args.npz_root,
        manifest_dir=args.manifest_dir,
        seed=args.seed,
        test_ratio=args.test_ratio,
        n_folds=args.n_folds,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
