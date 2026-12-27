from __future__ import annotations

"""Run PSDNorm or CMMN on the unified five-seed U-Sleep LODO4 protocol."""

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_lodo4_full_multiseed import Job, job_payload, run_scheduler


TARGET_CONFIGS = (
    ("hmc", "configs/lodo4_full_train_isruc_shhs_sleepedf_to_hmc_usleep.yaml"),
    ("isruc", "configs/lodo4_full_train_hmc_shhs_sleepedf_to_isruc_usleep.yaml"),
    ("shhs_ahi_lt5", "configs/lodo4_full_train_hmc_isruc_sleepedf_to_shhs_usleep.yaml"),
    ("sleepedf", "configs/lodo4_full_train_hmc_isruc_shhs_to_sleepedf_usleep.yaml"),
)
DEFAULT_SEEDS = (7, 17, 23, 42, 1337)
METHOD_OUTPUT_NAMES = {
    "psdnorm": "usleep_psdnorm_lodo4_multiseed",
    "cmmn": "usleep_cmmn_lodo4_multiseed",
}


def build_jobs(
    project_root: Path,
    output_root: Path,
    seeds: Sequence[int],
    *,
    method: str,
) -> list[Job]:
    project_root = project_root.resolve()
    output_root = output_root.resolve()
    if method not in METHOD_OUTPUT_NAMES:
        raise ValueError(f"Unknown method: {method}")

    jobs: list[Job] = []
    for seed in seeds:
        for target, relative_config in TARGET_CONFIGS:
            output_dir = (output_root / f"seed{int(seed)}" / target).resolve()
            if method == "psdnorm":
                extra_args = ("--model-norm", "psdnorm")
            else:
                extra_args = (
                    "--enable-cmmn",
                    "--cmmn-filter-size",
                    "128",
                    "--cmmn-artifact-path",
                    str((output_dir / "cmmn_artifact.npz").resolve()),
                )
            jobs.append(
                Job(
                    seed=int(seed),
                    target=target,
                    config=(project_root / relative_config).resolve(),
                    output_dir=output_dir,
                    experiment_name=f"usleep_{method}_lodo4_seed{int(seed)}_to_{target}",
                    extra_args=extra_args,
                )
            )
    return jobs


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--method", choices=tuple(METHOD_OUTPUT_NAMES), required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--max-parallel", type=int, default=1)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    output_root = (
        args.output_root
        if args.output_root is not None
        else project_root / "runs" / METHOD_OUTPUT_NAMES[args.method]
    ).resolve()
    python_executable = args.python.resolve()
    if args.max_parallel < 1:
        raise ValueError("--max-parallel must be at least 1")
    if args.poll_interval <= 0:
        raise ValueError("--poll-interval must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must not contain duplicates")

    jobs = build_jobs(project_root, output_root, args.seeds, method=args.method)
    missing_configs = sorted({str(job.config) for job in jobs if not job.config.is_file()})
    validation = {
        "state": "validated" if python_executable.is_file() and not missing_configs else "invalid",
        "python": str(python_executable),
        "method": args.method,
        "protocol": "unified_usleep_lodo4_only_method_changed",
        "seeds": list(args.seeds),
        "output_root": str(output_root),
        "max_parallel": args.max_parallel,
        "total_jobs": len(jobs),
        "missing_configs": missing_configs,
        "jobs": [job_payload(job) for job in jobs],
    }
    if args.dry_run:
        print(json.dumps(validation, indent=2, ensure_ascii=False))
        return 0 if validation["state"] == "validated" else 2
    if validation["state"] != "validated":
        print(json.dumps(validation, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2

    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "protocol.json").write_text(
        json.dumps(validation, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return run_scheduler(
        jobs=jobs,
        python_executable=python_executable,
        project_root=project_root,
        output_root=output_root,
        max_parallel=args.max_parallel,
        poll_interval=args.poll_interval,
    )


if __name__ == "__main__":
    raise SystemExit(main())
