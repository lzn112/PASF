from __future__ import annotations

"""Run BN Stats, Tent, EATA, and SAR on the five-seed LODO4 matrix."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence

try:
    from scripts.run_pasf_shared_energy_multiseed import (
        DEFAULT_SEEDS,
        MANIFESTS,
        PROJECT_ROOT,
        TARGETS,
        checkpoint_run_dir,
    )
except ModuleNotFoundError:  # Direct `python scripts/...py` execution.
    from run_pasf_shared_energy_multiseed import (
        DEFAULT_SEEDS,
        MANIFESTS,
        PROJECT_ROOT,
        TARGETS,
        checkpoint_run_dir,
    )


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True)
class Job:
    seed: int
    target: str
    checkpoint: Path
    source_predictions: Path
    manifest: Path
    output_dir: Path

    @property
    def key(self) -> str:
        return f"seed{self.seed}/{self.target}"

    def command(self, python: Path, *, device: str) -> list[str]:
        return [
            str(python),
            str(PROJECT_ROOT / "scripts/evaluate_lodo_tta_baselines.py"),
            "--checkpoint",
            str(self.checkpoint),
            "--manifest",
            str(self.manifest),
            "--source-predictions",
            str(self.source_predictions),
            "--output-dir",
            str(self.output_dir),
            "--model-seed",
            str(self.seed),
            "--tta-seed",
            "42",
            "--tent-learning-rate",
            "0.001",
            "--eata-learning-rate",
            "0.0001",
            "--sar-learning-rate",
            "0.001",
            "--batch-size",
            "32",
            "--num-workers",
            "0",
            "--steps-per-batch",
            "1",
            "--fisher-examples",
            "2048",
            "--fisher-batch-size",
            "8",
            "--device",
            device,
        ]


def build_jobs(
    project_root: Path,
    output_root: Path,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    targets: Sequence[str] = TARGETS,
    checkpoint_root: Path | None = None,
) -> list[Job]:
    jobs: list[Job] = []
    for seed in seeds:
        for target in targets:
            source_dir = (
                checkpoint_run_dir(project_root, int(seed), target)
                if checkpoint_root is None
                else checkpoint_root / f"seed{seed}" / target
            )
            jobs.append(
                Job(
                    seed=int(seed),
                    target=target,
                    checkpoint=source_dir / "best.ckpt",
                    source_predictions=source_dir / "target_source_only_predictions.csv",
                    manifest=project_root / MANIFESTS[target],
                    output_dir=output_root / f"seed{seed}" / target,
                )
            )
    return jobs


def is_job_complete(job: Job) -> bool:
    path = job.output_dir / "metrics_overall.json"
    if not path.is_file():
        return False
    if not all(
        (job.output_dir / f"{method}_metrics_by_subject.csv").is_file()
        for method in ("bn_stats", "tent", "eata", "sar")
    ):
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    protocol = payload.get("protocol", {})
    return (
        payload.get("experiment") == "lodo4_tta_baselines_multiseed"
        and int(payload.get("model_seed", -1)) == job.seed
        and Path(payload.get("checkpoint", "")).resolve() == job.checkpoint.resolve()
        and protocol.get("adaptation_scope") == "subject_reset"
        and protocol.get("prediction_timing") == "post_update"
        and float(protocol.get("tent_learning_rate", -1.0)) == 0.001
        and float(protocol.get("eata_learning_rate", -1.0)) == 0.0001
        and float(protocol.get("sar_learning_rate", -1.0)) == 0.001
        and int(protocol.get("batch_size", -1)) == 32
        and all(name in payload for name in ("source_only", "bn_stats", "tent", "eata", "sar"))
    )


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_strings(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/lodo4_tta_baselines_multiseed"),
    )
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--targets", default=",".join(TARGETS))
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        help=(
            "Optional root containing seed<seed>/<target>/best.ckpt and matching "
            "source-only predictions. The legacy U-Net LODO roots remain the default."
        ),
    )
    parser.add_argument(
        "--pasf-root",
        type=Path,
        default=Path("runs/pasf_shared_energy_multiseed"),
        help="Matching PASF result root used by the final six-condition summary.",
    )
    parser.add_argument(
        "--skip-summary",
        action="store_true",
        help="Finish the four generic baselines without requiring PASF outputs yet.",
    )
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    python = args.python.resolve()
    output_root = args.output_root.resolve() if args.output_root.is_absolute() else (PROJECT_ROOT / args.output_root).resolve()
    seeds = parse_ints(args.seeds)
    targets = parse_strings(args.targets)
    checkpoint_root = None
    if args.checkpoint_root is not None:
        checkpoint_root = (
            args.checkpoint_root.resolve()
            if args.checkpoint_root.is_absolute()
            else (PROJECT_ROOT / args.checkpoint_root).resolve()
        )
    jobs = build_jobs(PROJECT_ROOT, output_root, seeds, targets, checkpoint_root)
    for job in jobs:
        for path in (job.checkpoint, job.source_predictions, job.manifest):
            if not path.is_file():
                raise FileNotFoundError(path)
    commands = [job.command(python, device=args.device) for job in jobs]
    if args.dry_run:
        print(json.dumps({job.key: command for job, command in zip(jobs, commands)}, indent=2))
        return

    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "status.json"
    status = {
        "state": "running",
        "started_at": now_iso(),
        "updated_at": now_iso(),
        "total_jobs": len(jobs),
        "methods": ["bn_stats", "tent", "eata", "sar"],
        "completed_jobs": [],
        "skipped_jobs": [],
        "failed_jobs": [],
        "current_job": None,
    }
    atomic_json(status_path, status)
    for job, command in zip(jobs, commands):
        job.output_dir.mkdir(parents=True, exist_ok=True)
        command_path = job.output_dir / "command.json"
        if not command_path.is_file():
            atomic_json(command_path, command)
        if is_job_complete(job):
            status["skipped_jobs"].append(job.key)
            status["updated_at"] = now_iso()
            atomic_json(status_path, status)
            print(f"[{job.key}] already complete", flush=True)
            continue
        status["current_job"] = job.key
        status["updated_at"] = now_iso()
        atomic_json(status_path, status)
        print(f"[{job.key}] running BN/Tent/EATA/SAR", flush=True)
        with (job.output_dir / "stdout.log").open("w", encoding="utf-8") as stdout, (
            job.output_dir / "stderr.log"
        ).open("w", encoding="utf-8") as stderr:
            result = subprocess.run(command, cwd=PROJECT_ROOT, stdout=stdout, stderr=stderr, check=False)
        if result.returncode != 0 or not is_job_complete(job):
            status["state"] = "failed"
            status["failed_jobs"].append({"job": job.key, "returncode": result.returncode})
            status["updated_at"] = now_iso()
            atomic_json(status_path, status)
            raise RuntimeError(f"{job.key} failed; see {job.output_dir / 'stderr.log'}")
        status["completed_jobs"].append(job.key)
        status["updated_at"] = now_iso()
        atomic_json(status_path, status)
        print(f"[{job.key}] complete", flush=True)

    status["state"] = "complete"
    status["current_job"] = None
    status["completed_at"] = now_iso()
    status["updated_at"] = now_iso()
    atomic_json(status_path, status)
    if not args.skip_summary:
        pasf_root = (
            args.pasf_root.resolve()
            if args.pasf_root.is_absolute()
            else (PROJECT_ROOT / args.pasf_root).resolve()
        )
        summary_command = [
            str(python),
            str(PROJECT_ROOT / "scripts/summarize_lodo4_baselines_multiseed.py"),
            "--baseline-root",
            str(output_root),
            "--pasf-root",
            str(pasf_root),
        ]
        subprocess.run(summary_command, cwd=PROJECT_ROOT, check=True)


if __name__ == "__main__":
    main()
