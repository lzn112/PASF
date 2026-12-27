from __future__ import annotations

"""Run Shared-energy PASF for the complete five-seed, four-domain LODO matrix."""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
DEFAULT_SEEDS = (7, 17, 23, 42, 1337)
MANIFESTS = {
    "hmc": Path("data/manifests/hmc_c4_like_all.csv"),
    "isruc": Path("data/manifests/isruc_c4_like_all.csv"),
    "shhs_ahi_lt5": Path("data/manifests/shhs_ahi_lt5_c4_like_all.csv"),
    "sleepedf": Path("data/manifests/sleepedf_all.csv"),
}
SEED42_DIRS = {
    "hmc": "lodo4_full_isruc_shhs_sleepedf_to_hmc_usleep",
    "isruc": "lodo4_full_hmc_shhs_sleepedf_to_isruc_usleep",
    "shhs_ahi_lt5": "lodo4_full_hmc_isruc_sleepedf_to_shhs_usleep",
    "sleepedf": "lodo4_full_hmc_isruc_shhs_to_sleepedf_usleep",
}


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
    artifact: Path
    manifest: Path
    output_dir: Path

    @property
    def key(self) -> str:
        return f"seed{self.seed}/{self.target}"

    def command(
        self,
        python: Path,
        *,
        device: str,
        batch_size: int,
    ) -> list[str]:
        return [
            str(python),
            str(PROJECT_ROOT / "scripts/materialize_pasf_shared_energy_curves.py"),
            "--checkpoint",
            str(self.checkpoint),
            "--artifact",
            str(self.artifact),
            "--target-manifest",
            str(self.manifest),
            "--source-predictions",
            str(self.source_predictions),
            "--output-dir",
            str(self.output_dir),
            "--batch-size",
            str(batch_size),
            "--device",
            device,
            "--max-correction-db",
            "12",
            "--ridge",
            "0.001",
            "--smoothness",
            "1.0",
            "--coefficient-prior-weight",
            "0",
            "--max-target-records",
            "0",
            "--seed",
            str(self.seed),
        ]


def checkpoint_run_dir(project_root: Path, seed: int, target: str) -> Path:
    if seed == 42:
        return project_root / "runs/lodo4_full" / SEED42_DIRS[target]
    return project_root / "runs/lodo4_full_multiseed" / f"seed{seed}" / target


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
                    artifact=(
                        project_root
                        / "runs/lodo4_full_pasf_cosine_tau05_20260808"
                        / target
                        / "stage_spectral_artifact.npz"
                    ),
                    manifest=project_root / MANIFESTS[target],
                    output_dir=output_root / f"seed{seed}" / target,
                )
            )
    return jobs


def is_job_complete(job: Job) -> bool:
    required = (
        "nuisance_curves.csv",
        "recording_diagnostics.csv",
        "source_only_predictions.csv",
        "corrected_predictions.csv",
        "metrics_overall.json",
    )
    if not all((job.output_dir / name).is_file() for name in required):
        return False
    try:
        summary = json.loads((job.output_dir / "metrics_overall.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        summary.get("method") == "pasf_shared_energy_adaptive_strength_v1"
        and int(summary.get("seed", -1)) == job.seed
        and not bool(summary.get("source_prior"))
        and Path(summary.get("checkpoint", "")).resolve() == job.checkpoint.resolve()
        and Path(summary.get("source_predictions", "")).resolve()
        == job.source_predictions.resolve()
    )


def validate_inputs(jobs: Sequence[Job], python: Path) -> None:
    missing: list[str] = []
    if not python.is_file():
        missing.append(f"python: {python}")
    for job in jobs:
        for label, path in (
            ("checkpoint", job.checkpoint),
            ("source predictions", job.source_predictions),
            ("artifact", job.artifact),
            ("manifest", job.manifest),
        ):
            if not path.is_file():
                missing.append(f"{job.key} {label}: {path}")
    if missing:
        raise FileNotFoundError("Missing multi-seed inputs:\n" + "\n".join(missing))


def parse_csv_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_csv_strings(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/pasf_shared_energy_multiseed"),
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
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_root = (
        args.output_root.resolve()
        if args.output_root.is_absolute()
        else (PROJECT_ROOT / args.output_root).resolve()
    )
    python = args.python.resolve()
    seeds = parse_csv_ints(args.seeds)
    targets = parse_csv_strings(args.targets)
    unknown = sorted(set(targets).difference(TARGETS))
    if unknown:
        raise ValueError(f"unknown targets: {unknown}")
    checkpoint_root = None
    if args.checkpoint_root is not None:
        checkpoint_root = (
            args.checkpoint_root.resolve()
            if args.checkpoint_root.is_absolute()
            else (PROJECT_ROOT / args.checkpoint_root).resolve()
        )
    jobs = build_jobs(PROJECT_ROOT, output_root, seeds, targets, checkpoint_root)
    validate_inputs(jobs, python)

    commands = [
        job.command(python, device=args.device, batch_size=args.batch_size) for job in jobs
    ]
    if args.dry_run:
        print(json.dumps({job.key: command for job, command in zip(jobs, commands)}, indent=2))
        return

    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "status.json"
    status = {
        "state": "running",
        "started_at": now_iso(),
        "updated_at": now_iso(),
        "method": "pasf_shared_energy_adaptive_strength_v1",
        "seeds": list(seeds),
        "targets": list(targets),
        "total_jobs": len(jobs),
        "completed_jobs": [],
        "skipped_jobs": [],
        "failed_jobs": [],
        "current_job": None,
    }
    atomic_json(status_path, status)

    failures: list[str] = []
    for job, command in zip(jobs, commands):
        if is_job_complete(job):
            status["skipped_jobs"].append(job.key)
            status["updated_at"] = now_iso()
            atomic_json(status_path, status)
            print(f"[{job.key}] already complete", flush=True)
            continue

        job.output_dir.mkdir(parents=True, exist_ok=True)
        (job.output_dir / "command.json").write_text(
            json.dumps(command, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        status["current_job"] = job.key
        status["updated_at"] = now_iso()
        atomic_json(status_path, status)
        print(f"[{job.key}] running", flush=True)
        with (job.output_dir / "stdout.log").open("w", encoding="utf-8") as stdout, (
            job.output_dir / "stderr.log"
        ).open("w", encoding="utf-8") as stderr:
            result = subprocess.run(
                command,
                cwd=PROJECT_ROOT,
                stdout=stdout,
                stderr=stderr,
                check=False,
            )
        if result.returncode != 0 or not is_job_complete(job):
            failures.append(job.key)
            status["failed_jobs"].append(
                {"job": job.key, "returncode": int(result.returncode)}
            )
            status["state"] = "failed"
            status["updated_at"] = now_iso()
            atomic_json(status_path, status)
            raise RuntimeError(
                f"{job.key} failed with exit code {result.returncode}; "
                f"see {job.output_dir / 'stderr.log'}"
            )
        status["completed_jobs"].append(job.key)
        status["updated_at"] = now_iso()
        atomic_json(status_path, status)
        print(f"[{job.key}] complete", flush=True)

    status["state"] = "complete"
    status["current_job"] = None
    status["completed_at"] = now_iso()
    status["updated_at"] = now_iso()
    atomic_json(status_path, status)

    summary_command = [
        str(python),
        str(PROJECT_ROOT / "scripts/summarize_pasf_shared_energy_multiseed.py"),
        "--run-root",
        str(output_root),
        "--seeds",
        ",".join(map(str, seeds)),
        "--targets",
        ",".join(targets),
    ]
    subprocess.run(summary_command, cwd=PROJECT_ROOT, check=True)
    print(f"five-seed Shared-energy PASF complete: {output_root}", flush=True)


if __name__ == "__main__":
    main()
