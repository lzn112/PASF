from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any, Sequence

import yaml


TARGET_CONFIGS = (
    ("hmc", "configs/lodo4_full_train_isruc_shhs_sleepedf_to_hmc_usleep.yaml"),
    ("isruc", "configs/lodo4_full_train_hmc_shhs_sleepedf_to_isruc_usleep.yaml"),
    ("shhs_ahi_lt5", "configs/lodo4_full_train_hmc_isruc_sleepedf_to_shhs_usleep.yaml"),
    ("sleepedf", "configs/lodo4_full_train_hmc_isruc_shhs_to_sleepedf_usleep.yaml"),
)
REQUIRED_ARTIFACTS = (
    "best.ckpt",
    "training_summary.json",
    "target_source_only_metrics.json",
    "config.yaml",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True)
class Job:
    seed: int
    target: str
    config: Path
    output_dir: Path
    experiment_name: str
    extra_args: tuple[str, ...] = ()

    @property
    def job_id(self) -> str:
        return f"seed{self.seed}/{self.target}"

    def command(self, python_executable: Path, project_root: Path) -> tuple[str, ...]:
        return (
            str(python_executable),
            "-u",
            str(project_root / "scripts" / "train_lodo_source.py"),
            "--config",
            str(self.config),
            "--seed",
            str(self.seed),
            "--output-dir",
            str(self.output_dir),
            "--experiment-name",
            self.experiment_name,
            *self.extra_args,
        )


@dataclass
class RunningJob:
    job: Job
    process: subprocess.Popen[Any]
    stdout_handle: IO[bytes]
    stderr_handle: IO[bytes]
    started_at: str

    def close_logs(self) -> None:
        self.stdout_handle.close()
        self.stderr_handle.close()


def build_jobs(project_root: Path, output_root: Path, seeds: Sequence[int]) -> list[Job]:
    project_root = project_root.resolve()
    output_root = output_root.resolve()
    return [
        Job(
            seed=int(seed),
            target=target,
            config=(project_root / config_relative).resolve(),
            output_dir=(output_root / f"seed{int(seed)}" / target).resolve(),
            experiment_name=f"lodo4_full_seed{int(seed)}_to_{target}",
        )
        for seed in seeds
        for target, config_relative in TARGET_CONFIGS
    ]


def is_job_complete(job: Job) -> bool:
    if any(not (job.output_dir / name).is_file() for name in REQUIRED_ARTIFACTS):
        return False
    try:
        payload = yaml.safe_load((job.output_dir / "config.yaml").read_text(encoding="utf-8"))
        if int(payload["experiment"]["seed"]) != job.seed:
            return False
        arguments = list(job.extra_args)
        if "--model-norm" in arguments:
            expected = arguments[arguments.index("--model-norm") + 1]
            if str(payload["model"]["norm"]).lower() != expected.lower():
                return False
        if "--enable-cmmn" in arguments and not bool(payload["cmmn"]["enabled"]):
            return False
        if "--cmmn-filter-size" in arguments:
            expected_size = int(arguments[arguments.index("--cmmn-filter-size") + 1])
            if int(payload["cmmn"]["filter_size"]) != expected_size:
                return False
        return True
    except (OSError, TypeError, ValueError, KeyError, yaml.YAMLError):
        return False


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def job_payload(job: Job) -> dict[str, Any]:
    return {
        "job_id": job.job_id,
        "seed": job.seed,
        "target": job.target,
        "config": str(job.config),
        "output_dir": str(job.output_dir),
        "experiment_name": job.experiment_name,
        "extra_args": list(job.extra_args),
    }


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Run the four-domain full LODO protocol for multiple seeds.")
    parser.add_argument("--python", type=Path, default=Path(sys.executable), help="Training Python executable.")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project_root / "runs" / "lodo4_full_multiseed",
        help="Root directory for all seed/target outputs.",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[7, 17, 23, 1337])
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def write_status(
    path: Path,
    *,
    state: str,
    jobs: Sequence[Job],
    pending: Sequence[Job],
    running: dict[str, RunningJob],
    completed: Sequence[str],
    skipped: Sequence[str],
    failed: Sequence[dict[str, Any]],
    max_parallel: int,
    started_at: str,
) -> None:
    atomic_write_json(
        path,
        {
            "state": state,
            "scheduler_pid": os.getpid(),
            "started_at": started_at,
            "updated_at": utc_now(),
            "total_jobs": len(jobs),
            "max_parallel": max_parallel,
            "pending_jobs": [job.job_id for job in pending],
            "running_jobs": [
                {
                    **job_payload(item.job),
                    "pid": item.process.pid,
                    "started_at": item.started_at,
                }
                for item in running.values()
            ],
            "completed_jobs": list(completed),
            "skipped_jobs": list(skipped),
            "failed_jobs": list(failed),
        },
    )


def launch_job(job: Job, python_executable: Path, project_root: Path) -> RunningJob:
    job.output_dir.mkdir(parents=True, exist_ok=True)
    command = job.command(python_executable, project_root)
    launched_at = utc_now()
    atomic_write_json(
        job.output_dir / "command.json",
        {**job_payload(job), "command": list(command), "launched_at": launched_at},
    )
    stdout_handle = (job.output_dir / "stdout.log").open("wb")
    stderr_handle = (job.output_dir / "stderr.log").open("wb")
    try:
        process = subprocess.Popen(
            command,
            cwd=project_root,
            stdout=stdout_handle,
            stderr=stderr_handle,
        )
    except BaseException:
        stdout_handle.close()
        stderr_handle.close()
        raise
    (job.output_dir / "run.pid").write_text(str(process.pid), encoding="ascii")
    return RunningJob(job, process, stdout_handle, stderr_handle, launched_at)


def run_scheduler(
    *,
    jobs: Sequence[Job],
    python_executable: Path,
    project_root: Path,
    output_root: Path,
    max_parallel: int,
    poll_interval: float,
) -> int:
    status_path = output_root / "status.json"
    started_at = utc_now()
    skipped = [job.job_id for job in jobs if is_job_complete(job)]
    pending = [job for job in jobs if job.job_id not in skipped]
    running: dict[str, RunningJob] = {}
    completed: list[str] = []
    failed: list[dict[str, Any]] = []

    def persist(state: str) -> None:
        write_status(
            status_path,
            state=state,
            jobs=jobs,
            pending=pending,
            running=running,
            completed=completed,
            skipped=skipped,
            failed=failed,
            max_parallel=max_parallel,
            started_at=started_at,
        )

    persist("running")
    try:
        while pending or running:
            while pending and len(running) < max_parallel and not failed:
                job = pending.pop(0)
                try:
                    item = launch_job(job, python_executable, project_root)
                    running[job.job_id] = item
                except BaseException as exc:
                    failed.append({**job_payload(job), "reason": f"launch failed: {exc}"})
                persist("running")

            if failed and not running:
                break

            time.sleep(poll_interval)
            for job_id, item in list(running.items()):
                return_code = item.process.poll()
                if return_code is None:
                    continue
                item.close_logs()
                del running[job_id]
                if return_code == 0 and is_job_complete(item.job):
                    completed.append(job_id)
                else:
                    reason = f"exit code {return_code}"
                    if return_code == 0:
                        reason += " without complete validated artifacts"
                    failed.append({**job_payload(item.job), "reason": reason})
                persist("running")
        final_state = "failed" if failed else "complete"
        persist(final_state)
        return 1 if failed else 0
    except KeyboardInterrupt:
        persist("interrupted")
        return 130


def main() -> int:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    output_root = args.output_root.resolve()
    python_executable = args.python.resolve()
    if args.max_parallel < 1:
        raise ValueError("--max-parallel must be at least 1")
    if args.poll_interval <= 0:
        raise ValueError("--poll-interval must be greater than 0")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must not contain duplicates")
    jobs = build_jobs(project_root, output_root, args.seeds)
    missing_configs = [str(job.config) for job in jobs if not job.config.is_file()]
    dry_run_payload = {
        "state": "validated" if python_executable.is_file() and not missing_configs else "invalid",
        "python": str(python_executable),
        "python_exists": python_executable.is_file(),
        "output_root": str(output_root),
        "seeds": list(args.seeds),
        "max_parallel": args.max_parallel,
        "total_jobs": len(jobs),
        "missing_configs": sorted(set(missing_configs)),
        "jobs": [job_payload(job) for job in jobs],
    }
    if args.dry_run:
        print(json.dumps(dry_run_payload, indent=2, ensure_ascii=False))
        return 0 if dry_run_payload["state"] == "validated" else 2
    if dry_run_payload["state"] != "validated":
        print(json.dumps(dry_run_payload, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2
    output_root.mkdir(parents=True, exist_ok=True)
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
