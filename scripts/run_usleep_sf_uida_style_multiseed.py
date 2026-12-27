from __future__ import annotations

"""Run the existing single-channel SF-UIDA-style baseline on five U-Sleep seeds."""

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

import pandas as pd


TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
DEFAULT_SEEDS = (7, 17, 23, 42, 1337)
SEED42_DIRECTORIES = {
    "hmc": "lodo4_full_isruc_shhs_sleepedf_to_hmc_usleep",
    "isruc": "lodo4_full_hmc_shhs_sleepedf_to_isruc_usleep",
    "shhs_ahi_lt5": "lodo4_full_hmc_isruc_sleepedf_to_shhs_usleep",
    "sleepedf": "lodo4_full_hmc_isruc_shhs_to_sleepedf_usleep",
}
REQUIRED_ARTIFACTS = (
    "metrics_overall.json",
    "metrics_by_subject.csv",
    "source_only_predictions.csv",
    "shot_predictions.csv",
    "adaptation_trace.csv",
)
METRICS = ("accuracy", "balanced_accuracy", "macro_f1", "cohen_kappa")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


@dataclass(frozen=True)
class Job:
    seed: int
    target: str
    checkpoint: Path
    output_dir: Path

    @property
    def job_id(self) -> str:
        return f"seed{self.seed}/{self.target}"

    def command(
        self,
        python_executable: Path,
        project_root: Path,
        *,
        device: str,
        adaptation_seed: int,
        batch_size: int,
        adapt_epochs: int,
    ) -> tuple[str, ...]:
        return (
            str(python_executable),
            "-u",
            str(project_root / "scripts" / "run_shot.py"),
            "--checkpoint",
            str(self.checkpoint),
            "--output-dir",
            str(self.output_dir),
            "--device",
            device,
            "--seed",
            str(adaptation_seed),
            "--batch-size",
            str(batch_size),
            "--num-workers",
            "0",
            "--adapt-epochs",
            str(adapt_epochs),
            "--aggregation",
            "subject_mean",
        )


@dataclass
class RunningJob:
    job: Job
    process: subprocess.Popen[Any]
    stdout_handle: IO[bytes]
    stderr_handle: IO[bytes]

    def close(self) -> None:
        self.stdout_handle.close()
        self.stderr_handle.close()


def checkpoint_for_seed_target(
    project_root: Path,
    source_root: Path,
    seed42_root: Path,
    seed: int,
    target: str,
) -> Path:
    if int(seed) == 42:
        return (seed42_root / SEED42_DIRECTORIES[target] / "best.ckpt").resolve()
    return (source_root / f"seed{int(seed)}" / target / "best.ckpt").resolve()


def build_jobs(
    project_root: Path,
    source_root: Path,
    seed42_root: Path,
    output_root: Path,
    seeds: Sequence[int],
) -> list[Job]:
    return [
        Job(
            seed=int(seed),
            target=target,
            checkpoint=checkpoint_for_seed_target(
                project_root, source_root, seed42_root, int(seed), target
            ),
            output_dir=(output_root / f"seed{int(seed)}" / target).resolve(),
        )
        for seed in seeds
        for target in TARGETS
    ]


def is_complete(job: Job, *, adapt_epochs: int) -> bool:
    if any(not (job.output_dir / name).is_file() for name in REQUIRED_ARTIFACTS):
        return False
    try:
        payload = json.loads((job.output_dir / "metrics_overall.json").read_text(encoding="utf-8"))
        return (
            payload["method"] == "shot_individual_sfda"
            and payload.get("protocol_version") == "individual_sfda_v2_safe"
            and payload["screening_result"] is False
            and payload["uses_source_data_for_adaptation"] is False
            and payload["uses_target_labels_for_adaptation"] is False
            and payload["adaptation_scope"] == "subject_reset_offline_transductive"
            and payload["aggregation"] == "subject_mean"
            and int(payload["config"]["adapt_epochs"]) == int(adapt_epochs)
            and Path(payload["checkpoint"]).resolve() == job.checkpoint
        )
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return False


def job_payload(job: Job) -> dict[str, Any]:
    return {
        "job_id": job.job_id,
        "seed": job.seed,
        "target": job.target,
        "checkpoint": str(job.checkpoint),
        "output_dir": str(job.output_dir),
    }


def summarize(jobs: Sequence[Job], output_root: Path) -> None:
    rows: list[dict[str, Any]] = []
    for job in jobs:
        payload = json.loads((job.output_dir / "metrics_overall.json").read_text(encoding="utf-8"))
        for method_key, method_label in (
            ("source_only", "source_only"),
            ("shot", "sf_uida_style_shot_v2"),
        ):
            values = payload[method_key]
            rows.append(
                {
                    "seed": job.seed,
                    "target": job.target,
                    "method": method_label,
                    "subjects": int(payload["subjects"]),
                    "epochs": int(payload["epochs"]),
                    **{metric: float(values[metric]) for metric in METRICS},
                }
            )
    raw = pd.DataFrame.from_records(rows)
    raw.to_csv(output_root / "seed_target_metrics.csv", index=False)

    target_rows: list[dict[str, Any]] = []
    for (target, method), frame in raw.groupby(["target", "method"], sort=False):
        row: dict[str, Any] = {"target": target, "method": method, "n_seeds": int(len(frame))}
        for metric in METRICS:
            row[f"{metric}_mean"] = float(frame[metric].mean())
            row[f"{metric}_sd"] = float(frame[metric].std(ddof=1))
        target_rows.append(row)
    pd.DataFrame.from_records(target_rows).to_csv(output_root / "target_summary.csv", index=False)

    four_domain = raw.groupby(["seed", "method"], as_index=False)[list(METRICS)].mean()
    four_domain.to_csv(output_root / "seed_four_domain_metrics.csv", index=False)
    overall_rows: list[dict[str, Any]] = []
    for method, frame in four_domain.groupby("method", sort=False):
        row = {"method": method, "n_seeds": int(len(frame))}
        for metric in METRICS:
            row[f"{metric}_mean"] = float(frame[metric].mean())
            row[f"{metric}_sd"] = float(frame[metric].std(ddof=1))
        overall_rows.append(row)
    pd.DataFrame.from_records(overall_rows).to_csv(output_root / "overall_summary.csv", index=False)


def run_scheduler(
    jobs: Sequence[Job],
    *,
    python_executable: Path,
    project_root: Path,
    output_root: Path,
    device: str,
    adaptation_seed: int,
    batch_size: int,
    adapt_epochs: int,
    poll_interval: float,
) -> int:
    pending = [job for job in jobs if not is_complete(job, adapt_epochs=adapt_epochs)]
    skipped = [job.job_id for job in jobs if is_complete(job, adapt_epochs=adapt_epochs)]
    completed: list[str] = []
    failed: list[dict[str, Any]] = []
    started_at = utc_now()

    def persist(state: str, running: RunningJob | None = None) -> None:
        atomic_write_json(
            output_root / "status.json",
            {
                "state": state,
                "scheduler_pid": os.getpid(),
                "started_at": started_at,
                "updated_at": utc_now(),
                "total_jobs": len(jobs),
                "pending_jobs": [job.job_id for job in pending],
                "running_jobs": (
                    [{**job_payload(running.job), "pid": running.process.pid}]
                    if running is not None
                    else []
                ),
                "completed_jobs": completed,
                "skipped_jobs": skipped,
                "failed_jobs": failed,
            },
        )

    persist("running")
    while pending and not failed:
        job = pending.pop(0)
        job.output_dir.mkdir(parents=True, exist_ok=True)
        command = job.command(
            python_executable,
            project_root,
            device=device,
            adaptation_seed=adaptation_seed,
            batch_size=batch_size,
            adapt_epochs=adapt_epochs,
        )
        atomic_write_json(job.output_dir / "command.json", {**job_payload(job), "command": list(command)})
        stdout_handle = (job.output_dir / "stdout.log").open("wb")
        stderr_handle = (job.output_dir / "stderr.log").open("wb")
        try:
            process = subprocess.Popen(command, cwd=project_root, stdout=stdout_handle, stderr=stderr_handle)
        except BaseException as exc:
            stdout_handle.close()
            stderr_handle.close()
            failed.append({**job_payload(job), "reason": f"launch failed: {exc}"})
            break
        running = RunningJob(job, process, stdout_handle, stderr_handle)
        persist("running", running)
        while process.poll() is None:
            time.sleep(poll_interval)
        running.close()
        if process.returncode == 0 and is_complete(job, adapt_epochs=adapt_epochs):
            completed.append(job.job_id)
        else:
            failed.append({**job_payload(job), "reason": f"exit code {process.returncode}"})
        persist("running")

    state = "failed" if failed else "complete"
    if not failed:
        summarize(jobs, output_root)
    persist(state)
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--source-root", type=Path, default=project_root / "runs" / "lodo4_full_multiseed")
    parser.add_argument("--seed42-root", type=Path, default=project_root / "runs" / "lodo4_full")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project_root / "runs" / "usleep_sf_uida_style_multiseed",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--adaptation-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--adapt-epochs", type=int, default=15)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    source_root = args.source_root.resolve()
    seed42_root = args.seed42_root.resolve()
    output_root = args.output_root.resolve()
    python_executable = args.python.resolve()
    if min(args.batch_size, args.adapt_epochs) < 1 or args.poll_interval <= 0:
        raise ValueError("batch-size, adapt-epochs and poll-interval must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must not contain duplicates")
    jobs = build_jobs(project_root, source_root, seed42_root, output_root, args.seeds)
    missing = [str(job.checkpoint) for job in jobs if not job.checkpoint.is_file()]
    protocol = {
        "state": "validated" if python_executable.is_file() and not missing else "invalid",
        "method": "sf_uida_style_shot_v2",
        "implementation_status": "single_channel_SHOT_style_proxy_not_strict_official_SF_UIDA",
        "python": str(python_executable),
        "source_root": str(source_root),
        "seed42_root": str(seed42_root),
        "output_root": str(output_root),
        "seeds": list(args.seeds),
        "adaptation_seed": args.adaptation_seed,
        "adapt_epochs": args.adapt_epochs,
        "total_jobs": len(jobs),
        "missing_checkpoints": missing,
        "jobs": [job_payload(job) for job in jobs],
    }
    if args.dry_run:
        print(json.dumps(protocol, indent=2, ensure_ascii=False))
        return 0 if protocol["state"] == "validated" else 2
    if protocol["state"] != "validated":
        print(json.dumps(protocol, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_root / "protocol.json", protocol)
    return run_scheduler(
        jobs,
        python_executable=python_executable,
        project_root=project_root,
        output_root=output_root,
        device=args.device,
        adaptation_seed=args.adaptation_seed,
        batch_size=args.batch_size,
        adapt_epochs=args.adapt_epochs,
        poll_interval=args.poll_interval,
    )


if __name__ == "__main__":
    raise SystemExit(main())
