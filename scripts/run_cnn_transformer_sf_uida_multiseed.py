from __future__ import annotations

"""Run the two-stage single-channel SF-UIDA port on CNN+Transformer LODO4 models."""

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

import numpy as np
import pandas as pd


TARGETS = ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
DEFAULT_SEEDS = (7, 17, 23, 42, 1337)
REQUIRED_ARTIFACTS = (
    "metrics_overall.json",
    "metrics_by_subject.csv",
    "source_only_predictions.csv",
    "sf_uida_predictions.csv",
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
        ssl_epochs: int,
        finetune_epochs: int,
    ) -> tuple[str, ...]:
        return (
            str(python_executable),
            "-u",
            str(project_root / "scripts" / "run_sf_uida.py"),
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
            "--ssl-epochs",
            str(ssl_epochs),
            "--finetune-epochs",
            str(finetune_epochs),
            "--ssl-learning-rate",
            "1e-7",
            "--finetune-learning-rate",
            "1e-7",
            "--weight-decay",
            "3e-4",
            "--sequence-confidence-threshold",
            "0.8",
            "--sequence-confident-fraction",
            "0.75",
            "--epoch-confidence-threshold",
            "0.9",
            "--teacher-momentum",
            "0.996",
            "--aggregation",
            "subject_mean",
        )


@dataclass
class RunningJob:
    job: Job
    process: subprocess.Popen[Any]
    stdout_handle: IO[bytes]
    stderr_handle: IO[bytes]
    started_at: str

    def close(self) -> None:
        self.stdout_handle.close()
        self.stderr_handle.close()


def build_jobs(source_root: Path, output_root: Path, seeds: Sequence[int]) -> list[Job]:
    return [
        Job(
            seed=int(seed),
            target=target,
            checkpoint=(source_root / f"seed{int(seed)}" / target / "best.ckpt").resolve(),
            output_dir=(output_root / f"seed{int(seed)}" / target).resolve(),
        )
        for seed in seeds
        for target in TARGETS
    ]


def is_complete(job: Job) -> bool:
    if any(not (job.output_dir / name).is_file() for name in REQUIRED_ARTIFACTS):
        return False
    try:
        payload = json.loads((job.output_dir / "metrics_overall.json").read_text(encoding="utf-8"))
        return (
            payload["method"] == "sf_uida_single_channel_reimplementation"
            and payload["screening_result"] is False
            and payload.get("protocol_version") == "sf_uida_sc_v1"
            and payload["uses_source_data_for_adaptation"] is False
            and payload["uses_target_labels_for_adaptation"] is False
            and payload["adaptation_scope"] == "subject_reset_offline_transductive"
            and payload["aggregation"] == "subject_mean"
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
        for method_key, method_label in (("source_only", "source_only"), ("sf_uida", "sf_uida_sc_v1")):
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
    target_summary = pd.DataFrame.from_records(target_rows)
    target_summary.to_csv(output_root / "target_summary.csv", index=False)

    four_domain = (
        raw.groupby(["seed", "method"], as_index=False)[list(METRICS)]
        .mean()
        .rename(columns={metric: f"four_domain_{metric}" for metric in METRICS})
    )
    four_domain.to_csv(output_root / "seed_four_domain_metrics.csv", index=False)
    overall_rows: list[dict[str, Any]] = []
    for method, frame in four_domain.groupby("method", sort=False):
        row = {"method": method, "n_seeds": int(len(frame))}
        for metric in METRICS:
            values = frame[f"four_domain_{metric}"]
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sd"] = float(values.std(ddof=1))
        overall_rows.append(row)
    overall = pd.DataFrame.from_records(overall_rows)
    overall.to_csv(output_root / "overall_summary.csv", index=False)

    lines = [
        "# CNN+Transformer single-channel SF-UIDA reimplementation",
        "",
        "Protocol: five source-model seeds, full target datasets, two-stage label-free subject-reset adaptation, subject-mean metrics.",
        "This is a mechanism-consistent single-channel port, not the strict official EEG/EOG implementation.",
        "",
        "| Target | Method | Accuracy | BACC | Macro-F1 | Kappa |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for row in target_summary.itertuples(index=False):
        lines.append(
            f"| {row.target} | {row.method} | {row.accuracy_mean:.4f} ± {row.accuracy_sd:.4f} | "
            f"{row.balanced_accuracy_mean:.4f} ± {row.balanced_accuracy_sd:.4f} | "
            f"{row.macro_f1_mean:.4f} ± {row.macro_f1_sd:.4f} | "
            f"{row.cohen_kappa_mean:.4f} ± {row.cohen_kappa_sd:.4f} |"
        )
    lines.extend(("", "| Four-domain mean | Accuracy | BACC | Macro-F1 | Kappa |", "|---|---:|---:|---:|---:|"))
    for row in overall.itertuples(index=False):
        lines.append(
            f"| {row.method} | {row.accuracy_mean:.4f} ± {row.accuracy_sd:.4f} | "
            f"{row.balanced_accuracy_mean:.4f} ± {row.balanced_accuracy_sd:.4f} | "
            f"{row.macro_f1_mean:.4f} ± {row.macro_f1_sd:.4f} | "
            f"{row.cohen_kappa_mean:.4f} ± {row.cohen_kappa_sd:.4f} |"
        )
    (output_root / "sf_uida_sc_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_scheduler(
    jobs: Sequence[Job],
    *,
    python_executable: Path,
    project_root: Path,
    output_root: Path,
    device: str,
    adaptation_seed: int,
    batch_size: int,
    ssl_epochs: int,
    finetune_epochs: int,
    max_parallel: int,
    poll_interval: float,
) -> int:
    pending = [job for job in jobs if not is_complete(job)]
    skipped = [job.job_id for job in jobs if is_complete(job)]
    running: dict[str, RunningJob] = {}
    completed: list[str] = []
    failed: list[dict[str, Any]] = []
    started_at = utc_now()

    def persist(state: str) -> None:
        atomic_write_json(
            output_root / "status.json",
            {
                "state": state,
                "scheduler_pid": os.getpid(),
                "started_at": started_at,
                "updated_at": utc_now(),
                "total_jobs": len(jobs),
                "pending_jobs": [job.job_id for job in pending],
                "running_jobs": [{**job_payload(item.job), "pid": item.process.pid} for item in running.values()],
                "completed_jobs": completed,
                "skipped_jobs": skipped,
                "failed_jobs": failed,
            },
        )

    persist("running")
    while pending or running:
        while pending and len(running) < max_parallel and not failed:
            job = pending.pop(0)
            job.output_dir.mkdir(parents=True, exist_ok=True)
            command = job.command(
                python_executable,
                project_root,
                device=device,
                adaptation_seed=adaptation_seed,
                batch_size=batch_size,
                ssl_epochs=ssl_epochs,
                finetune_epochs=finetune_epochs,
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
            running[job.job_id] = RunningJob(job, process, stdout_handle, stderr_handle, utc_now())
            persist("running")
        if failed and not running:
            break
        time.sleep(poll_interval)
        for job_id, item in list(running.items()):
            return_code = item.process.poll()
            if return_code is None:
                continue
            item.close()
            del running[job_id]
            if return_code == 0 and is_complete(item.job):
                completed.append(job_id)
            else:
                failed.append({**job_payload(item.job), "reason": f"exit code {return_code}"})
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
    parser.add_argument("--source-root", type=Path, default=project_root / "runs" / "cnn_transformer_lodo4_multiseed")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=project_root / "runs" / "cnn_transformer_sf_uida_sc_multiseed_v1",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--adaptation-seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--ssl-epochs", type=int, default=5)
    parser.add_argument("--finetune-epochs", type=int, default=10)
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--poll-interval", type=float, default=5.0)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    project_root = Path(__file__).resolve().parents[1]
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    python_executable = args.python.resolve()
    if min(args.batch_size, args.ssl_epochs, args.finetune_epochs, args.max_parallel) < 1 or args.poll_interval <= 0:
        raise ValueError("batch-size, stage epochs, max-parallel and poll-interval must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must not contain duplicates")
    jobs = build_jobs(source_root, output_root, args.seeds)
    missing = [str(job.checkpoint) for job in jobs if not job.checkpoint.is_file()]
    validation = {
        "state": "validated" if python_executable.is_file() and not missing else "invalid",
        "python": str(python_executable),
        "source_root": str(source_root),
        "output_root": str(output_root),
        "device": args.device,
        "adaptation_seed": args.adaptation_seed,
        "ssl_epochs": args.ssl_epochs,
        "finetune_epochs": args.finetune_epochs,
        "total_jobs": len(jobs),
        "missing_checkpoints": missing,
        "jobs": [job_payload(job) for job in jobs],
    }
    if args.dry_run:
        print(json.dumps(validation, indent=2, ensure_ascii=False))
        return 0 if validation["state"] == "validated" else 2
    if validation["state"] != "validated":
        print(json.dumps(validation, indent=2, ensure_ascii=False), file=sys.stderr)
        return 2
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output_root / "protocol.json", validation)
    return run_scheduler(
        jobs,
        python_executable=python_executable,
        project_root=project_root,
        output_root=output_root,
        device=args.device,
        adaptation_seed=args.adaptation_seed,
        batch_size=args.batch_size,
        ssl_epochs=args.ssl_epochs,
        finetune_epochs=args.finetune_epochs,
        max_parallel=args.max_parallel,
        poll_interval=args.poll_interval,
    )


if __name__ == "__main__":
    raise SystemExit(main())
