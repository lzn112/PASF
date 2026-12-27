from __future__ import annotations

"""Run the approved five-seed real target-channel experiment.

The runner waits for the already-running CMMN five-seed training queue, then
evaluates ordinary source-only, Shared-energy PASF, BN Stats/Tent/EATA/SAR,
PSDNorm, and CMMN on every real paired channel setting. No synthetic corruption
is created or evaluated.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time
from typing import Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_ROOT = PROJECT_ROOT / "scripts"
if str(SCRIPT_ROOT) not in sys.path:
    sys.path.insert(0, str(SCRIPT_ROOT))

from run_pasf_shared_energy_multiseed import checkpoint_run_dir  # noqa: E402


DEFAULT_SEEDS = (7, 17, 23, 42, 1337)
SETTINGS = (
    ("hmc_c4_matched", "hmc", "data/manifests/channel_shift/hmc_c4_matched_f4_all.csv"),
    ("hmc_f4", "hmc", "data/manifests/channel_shift/hmc_f4_like_f4_like_all.csv"),
    ("hmc_o2", "hmc", "data/manifests/channel_shift/hmc_o2_like_o2_like_all.csv"),
    (
        "isruc_c4_matched",
        "isruc",
        "data/manifests/channel_shift/isruc_c4_matched_f4_all.csv",
    ),
    ("isruc_f4", "isruc", "data/manifests/channel_shift/isruc_f4_like_f4_like_all.csv"),
    ("shhs_c4", "shhs_ahi_lt5", "data/manifests/shhs_ahi_lt5_c4_like_all.csv"),
    ("shhs_c3", "shhs_ahi_lt5", "data/manifests/channel_shift/shhs_c3_like_all.csv"),
    ("sleepedf_fpzcz", "sleepedf", "data/manifests/sleepedf_all.csv"),
    (
        "sleepedf_pzoz",
        "sleepedf",
        "data/manifests/channel_shift/sleepedf_pzoz_all.csv",
    ),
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
    setting: str
    target: str
    manifest: Path
    ordinary_checkpoint: Path
    psdnorm_checkpoint: Path
    cmmn_checkpoint: Path
    artifact: Path
    output_dir: Path

    @property
    def key(self) -> str:
        return f"seed{self.seed}/{self.setting}"


def build_jobs(output_root: Path, seeds: Sequence[int]) -> list[Job]:
    jobs: list[Job] = []
    for seed in seeds:
        for setting, target, manifest in SETTINGS:
            jobs.append(
                Job(
                    seed=int(seed),
                    setting=setting,
                    target=target,
                    manifest=(PROJECT_ROOT / manifest).resolve(),
                    ordinary_checkpoint=(
                        checkpoint_run_dir(PROJECT_ROOT, int(seed), target) / "best.ckpt"
                    ).resolve(),
                    psdnorm_checkpoint=(
                        PROJECT_ROOT
                        / "runs/usleep_psdnorm_lodo4_multiseed"
                        / f"seed{seed}"
                        / target
                        / "best.ckpt"
                    ).resolve(),
                    cmmn_checkpoint=(
                        PROJECT_ROOT
                        / "runs/usleep_cmmn_lodo4_multiseed"
                        / f"seed{seed}"
                        / target
                        / "best.ckpt"
                    ).resolve(),
                    artifact=(
                        PROJECT_ROOT
                        / "runs/lodo4_full_pasf_cosine_tau05_20260808"
                        / target
                        / "stage_spectral_artifact.npz"
                    ).resolve(),
                    output_dir=(output_root / f"seed{seed}" / setting).resolve(),
                )
            )
    return jobs


def source_complete(job: Job) -> bool:
    root = job.output_dir / "source"
    required = ("source_only_predictions.csv", "metrics_by_subject.csv", "metrics_overall.json")
    if not all((root / name).is_file() for name in required):
        return False
    try:
        payload = json.loads((root / "metrics_overall.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        payload.get("method") == "source_only"
        and Path(payload.get("checkpoint", "")).resolve() == job.ordinary_checkpoint
        and Path(payload.get("target_manifest", "")).resolve() == job.manifest
    )


def input_baseline_complete(job: Job, method: str) -> bool:
    root = job.output_dir / method
    required = ("source_only_predictions.csv", "metrics_by_subject.csv", "metrics_overall.json")
    if not all((root / name).is_file() for name in required):
        return False
    checkpoint = job.psdnorm_checkpoint if method == "psdnorm" else job.cmmn_checkpoint
    try:
        payload = json.loads((root / "metrics_overall.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        payload.get("method") == "source_only"
        and Path(payload.get("checkpoint", "")).resolve() == checkpoint
        and Path(payload.get("target_manifest", "")).resolve() == job.manifest
    )


def pasf_complete(job: Job) -> bool:
    root = job.output_dir / "pasf"
    required = (
        "corrected_predictions.csv",
        "source_only_predictions.csv",
        "recording_diagnostics.csv",
        "metrics_overall.json",
    )
    if not all((root / name).is_file() for name in required):
        return False
    try:
        payload = json.loads((root / "metrics_overall.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        payload.get("method") == "pasf_shared_energy_adaptive_strength_v1"
        and int(payload.get("seed", -1)) == job.seed
        and not bool(payload.get("source_prior"))
        and Path(payload.get("checkpoint", "")).resolve() == job.ordinary_checkpoint
        and Path(payload.get("target_manifest", "")).resolve() == job.manifest
        and Path(payload.get("source_predictions", "")).resolve()
        == (job.output_dir / "source/source_only_predictions.csv").resolve()
    )


def tta_complete(job: Job) -> bool:
    root = job.output_dir / "tta"
    required = (
        "metrics_overall.json",
        "bn_stats_metrics_by_subject.csv",
        "tent_metrics_by_subject.csv",
        "eata_metrics_by_subject.csv",
        "sar_metrics_by_subject.csv",
    )
    if not all((root / name).is_file() for name in required):
        return False
    try:
        payload = json.loads((root / "metrics_overall.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    protocol = payload.get("protocol", {})
    return (
        payload.get("experiment") == "lodo4_tta_baselines_multiseed"
        and int(payload.get("model_seed", -1)) == job.seed
        and Path(payload.get("checkpoint", "")).resolve() == job.ordinary_checkpoint
        and Path(payload.get("manifest", "")).resolve() == job.manifest
        and int(protocol.get("batch_size", -1)) == 32
        and protocol.get("adaptation_scope") == "subject_reset"
        and protocol.get("prediction_timing") == "post_update"
    )


def source_command(job: Job, python: Path, checkpoint: Path, output_name: str) -> list[str]:
    return [
        str(python),
        str(PROJECT_ROOT / "scripts/evaluate_checkpoint_target.py"),
        "--checkpoint",
        str(checkpoint),
        "--target-manifest",
        str(job.manifest),
        "--target-name",
        job.setting,
        "--output-dir",
        str(job.output_dir / output_name),
        "--device",
        "cuda",
        "--batch-size",
        "32",
        "--num-workers",
        "0",
        "--aggregation",
        "subject_mean",
        "--seed",
        str(job.seed),
    ]


def pasf_command(job: Job, python: Path) -> list[str]:
    return [
        str(python),
        str(PROJECT_ROOT / "scripts/materialize_pasf_shared_energy_curves.py"),
        "--checkpoint",
        str(job.ordinary_checkpoint),
        "--artifact",
        str(job.artifact),
        "--target-manifest",
        str(job.manifest),
        "--source-predictions",
        str(job.output_dir / "source/source_only_predictions.csv"),
        "--output-dir",
        str(job.output_dir / "pasf"),
        "--batch-size",
        "32",
        "--device",
        "cuda",
        "--max-correction-db",
        "12",
        "--ridge",
        "0.001",
        "--smoothness",
        "1.0",
        "--coefficient-prior-weight",
        "0",
        "--welch-nperseg",
        "512",
        "--max-target-records",
        "0",
        "--seed",
        str(job.seed),
    ]


def tta_command(job: Job, python: Path) -> list[str]:
    return [
        str(python),
        str(PROJECT_ROOT / "scripts/evaluate_lodo_tta_baselines.py"),
        "--checkpoint",
        str(job.ordinary_checkpoint),
        "--manifest",
        str(job.manifest),
        "--source-predictions",
        str(job.output_dir / "source/source_only_predictions.csv"),
        "--output-dir",
        str(job.output_dir / "tta"),
        "--model-seed",
        str(job.seed),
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
        "cuda",
    ]


def wait_for_cmmn(status: dict[str, object], status_path: Path, poll_seconds: float) -> None:
    upstream = PROJECT_ROOT / "runs/usleep_cmmn_lodo4_multiseed/status.json"
    while True:
        if not upstream.is_file():
            raise FileNotFoundError(upstream)
        payload = json.loads(upstream.read_text(encoding="utf-8"))
        state = payload.get("state")
        status["state"] = "waiting_for_cmmn"
        status["upstream_cmmn_state"] = state
        status["updated_at"] = now_iso()
        atomic_json(status_path, status)
        if state == "complete":
            return
        if state == "failed":
            raise RuntimeError("the prerequisite CMMN five-seed queue failed")
        time.sleep(poll_seconds)


def run_stage(
    *,
    job: Job,
    stage: str,
    command: list[str],
    complete: bool,
    status: dict[str, object],
    status_path: Path,
) -> None:
    job.output_dir.mkdir(parents=True, exist_ok=True)
    stage_root = job.output_dir / stage
    stage_root.mkdir(parents=True, exist_ok=True)
    command_path = stage_root / "command.json"
    if not command_path.is_file():
        atomic_json(command_path, command)
    if complete:
        return
    status["state"] = "running"
    status["current_job"] = job.key
    status["current_stage"] = stage
    status["updated_at"] = now_iso()
    atomic_json(status_path, status)
    with (stage_root / "stdout.log").open("w", encoding="utf-8") as stdout, (
        stage_root / "stderr.log"
    ).open("w", encoding="utf-8") as stderr:
        result = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=stdout,
            stderr=stderr,
            check=False,
        )
    if result.returncode != 0:
        raise RuntimeError(
            f"{job.key} {stage} failed with exit code {result.returncode}; "
            f"see {stage_root / 'stderr.log'}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/shared_energy_cross_channel_multiseed"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--poll-seconds", type=float, default=30.0)
    parser.add_argument("--skip-cmmn-wait", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.poll_seconds <= 0.0 or args.poll_seconds > 60.0:
        raise ValueError("--poll-seconds must be in (0, 60]")
    if len(set(args.seeds)) != len(args.seeds):
        raise ValueError("--seeds must not contain duplicates")
    python = args.python.resolve()
    output_root = (
        args.output_root.resolve()
        if args.output_root.is_absolute()
        else (PROJECT_ROOT / args.output_root).resolve()
    )
    jobs = build_jobs(output_root, args.seeds)
    if args.dry_run:
        payload = {
            job.key: {
                "manifest": str(job.manifest),
                "ordinary_checkpoint": str(job.ordinary_checkpoint),
                "psdnorm_checkpoint": str(job.psdnorm_checkpoint),
                "cmmn_checkpoint": str(job.cmmn_checkpoint),
                "artifact": str(job.artifact),
            }
            for job in jobs
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "status.json"
    status: dict[str, object] = {
        "state": "starting",
        "started_at": now_iso(),
        "updated_at": now_iso(),
        "seeds": list(args.seeds),
        "settings": [setting for setting, _, _ in SETTINGS],
        "total_jobs": len(jobs),
        "current_job": None,
        "current_stage": None,
        "completed_jobs": [],
        "protocol": {
            "synthetic_corruption": False,
            "pasf": "shared_energy_adaptive_gamma_no_prior",
            "batch_size": 32,
            "tta_scope": "subject_reset",
            "tta_prediction_timing": "post_update",
        },
    }
    atomic_json(status_path, status)
    try:
        if not args.skip_cmmn_wait:
            wait_for_cmmn(status, status_path, float(args.poll_seconds))
        for job in jobs:
            for label, path in (
                ("python", python),
                ("manifest", job.manifest),
                ("ordinary checkpoint", job.ordinary_checkpoint),
                ("PSDNorm checkpoint", job.psdnorm_checkpoint),
                ("CMMN checkpoint", job.cmmn_checkpoint),
                ("PASF artifact", job.artifact),
            ):
                if not path.is_file():
                    raise FileNotFoundError(f"{job.key} {label}: {path}")

            run_stage(
                job=job,
                stage="source",
                command=source_command(job, python, job.ordinary_checkpoint, "source"),
                complete=source_complete(job),
                status=status,
                status_path=status_path,
            )
            if not source_complete(job):
                raise RuntimeError(f"{job.key} source output failed validation")
            run_stage(
                job=job,
                stage="pasf",
                command=pasf_command(job, python),
                complete=pasf_complete(job),
                status=status,
                status_path=status_path,
            )
            if not pasf_complete(job):
                raise RuntimeError(f"{job.key} PASF output failed validation")
            run_stage(
                job=job,
                stage="tta",
                command=tta_command(job, python),
                complete=tta_complete(job),
                status=status,
                status_path=status_path,
            )
            if not tta_complete(job):
                raise RuntimeError(f"{job.key} TTA output failed validation")
            for method, checkpoint in (
                ("psdnorm", job.psdnorm_checkpoint),
                ("cmmn", job.cmmn_checkpoint),
            ):
                run_stage(
                    job=job,
                    stage=method,
                    command=source_command(job, python, checkpoint, method),
                    complete=input_baseline_complete(job, method),
                    status=status,
                    status_path=status_path,
                )
                if not input_baseline_complete(job, method):
                    raise RuntimeError(f"{job.key} {method} output failed validation")
            completed = list(status["completed_jobs"])
            if job.key not in completed:
                completed.append(job.key)
            status["completed_jobs"] = completed
            status["updated_at"] = now_iso()
            atomic_json(status_path, status)

        status["state"] = "summarizing"
        status["current_job"] = None
        status["current_stage"] = "cross_channel_summary"
        status["updated_at"] = now_iso()
        atomic_json(status_path, status)
        subprocess.run(
            [
                str(python),
                str(PROJECT_ROOT / "scripts/summarize_shared_energy_cross_channel_multiseed.py"),
                "--run-root",
                str(output_root),
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
        subprocess.run(
            [
                str(python),
                str(PROJECT_ROOT / "scripts/summarize_normal_subject_negative_transfer.py"),
                "--output-dir",
                str(output_root / "normal_subject_negative_transfer"),
                "--bootstrap-samples",
                "5000",
            ],
            cwd=PROJECT_ROOT,
            check=True,
        )
        status["state"] = "complete"
        status["current_stage"] = None
        status["completed_at"] = now_iso()
        status["updated_at"] = now_iso()
        atomic_json(status_path, status)
        return 0
    except Exception as error:
        status["state"] = "failed"
        status["error"] = str(error)
        status["failed_at"] = now_iso()
        status["updated_at"] = now_iso()
        atomic_json(status_path, status)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
