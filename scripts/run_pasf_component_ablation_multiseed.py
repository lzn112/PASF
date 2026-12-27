from __future__ import annotations

"""Run and summarize the PASF component ablation over five seeds and four targets."""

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


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def parse_ints(value: str) -> tuple[int, ...]:
    return tuple(int(item.strip()) for item in value.split(",") if item.strip())


def parse_strings(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


@dataclass(frozen=True)
class Job:
    seed: int
    target: str
    checkpoint: Path
    predictions: Path
    artifact: Path
    manifest: Path
    output_dir: Path

    @property
    def key(self) -> str:
        return f"seed{self.seed}/{self.target}"

    def command(self, python: Path, *, device: str, batch_size: int) -> list[str]:
        return [
            str(python),
            str(PROJECT_ROOT / "scripts/run_pasf_component_ablation_target.py"),
            "--checkpoint",
            str(self.checkpoint),
            "--artifact",
            str(self.artifact),
            "--target-manifest",
            str(self.manifest),
            "--source-predictions",
            str(self.predictions),
            "--output-dir",
            str(self.output_dir),
            "--device",
            device,
            "--batch-size",
            str(batch_size),
            "--seed",
            str(self.seed),
        ]


def build_jobs(
    output_root: Path,
    checkpoint_root: Path,
    pasf_root: Path,
    seeds: Sequence[int],
    targets: Sequence[str],
) -> list[Job]:
    jobs: list[Job] = []
    for seed in seeds:
        for target in targets:
            source = checkpoint_root / f"seed{seed}" / target
            reference_path = pasf_root / f"seed{seed}" / target / "metrics_overall.json"
            reference = (
                json.loads(reference_path.read_text(encoding="utf-8"))
                if reference_path.is_file()
                else None
            )
            jobs.append(
                Job(
                    seed=int(seed),
                    target=target,
                    checkpoint=(
                        Path(reference["checkpoint"]).resolve()
                        if reference is not None
                        else source / "best.ckpt"
                    ),
                    predictions=(
                        Path(reference["source_predictions"]).resolve()
                        if reference is not None
                        else source / "target_source_only_predictions.csv"
                    ),
                    artifact=(
                        Path(reference["artifact"]).resolve()
                        if reference is not None
                        else (
                            PROJECT_ROOT
                            / "runs/lodo4_full_pasf_cosine_tau05_20260808"
                            / target
                            / "stage_spectral_artifact.npz"
                        )
                    ),
                    manifest=(
                        Path(reference["target_manifest"]).resolve()
                        if reference is not None
                        else PROJECT_ROOT / MANIFESTS[target]
                    ),
                    output_dir=output_root / f"seed{seed}" / target,
                )
            )
    return jobs


def complete(job: Job) -> bool:
    path = job.output_dir / "metrics_overall.json"
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (
        payload.get("experiment") == "pasf_component_ablation_v1"
        and int(payload.get("seed", -1)) == job.seed
        and set(payload.get("metrics", {}))
        == {"marginal", "shared_only", "prevalence_weighted", "no_smoothing"}
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("runs/cnn_transformer_pasf_component_ablation_multiseed"),
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        default=Path("runs/cnn_transformer_lodo4_multiseed"),
    )
    parser.add_argument("--pasf-root", type=Path, default=Path("runs/cnn_transformer_pasf_shared_energy_multiseed"))
    parser.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    parser.add_argument("--targets", default=",".join(TARGETS))
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def resolved(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def main() -> None:
    args = build_parser().parse_args()
    python = args.python.resolve()
    output_root = resolved(args.output_root)
    checkpoint_root = resolved(args.checkpoint_root)
    pasf_root = resolved(args.pasf_root)
    seeds = parse_ints(args.seeds)
    targets = parse_strings(args.targets)
    unknown = sorted(set(targets).difference(TARGETS))
    if unknown:
        raise ValueError(f"unknown targets: {unknown}")
    jobs = build_jobs(output_root, checkpoint_root, pasf_root, seeds, targets)
    missing: list[str] = []
    for job in jobs:
        for label, path in (
            ("checkpoint", job.checkpoint),
            ("source predictions", job.predictions),
            ("artifact", job.artifact),
            ("manifest", job.manifest),
        ):
            if not path.is_file():
                missing.append(f"{job.key} {label}: {path}")
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))

    commands = [
        job.command(python, device=args.device, batch_size=args.batch_size) for job in jobs
    ]
    if args.dry_run:
        print(json.dumps({job.key: command for job, command in zip(jobs, commands)}, indent=2))
        return

    output_root.mkdir(parents=True, exist_ok=True)
    status_path = output_root / "status.json"
    status: dict[str, object] = {
        "state": "running",
        "started_at": now_iso(),
        "updated_at": now_iso(),
        "seeds": list(seeds),
        "targets": list(targets),
        "total_jobs": len(jobs),
        "completed_jobs": [],
        "skipped_jobs": [],
        "failed_jobs": [],
        "current_job": None,
    }
    atomic_json(status_path, status)
    for job, command in zip(jobs, commands):
        if complete(job):
            status["skipped_jobs"].append(job.key)  # type: ignore[union-attr]
            status["updated_at"] = now_iso()
            atomic_json(status_path, status)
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
        if result.returncode != 0 or not complete(job):
            status["failed_jobs"].append(  # type: ignore[union-attr]
                {"job": job.key, "returncode": int(result.returncode)}
            )
            status["state"] = "failed"
            status["updated_at"] = now_iso()
            atomic_json(status_path, status)
            raise RuntimeError(f"{job.key} failed; see {job.output_dir / 'stderr.log'}")
        status["completed_jobs"].append(job.key)  # type: ignore[union-attr]
        status["updated_at"] = now_iso()
        atomic_json(status_path, status)

    status["state"] = "complete"
    status["current_job"] = None
    status["completed_at"] = now_iso()
    status["updated_at"] = now_iso()
    atomic_json(status_path, status)
    subprocess.run(
        [
            str(python),
            str(PROJECT_ROOT / "scripts/summarize_pasf_component_ablation.py"),
            "--run-root",
            str(output_root),
            "--pasf-root",
            str(pasf_root),
            "--seeds",
            ",".join(map(str, seeds)),
            "--targets",
            ",".join(targets),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


if __name__ == "__main__":
    main()
