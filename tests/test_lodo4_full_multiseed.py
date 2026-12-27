from __future__ import annotations

import tempfile
from pathlib import Path

import yaml

from scripts.run_lodo4_full_multiseed import build_jobs, is_job_complete


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_build_jobs_creates_unique_four_by_four_matrix() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        output_root = Path(tmp) / "runs"
        seeds = (7, 17, 23, 1337)

        jobs = build_jobs(PROJECT_ROOT, output_root, seeds)

        assert len(jobs) == 16
        assert {(job.seed, job.target) for job in jobs} == {
            (seed, target)
            for seed in seeds
            for target in ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
        }
        assert len({job.output_dir for job in jobs}) == 16
        for job in jobs:
            command = job.command(Path("python.exe"), PROJECT_ROOT)
            assert command[command.index("--seed") + 1] == str(job.seed)
            assert Path(command[command.index("--output-dir") + 1]) == job.output_dir
            assert Path(command[command.index("--config") + 1]) == job.config
            assert job.output_dir == output_root / f"seed{job.seed}" / job.target


def test_is_job_complete_requires_all_artifacts_and_matching_saved_seed() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        output_root = Path(tmp) / "runs"
        job = build_jobs(PROJECT_ROOT, output_root, (17,))[0]
        job.output_dir.mkdir(parents=True)

        assert not is_job_complete(job)
        for name in ("best.ckpt", "training_summary.json", "target_source_only_metrics.json"):
            (job.output_dir / name).write_text("{}", encoding="utf-8")
        (job.output_dir / "config.yaml").write_text(
            yaml.safe_dump({"experiment": {"seed": 42}}),
            encoding="utf-8",
        )
        assert not is_job_complete(job)

        (job.output_dir / "config.yaml").write_text(
            yaml.safe_dump({"experiment": {"seed": 17}}),
            encoding="utf-8",
        )
        assert is_job_complete(job)

