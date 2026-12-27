from __future__ import annotations

import json
from pathlib import Path

from scripts.run_pasf_shared_energy_multiseed import build_jobs, is_job_complete


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_build_jobs_creates_five_by_four_matrix(tmp_path) -> None:
    jobs = build_jobs(PROJECT_ROOT, tmp_path, (7, 17, 23, 42, 1337))

    assert len(jobs) == 20
    assert len({job.output_dir for job in jobs}) == 20
    assert {(job.seed, job.target) for job in jobs} == {
        (seed, target)
        for seed in (7, 17, 23, 42, 1337)
        for target in ("hmc", "isruc", "shhs_ahi_lt5", "sleepedf")
    }
    assert "lodo4_full" in str(next(job for job in jobs if job.seed == 42).checkpoint)
    assert "lodo4_full_multiseed" in str(next(job for job in jobs if job.seed == 7).checkpoint)


def test_build_jobs_accepts_explicit_checkpoint_root(tmp_path) -> None:
    checkpoint_root = tmp_path / "cnn_transformer"
    job = build_jobs(
        PROJECT_ROOT,
        tmp_path / "outputs",
        (23,),
        ("isruc",),
        checkpoint_root,
    )[0]
    assert job.checkpoint == checkpoint_root / "seed23" / "isruc" / "best.ckpt"
    assert job.source_predictions == (
        checkpoint_root / "seed23" / "isruc" / "target_source_only_predictions.csv"
    )


def test_is_job_complete_checks_seed_checkpoint_and_protocol(tmp_path) -> None:
    job = build_jobs(PROJECT_ROOT, tmp_path, (7,), ("hmc",))[0]
    job.output_dir.mkdir(parents=True)
    for name in (
        "nuisance_curves.csv",
        "recording_diagnostics.csv",
        "source_only_predictions.csv",
        "corrected_predictions.csv",
    ):
        (job.output_dir / name).write_text("x", encoding="utf-8")
    summary = {
        "method": "pasf_shared_energy_adaptive_strength_v1",
        "seed": 7,
        "checkpoint": str(job.checkpoint),
        "source_predictions": str(job.source_predictions),
        "source_prior": False,
    }
    (job.output_dir / "metrics_overall.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )

    assert is_job_complete(job)
    summary["seed"] = 42
    (job.output_dir / "metrics_overall.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    assert not is_job_complete(job)
