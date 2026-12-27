from __future__ import annotations

import importlib.util
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = PROJECT_ROOT / "scripts" / "run_cnn_transformer_lodo4_multiseed.py"
SPEC = importlib.util.spec_from_file_location("run_cnn_transformer_lodo4_multiseed", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_five_seed_four_target_matrix_is_unique(tmp_path: Path) -> None:
    jobs = MODULE.build_jobs(PROJECT_ROOT, tmp_path, MODULE.DEFAULT_SEEDS)
    assert len(jobs) == 20
    assert len({job.job_id for job in jobs}) == 20
    assert len({job.output_dir for job in jobs}) == 20
    assert {job.seed for job in jobs} == {7, 17, 23, 42, 1337}
    assert {job.target for job in jobs} == {"hmc", "isruc", "shhs_ahi_lt5", "sleepedf"}


def test_psdnorm_jobs_override_sleepband_normalization(tmp_path: Path) -> None:
    jobs = MODULE.build_jobs(PROJECT_ROOT, tmp_path, [7], method="psdnorm")
    assert len(jobs) == 4
    assert all(job.extra_args == ("--model-norm", "psdnorm") for job in jobs)
    assert all("psdnorm" in job.experiment_name for job in jobs)


def test_cmmn_jobs_share_one_source_artifact_per_target(tmp_path: Path) -> None:
    jobs = MODULE.build_jobs(PROJECT_ROOT, tmp_path, [7, 17], method="cmmn")
    assert len(jobs) == 8
    for target in {job.target for job in jobs}:
        target_jobs = [job for job in jobs if job.target == target]
        artifact_paths = {
            job.extra_args[job.extra_args.index("--cmmn-artifact-path") + 1]
            for job in target_jobs
        }
        assert artifact_paths == {str((tmp_path / "artifacts" / f"{target}.npz").resolve())}
        assert all("--enable-cmmn" in job.extra_args for job in target_jobs)


def test_configs_match_usleep_protocol_except_backbone() -> None:
    pairs = (
        (
            "configs/cnn_transformer_lodo4/train_isruc_shhs_sleepedf_to_hmc.yaml",
            "configs/lodo4_full_train_isruc_shhs_sleepedf_to_hmc_usleep.yaml",
        ),
        (
            "configs/cnn_transformer_lodo4/train_hmc_shhs_sleepedf_to_isruc.yaml",
            "configs/lodo4_full_train_hmc_shhs_sleepedf_to_isruc_usleep.yaml",
        ),
        (
            "configs/cnn_transformer_lodo4/train_hmc_isruc_sleepedf_to_shhs.yaml",
            "configs/lodo4_full_train_hmc_isruc_sleepedf_to_shhs_usleep.yaml",
        ),
        (
            "configs/cnn_transformer_lodo4/train_hmc_isruc_shhs_to_sleepedf.yaml",
            "configs/lodo4_full_train_hmc_isruc_shhs_to_sleepedf_usleep.yaml",
        ),
    )
    for cnn_relative, usleep_relative in pairs:
        cnn = yaml.safe_load((PROJECT_ROOT / cnn_relative).read_text(encoding="utf-8"))
        usleep = yaml.safe_load((PROJECT_ROOT / usleep_relative).read_text(encoding="utf-8"))
        assert cnn["data"] == {**usleep["data"], "normalize_mode": "none"}
        assert cnn["train"] == usleep["train"]
        assert cnn["eval"] == usleep["eval"]
        assert cnn["model"]["name"] == "sleepband_official_1eeg"
        assert cnn["model"]["use_mean_teacher"] is False
