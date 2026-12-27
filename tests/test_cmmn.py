from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import fft as scipy_fft
from scipy import signal as scipy_signal

from tentsleep.cmmn import (
    CMMNArtifact,
    CMMNRecordTransform,
    CMMNSourceDomain,
    apply_cmmn,
    estimate_cmmn_psd,
    fit_cmmn_artifact,
    fit_cmmn_artifact_from_manifests,
    wasserstein_psd_barycenter,
)
from tentsleep.data.npz import SleepSequenceDataset
from tentsleep.lodo_config import load_lodo_experiment_config


def test_wasserstein_psd_barycenter_matches_closed_form() -> None:
    psds = np.asarray(
        [
            [[1.0, 4.0, 9.0]],
            [[9.0, 16.0, 25.0]],
        ]
    )
    expected = np.square((np.sqrt(psds[0]) + np.sqrt(psds[1])) / 2.0)
    np.testing.assert_allclose(wasserstein_psd_barycenter(psds), expected)


def test_apply_cmmn_matches_reference_algorithm() -> None:
    rng = np.random.default_rng(7)
    sources = [
        CMMNSourceDomain("a", rng.normal(size=(4, 2, 256)).astype(np.float32)),
        CMMNSourceDomain("b", (2.5 * rng.normal(size=(3, 2, 256))).astype(np.float32)),
    ]
    target = (0.4 * rng.normal(size=(5, 2, 256))).astype(np.float32)
    artifact = fit_cmmn_artifact(sources, filter_size=64, sampling_rate=100, reg=1e-12)
    actual = apply_cmmn(target, artifact)

    source_psds = []
    for source in sources:
        continuous = source.signal.transpose(1, 0, 2).reshape(2, -1)
        source_psds.append(
            scipy_signal.welch(continuous, fs=100, nperseg=64, axis=-1)[1]
        )
    barycenter = np.square(np.mean(np.sqrt(np.stack(source_psds)), axis=0))
    target_continuous = target.transpose(1, 0, 2).reshape(2, -1)
    target_psd = scipy_signal.welch(
        target_continuous, fs=100, nperseg=64, axis=-1
    )[1]
    gain = np.sqrt(barycenter) / np.sqrt(target_psd)
    impulse = np.fft.fftshift(scipy_fft.irfft(gain, n=64, axis=-1), axes=-1)
    corrected = np.stack(
        [np.convolve(target_continuous[c], impulse[c], mode="same") for c in range(2)]
    )
    expected = corrected.reshape(2, 5, 256).transpose(1, 0, 2).astype(np.float32)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)


def test_artifact_round_trip(tmp_path: Path) -> None:
    rng = np.random.default_rng(11)
    artifact = fit_cmmn_artifact(
        [CMMNSourceDomain("recording", rng.normal(size=(3, 1, 128)))],
        filter_size=32,
        metadata={"purpose": "test"},
    )
    loaded = CMMNArtifact.load(artifact.save(tmp_path / "artifact.npz"))
    np.testing.assert_array_equal(loaded.barycenter_psd, artifact.barycenter_psd)
    np.testing.assert_array_equal(loaded.frequency_hz, artifact.frequency_hz)
    assert loaded.source_domain_keys == ("recording",)
    assert loaded.metadata["purpose"] == "test"


def test_manifest_fit_uses_signals_only_and_dataset_transform(tmp_path: Path) -> None:
    rng = np.random.default_rng(19)
    source_path = tmp_path / "source.npz"
    target_path = tmp_path / "target.npz"
    source_x = rng.normal(size=(5, 128)).astype(np.float32)
    target_x = rng.normal(size=(4, 128)).astype(np.float32)
    np.savez(source_path, x=source_x, y=np.arange(5) % 5)
    np.savez(target_path, x=target_x, y=np.arange(4) % 5)
    source_manifest = tmp_path / "source.csv"
    target_manifest = tmp_path / "target.csv"
    pd.DataFrame(
        [{"path": source_path.name, "domain": "src", "subject_id": "s", "recording_id": "r"}]
    ).to_csv(source_manifest, index=False)
    pd.DataFrame(
        [{"path": target_path.name, "domain": "tgt", "subject_id": "t", "recording_id": "q"}]
    ).to_csv(target_manifest, index=False)

    artifact = fit_cmmn_artifact_from_manifests(
        [source_manifest],
        signal_key="x",
        n_channels=1,
        input_samples=128,
        signal_scales={},
        normalize_mode="none",
        filter_size=32,
        sampling_rate=100,
    )
    assert artifact.source_domain_keys == ("src/s/r",)
    expected_source_psd = estimate_cmmn_psd(source_x, filter_size=32, sampling_rate=100)
    np.testing.assert_allclose(artifact.barycenter_psd, expected_source_psd)

    transform = CMMNRecordTransform(artifact, n_channels=1, input_samples=128)
    dataset = SleepSequenceDataset(
        target_manifest,
        input_channels=1,
        input_samples=128,
        n_periods=3,
        sequence_stride=3,
        record_transform=transform,
    )
    transformed = apply_cmmn(target_x, artifact)
    np.testing.assert_allclose(dataset._load_signal_only(0), transformed[:, None, :])
    assert dataset.get_unlabeled_item(0)["x"].shape == (3, 1, 128)


def test_lodo_config_parses_cmmn_section(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
experiment: {name: test, seed: 42, output_dir: runs/test}
data:
  train_manifests: [train.csv]
  val_manifests: []
  target_test_manifest: target.csv
model: {name: usleep_official}
train: {selection_mode: fixed_epochs, epochs: 1}
cmmn:
  enabled: true
  filter_size: 256
  reg: 1.0e-10
  domain_unit: recording
""".strip(),
        encoding="utf-8",
    )
    cfg = load_lodo_experiment_config(config_path)
    assert cfg.cmmn.enabled is True
    assert cfg.cmmn.filter_size == 256
    assert cfg.cmmn.reg == 1e-10
    assert cfg.cmmn.domain_unit == "recording"
