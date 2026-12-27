from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from tentsleep.config import ExperimentConfig

PROJECT_ROOT = Path(__file__).resolve().parents[3]
IGNORE_INDEX = -100

RecordTransform = Callable[..., np.ndarray]


def prepare_record_signal(
    signal: np.ndarray,
    *,
    domain: str,
    signal_scales: dict[str, float] | None = None,
    normalize_mode: str = "none",
) -> np.ndarray:
    """Apply the dataset's deterministic pre-model signal preprocessing."""

    values = np.asarray(signal).astype(np.float32, copy=False)
    scales = {str(key).lower(): float(value) for key, value in (signal_scales or {}).items()}
    mode = str(normalize_mode).lower()
    if mode not in {"none", "per_record_zscore", "per_epoch_zscore"}:
        raise ValueError(f"Unsupported normalize_mode: {normalize_mode}")
    signal_scale = scales.get(str(domain).lower(), 1.0)
    if signal_scale != 1.0:
        values = values * signal_scale
    if mode == "per_record_zscore":
        if values.ndim == 2:
            axes = (0, 1)
        elif values.ndim == 3:
            axes = (0, 2)
        else:
            raise ValueError(f"Expected record signal with 2 or 3 dimensions, got {values.shape}")
        mean = values.mean(axis=axes, keepdims=True, dtype=np.float64)
        std = values.std(axis=axes, keepdims=True, dtype=np.float64)
        values = ((values - mean) / np.maximum(std, 1e-6)).astype(np.float32, copy=False)
    elif mode == "per_epoch_zscore":
        if values.ndim == 2:
            axes = (1,)
        elif values.ndim == 3:
            axes = (2,)
        else:
            raise ValueError(f"Expected record signal with 2 or 3 dimensions, got {values.shape}")
        mean = values.mean(axis=axes, keepdims=True, dtype=np.float64)
        std = values.std(axis=axes, keepdims=True, dtype=np.float64)
        values = ((values - mean) / np.maximum(std, 1e-6)).astype(np.float32, copy=False)
    return values


def load_npz_with_retry(path: Path, *, allow_pickle: bool = False, retries: int = 3, delay_sec: float = 0.2):
    last_error = None
    for attempt in range(retries):
        try:
            return np.load(path, allow_pickle=allow_pickle)
        except Exception as exc:  # pragma: no cover - defensive IO retry
            last_error = exc
            if attempt + 1 >= retries:
                raise
            time.sleep(delay_sec)
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"Failed to load NPZ file: {path}")


@dataclass
class ManifestRecord:
    path: Path
    domain: str
    subject_id: str
    recording_id: str


class _BaseSleepDataset(Dataset):
    def __init__(
        self,
        manifest_path: str | Path,
        signal_key: str = "x",
        label_key: str = "y",
        input_channels: int = 1,
        input_samples: int = 3000,
        signal_scales: dict[str, float] | None = None,
        normalize_mode: str = "none",
        record_transform: RecordTransform | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path).resolve()
        self.signal_key = signal_key
        self.label_key = label_key
        self.input_channels = int(input_channels)
        self.input_samples = int(input_samples)
        self.signal_scales = {str(key).lower(): float(value) for key, value in (signal_scales or {}).items()}
        self.normalize_mode = str(normalize_mode).lower()
        if self.normalize_mode not in {"none", "per_record_zscore", "per_epoch_zscore"}:
            raise ValueError(f"Unsupported normalize_mode: {normalize_mode}")
        self.record_transform = record_transform
        self.records = self._load_manifest()
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._signal_only_cache: dict[int, np.ndarray] = {}

    def _load_manifest(self) -> list[ManifestRecord]:
        frame = pd.read_csv(self.manifest_path)
        required = {"path"}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"Manifest {self.manifest_path} is missing columns: {sorted(missing)}")

        records: list[ManifestRecord] = []
        for row in frame.itertuples(index=False):
            raw_path = Path(getattr(row, "path"))
            if raw_path.is_absolute():
                resolved = raw_path
            else:
                candidates = [
                    (self.manifest_path.parent / raw_path).resolve(),
                    (PROJECT_ROOT / raw_path).resolve(),
                ]
                resolved = next((candidate for candidate in candidates if candidate.exists()), candidates[0])
            records.append(
                ManifestRecord(
                    path=resolved,
                    domain=str(getattr(row, "domain", getattr(row, "dataset", "unknown"))),
                    subject_id=str(getattr(row, "subject_id", "unknown")),
                    recording_id=str(getattr(row, "recording_id", getattr(row, "subject_id", raw_path.stem))),
                )
            )
        return records

    def _prepare_signal(self, signal: np.ndarray, *, domain: str) -> np.ndarray:
        return prepare_record_signal(
            signal,
            domain=domain,
            signal_scales=self.signal_scales,
            normalize_mode=self.normalize_mode,
        )

    def _transform_record(self, signal: np.ndarray, record: ManifestRecord) -> np.ndarray:
        if self.record_transform is None:
            return signal
        transformed = self.record_transform(
            signal,
            domain=record.domain,
            subject_id=record.subject_id,
            recording_id=record.recording_id,
        )
        return np.asarray(transformed, dtype=np.float32)

    def _load_record(self, record_idx: int) -> tuple[np.ndarray, np.ndarray]:
        if record_idx not in self._cache:
            record = self.records[record_idx]
            with load_npz_with_retry(record.path, allow_pickle=False) as payload:
                signal = self._signal_only_cache.get(record_idx)
                if signal is None:
                    signal = payload[self.signal_key]
                label = payload[self.label_key]
            if record_idx not in self._signal_only_cache:
                signal = self._prepare_signal(signal, domain=record.domain)
                signal = self._transform_record(signal, record)
            self._cache[record_idx] = (signal, label)
        return self._cache[record_idx]

    def _load_signal_only(self, record_idx: int) -> np.ndarray:
        """Load signal data without accessing the NPZ label member."""
        if record_idx in self._cache:
            return self._cache[record_idx][0]
        if record_idx not in self._signal_only_cache:
            record = self.records[record_idx]
            with load_npz_with_retry(record.path, allow_pickle=False) as payload:
                signal = payload[self.signal_key]
            signal = self._prepare_signal(signal, domain=record.domain)
            signal = self._transform_record(signal, record)
            self._signal_only_cache[record_idx] = signal
        return self._signal_only_cache[record_idx]

    def _normalize_epoch_array(self, x: np.ndarray) -> np.ndarray:
        if x.ndim == 1:
            x = x[None, :]
        if x.ndim != 2:
            raise ValueError(f"Expected epoch shape (C, T) or (T,), got {x.shape}")

        x = x[: self.input_channels, : self.input_samples]
        if x.shape[0] < self.input_channels:
            pad_channels = self.input_channels - x.shape[0]
            x = np.pad(x, ((0, pad_channels), (0, 0)))
        if x.shape[1] < self.input_samples:
            pad_samples = self.input_samples - x.shape[1]
            x = np.pad(x, ((0, 0), (0, pad_samples)))
        return x.astype(np.float32, copy=False)


class SleepEpochDataset(_BaseSleepDataset):
    """Manifest-driven dataset that expands record-level NPZ files to single epochs."""

    def __init__(
        self,
        manifest_path: str | Path,
        signal_key: str = "x",
        label_key: str = "y",
        input_channels: int = 1,
        input_samples: int = 3000,
        signal_scales: dict[str, float] | None = None,
        normalize_mode: str = "none",
        record_transform: RecordTransform | None = None,
    ) -> None:
        super().__init__(
            manifest_path=manifest_path,
            signal_key=signal_key,
            label_key=label_key,
            input_channels=input_channels,
            input_samples=input_samples,
            signal_scales=signal_scales,
            normalize_mode=normalize_mode,
            record_transform=record_transform,
        )
        self.index = self._build_index()

    def _build_index(self) -> list[tuple[int, int]]:
        index: list[tuple[int, int]] = []
        for record_idx, _record in enumerate(self.records):
            signal, _ = self._load_record(record_idx)
            num_epochs = int(signal.shape[0])
            index.extend((record_idx, epoch_idx) for epoch_idx in range(num_epochs))
        return index

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor | str]:
        record_idx, epoch_idx = self.index[item]
        record = self.records[record_idx]
        signal, label = self._load_record(record_idx)

        x = self._normalize_epoch_array(signal[epoch_idx])
        y = int(label[epoch_idx])

        return {
            "x": torch.tensor(x, dtype=torch.float32),
            "y": torch.tensor(y, dtype=torch.long),
            "domain": record.domain,
            "subject_id": record.subject_id,
            "recording_id": record.recording_id,
            "epoch_idx": torch.tensor(epoch_idx, dtype=torch.long),
            "valid_mask": torch.tensor(True, dtype=torch.bool),
        }


class SleepSequenceDataset(_BaseSleepDataset):
    """Sequence dataset for U-Sleep-style multi-epoch dense sleep staging."""

    def __init__(
        self,
        manifest_path: str | Path,
        signal_key: str = "x",
        label_key: str = "y",
        input_channels: int = 1,
        input_samples: int = 3000,
        *,
        n_periods: int = 35,
        sequence_stride: int | None = None,
        signal_scales: dict[str, float] | None = None,
        normalize_mode: str = "none",
        record_transform: RecordTransform | None = None,
    ) -> None:
        super().__init__(
            manifest_path=manifest_path,
            signal_key=signal_key,
            label_key=label_key,
            input_channels=input_channels,
            input_samples=input_samples,
            signal_scales=signal_scales,
            normalize_mode=normalize_mode,
            record_transform=record_transform,
        )
        if n_periods < 1:
            raise ValueError("n_periods must be >= 1")
        self.n_periods = int(n_periods)
        self.sequence_stride = int(sequence_stride or n_periods)
        if self.sequence_stride < 1:
            raise ValueError("sequence_stride must be >= 1")
        self.index = self._build_index()

    def _build_index(self) -> list[tuple[int, int]]:
        index: list[tuple[int, int]] = []
        for record_idx, _record in enumerate(self.records):
            signal = self._load_signal_only(record_idx)
            num_epochs = int(signal.shape[0])
            for start_idx in range(0, num_epochs, self.sequence_stride):
                index.append((record_idx, start_idx))
        return index

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, item: int) -> dict[str, torch.Tensor | str]:
        record_idx, start_idx = self.index[item]
        record = self.records[record_idx]
        signal, label = self._load_record(record_idx)

        stop_idx = min(start_idx + self.n_periods, int(signal.shape[0]))
        epochs = [self._normalize_epoch_array(epoch) for epoch in signal[start_idx:stop_idx]]
        x = np.stack(epochs, axis=0) if epochs else np.zeros(
            (0, self.input_channels, self.input_samples),
            dtype=np.float32,
        )
        y = label[start_idx:stop_idx].astype(np.int64, copy=False)
        valid_mask = np.ones(y.shape[0], dtype=bool)
        epoch_indices = np.arange(start_idx, stop_idx, dtype=np.int64)

        if x.shape[0] < self.n_periods:
            pad_periods = self.n_periods - x.shape[0]
            x = np.pad(x, ((0, pad_periods), (0, 0), (0, 0)))
            y = np.pad(y, (0, pad_periods), constant_values=IGNORE_INDEX)
            valid_mask = np.pad(valid_mask, (0, pad_periods), constant_values=False)
            epoch_indices = np.pad(epoch_indices, (0, pad_periods), constant_values=-1)

        return {
            "x": torch.tensor(x, dtype=torch.float32),
            "y": torch.tensor(y, dtype=torch.long),
            "valid_mask": torch.tensor(valid_mask, dtype=torch.bool),
            "domain": record.domain,
            "subject_id": record.subject_id,
            "recording_id": record.recording_id,
            "epoch_idx": torch.tensor(epoch_indices, dtype=torch.long),
        }

    def get_unlabeled_item(self, item: int) -> dict[str, torch.Tensor | str]:
        """Return the same model input/metadata without loading target labels."""
        record_idx, start_idx = self.index[item]
        record = self.records[record_idx]
        signal = self._load_signal_only(record_idx)
        stop_idx = min(start_idx + self.n_periods, int(signal.shape[0]))
        epochs = [self._normalize_epoch_array(epoch) for epoch in signal[start_idx:stop_idx]]
        x = np.stack(epochs, axis=0) if epochs else np.zeros(
            (0, self.input_channels, self.input_samples), dtype=np.float32
        )
        valid_mask = np.ones(stop_idx - start_idx, dtype=bool)
        epoch_indices = np.arange(start_idx, stop_idx, dtype=np.int64)
        if x.shape[0] < self.n_periods:
            pad_periods = self.n_periods - x.shape[0]
            x = np.pad(x, ((0, pad_periods), (0, 0), (0, 0)))
            valid_mask = np.pad(valid_mask, (0, pad_periods), constant_values=False)
            epoch_indices = np.pad(epoch_indices, (0, pad_periods), constant_values=-1)
        return {
            "x": torch.tensor(x, dtype=torch.float32),
            "valid_mask": torch.tensor(valid_mask, dtype=torch.bool),
            "domain": record.domain,
            "subject_id": record.subject_id,
            "recording_id": record.recording_id,
            "epoch_idx": torch.tensor(epoch_indices, dtype=torch.long),
        }


def build_dataloaders(cfg: ExperimentConfig) -> dict[str, DataLoader]:
    train_dataset = SleepEpochDataset(
        manifest_path=cfg.resolve_path(cfg.data.source_train_manifest),
        signal_key=cfg.data.signal_key,
        label_key=cfg.data.label_key,
        input_channels=cfg.data.input_channels,
        input_samples=cfg.data.input_samples,
        signal_scales=getattr(cfg.data, "signal_scales", {}),
    )
    val_dataset = SleepEpochDataset(
        manifest_path=cfg.resolve_path(cfg.data.source_val_manifest),
        signal_key=cfg.data.signal_key,
        label_key=cfg.data.label_key,
        input_channels=cfg.data.input_channels,
        input_samples=cfg.data.input_samples,
        signal_scales=getattr(cfg.data, "signal_scales", {}),
    )
    target_dataset = SleepEpochDataset(
        manifest_path=cfg.resolve_path(cfg.data.target_test_manifest),
        signal_key=cfg.data.signal_key,
        label_key=cfg.data.label_key,
        input_channels=cfg.data.input_channels,
        input_samples=cfg.data.input_samples,
        signal_scales=getattr(cfg.data, "signal_scales", {}),
    )

    return {
        "source_train": DataLoader(
            train_dataset,
            batch_size=cfg.data.batch_size,
            shuffle=True,
            num_workers=cfg.data.num_workers,
            pin_memory=True,
        ),
        "source_val": DataLoader(
            val_dataset,
            batch_size=cfg.data.batch_size,
            shuffle=False,
            num_workers=cfg.data.num_workers,
            pin_memory=True,
        ),
        "target_test": DataLoader(
            target_dataset,
            batch_size=cfg.data.target_batch_size,
            shuffle=False,
            num_workers=cfg.data.num_workers,
            pin_memory=True,
        ),
    }
