from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class ExperimentSection:
    name: str
    seed: int
    output_dir: str


@dataclass
class DataSection:
    source_train_manifest: str
    source_val_manifest: str
    target_test_manifest: str
    signal_key: str = "x"
    label_key: str = "y"
    input_channels: int = 1
    input_samples: int = 3000
    batch_size: int = 64
    target_batch_size: int = 64
    num_workers: int = 0


@dataclass
class ModelSection:
    name: str = "simple_sleep_cnn"
    num_classes: int = 5
    channels: tuple[int, ...] = (32, 64, 128)
    kernel_sizes: tuple[int, ...] = (9, 7, 5)
    dropout: float = 0.25
    blocks_per_stage: int = 2


@dataclass
class TrainingSection:
    epochs: int = 10
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    device: str = "cuda"
    checkpoint_path: str | None = None


@dataclass
class TentSection:
    enabled: bool = True
    learning_rate: float = 1e-4
    steps_per_batch: int = 1
    episodic: bool = False
    bn_affine_only: bool = True


@dataclass
class ExperimentConfig:
    experiment: ExperimentSection
    data: DataSection
    model: ModelSection
    training: TrainingSection
    tent: TentSection
    config_path: Path | None = None

    @property
    def output_dir(self) -> Path:
        path = Path(self.experiment.output_dir)
        if path.is_absolute():
            return path.resolve()
        return (PROJECT_ROOT / path).resolve()

    def resolve_path(self, value: str | None) -> Path | None:
        if value is None:
            return None
        path = Path(value)
        if path.is_absolute():
            return path
        candidates = [
            (self.config_path.parent / path).resolve() if self.config_path else None,
            (PROJECT_ROOT / path).resolve(),
        ]
        for candidate in candidates:
            if candidate is not None and candidate.exists():
                return candidate
        return (PROJECT_ROOT / path).resolve()


def _tuple_from_section(section: dict[str, Any], key: str) -> tuple[int, ...]:
    value = section.get(key)
    if value is None:
        raise ValueError(f"Missing required key: {key}")
    return tuple(int(v) for v in value)


def load_experiment_config(path: str | Path) -> ExperimentConfig:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    experiment = raw["experiment"]
    data = raw["data"]
    model = raw["model"]
    training = raw["training"]
    tent = raw["tent"]

    cfg = ExperimentConfig(
        experiment=ExperimentSection(
            name=str(experiment["name"]),
            seed=int(experiment.get("seed", 42)),
            output_dir=str(experiment["output_dir"]),
        ),
        data=DataSection(
            source_train_manifest=str(data["source_train_manifest"]),
            source_val_manifest=str(data["source_val_manifest"]),
            target_test_manifest=str(data["target_test_manifest"]),
            signal_key=str(data.get("signal_key", "x")),
            label_key=str(data.get("label_key", "y")),
            input_channels=int(data.get("input_channels", 1)),
            input_samples=int(data.get("input_samples", 3000)),
            batch_size=int(data.get("batch_size", 64)),
            target_batch_size=int(data.get("target_batch_size", data.get("batch_size", 64))),
            num_workers=int(data.get("num_workers", 0)),
        ),
        model=ModelSection(
            name=str(model.get("name", "simple_sleep_cnn")),
            num_classes=int(model.get("num_classes", 5)),
            channels=_tuple_from_section(model, "channels"),
            kernel_sizes=_tuple_from_section(model, "kernel_sizes"),
            dropout=float(model.get("dropout", 0.25)),
            blocks_per_stage=int(model.get("blocks_per_stage", 2)),
        ),
        training=TrainingSection(
            epochs=int(training.get("epochs", 10)),
            learning_rate=float(training.get("learning_rate", 1e-3)),
            weight_decay=float(training.get("weight_decay", 1e-4)),
            device=str(training.get("device", "cuda")),
            checkpoint_path=training.get("checkpoint_path"),
        ),
        tent=TentSection(
            enabled=bool(tent.get("enabled", True)),
            learning_rate=float(tent.get("learning_rate", 1e-4)),
            steps_per_batch=int(tent.get("steps_per_batch", 1)),
            episodic=bool(tent.get("episodic", False)),
            bn_affine_only=bool(tent.get("bn_affine_only", True)),
        ),
        config_path=config_path,
    )
    return cfg
