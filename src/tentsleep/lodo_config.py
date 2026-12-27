from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class LodoExperimentSection:
    name: str
    seed: int
    output_dir: str
    protocol: str = "cross_dataset"
    fold: int | None = None


@dataclass
class LodoDataSection:
    train_manifests: tuple[str, ...]
    val_manifests: tuple[str, ...]
    target_test_manifest: str | None = None
    source_test_manifests: tuple[str, ...] = ()
    num_classes: int = 5
    in_channels: int = 1
    sampling_rate: int = 100
    epoch_sec: int = 30
    signal_key: str = "x"
    label_key: str = "y"
    input_samples: int = 3000
    n_periods: int = 1
    sequence_stride: int | None = None
    train_sequence_stride: int | None = None
    val_sequence_stride: int | None = None
    test_sequence_stride: int | None = None
    channel_setting: str | None = None
    montage_setting: str | None = None
    target_dataset: str | None = None
    source_datasets: tuple[str, ...] = ()
    signal_scales: dict[str, float] = field(default_factory=dict)
    normalize_mode: str = "none"


@dataclass
class LodoModelSection:
    name: str = "usleep_official"
    in_channels: int = 1
    num_classes: int = 5
    base_channels: int = 16
    depth: int = 12
    kernel_size: int = 9
    blocks_per_stage: int = 2
    dropout: float = 0.2
    norm: str = "batchnorm"
    channels: tuple[int, ...] | None = None
    kernel_sizes: tuple[int, ...] | None = None
    init_filters: int = 5
    complexity_factor: float = 2.0
    transition_window: int = 1
    activation: str = "elu"
    dense_classifier_activation: str = "tanh"
    psdnorm_filter_size: int = 5
    psdnorm_num_layers: int = 3
    psdnorm_momentum: float = 0.01
    psdnorm_reg: float = 1e-5
    psdnorm_bias_learnable: bool = False
    psdnorm_target_learnable: bool = False
    psdnorm_detrend: bool = False
    psdnorm_whitening: bool = False
    sleepdg_alignment_weight: float = 1.0
    sleepdg_reconstruction_weight: float = 1.0
    expert_dim: int = 64
    atom_kernel_size: int = 801
    pooled_bins: int = 120
    temporal_layers: int = 2
    temporal_heads: int = 4
    temporal_ffn_dim: int = 128
    gate_heads: int = 4
    gate_layers: int = 1
    gate_ffn_dim: int = 128
    relative_position_limit: int = 8
    floor_mass: float = 0.02
    initial_dynamic_strength: float = 0.1
    initial_evidence_scale: float = 5.0
    use_absolute_amplitude: bool = False
    use_evidence_strength: bool = False
    initial_evidence_strength: float = 1.0
    epoch_chunk_size: int | None = 64
    d_model: int = 512
    frontend_num_filters: int = 30
    frontend_kernel_size: int = 101
    sleepband_transformer_layers: int = 1
    sleepband_transformer_heads: int = 8
    use_mean_teacher: bool = False
    teacher_momentum: float = 0.999
    consistency_temperature: float = 10.0
    consistency_weight: float = 2.0
    teacher_init_copy: bool = True
    phase_jitter_std: float = 0.02
    frequency_mask_probability: float = 0.05
    augmentation_max_mix: float = 0.5


@dataclass
class LodoTrainSection:
    batch_size: int = 32
    epochs: int = 80
    lr: float = 1e-3
    weight_decay: float = 1e-4
    label_smoothing: float = 0.0
    source_sampling: str = "natural"
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    early_stopping_patience: int = 15
    early_stopping_min_epochs: int = 0
    early_stopping_min_delta: float = 0.0
    monitor: str = "val_macro_f1"
    class_weight: str = "balanced"
    num_workers: int = 4
    device: str = "auto"
    selection_mode: str = "early_stopping"
    gradient_clip_value: float = 0.0
    gradient_accumulation_steps: int = 1


@dataclass
class LodoEvalSection:
    aggregation: str = "pooled"
    metrics: tuple[str, ...] = (
        "accuracy",
        "macro_f1",
        "balanced_accuracy",
        "cohen_kappa",
        "per_stage_f1",
        "confusion_matrix",
    )


@dataclass
class LodoCMMNSection:
    enabled: bool = False
    filter_size: int = 128
    reg: float = 1e-12
    artifact_path: str | None = None
    rebuild_artifact: bool = False
    domain_unit: str = "recording"


@dataclass
class LodoExperimentConfig:
    experiment: LodoExperimentSection
    data: LodoDataSection
    model: LodoModelSection
    train: LodoTrainSection
    eval: LodoEvalSection
    cmmn: LodoCMMNSection = field(default_factory=LodoCMMNSection)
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

    def resolve_paths(self, values: tuple[str, ...] | list[str]) -> list[Path]:
        return [self.resolve_path(value) for value in values if self.resolve_path(value) is not None]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("config_path", None)
        return payload


def _tuple_or_none(section: dict[str, Any], key: str) -> tuple[int, ...] | None:
    value = section.get(key)
    if value is None:
        return None
    return tuple(int(item) for item in value)


def _string_tuple(section: dict[str, Any], *keys: str) -> tuple[str, ...]:
    for key in keys:
        value = section.get(key)
        if value is None:
            continue
        if isinstance(value, (list, tuple)):
            return tuple(str(item) for item in value)
        return (str(value),)
    return ()


def load_lodo_experiment_config(path: str | Path) -> LodoExperimentConfig:
    config_path = Path(path).resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    experiment = raw["experiment"]
    data = raw["data"]
    model = raw["model"]
    train = raw["train"]
    eval_section = raw.get("eval", {})
    cmmn_section = raw.get("cmmn", {})

    return LodoExperimentConfig(
        experiment=LodoExperimentSection(
            name=str(experiment["name"]),
            seed=int(experiment.get("seed", 42)),
            output_dir=str(experiment["output_dir"]),
            protocol=str(experiment.get("protocol", "cross_dataset")),
            fold=(int(experiment["fold"]) if experiment.get("fold") is not None else None),
        ),
        data=LodoDataSection(
            train_manifests=_string_tuple(data, "train_manifests", "train_manifest", "source_train_manifests"),
            val_manifests=_string_tuple(data, "val_manifests", "val_manifest", "source_val_manifests"),
            target_test_manifest=(
                str(data["target_test_manifest"])
                if data.get("target_test_manifest") is not None
                else None
            ),
            source_test_manifests=_string_tuple(data, "source_test_manifests", "source_test_manifest"),
            num_classes=int(data.get("num_classes", 5)),
            in_channels=int(data.get("in_channels", data.get("input_channels", 1))),
            sampling_rate=int(data.get("sampling_rate", 100)),
            epoch_sec=int(data.get("epoch_sec", 30)),
            signal_key=str(data.get("signal_key", "x")),
            label_key=str(data.get("label_key", "y")),
            input_samples=int(data.get("input_samples", 3000)),
            n_periods=int(data.get("n_periods", 1)),
            sequence_stride=(
                int(data["sequence_stride"])
                if data.get("sequence_stride") is not None
                else None
            ),
            train_sequence_stride=(
                int(data["train_sequence_stride"])
                if data.get("train_sequence_stride") is not None
                else None
            ),
            val_sequence_stride=(
                int(data["val_sequence_stride"])
                if data.get("val_sequence_stride") is not None
                else None
            ),
            test_sequence_stride=(
                int(data["test_sequence_stride"])
                if data.get("test_sequence_stride") is not None
                else None
            ),
            channel_setting=(
                str(data["channel_setting"])
                if data.get("channel_setting") is not None
                else None
            ),
            montage_setting=(
                str(data["montage_setting"])
                if data.get("montage_setting") is not None
                else None
            ),
            target_dataset=(
                str(data["target_dataset"])
                if data.get("target_dataset") is not None
                else None
            ),
            source_datasets=_string_tuple(data, "source_datasets", "source_dataset"),
            signal_scales={
                str(dataset): float(scale)
                for dataset, scale in data.get("signal_scales", {}).items()
            },
            normalize_mode=str(data.get("normalize_mode", "none")),
        ),
        model=LodoModelSection(
            name=str(model.get("name", "usleep_official")),
            in_channels=int(model.get("in_channels", data.get("in_channels", 1))),
            num_classes=int(model.get("num_classes", data.get("num_classes", 5))),
            base_channels=int(model.get("base_channels", 16)),
            depth=int(model.get("depth", 12)),
            kernel_size=int(model.get("kernel_size", 9)),
            blocks_per_stage=int(model.get("blocks_per_stage", 2)),
            dropout=float(model.get("dropout", 0.2)),
            norm=str(model.get("norm", "batchnorm")),
            channels=_tuple_or_none(model, "channels"),
            kernel_sizes=_tuple_or_none(model, "kernel_sizes"),
            init_filters=int(model.get("init_filters", 5)),
            complexity_factor=float(model.get("complexity_factor", 2.0)),
            transition_window=int(model.get("transition_window", 1)),
            activation=str(model.get("activation", "elu")),
            dense_classifier_activation=str(model.get("dense_classifier_activation", "tanh")),
            psdnorm_filter_size=int(model.get("psdnorm_filter_size", 5)),
            psdnorm_num_layers=int(model.get("psdnorm_num_layers", 3)),
            psdnorm_momentum=float(model.get("psdnorm_momentum", 0.01)),
            psdnorm_reg=float(model.get("psdnorm_reg", 1e-5)),
            psdnorm_bias_learnable=bool(model.get("psdnorm_bias_learnable", False)),
            psdnorm_target_learnable=bool(model.get("psdnorm_target_learnable", False)),
            psdnorm_detrend=bool(model.get("psdnorm_detrend", False)),
            psdnorm_whitening=bool(model.get("psdnorm_whitening", False)),
            sleepdg_alignment_weight=float(model.get("sleepdg_alignment_weight", 1.0)),
            sleepdg_reconstruction_weight=float(model.get("sleepdg_reconstruction_weight", 1.0)),
            expert_dim=int(model.get("expert_dim", 64)),
            atom_kernel_size=int(model.get("atom_kernel_size", 801)),
            pooled_bins=int(model.get("pooled_bins", 120)),
            temporal_layers=int(model.get("temporal_layers", 2)),
            temporal_heads=int(model.get("temporal_heads", 4)),
            temporal_ffn_dim=int(model.get("temporal_ffn_dim", 128)),
            gate_heads=int(model.get("gate_heads", 4)),
            gate_layers=int(model.get("gate_layers", 1)),
            gate_ffn_dim=int(model.get("gate_ffn_dim", 128)),
            relative_position_limit=int(model.get("relative_position_limit", 8)),
            floor_mass=float(model.get("floor_mass", 0.02)),
            initial_dynamic_strength=float(model.get("initial_dynamic_strength", 0.1)),
            initial_evidence_scale=float(model.get("initial_evidence_scale", 5.0)),
            use_absolute_amplitude=bool(model.get("use_absolute_amplitude", False)),
            use_evidence_strength=bool(model.get("use_evidence_strength", False)),
            initial_evidence_strength=float(model.get("initial_evidence_strength", 1.0)),
            epoch_chunk_size=(
                int(model["epoch_chunk_size"])
                if model.get("epoch_chunk_size") is not None
                else None
            ),
            d_model=int(model.get("d_model", 512)),
            frontend_num_filters=int(model.get("frontend_num_filters", 30)),
            frontend_kernel_size=int(model.get("frontend_kernel_size", 101)),
            sleepband_transformer_layers=int(model.get("sleepband_transformer_layers", 1)),
            sleepband_transformer_heads=int(model.get("sleepband_transformer_heads", 8)),
            use_mean_teacher=bool(model.get("use_mean_teacher", False)),
            teacher_momentum=float(model.get("teacher_momentum", 0.999)),
            consistency_temperature=float(model.get("consistency_temperature", 10.0)),
            consistency_weight=float(model.get("consistency_weight", 2.0)),
            teacher_init_copy=bool(model.get("teacher_init_copy", True)),
            phase_jitter_std=float(model.get("phase_jitter_std", 0.02)),
            frequency_mask_probability=float(model.get("frequency_mask_probability", 0.05)),
            augmentation_max_mix=float(model.get("augmentation_max_mix", 0.5)),
        ),
        train=LodoTrainSection(
            batch_size=int(train.get("batch_size", 32)),
            epochs=int(train.get("epochs", 80)),
            lr=float(train.get("lr", train.get("learning_rate", 1e-3))),
            weight_decay=float(train.get("weight_decay", 1e-4)),
            label_smoothing=float(train.get("label_smoothing", 0.0)),
            source_sampling=str(train.get("source_sampling", "natural")),
            optimizer=str(train.get("optimizer", "adamw")),
            scheduler=str(train.get("scheduler", "cosine")),
            early_stopping_patience=int(train.get("early_stopping_patience", 15)),
            early_stopping_min_epochs=int(train.get("early_stopping_min_epochs", 0)),
            early_stopping_min_delta=float(train.get("early_stopping_min_delta", 0.0)),
            monitor=str(train.get("monitor", "val_macro_f1")),
            class_weight=str(train.get("class_weight", "balanced")),
            num_workers=int(train.get("num_workers", 4)),
            device=str(train.get("device", "auto")),
            selection_mode=str(train.get("selection_mode", "early_stopping")),
            gradient_clip_value=float(train.get("gradient_clip_value", train.get("clip_value", 0.0))),
            gradient_accumulation_steps=int(train.get("gradient_accumulation_steps", 1)),
        ),
        eval=LodoEvalSection(
            aggregation=str(eval_section.get("aggregation", "pooled")),
            metrics=tuple(str(metric) for metric in eval_section.get("metrics", LodoEvalSection().metrics))
        ),
        cmmn=LodoCMMNSection(
            enabled=bool(cmmn_section.get("enabled", False)),
            filter_size=int(cmmn_section.get("filter_size", 128)),
            reg=float(cmmn_section.get("reg", 1e-12)),
            artifact_path=(
                str(cmmn_section["artifact_path"])
                if cmmn_section.get("artifact_path") is not None
                else None
            ),
            rebuild_artifact=bool(cmmn_section.get("rebuild_artifact", False)),
            domain_unit=str(cmmn_section.get("domain_unit", "recording")),
        ),
        config_path=config_path,
    )
