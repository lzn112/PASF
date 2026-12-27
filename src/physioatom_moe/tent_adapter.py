from __future__ import annotations

from typing import Any

from torch import nn

from .model import PhysioAtomMoE, PhysioAtomTransformerClassifier
from .sleepband_baseline import OfficialSleepBand1EEG
from .sleepband_fusion import PhysioAtomSleepBandFusion
from .training import MeanTeacherTrainingModel


def _get(config: object, name: str, default: Any) -> Any:
    return getattr(config, name, default)


def _wrap_for_official_training(
    student: nn.Module,
    teacher: nn.Module,
    config: object,
    *,
    sampling_rate: int,
) -> MeanTeacherTrainingModel:
    return MeanTeacherTrainingModel(
        student,
        teacher,
        sampling_rate=sampling_rate,
        teacher_momentum=float(_get(config, "teacher_momentum", 0.999)),
        consistency_temperature=float(_get(config, "consistency_temperature", 10.0)),
        consistency_weight=float(_get(config, "consistency_weight", 2.0)),
        teacher_init_copy=bool(_get(config, "teacher_init_copy", True)),
        phase_jitter_std=float(_get(config, "phase_jitter_std", 0.02)),
        mask_probability=float(_get(config, "frequency_mask_probability", 0.05)),
        max_mix=float(_get(config, "augmentation_max_mix", 0.5)),
    )


def _build_physioatom(
    config: object,
    *,
    in_channels: int,
    input_samples: int,
    n_periods: int,
    sampling_rate: int,
) -> PhysioAtomMoE:
    model_class = (
        PhysioAtomTransformerClassifier
        if str(_get(config, "name", "")).lower() == PhysioAtomTransformerClassifier.model_name
        else PhysioAtomMoE
    )
    return model_class(
        in_channels=in_channels,
        num_classes=int(_get(config, "num_classes", 5)),
        input_samples=input_samples,
        n_periods=n_periods,
        sampling_rate=int(_get(config, "sampling_rate", sampling_rate)),
        expert_dim=int(_get(config, "expert_dim", 64)),
        atom_kernel_size=int(_get(config, "atom_kernel_size", 801)),
        pooled_bins=int(_get(config, "pooled_bins", 120)),
        temporal_layers=int(_get(config, "temporal_layers", 2)),
        temporal_heads=int(_get(config, "temporal_heads", 4)),
        temporal_ffn_dim=int(_get(config, "temporal_ffn_dim", 128)),
        gate_heads=int(_get(config, "gate_heads", 4)),
        gate_layers=int(_get(config, "gate_layers", 1)),
        gate_ffn_dim=int(_get(config, "gate_ffn_dim", 2 * int(_get(config, "expert_dim", 64)))),
        dropout=float(_get(config, "dropout", 0.1)),
        relative_position_limit=int(_get(config, "relative_position_limit", 8)),
        floor_mass=float(_get(config, "floor_mass", 0.02)),
        initial_dynamic_strength=float(_get(config, "initial_dynamic_strength", 0.1)),
        initial_evidence_scale=float(_get(config, "initial_evidence_scale", 5.0)),
        use_absolute_amplitude=bool(_get(config, "use_absolute_amplitude", False)),
        use_evidence_strength=bool(_get(config, "use_evidence_strength", False)),
        initial_evidence_strength=float(_get(config, "initial_evidence_strength", 1.0)),
        epoch_chunk_size=_get(config, "epoch_chunk_size", 64),
    )


def _build_physioatom_sleepband_fusion(
    config: object,
    *,
    in_channels: int,
    input_samples: int,
    n_periods: int,
    sampling_rate: int,
) -> PhysioAtomSleepBandFusion:
    return PhysioAtomSleepBandFusion(
        in_channels=in_channels,
        num_classes=int(_get(config, "num_classes", 5)),
        input_samples=input_samples,
        n_periods=n_periods,
        sampling_rate=int(_get(config, "sampling_rate", sampling_rate)),
        expert_dim=int(_get(config, "expert_dim", 128)),
        atom_kernel_size=int(_get(config, "atom_kernel_size", 801)),
        pooled_bins=int(_get(config, "pooled_bins", 120)),
        gate_heads=int(_get(config, "gate_heads", 4)),
        gate_layers=int(_get(config, "gate_layers", 1)),
        gate_ffn_dim=int(_get(config, "gate_ffn_dim", 2 * int(_get(config, "expert_dim", 128)))),
        d_model=int(_get(config, "d_model", 512)),
        transformer_layers=int(_get(config, "sleepband_transformer_layers", 1)),
        transformer_heads=int(_get(config, "sleepband_transformer_heads", 8)),
        dropout=float(_get(config, "dropout", 0.1)),
        floor_mass=float(_get(config, "floor_mass", 0.02)),
        initial_dynamic_strength=float(_get(config, "initial_dynamic_strength", 0.1)),
        epoch_chunk_size=_get(config, "epoch_chunk_size", 32),
        response_curve_bins=int(_get(config, "pooled_bins", 120)),
    )


def build_from_tent_config(
    config: object,
    *,
    in_channels: int,
    input_samples: int,
    n_periods: int,
    sampling_rate: int = 100,
) -> nn.Module:
    """Build PhysioAtomMoE from a Tent model config/dataclass-like object."""
    rate = int(_get(config, "sampling_rate", sampling_rate))
    student = _build_physioatom(
        config,
        in_channels=in_channels,
        input_samples=input_samples,
        n_periods=n_periods,
        sampling_rate=rate,
    )
    name = str(_get(config, "name", PhysioAtomMoE.model_name)).lower()
    use_teacher = bool(_get(config, "use_mean_teacher", name == "physioatom_moe_aligned"))
    if not use_teacher:
        return student
    teacher = _build_physioatom(
        config,
        in_channels=in_channels,
        input_samples=input_samples,
        n_periods=n_periods,
        sampling_rate=rate,
    )
    return _wrap_for_official_training(student, teacher, config, sampling_rate=rate)


def build_sleepband_from_tent_config(
    config: object,
    *,
    in_channels: int,
    input_samples: int,
    n_periods: int,
    sampling_rate: int = 100,
) -> nn.Module:
    if in_channels != 1:
        raise ValueError("The aligned baseline is specifically SleepBand-1EEG.")
    rate = int(_get(config, "sampling_rate", sampling_rate))

    def build() -> OfficialSleepBand1EEG:
        return OfficialSleepBand1EEG(
            num_classes=int(_get(config, "num_classes", 5)),
            input_samples=input_samples,
            n_periods=n_periods,
            sampling_rate=rate,
            d_model=int(_get(config, "d_model", 512)),
            num_filters=int(_get(config, "frontend_num_filters", 30)),
            frontend_kernel_size=int(_get(config, "frontend_kernel_size", 101)),
            transformer_layers=int(_get(config, "sleepband_transformer_layers", 1)),
            transformer_heads=int(_get(config, "sleepband_transformer_heads", 8)),
            dropout=float(_get(config, "dropout", 0.1)),
        )

    student = build()
    if not bool(_get(config, "use_mean_teacher", True)):
        return student
    return _wrap_for_official_training(student, build(), config, sampling_rate=rate)


def build_model_if_supported(
    config: object,
    *,
    in_channels: int,
    input_samples: int,
    n_periods: int,
    sampling_rate: int = 100,
) -> nn.Module | None:
    """Tent builder hook for PhysioAtom and the aligned SleepBand-1EEG control."""
    name = str(_get(config, "name", "")).lower()
    if name == "sleepband_official_1eeg":
        return build_sleepband_from_tent_config(
            config,
            in_channels=in_channels,
            input_samples=input_samples,
            n_periods=n_periods,
            sampling_rate=sampling_rate,
        )
    if name == PhysioAtomSleepBandFusion.model_name:
        rate = int(_get(config, "sampling_rate", sampling_rate))
        student = _build_physioatom_sleepband_fusion(
            config,
            in_channels=in_channels,
            input_samples=input_samples,
            n_periods=n_periods,
            sampling_rate=rate,
        )
        if not bool(_get(config, "use_mean_teacher", True)):
            return student
        teacher = _build_physioatom_sleepband_fusion(
            config,
            in_channels=in_channels,
            input_samples=input_samples,
            n_periods=n_periods,
            sampling_rate=rate,
        )
        return _wrap_for_official_training(student, teacher, config, sampling_rate=rate)
    if name not in {
        PhysioAtomMoE.model_name,
        "physioatom_moe_aligned",
        PhysioAtomTransformerClassifier.model_name,
        PhysioAtomSleepBandFusion.model_name,
    }:
        return None
    return build_from_tent_config(
        config,
        in_channels=in_channels,
        input_samples=input_samples,
        n_periods=n_periods,
        sampling_rate=sampling_rate,
    )


__all__ = ["build_from_tent_config", "build_model_if_supported", "build_sleepband_from_tent_config"]
