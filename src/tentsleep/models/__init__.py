from __future__ import annotations

from torch import nn

from tentsleep.config import ModelSection

from .simple_sleep_cnn import SimpleSleepCNN
from .psdnorm import PSDNorm
from .sleepdg_usleep import SleepDGUSleep
from .usleep_standard import USleepStandard
from .utime1d import UTime1D


def _resolve_norm_name(cfg: object) -> str:
    norm = str(getattr(cfg, "norm", "batchnorm")).lower()
    if norm not in {"batchnorm", "bn", "psdnorm", "psd"}:
        raise ValueError(f"Unsupported normalization type: {norm}")
    return norm


def _resolve_channels_and_kernels(cfg: object) -> tuple[tuple[int, ...], tuple[int, ...]]:
    channels = getattr(cfg, "channels", None)
    kernel_sizes = getattr(cfg, "kernel_sizes", None)
    if channels is not None and kernel_sizes is not None:
        return tuple(int(v) for v in channels), tuple(int(v) for v in kernel_sizes)

    depth = int(getattr(cfg, "depth", 4))
    base_channels = int(getattr(cfg, "base_channels", 16))
    kernel_size = int(getattr(cfg, "kernel_size", 9))
    channels = tuple(base_channels * (2**idx) for idx in range(depth))
    kernel_sizes = tuple(kernel_size for _ in range(depth))
    return channels, kernel_sizes


def _configure_sleepband_normalization(model: nn.Module, cfg: object) -> nn.Module:
    """Apply the repository PSDNorm convention to the external SleepBand stem."""

    norm = _resolve_norm_name(cfg)
    setattr(model, "norm_name", norm)
    if norm in {"batchnorm", "bn"}:
        return model
    encoder = getattr(model, "epoch_encoder", None)
    if not isinstance(encoder, nn.Sequential):
        raise TypeError("SleepBand PSDNorm integration requires a Sequential epoch_encoder")
    count = int(getattr(cfg, "psdnorm_num_layers", 3))
    bn_indices = [
        index for index, module in enumerate(encoder)
        if isinstance(module, nn.BatchNorm1d)
    ]
    if count < 1 or count > len(bn_indices):
        raise ValueError(
            f"psdnorm_num_layers must be between 1 and {len(bn_indices)} for SleepBand"
        )
    for index in bn_indices[:count]:
        activation_index = index + 1
        if activation_index >= len(encoder) or not isinstance(encoder[activation_index], nn.GELU):
            raise RuntimeError("Unexpected SleepBand block layout while inserting PSDNorm")
        channels = int(encoder[index].num_features)
        # Match the reference placement: integration -> activation -> PSDNorm.
        encoder[index] = nn.GELU()
        encoder[activation_index] = PSDNorm(
            filter_size=int(getattr(cfg, "psdnorm_filter_size", 5)),
            n_channels=channels,
            momentum=float(getattr(cfg, "psdnorm_momentum", 0.01)),
            reg=float(getattr(cfg, "psdnorm_reg", 1e-5)),
            bias_learnable=bool(getattr(cfg, "psdnorm_bias_learnable", False)),
            target_learnable=bool(getattr(cfg, "psdnorm_target_learnable", False)),
            detrend=bool(getattr(cfg, "psdnorm_detrend", False)),
            whitening=bool(getattr(cfg, "psdnorm_whitening", False)),
        )
    setattr(model, "psdnorm_num_layers", count)
    return model


def build_model(
    cfg: ModelSection | object,
    in_channels: int = 1,
    *,
    input_samples: int | None = None,
    n_periods: int | None = None,
) -> nn.Module:
    name = str(getattr(cfg, "name", "simple_sleep_cnn")).lower()
    if name in {
        "physioatom_moe",
        "physioatom_moe_aligned",
        "physioatom_transformer_classifier",
        "physioatom_sleepband_fusion",
        "sleepband_official_1eeg",
    }:
        if input_samples is None or n_periods is None:
            raise ValueError("PhysioAtomMoE requires input_samples and n_periods.")
        try:
            from physioatom_moe import build_model_if_supported
        except ImportError as exc:
            raise ImportError(
                "Install this release (including physioatom_moe) with "
                "`python -m pip install -e .` "
                "before selecting a PhysioAtom/SleepBand-aligned model."
            ) from exc
        external_model = build_model_if_supported(
            cfg,
            in_channels=in_channels,
            input_samples=int(input_samples),
            n_periods=int(n_periods),
        )
        if external_model is None:
            raise ValueError(f"External sleepband package did not recognize model.name={name!r}.")
        if name == "sleepband_official_1eeg":
            external_model = _configure_sleepband_normalization(external_model, cfg)
        return external_model
    if name == "simple_sleep_cnn":
        return SimpleSleepCNN(
            in_channels=in_channels,
            num_classes=cfg.num_classes,
            channels=cfg.channels,
            kernel_sizes=cfg.kernel_sizes,
            dropout=cfg.dropout,
        )
    if name in {"utime1d", "usleep1d", "usleep_like"}:
        _resolve_norm_name(cfg)
        channels, kernel_sizes = _resolve_channels_and_kernels(cfg)
        return UTime1D(
            in_channels=in_channels,
            num_classes=cfg.num_classes,
            channels=channels,
            kernel_sizes=kernel_sizes,
            dropout=float(getattr(cfg, "dropout", 0.25)),
            blocks_per_stage=int(getattr(cfg, "blocks_per_stage", 2)),
        )
    if name in {"usleep_standard", "usleep_official", "usleep"}:
        if input_samples is None or n_periods is None:
            raise ValueError("USleepStandard requires input_samples and n_periods.")
        return USleepStandard(
            in_channels=in_channels,
            num_classes=cfg.num_classes,
            input_samples=int(input_samples),
            n_periods=int(n_periods),
            depth=int(getattr(cfg, "depth", 12)),
            kernel_size=int(getattr(cfg, "kernel_size", 9)),
            init_filters=int(getattr(cfg, "init_filters", 5)),
            complexity_factor=float(getattr(cfg, "complexity_factor", 2.0)),
            transition_window=int(getattr(cfg, "transition_window", 1)),
            activation=str(getattr(cfg, "activation", "elu")),
            dense_classifier_activation=str(getattr(cfg, "dense_classifier_activation", "tanh")),
            norm=_resolve_norm_name(cfg),
            psdnorm_filter_size=int(getattr(cfg, "psdnorm_filter_size", 5)),
            psdnorm_num_layers=int(getattr(cfg, "psdnorm_num_layers", 3)),
            psdnorm_momentum=float(getattr(cfg, "psdnorm_momentum", 0.01)),
            psdnorm_reg=float(getattr(cfg, "psdnorm_reg", 1e-5)),
            psdnorm_bias_learnable=bool(getattr(cfg, "psdnorm_bias_learnable", False)),
            psdnorm_target_learnable=bool(getattr(cfg, "psdnorm_target_learnable", False)),
            psdnorm_detrend=bool(getattr(cfg, "psdnorm_detrend", False)),
            psdnorm_whitening=bool(getattr(cfg, "psdnorm_whitening", False)),
        )
    if name in {"sleepdg_usleep", "sleepdg_usleep_port"}:
        if input_samples is None or n_periods is None:
            raise ValueError("SleepDGUSleep requires input_samples and n_periods.")
        return SleepDGUSleep(
            in_channels=in_channels,
            num_classes=cfg.num_classes,
            input_samples=int(input_samples),
            n_periods=int(n_periods),
            depth=int(getattr(cfg, "depth", 12)),
            kernel_size=int(getattr(cfg, "kernel_size", 9)),
            init_filters=int(getattr(cfg, "init_filters", 5)),
            complexity_factor=float(getattr(cfg, "complexity_factor", 2.0)),
            transition_window=int(getattr(cfg, "transition_window", 1)),
            activation=str(getattr(cfg, "activation", "elu")),
            dense_classifier_activation=str(getattr(cfg, "dense_classifier_activation", "tanh")),
            norm=_resolve_norm_name(cfg),
            psdnorm_filter_size=int(getattr(cfg, "psdnorm_filter_size", 5)),
            psdnorm_num_layers=int(getattr(cfg, "psdnorm_num_layers", 3)),
            psdnorm_momentum=float(getattr(cfg, "psdnorm_momentum", 0.01)),
            psdnorm_reg=float(getattr(cfg, "psdnorm_reg", 1e-5)),
            psdnorm_bias_learnable=bool(getattr(cfg, "psdnorm_bias_learnable", False)),
            psdnorm_target_learnable=bool(getattr(cfg, "psdnorm_target_learnable", False)),
            psdnorm_detrend=bool(getattr(cfg, "psdnorm_detrend", False)),
            psdnorm_whitening=bool(getattr(cfg, "psdnorm_whitening", False)),
            alignment_weight=float(getattr(cfg, "sleepdg_alignment_weight", 1.0)),
            reconstruction_weight=float(getattr(cfg, "sleepdg_reconstruction_weight", 1.0)),
        )
    raise ValueError(f"Unsupported model name: {name}")


__all__ = ["PSDNorm", "SimpleSleepCNN", "SleepDGUSleep", "UTime1D", "USleepStandard", "build_model"]
