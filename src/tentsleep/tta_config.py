from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class TTARunSpec:
    name: str
    checkpoint: str
    reference_metrics: str
    target_manifest: str | None = None


@dataclass(frozen=True)
class TentSelectionConfig:
    learning_rates: tuple[float, ...]
    min_batch_entropies: tuple[float | None, ...] = ()
    source_subject_entropy_thresholds: tuple[float | None, ...] = ()
    source_subject_entropy_z_thresholds: tuple[float | None, ...] = ()
    tie_tolerance: float = 1e-6
    metric: str = "macro_f1"
    secondary_metric: str = "balanced_accuracy"


@dataclass(frozen=True)
class UpdateGateConfig:
    enabled: bool = False
    entropy_margin_factor: float = 0.4
    absolute_entropy_margin: float | None = None
    min_batch_entropy: float | None = None
    source: str = "default"


def _parse_update_gate(
    raw: dict[str, Any],
    *,
    legacy_enabled: bool,
    legacy_factor: float,
    legacy_absolute_margin: float | None = None,
) -> UpdateGateConfig:
    section = raw.get("update_gate")
    if section is None:
        gate = UpdateGateConfig(
            enabled=legacy_enabled,
            entropy_margin_factor=float(legacy_factor),
            absolute_entropy_margin=legacy_absolute_margin,
            min_batch_entropy=None,
            source="legacy" if legacy_enabled else "default",
        )
    else:
        if not isinstance(section, dict):
            raise ValueError("update_gate must be a mapping.")
        gate = UpdateGateConfig(
            enabled=bool(section.get("enabled", True)),
            entropy_margin_factor=float(section.get("entropy_margin_factor", 0.4)),
            absolute_entropy_margin=None,
            min_batch_entropy=(
                None
                if section.get("min_batch_entropy") in {None, ""}
                else float(section["min_batch_entropy"])
            ),
            source="explicit",
        )
    if not 0.0 < gate.entropy_margin_factor <= 1.0:
        raise ValueError("update_gate.entropy_margin_factor must satisfy 0 < factor <= 1.")
    if gate.absolute_entropy_margin is not None and gate.absolute_entropy_margin <= 0.0:
        raise ValueError("legacy absolute entropy margin must be positive.")
    if gate.min_batch_entropy is not None and gate.min_batch_entropy <= 0.0:
        raise ValueError("update_gate.min_batch_entropy must be positive when provided.")
    return gate


def resolve_update_gate_entropy_margin(gate: UpdateGateConfig, *, num_classes: int) -> float | None:
    if not gate.enabled:
        return None
    if gate.absolute_entropy_margin is not None:
        return float(gate.absolute_entropy_margin)
    import math

    return float(gate.entropy_margin_factor * math.log(max(2, int(num_classes))))


@dataclass(frozen=True)
class TentEvaluationConfig:
    batch_size: int = 4
    num_workers: int = 0
    steps_per_batch: int = 1
    weight_decay: float = 0.0
    sar_rho: float = 0.05
    sar_margin_factor: float = 0.4
    sar_reset_constant_em: float = 0.2
    reset_per_subject: bool = True
    aggregation: str = "subject_mean"
    regression_tolerance: float = 1e-8
    device: str = "auto"
    prediction_timing: str = "post_update"
    adaptation_scope: str = "subject_reset"
    parameter_scope: str = "bn_affine"
    bn_stats_mode: str = "target"
    bn_stats_ema_momentum: float = 0.1
    bn_stats_virtual_batches: int = 2
    psd_target_learning_rate: float | None = None
    l2sp_weight: float = 0.0
    gradient_clip_norm: float | None = None
    max_updates_per_subject: int | None = None
    min_update_epochs: int | None = None


@dataclass(frozen=True)
class SpectralAlignmentConfig:
    """Optional input-only spectral alignment performed before U-Sleep.

    The defaults deliberately preserve the historical experiment path.
    ``anchor_path`` may contain ``{run}``, which is expanded by the LODO
    runner (for example ``runs/spectral_anchors/{run}.npz``).
    """

    enabled: bool = False
    mode: str = "align_tent"
    anchor_path: str = ""
    alpha: float = 0.25
    gain_min: float = 0.7
    gain_max: float = 1.4
    gain_smoothing_bins: int = 9
    distance_temperature: float = 1.0
    target_psd_mode: str = "history"
    history_window_epochs: int = 128
    ema_decay: float = 0.95
    welch_nperseg: int | None = None
    welch_overlap: float = 0.5
    eps: float = 1e-8
    aligned_probability_weight: float = 1.0
    preserve_state_across_subjects: bool = False


@dataclass(frozen=True)
class TentLODOConfig:
    name: str
    seed: int
    output_dir: str
    runs: tuple[TTARunSpec, ...]
    selection: TentSelectionConfig
    evaluation: TentEvaluationConfig
    update_gate: UpdateGateConfig
    spectral_alignment: SpectralAlignmentConfig
    config_path: Path

    @property
    def resolved_output_dir(self) -> Path:
        return resolve_project_path(self.output_dir)


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def _load_tent_lodo_config(path: str | Path, *, method: str) -> TentLODOConfig:
    config_path = Path(path).resolve()
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    experiment = raw["experiment"]
    selection = raw["selection"]
    evaluation = raw.get("evaluation", {})
    spectral = raw.get("spectral_alignment", {})
    if not isinstance(spectral, dict):
        raise ValueError("spectral_alignment must be a mapping.")
    if method not in {"tent", "sar"}:
        raise ValueError(f"Unsupported Tent-like method: {method}")
    runs = tuple(
        TTARunSpec(
            name=str(item["name"]),
            checkpoint=str(item["checkpoint"]),
            reference_metrics=str(item["reference_metrics"]),
            target_manifest=(None if item.get("target_manifest") in {None, ""} else str(item["target_manifest"])),
        )
        for item in raw["runs"]
    )
    if not runs:
        raise ValueError("Tent LODO config must contain at least one run.")
    learning_rates = tuple(float(value) for value in selection["learning_rates"])
    if not learning_rates or any(value <= 0 for value in learning_rates):
        raise ValueError("selection.learning_rates must contain positive values.")
    min_batch_entropies = tuple(
        None if value is None or str(value).strip().lower() in {"", "none", "null", "off"} else float(value)
        for value in selection.get("min_batch_entropies", ())
    )
    if any(value is not None and value <= 0 for value in min_batch_entropies):
        raise ValueError("selection.min_batch_entropies must contain positive values.")
    source_subject_entropy_thresholds = tuple(
        None if value is None or str(value).strip().lower() in {"", "none", "null", "off"} else float(value)
        for value in selection.get("source_subject_entropy_thresholds", ())
    )
    if any(value is not None and value <= 0 for value in source_subject_entropy_thresholds):
        raise ValueError("selection.source_subject_entropy_thresholds must contain positive values.")
    source_subject_entropy_z_thresholds = tuple(
        None if value is None or str(value).strip().lower() in {"", "none", "null", "off"} else float(value)
        for value in selection.get("source_subject_entropy_z_thresholds", ())
    )
    if any(value is not None and not math.isfinite(value) for value in source_subject_entropy_z_thresholds):
        raise ValueError("selection.source_subject_entropy_z_thresholds must contain finite values.")
    config = TentLODOConfig(
        name=str(experiment["name"]),
        seed=int(experiment.get("seed", 42)),
        output_dir=str(experiment["output_dir"]),
        runs=runs,
        selection=TentSelectionConfig(
            learning_rates=learning_rates,
            min_batch_entropies=min_batch_entropies,
            source_subject_entropy_thresholds=source_subject_entropy_thresholds,
            source_subject_entropy_z_thresholds=source_subject_entropy_z_thresholds,
            tie_tolerance=float(selection.get("tie_tolerance", 1e-6)),
            metric=str(selection.get("metric", "macro_f1")),
            secondary_metric=str(selection.get("secondary_metric", "balanced_accuracy")),
        ),
        evaluation=TentEvaluationConfig(
            batch_size=int(evaluation.get("batch_size", 4)),
            num_workers=int(evaluation.get("num_workers", 0)),
            steps_per_batch=int(evaluation.get("steps_per_batch", 1)),
            weight_decay=float(evaluation.get("weight_decay", 0.0)),
            sar_rho=float(evaluation.get("sar_rho", 0.05)),
            sar_margin_factor=float(evaluation.get("sar_margin_factor", 0.4)),
            sar_reset_constant_em=float(evaluation.get("sar_reset_constant_em", 0.2)),
            reset_per_subject=bool(evaluation.get("reset_per_subject", True)),
            aggregation=str(evaluation.get("aggregation", "subject_mean")),
            regression_tolerance=float(evaluation.get("regression_tolerance", 1e-8)),
            device=str(evaluation.get("device", "auto")),
            prediction_timing=str(evaluation.get("prediction_timing", "post_update")),
            adaptation_scope=str(evaluation.get("adaptation_scope", "subject_reset")),
            parameter_scope=str(evaluation.get("parameter_scope", "bn_affine")),
            bn_stats_mode=str(evaluation.get("bn_stats_mode", "target")),
            bn_stats_ema_momentum=float(evaluation.get("bn_stats_ema_momentum", 0.1)),
            bn_stats_virtual_batches=int(evaluation.get("bn_stats_virtual_batches", 2)),
            psd_target_learning_rate=(
                None
                if evaluation.get("psd_target_learning_rate") in {None, ""}
                else float(evaluation["psd_target_learning_rate"])
            ),
            l2sp_weight=float(evaluation.get("l2sp_weight", 0.0)),
            gradient_clip_norm=(
                None
                if evaluation.get("gradient_clip_norm") in {None, ""}
                else float(evaluation["gradient_clip_norm"])
            ),
            max_updates_per_subject=(
                None
                if evaluation.get("max_updates_per_subject") in {None, ""}
                else int(evaluation["max_updates_per_subject"])
            ),
            min_update_epochs=(
                None
                if evaluation.get("min_update_epochs") in {None, ""}
                else int(evaluation["min_update_epochs"])
            ),
        ),
        update_gate=_parse_update_gate(
            raw,
            legacy_enabled=method == "sar",
            legacy_factor=float(evaluation.get("sar_margin_factor", 0.4)),
        ),
        spectral_alignment=SpectralAlignmentConfig(
            enabled=bool(spectral.get("enabled", False)),
            mode=str(spectral.get("mode", "align_tent")),
            anchor_path=str(spectral.get("anchor_path", "")),
            alpha=float(spectral.get("alpha", 0.25)),
            gain_min=float(spectral.get("gain_min", 0.7)),
            gain_max=float(spectral.get("gain_max", 1.4)),
            gain_smoothing_bins=int(spectral.get("gain_smoothing_bins", 9)),
            distance_temperature=float(spectral.get("distance_temperature", 1.0)),
            target_psd_mode=str(spectral.get("target_psd_mode", "history")),
            history_window_epochs=int(spectral.get("history_window_epochs", 128)),
            ema_decay=float(spectral.get("ema_decay", 0.95)),
            welch_nperseg=(
                None if spectral.get("welch_nperseg") in {None, ""}
                else int(spectral["welch_nperseg"])
            ),
            welch_overlap=float(spectral.get("welch_overlap", 0.5)),
            eps=float(spectral.get("eps", 1e-8)),
            aligned_probability_weight=float(spectral.get("aligned_probability_weight", 1.0)),
            preserve_state_across_subjects=bool(
                spectral.get("preserve_state_across_subjects", False)
            ),
        ),
        config_path=config_path,
    )
    if config.evaluation.batch_size < 1:
        raise ValueError("evaluation.batch_size must be >= 1.")
    if config.evaluation.steps_per_batch < 1:
        raise ValueError("evaluation.steps_per_batch must be >= 1.")
    if config.evaluation.prediction_timing not in {"pre_update", "post_update"}:
        raise ValueError("evaluation.prediction_timing must be 'pre_update' or 'post_update'.")
    if config.evaluation.sar_rho < 0.0:
        raise ValueError("evaluation.sar_rho must be >= 0.")
    if config.evaluation.sar_margin_factor <= 0.0:
        raise ValueError("evaluation.sar_margin_factor must be > 0.")
    if config.evaluation.sar_reset_constant_em <= 0.0:
        raise ValueError("evaluation.sar_reset_constant_em must be > 0.")
    if config.evaluation.adaptation_scope not in {"subject_reset", "continuous_subjects"}:
        raise ValueError("evaluation.adaptation_scope must be 'subject_reset' or 'continuous_subjects'.")
    if config.evaluation.adaptation_scope == "subject_reset" and not config.evaluation.reset_per_subject:
        raise ValueError("subject_reset adaptation requires reset_per_subject=true.")
    if config.evaluation.adaptation_scope == "continuous_subjects" and config.evaluation.reset_per_subject:
        raise ValueError("continuous_subjects adaptation requires reset_per_subject=false.")
    valid_parameter_scopes = {
        "bn_affine",
        "psd_target",
        "psd_target_and_bn_affine",
        "full",
    }
    if config.evaluation.parameter_scope not in valid_parameter_scopes:
        raise ValueError(
            "evaluation.parameter_scope must be 'bn_affine', 'psd_target', "
            "'psd_target_and_bn_affine', or 'full'."
        )
    if config.evaluation.bn_stats_mode not in {"target", "frozen", "ema", "source_ema", "virtual"}:
        raise ValueError("evaluation.bn_stats_mode must be 'target', 'frozen', 'ema', 'source_ema', or 'virtual'.")
    if not 0.0 < config.evaluation.bn_stats_ema_momentum <= 1.0:
        raise ValueError("evaluation.bn_stats_ema_momentum must satisfy 0 < momentum <= 1.")
    if config.evaluation.bn_stats_virtual_batches < 1:
        raise ValueError("evaluation.bn_stats_virtual_batches must be >= 1.")
    if (
        config.evaluation.psd_target_learning_rate is not None
        and config.evaluation.psd_target_learning_rate <= 0.0
    ):
        raise ValueError("evaluation.psd_target_learning_rate must be positive when provided.")
    if config.evaluation.l2sp_weight < 0.0:
        raise ValueError("evaluation.l2sp_weight must be non-negative.")
    if config.evaluation.gradient_clip_norm is not None and config.evaluation.gradient_clip_norm <= 0.0:
        raise ValueError("evaluation.gradient_clip_norm must be positive when provided.")
    if config.evaluation.max_updates_per_subject is not None and config.evaluation.max_updates_per_subject < 0:
        raise ValueError("evaluation.max_updates_per_subject must be non-negative when provided.")
    if config.evaluation.min_update_epochs is not None and config.evaluation.min_update_epochs < 1:
        raise ValueError("evaluation.min_update_epochs must be >= 1 when provided.")
    if config.evaluation.aggregation != "subject_mean":
        raise ValueError("Phase-one Tent protocol requires aggregation=subject_mean.")
    alignment = config.spectral_alignment
    if alignment.mode not in {"align_only", "align_bn_stats", "align_tent"}:
        raise ValueError("spectral_alignment.mode must be align_only, align_bn_stats, or align_tent.")
    if alignment.enabled and not alignment.anchor_path:
        raise ValueError("spectral_alignment.anchor_path is required when alignment is enabled.")
    if alignment.alpha < 0.0:
        raise ValueError("spectral_alignment.alpha must be non-negative.")
    if not 0.0 < alignment.gain_min <= alignment.gain_max:
        raise ValueError("spectral_alignment gain bounds must satisfy 0 < gain_min <= gain_max.")
    if alignment.gain_smoothing_bins < 1:
        raise ValueError("spectral_alignment.gain_smoothing_bins must be >= 1.")
    if alignment.distance_temperature <= 0.0:
        raise ValueError("spectral_alignment.distance_temperature must be positive.")
    if alignment.target_psd_mode not in {"history", "ema"}:
        raise ValueError("spectral_alignment.target_psd_mode must be history or ema.")
    if alignment.history_window_epochs < 1:
        raise ValueError("spectral_alignment.history_window_epochs must be >= 1.")
    if not 0.0 <= alignment.ema_decay < 1.0:
        raise ValueError("spectral_alignment.ema_decay must satisfy 0 <= decay < 1.")
    if alignment.welch_nperseg is not None and alignment.welch_nperseg < 2:
        raise ValueError("spectral_alignment.welch_nperseg must be >= 2.")
    if not 0.0 <= alignment.welch_overlap < 1.0:
        raise ValueError("spectral_alignment.welch_overlap must satisfy 0 <= overlap < 1.")
    if alignment.eps <= 0.0:
        raise ValueError("spectral_alignment.eps must be positive.")
    if not 0.0 <= alignment.aligned_probability_weight <= 1.0:
        raise ValueError("spectral_alignment.aligned_probability_weight must be in [0, 1].")
    return config


def load_tent_lodo_config(path: str | Path) -> TentLODOConfig:
    return _load_tent_lodo_config(path, method="tent")


def load_sar_lodo_config(path: str | Path) -> TentLODOConfig:
    return _load_tent_lodo_config(path, method="sar")


@dataclass(frozen=True)
class EATAConfig:
    fisher_examples: int = 2048
    fisher_batch_size: int = 8
    fisher_alpha: float = 50.0
    entropy_margin: float | None = None
    entropy_margin_factor: float = 0.4
    redundancy_margin: float = 0.05
    probs_momentum: float = 0.9


@dataclass(frozen=True)
class EATALODOConfig:
    name: str
    seed: int
    output_dir: str
    runs: tuple[TTARunSpec, ...]
    selection: TentSelectionConfig
    evaluation: TentEvaluationConfig
    eata: EATAConfig
    update_gate: UpdateGateConfig
    config_path: Path

    @property
    def resolved_output_dir(self) -> Path:
        return resolve_project_path(self.output_dir)


def load_eata_lodo_config(path: str | Path) -> EATALODOConfig:
    config_path = Path(path).resolve()
    raw: dict[str, Any] = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    experiment = raw["experiment"]
    selection = raw["selection"]
    evaluation = raw.get("evaluation", {})
    eata = raw.get("eata", {})
    runs = tuple(
        TTARunSpec(
            name=str(item["name"]),
            checkpoint=str(item["checkpoint"]),
            reference_metrics=str(item["reference_metrics"]),
            target_manifest=(None if item.get("target_manifest") in {None, ""} else str(item["target_manifest"])),
        )
        for item in raw["runs"]
    )
    if not runs:
        raise ValueError("EATA LODO config must contain at least one run.")
    learning_rates = tuple(float(value) for value in selection["learning_rates"])
    if not learning_rates or any(value <= 0 for value in learning_rates):
        raise ValueError("selection.learning_rates must contain positive values.")
    min_batch_entropies = tuple(float(value) for value in selection.get("min_batch_entropies", ()))
    if any(value <= 0 for value in min_batch_entropies):
        raise ValueError("selection.min_batch_entropies must contain positive values.")
    entropy_margin_raw = eata.get("entropy_margin")
    entropy_margin = None if entropy_margin_raw in {None, ""} else float(entropy_margin_raw)
    config = EATALODOConfig(
        name=str(experiment["name"]),
        seed=int(experiment.get("seed", 42)),
        output_dir=str(experiment["output_dir"]),
        runs=runs,
        selection=TentSelectionConfig(
            learning_rates=learning_rates,
            min_batch_entropies=min_batch_entropies,
            tie_tolerance=float(selection.get("tie_tolerance", 1e-6)),
            metric=str(selection.get("metric", "macro_f1")),
            secondary_metric=str(selection.get("secondary_metric", "balanced_accuracy")),
        ),
        evaluation=TentEvaluationConfig(
            batch_size=int(evaluation.get("batch_size", 4)),
            num_workers=int(evaluation.get("num_workers", 0)),
            steps_per_batch=int(evaluation.get("steps_per_batch", 1)),
            weight_decay=float(evaluation.get("weight_decay", 0.0)),
            reset_per_subject=bool(evaluation.get("reset_per_subject", True)),
            aggregation=str(evaluation.get("aggregation", "subject_mean")),
            regression_tolerance=float(evaluation.get("regression_tolerance", 1e-8)),
            device=str(evaluation.get("device", "auto")),
            prediction_timing=str(evaluation.get("prediction_timing", "post_update")),
            adaptation_scope=str(evaluation.get("adaptation_scope", "subject_reset")),
        ),
        eata=EATAConfig(
            fisher_examples=int(eata.get("fisher_examples", 2048)),
            fisher_batch_size=int(eata.get("fisher_batch_size", 8)),
            fisher_alpha=float(eata.get("fisher_alpha", 50.0)),
            entropy_margin=entropy_margin,
            entropy_margin_factor=float(eata.get("entropy_margin_factor", 0.4)),
            redundancy_margin=float(eata.get("redundancy_margin", 0.05)),
            probs_momentum=float(eata.get("probs_momentum", 0.9)),
        ),
        update_gate=_parse_update_gate(
            raw,
            legacy_enabled=True,
            legacy_factor=float(eata.get("entropy_margin_factor", 0.4)),
            legacy_absolute_margin=entropy_margin,
        ),
        config_path=config_path,
    )
    if config.evaluation.batch_size < 1:
        raise ValueError("evaluation.batch_size must be >= 1.")
    if config.evaluation.steps_per_batch < 1:
        raise ValueError("evaluation.steps_per_batch must be >= 1.")
    if config.evaluation.adaptation_scope != "subject_reset":
        raise ValueError("Phase-one EATA protocol requires adaptation_scope=subject_reset.")
    if not config.evaluation.reset_per_subject:
        raise ValueError("Phase-one EATA protocol requires reset_per_subject=true.")
    if config.evaluation.aggregation != "subject_mean":
        raise ValueError("Phase-one EATA protocol requires aggregation=subject_mean.")
    if config.eata.fisher_examples < 1:
        raise ValueError("eata.fisher_examples must be >= 1.")
    if config.eata.fisher_batch_size < 1:
        raise ValueError("eata.fisher_batch_size must be >= 1.")
    if config.eata.entropy_margin is not None and config.eata.entropy_margin <= 0:
        raise ValueError("eata.entropy_margin must be positive when provided.")
    if config.eata.entropy_margin_factor <= 0:
        raise ValueError("eata.entropy_margin_factor must be positive.")
    if config.eata.redundancy_margin < 0:
        raise ValueError("eata.redundancy_margin must be >= 0.")
    if not 0.0 <= config.eata.probs_momentum < 1.0:
        raise ValueError("eata.probs_momentum must satisfy 0 <= momentum < 1.")
    return config
