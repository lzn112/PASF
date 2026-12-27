from .eata import EATAAdapter, EATAStepState, configure_model_for_eata, update_model_probs
from .gating import (
    BufferedEpochGateResult,
    ClassConditionalEntropyBuffer,
    EntropyGateResult,
    apply_entropy_gate,
    flatten_valid_logits,
    softmax_entropy,
    soft_transition_matrix,
    transition_consistency_penalty,
)
from .tent import (
    TentAdapter,
    TentStepState,
    collect_bn_affine_params,
    collect_psd_target_params,
    collect_tent_params,
    configure_model_for_bn_stats,
    configure_model_for_tent,
    psd_target_diagnostics,
)
from .dual_view_tent import DualViewTentAdapter, DualViewTentStepState
from .masksync import MaskSyncAdapter, MaskSyncConfig, MaskSyncEpochStats
from .probe import ProbeBatch, RollingSequenceProbeBuffer
from .sar import SARAdapter, SARStepState, SAMOptimizer, configure_model_for_sar, update_ema
from .shot import SHOTAdapter, SHOTConfig, SHOTEpochStats
from .sf_uida import SFUIDAAdapter, SFUIDAConfig, SFUIDAEpochStats

__all__ = [
    "MaskSyncAdapter",
    "MaskSyncConfig",
    "MaskSyncEpochStats",
    "EATAAdapter",
    "EATAStepState",
    "BufferedEpochGateResult",
    "ClassConditionalEntropyBuffer",
    "EntropyGateResult",
    "SAMOptimizer",
    "ProbeBatch",
    "RollingSequenceProbeBuffer",
    "SARAdapter",
    "SARStepState",
    "SHOTAdapter",
    "SHOTConfig",
    "SHOTEpochStats",
    "SFUIDAAdapter",
    "SFUIDAConfig",
    "SFUIDAEpochStats",
    "TentAdapter",
    "TentStepState",
    "DualViewTentAdapter",
    "DualViewTentStepState",
    "collect_bn_affine_params",
    "collect_psd_target_params",
    "collect_tent_params",
    "apply_entropy_gate",
    "configure_model_for_bn_stats",
    "configure_model_for_eata",
    "configure_model_for_sar",
    "configure_model_for_tent",
    "psd_target_diagnostics",
    "flatten_valid_logits",
    "softmax_entropy",
    "soft_transition_matrix",
    "transition_consistency_penalty",
    "update_ema",
    "update_model_probs",
]
