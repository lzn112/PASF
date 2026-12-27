from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from tentsleep.models.psdnorm import PSDNorm

from .gating import (
    BufferedEpochGateResult,
    ClassConditionalEntropyBuffer,
    apply_entropy_gate,
    softmax_entropy,
    flatten_valid_logits,
)
from .probe import RollingSequenceProbeBuffer


class _TargetBNStatsHook:
    """Maintain target-only smoothed BN statistics for eval-mode BatchNorm.

    PyTorch BatchNorm in training mode always normalizes with the current batch
    statistics. For strict TTA smoothing/virtual-batch ablations we instead
    update the running buffers from target batches in a forward pre-hook, keep
    the module in eval mode, and let BatchNorm normalize with those buffers.
    ``source_ema`` preserves the checkpoint running buffers as the EMA initial
    state; ``ema`` matches the historical target-only smoothing ablation by
    replacing the initial state with the first target batch.
    """

    def __init__(self, *, mode: str, momentum: float = 0.1, virtual_batches: int = 1) -> None:
        if mode not in {"ema", "source_ema", "virtual"}:
            raise ValueError("Target BN stats hook mode must be 'ema', 'source_ema', or 'virtual'.")
        if momentum <= 0.0 or momentum > 1.0:
            raise ValueError("BN EMA momentum must satisfy 0 < momentum <= 1.")
        if virtual_batches < 1:
            raise ValueError("BN virtual batch window must be >= 1.")
        self.mode = mode
        self.momentum = float(momentum)
        self.virtual_batches = int(virtual_batches)
        self.enabled = True
        self.initialized = False
        self.mean_history: list[torch.Tensor] = []
        self.var_history: list[torch.Tensor] = []

    @staticmethod
    def _batch_moments(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if x.ndim < 2:
            raise ValueError("BatchNorm input must have at least two dimensions.")
        reduce_dims = [0, *range(2, x.ndim)]
        detached = x.detach()
        mean = detached.mean(dim=reduce_dims)
        var = detached.var(dim=reduce_dims, unbiased=False)
        return mean, var

    def __call__(self, module: nn.modules.batchnorm._BatchNorm, inputs: tuple[torch.Tensor, ...]) -> None:
        if not self.enabled or not inputs:
            return
        x = inputs[0]
        if not isinstance(x, torch.Tensor):
            return
        mean, var = self._batch_moments(x)
        with torch.no_grad():
            if module.running_mean is None:
                module.running_mean = torch.zeros_like(mean)
            if module.running_var is None:
                module.running_var = torch.ones_like(var)
            if self.mode in {"ema", "source_ema"}:
                if self.mode == "ema" and not self.initialized:
                    module.running_mean.copy_(mean)
                    module.running_var.copy_(var)
                    self.initialized = True
                else:
                    module.running_mean.mul_(1.0 - self.momentum).add_(mean, alpha=self.momentum)
                    module.running_var.mul_(1.0 - self.momentum).add_(var, alpha=self.momentum)
                    self.initialized = True
            else:
                self.mean_history.append(mean.clone())
                self.var_history.append(var.clone())
                if len(self.mean_history) > self.virtual_batches:
                    self.mean_history.pop(0)
                    self.var_history.pop(0)
                module.running_mean.copy_(torch.stack(self.mean_history, dim=0).mean(dim=0))
                module.running_var.copy_(torch.stack(self.var_history, dim=0).mean(dim=0))


def _batch_norm_modules(model: nn.Module) -> list[nn.Module]:
    return [
        module
        for module in model.modules()
        if isinstance(module, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    ]


def collect_bn_affine_params(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for module in _batch_norm_modules(model):
        if module.affine:
            module.weight.requires_grad_(True)
            module.bias.requires_grad_(True)
            params.extend([module.weight, module.bias])
    return params


def _psdnorm_modules(model: nn.Module) -> list[PSDNorm]:
    return [module for module in model.modules() if isinstance(module, PSDNorm)]


def collect_psd_target_params(model: nn.Module) -> list[nn.Parameter]:
    """Collect trainable log-PSD targets exposed by PSDNorm layers."""

    params: list[nn.Parameter] = []
    for module in _psdnorm_modules(model):
        if module.target is not None:
            module.target.requires_grad_(True)
            params.append(module.target)
    return params


def psd_target_diagnostics(model: nn.Module) -> dict[str, float | int | None]:
    """Summarize PSD-target drift relative to each checkpoint barycenter."""

    log_ratios: list[torch.Tensor] = []
    layers = 0
    parameters = 0
    for module in _psdnorm_modules(model):
        if module.target is None or module.barycenter.numel() == 0:
            continue
        source = module.barycenter.detach().clamp_min(module.reg)
        current_log = module.target.detach()
        log_ratio = current_log - source.log()
        log_ratios.append(log_ratio.reshape(-1))
        layers += 1
        parameters += int(current_log.numel())
    if not log_ratios:
        return {
            "psd_target_layers": 0,
            "psd_target_parameters": 0,
            "psd_target_log_rms_drift": None,
            "psd_target_ratio_geometric_mean": None,
            "psd_target_ratio_min": None,
            "psd_target_ratio_max": None,
        }
    values = torch.cat(log_ratios)
    return {
        "psd_target_layers": layers,
        "psd_target_parameters": parameters,
        "psd_target_log_rms_drift": float(values.square().mean().sqrt().cpu().item()),
        "psd_target_ratio_geometric_mean": float(values.mean().exp().cpu().item()),
        "psd_target_ratio_min": float(values.min().exp().cpu().item()),
        "psd_target_ratio_max": float(values.max().exp().cpu().item()),
    }


def collect_tent_params(model: nn.Module, *, parameter_scope: str = "bn_affine") -> list[nn.Parameter]:
    """Collect the parameters enabled by ``configure_model_for_tent``."""
    if parameter_scope == "bn_affine":
        return collect_bn_affine_params(model)
    if parameter_scope == "psd_target":
        return collect_psd_target_params(model)
    if parameter_scope == "psd_target_and_bn_affine":
        return collect_psd_target_params(model) + collect_bn_affine_params(model)
    if parameter_scope == "full":
        return [parameter for parameter in model.parameters() if parameter.requires_grad]
    raise ValueError(
        "parameter_scope must be 'bn_affine', 'psd_target', "
        "'psd_target_and_bn_affine', or 'full'."
    )


def configure_model_for_bn_stats(model: nn.Module, *, affine_trainable: bool = False) -> nn.Module:
    """Keep stochastic layers disabled while using current-batch BN statistics."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    for module in _batch_norm_modules(model):
        module.train()
        if module.affine:
            module.weight.requires_grad_(affine_trainable)
            module.bias.requires_grad_(affine_trainable)
        # Use current target-batch statistics without accumulating target state.
        module.track_running_stats = False
        module.running_mean = None
        module.running_var = None
    return model


def configure_model_for_smoothed_bn_stats(
    model: nn.Module,
    *,
    affine_trainable: bool = False,
    mode: str = "ema",
    momentum: float = 0.1,
    virtual_batches: int = 2,
) -> nn.Module:
    """Use target-only smoothed BN running buffers while keeping BN in eval mode."""
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    hooks: list[_TargetBNStatsHook] = []
    for module in _batch_norm_modules(model):
        module.eval()
        module.track_running_stats = True
        if module.affine:
            module.weight.requires_grad_(affine_trainable)
            module.bias.requires_grad_(affine_trainable)
        hook = _TargetBNStatsHook(
            mode=mode,
            momentum=momentum,
            virtual_batches=virtual_batches,
        )
        module.register_forward_pre_hook(hook)
        hooks.append(hook)
    setattr(model, "_tent_target_bn_stat_hooks", hooks)
    return model


def set_target_bn_stat_updates_enabled(model: nn.Module, enabled: bool) -> None:
    for hook in getattr(model, "_tent_target_bn_stat_hooks", []):
        hook.enabled = bool(enabled)


def configure_model_for_tent(
    model: nn.Module,
    bn_affine_only: bool = True,
    *,
    parameter_scope: str | None = None,
    bn_stats_mode: str = "target",
    bn_stats_ema_momentum: float = 0.1,
    bn_stats_virtual_batches: int = 2,
) -> nn.Module:
    """Configure BN-affine Tent or an explicitly requested full-model ablation.

    ``bn_stats_mode="target"`` matches the existing Tent protocol: stochastic
    modules stay in evaluation mode while BN layers use current target-batch
    statistics. ``bn_stats_mode="frozen"`` keeps BN layers in evaluation mode
    and therefore uses the checkpoint running statistics while still allowing
    the requested affine/PSD parameters to be optimized. ``"ema"`` and
    ``"virtual"`` are target-only smoothed-statistics ablations. ``source_ema``
    starts from checkpoint BN statistics and slowly mixes in target moments.
    ``bn_affine_only`` is retained for compatibility with older callers.
    """
    scope = parameter_scope or ("bn_affine" if bn_affine_only else "full")
    if bn_stats_mode not in {"target", "frozen", "ema", "source_ema", "virtual"}:
        raise ValueError("bn_stats_mode must be 'target', 'frozen', 'ema', 'source_ema', or 'virtual'.")
    valid_scopes = {
        "bn_affine",
        "psd_target",
        "psd_target_and_bn_affine",
        "full",
    }
    if scope not in valid_scopes:
        raise ValueError(
            "parameter_scope must be 'bn_affine', 'psd_target', "
            "'psd_target_and_bn_affine', or 'full'."
        )

    if bn_stats_mode == "target":
        configure_model_for_bn_stats(
            model,
            affine_trainable=scope in {"bn_affine", "psd_target_and_bn_affine", "full"},
        )
    elif bn_stats_mode in {"ema", "source_ema", "virtual"}:
        configure_model_for_smoothed_bn_stats(
            model,
            affine_trainable=scope in {"bn_affine", "psd_target_and_bn_affine", "full"},
            mode=bn_stats_mode,
            momentum=bn_stats_ema_momentum,
            virtual_batches=bn_stats_virtual_batches,
        )
    else:
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)

    if scope in {"psd_target", "psd_target_and_bn_affine"}:
        for module in _psdnorm_modules(model):
            module.promote_barycenter_to_target()
    if scope == "full":
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    return model


@dataclass(frozen=True)
class TentStepState:
    entropy: float | None
    batch_entropy_all: float | None
    valid_examples: int
    gate_selected_examples: int
    gate_rejected_examples: int
    updated: bool
    reason: str
    steps_completed: int
    overconfidence_blocked: bool
    epoch_gate_frozen_examples: int
    epoch_gate_ready_examples: int
    epoch_gate_history_size: int
    epoch_gate_ready_classes: int
    epoch_gate_thresholds: dict[int, float]
    epoch_gate_history_sizes: dict[int, int]
    epoch_gate_frozen_counts: dict[int, int]
    probe_buffer_size: int
    probe_ready: bool
    probe_entropy_pre: float | None
    probe_entropy_post: float | None
    probe_gain: float | None
    probe_drift: float | None
    probe_ratio: float | None
    probe_would_accept: bool | None
    probe_candidate_accepted: bool | None
    probe_rolled_back: bool
    sequence_consistency_loss: float | None
    sequence_selected_examples: int
    sequence_rejected_examples: int
    sequence_mean_weight: float | None
    sequence_memory_ready: bool
    sequence_memory_batches: int
    sequence_memory_drift: float | None
    sequence_teacher_loss: float | None


class TentAdapter(nn.Module):
    """Minimal Tent wrapper for online entropy minimization."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        steps_per_batch: int = 1,
        episodic: bool = False,
        prediction_timing: str = "post_update",
        entropy_margin: float | None = None,
        min_batch_entropy: float | None = None,
        epoch_gate_freeze_fraction: float | None = None,
        epoch_gate_history_window: int = 512,
        epoch_gate_min_history: int = 64,
        probe_gate_mode: str = "off",
        probe_acceptance_threshold: float = 0.0,
        probe_gain_threshold: float | None = None,
        probe_acceptance_rule: str = "gain_ratio",
        probe_drift_metric: str = "js",
        probe_buffer_sequences: int = 8,
        probe_min_sequences: int = 4,
        probe_eval_sequences: int = 4,
        probe_samples_per_batch: int = 1,
        probe_ratio_epsilon: float = 1e-8,
        sequence_consistency_weight: float = 0.0,
        sequence_consistency_metric: str = "transition",
        sequence_weighting_mode: str = "off",
        sequence_entropy_quantile: float | None = None,
        sequence_js_threshold: float | None = None,
        sequence_soft_entropy_temperature: float = 0.5,
        sequence_soft_js_temperature: float = 0.02,
        sequence_min_selected_examples: int = 1,
        sequence_memory_mode: str = "off",
        sequence_memory_threshold: float | None = None,
        sequence_memory_momentum: float = 0.05,
        sequence_memory_warmup_batches: int = 4,
        sequence_teacher_weight: float = 0.0,
        class_balanced_entropy: bool = False,
        class_balanced_teacher: bool = False,
        l2sp_weight: float = 0.0,
        gradient_clip_norm: float | None = None,
    ) -> None:
        super().__init__()
        if prediction_timing not in {"pre_update", "post_update"}:
            raise ValueError("prediction_timing must be 'pre_update' or 'post_update'.")
        self.model = model
        self.optimizer = optimizer
        self.steps_per_batch = int(steps_per_batch)
        self.episodic = bool(episodic)
        self.prediction_timing = prediction_timing
        if l2sp_weight < 0.0:
            raise ValueError("l2sp_weight must be non-negative.")
        if gradient_clip_norm is not None and gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive when provided.")
        self.l2sp_weight = float(l2sp_weight)
        self.gradient_clip_norm = None if gradient_clip_norm is None else float(gradient_clip_norm)
        self._adapted_parameters = self._optimizer_parameters()
        self._source_parameter_anchors = [
            parameter.detach().clone() for parameter in self._adapted_parameters
        ]
        if entropy_margin is not None and entropy_margin <= 0.0:
            raise ValueError("entropy_margin must be positive when provided.")
        self.entropy_margin = None if entropy_margin is None else float(entropy_margin)
        if min_batch_entropy is not None and min_batch_entropy <= 0.0:
            raise ValueError("min_batch_entropy must be positive when provided.")
        self.min_batch_entropy = None if min_batch_entropy is None else float(min_batch_entropy)
        self.epoch_entropy_buffer = (
            None
            if epoch_gate_freeze_fraction is None
            else ClassConditionalEntropyBuffer(
                freeze_fraction=epoch_gate_freeze_fraction,
                history_window=epoch_gate_history_window,
                min_history=epoch_gate_min_history,
            )
        )
        if probe_gate_mode not in {"off", "shadow", "gate"}:
            raise ValueError("probe_gate_mode must be 'off', 'shadow', or 'gate'.")
        if not torch.isfinite(torch.tensor(probe_acceptance_threshold)):
            raise ValueError("probe_acceptance_threshold must be finite.")
        if probe_gain_threshold is not None and not torch.isfinite(torch.tensor(probe_gain_threshold)):
            raise ValueError("probe_gain_threshold must be finite when provided.")
        if probe_acceptance_rule not in {
            "gain_ratio",
            "max_drift",
            "max_drift_entropy_gain",
            "max_gain",
            "max_drift_max_gain",
        }:
            raise ValueError(
                "probe_acceptance_rule must be 'gain_ratio', 'max_drift', "
                "'max_drift_entropy_gain', 'max_gain', or 'max_drift_max_gain'."
            )
        if probe_drift_metric not in {"js", "transition"}:
            raise ValueError("probe_drift_metric must be 'js' or 'transition'.")
        if probe_min_sequences < 1 or probe_min_sequences > probe_buffer_sequences:
            raise ValueError("probe_min_sequences must satisfy 1 <= min <= buffer size.")
        if probe_eval_sequences < 1 or probe_eval_sequences > probe_buffer_sequences:
            raise ValueError("probe_eval_sequences must satisfy 1 <= eval <= buffer size.")
        if probe_ratio_epsilon <= 0.0:
            raise ValueError("probe_ratio_epsilon must be positive.")
        self.probe_gate_mode = probe_gate_mode
        self.probe_acceptance_threshold = float(probe_acceptance_threshold)
        self.probe_gain_threshold = None if probe_gain_threshold is None else float(probe_gain_threshold)
        self.probe_acceptance_rule = probe_acceptance_rule
        self.probe_drift_metric = probe_drift_metric
        self.probe_min_sequences = int(probe_min_sequences)
        self.probe_eval_sequences = int(probe_eval_sequences)
        self.probe_ratio_epsilon = float(probe_ratio_epsilon)
        self.probe_buffer = (
            None
            if probe_gate_mode == "off"
            else RollingSequenceProbeBuffer(
                capacity_sequences=probe_buffer_sequences,
                samples_per_batch=probe_samples_per_batch,
            )
        )
        if sequence_consistency_weight < 0.0:
            raise ValueError("sequence_consistency_weight must be non-negative.")
        if sequence_consistency_metric not in {"transition"}:
            raise ValueError("sequence_consistency_metric must be 'transition'.")
        self.sequence_consistency_weight = float(sequence_consistency_weight)
        self.sequence_consistency_metric = sequence_consistency_metric
        self.sequence_reference_model: nn.Module | None = None
        if self.sequence_consistency_weight > 0.0:
            self.sequence_reference_model = deepcopy(model)
            self.sequence_reference_model.eval()
            for parameter in self.sequence_reference_model.parameters():
                parameter.requires_grad_(False)
        if sequence_weighting_mode not in {"off", "local_hard", "local_soft"}:
            raise ValueError("sequence_weighting_mode must be 'off', 'local_hard', or 'local_soft'.")
        if sequence_entropy_quantile is not None and not 0.0 < sequence_entropy_quantile <= 1.0:
            raise ValueError("sequence_entropy_quantile must satisfy 0 < q <= 1 when provided.")
        if sequence_js_threshold is not None and sequence_js_threshold < 0.0:
            raise ValueError("sequence_js_threshold must be non-negative when provided.")
        if sequence_soft_entropy_temperature <= 0.0:
            raise ValueError("sequence_soft_entropy_temperature must be positive.")
        if sequence_soft_js_temperature <= 0.0:
            raise ValueError("sequence_soft_js_temperature must be positive.")
        if sequence_min_selected_examples < 1:
            raise ValueError("sequence_min_selected_examples must be >= 1.")
        if sequence_memory_mode not in {"off", "gate"}:
            raise ValueError("sequence_memory_mode must be 'off' or 'gate'.")
        if sequence_memory_mode == "gate" and sequence_memory_threshold is None:
            raise ValueError("sequence_memory_threshold is required when sequence_memory_mode='gate'.")
        if sequence_memory_threshold is not None and sequence_memory_threshold < 0.0:
            raise ValueError("sequence_memory_threshold must be non-negative when provided.")
        if not 0.0 < sequence_memory_momentum <= 1.0:
            raise ValueError("sequence_memory_momentum must satisfy 0 < momentum <= 1.")
        if sequence_memory_warmup_batches < 0:
            raise ValueError("sequence_memory_warmup_batches must be non-negative.")
        if sequence_teacher_weight < 0.0:
            raise ValueError("sequence_teacher_weight must be non-negative.")
        self.sequence_weighting_mode = sequence_weighting_mode
        self.sequence_entropy_quantile = (
            None if sequence_entropy_quantile is None else float(sequence_entropy_quantile)
        )
        self.sequence_js_threshold = None if sequence_js_threshold is None else float(sequence_js_threshold)
        self.sequence_soft_entropy_temperature = float(sequence_soft_entropy_temperature)
        self.sequence_soft_js_temperature = float(sequence_soft_js_temperature)
        self.sequence_min_selected_examples = int(sequence_min_selected_examples)
        self.sequence_memory_mode = sequence_memory_mode
        self.sequence_memory_threshold = (
            None if sequence_memory_threshold is None else float(sequence_memory_threshold)
        )
        self.sequence_memory_momentum = float(sequence_memory_momentum)
        self.sequence_memory_warmup_batches = int(sequence_memory_warmup_batches)
        self.sequence_teacher_weight = float(sequence_teacher_weight)
        self.class_balanced_entropy = bool(class_balanced_entropy)
        self.class_balanced_teacher = bool(class_balanced_teacher)
        self.sequence_memory_matrix: torch.Tensor | None = None
        self.sequence_memory_batches = 0
        self.model_state = deepcopy(model.state_dict())
        self.optimizer_state = deepcopy(optimizer.state_dict())
        self.update_count = 0
        self.gate_valid_count = 0
        self.gate_selected_count = 0
        self.overconfidence_skip_count = 0
        self.probe_candidate_count = 0
        self.probe_accept_count = 0
        self.probe_reject_count = 0
        self.probe_would_reject_count = 0
        self.last_pre_update_outputs: torch.Tensor | None = None
        self.last_epoch_gate_entropies: torch.Tensor | None = None
        self.last_epoch_gate_classes: torch.Tensor | None = None
        self.last_epoch_gate_ready_mask: torch.Tensor | None = None
        self.last_epoch_gate_selected_mask: torch.Tensor | None = None
        self.last_epoch_gate_thresholds: torch.Tensor | None = None
        self.last_step = TentStepState(
            entropy=None,
            batch_entropy_all=None,
            valid_examples=0,
            gate_selected_examples=0,
            gate_rejected_examples=0,
            updated=False,
            reason="not_run",
            steps_completed=0,
            overconfidence_blocked=False,
            epoch_gate_frozen_examples=0,
            epoch_gate_ready_examples=0,
            epoch_gate_history_size=0,
            epoch_gate_ready_classes=0,
            epoch_gate_thresholds={},
            epoch_gate_history_sizes={},
            epoch_gate_frozen_counts={},
            probe_buffer_size=0,
            probe_ready=False,
            probe_entropy_pre=None,
            probe_entropy_post=None,
            probe_gain=None,
            probe_drift=None,
            probe_ratio=None,
            probe_would_accept=None,
            probe_candidate_accepted=None,
            probe_rolled_back=False,
            sequence_consistency_loss=None,
            sequence_selected_examples=0,
            sequence_rejected_examples=0,
            sequence_mean_weight=None,
            sequence_memory_ready=False,
            sequence_memory_batches=0,
            sequence_memory_drift=None,
            sequence_teacher_loss=None,
        )

    @staticmethod
    def _masked_entropy(logits: torch.Tensor, valid_mask: torch.Tensor | None) -> tuple[torch.Tensor | None, int]:
        entropy = softmax_entropy(logits, class_dim=-1)
        if valid_mask is None:
            selected = entropy.reshape(-1)
        else:
            mask = valid_mask.to(device=entropy.device, dtype=torch.bool)
            if mask.shape != entropy.shape:
                raise ValueError(
                    f"valid_mask shape {tuple(mask.shape)} does not match entropy shape {tuple(entropy.shape)}"
                )
            selected = entropy[mask]
        if selected.numel() == 0:
            return None, 0
        return selected.mean(), int(selected.numel())

    def _gradients_are_finite(self) -> bool:
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    return False
        return True

    def _optimizer_parameters(self) -> list[nn.Parameter]:
        return list(
            dict.fromkeys(
                parameter
                for group in self.optimizer.param_groups
                for parameter in group["params"]
            )
        )

    def _l2sp_penalty(self) -> torch.Tensor:
        penalty = torch.zeros((), device=self._adapted_parameters[0].device)
        for parameter, anchor in zip(self._adapted_parameters, self._source_parameter_anchors):
            penalty = penalty + (parameter - anchor).pow(2).sum()
        return penalty

    @staticmethod
    def _soft_transition_matrix(
        logits: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return a target-only soft sleep-stage transition matrix.

        The matrix is computed from adjacent valid epochs in each sequence:
        ``sum_t p_t p_{t+1}^T / n_transitions``.  Labels are not used.
        """

        probs = torch.softmax(logits, dim=-1)
        num_classes = int(probs.shape[-1])
        matrix = torch.zeros(
            (num_classes, num_classes),
            device=probs.device,
            dtype=probs.dtype,
        )
        transitions = 0
        if probs.ndim == 2:
            if valid_mask is None:
                sequence = probs
            else:
                mask = valid_mask.to(device=probs.device, dtype=torch.bool).reshape(-1)
                if mask.numel() != probs.shape[0]:
                    raise ValueError(
                        f"valid_mask has {mask.numel()} elements but logits has batch size {probs.shape[0]}"
                    )
                sequence = probs[mask]
            if sequence.shape[0] >= 2:
                matrix = matrix + torch.einsum("ti,tj->ij", sequence[:-1], sequence[1:])
                transitions += int(sequence.shape[0] - 1)
        elif probs.ndim == 3:
            if valid_mask is None:
                mask = torch.ones(probs.shape[:-1], device=probs.device, dtype=torch.bool)
            else:
                mask = valid_mask.to(device=probs.device, dtype=torch.bool)
                if mask.shape != probs.shape[:-1]:
                    raise ValueError(
                        f"valid_mask shape {tuple(mask.shape)} does not match logits shape {tuple(probs.shape[:-1])}"
                    )
            for batch_index in range(probs.shape[0]):
                sequence = probs[batch_index][mask[batch_index]]
                if sequence.shape[0] < 2:
                    continue
                matrix = matrix + torch.einsum("ti,tj->ij", sequence[:-1], sequence[1:])
                transitions += int(sequence.shape[0] - 1)
        else:
            raise ValueError(f"Unsupported logits shape for transition probe: {tuple(logits.shape)}")
        if transitions == 0:
            return matrix
        return matrix / float(transitions)

    @staticmethod
    def _js_divergence_probs(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        midpoint = 0.5 * (p + q)
        tiny = torch.finfo(p.dtype).tiny
        kl_p = (p * (p.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())).sum(dim=-1)
        kl_q = (q * (q.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())).sum(dim=-1)
        return 0.5 * (kl_p + kl_q)

    @classmethod
    def _local_js_scores(
        cls,
        logits: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        probs = torch.softmax(logits.detach(), dim=-1)
        scores: list[torch.Tensor] = []
        if probs.ndim == 2:
            if valid_mask is None:
                sequence = probs
            else:
                mask = valid_mask.to(device=probs.device, dtype=torch.bool).reshape(-1)
                if mask.numel() != probs.shape[0]:
                    raise ValueError(
                        f"valid_mask has {mask.numel()} elements but logits has batch size {probs.shape[0]}"
                    )
                sequence = probs[mask]
            if sequence.shape[0] == 0:
                return torch.empty(0, device=probs.device, dtype=probs.dtype)
            local = torch.zeros(sequence.shape[0], device=probs.device, dtype=probs.dtype)
            counts = torch.zeros_like(local)
            if sequence.shape[0] >= 2:
                js = cls._js_divergence_probs(sequence[:-1], sequence[1:])
                local[:-1] += js
                local[1:] += js
                counts[:-1] += 1
                counts[1:] += 1
            return local / counts.clamp_min(1.0)
        if probs.ndim == 3:
            if valid_mask is None:
                mask = torch.ones(probs.shape[:-1], device=probs.device, dtype=torch.bool)
            else:
                mask = valid_mask.to(device=probs.device, dtype=torch.bool)
                if mask.shape != probs.shape[:-1]:
                    raise ValueError(
                        f"valid_mask shape {tuple(mask.shape)} does not match logits shape {tuple(probs.shape[:-1])}"
                    )
            for batch_index in range(probs.shape[0]):
                sequence = probs[batch_index][mask[batch_index]]
                if sequence.shape[0] == 0:
                    continue
                local = torch.zeros(sequence.shape[0], device=probs.device, dtype=probs.dtype)
                counts = torch.zeros_like(local)
                if sequence.shape[0] >= 2:
                    js = cls._js_divergence_probs(sequence[:-1], sequence[1:])
                    local[:-1] += js
                    local[1:] += js
                    counts[:-1] += 1
                    counts[1:] += 1
                scores.append(local / counts.clamp_min(1.0))
            if not scores:
                return torch.empty(0, device=probs.device, dtype=probs.dtype)
            return torch.cat(scores, dim=0)
        raise ValueError(f"Unsupported logits shape for local sequence scores: {tuple(logits.shape)}")

    def _sequence_entropy_weights(
        self,
        logits: torch.Tensor,
        valid_mask: torch.Tensor | None,
        entropies: torch.Tensor,
        selected_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, int, int, float | None]:
        if self.sequence_weighting_mode == "off":
            return selected_mask, int(selected_mask.sum().item()), int((~selected_mask).sum().item()), None
        local_js = self._local_js_scores(logits, valid_mask)
        if local_js.shape != entropies.shape:
            raise ValueError(
                f"local JS scores shape {tuple(local_js.shape)} does not match entropies shape {tuple(entropies.shape)}"
            )
        finite = torch.isfinite(entropies) & torch.isfinite(local_js)
        if self.sequence_weighting_mode == "local_hard":
            sequence_mask = finite.clone()
            if self.sequence_entropy_quantile is not None and finite.any():
                threshold = torch.quantile(entropies[finite].detach(), self.sequence_entropy_quantile)
                sequence_mask = sequence_mask & (entropies.detach() <= threshold)
            if self.sequence_js_threshold is not None:
                sequence_mask = sequence_mask & (local_js <= self.sequence_js_threshold)
            combined = selected_mask & sequence_mask
            selected = int(combined.sum().item())
            rejected = int(selected_mask.sum().item()) - selected
            return combined, selected, rejected, None
        entropy_weight = torch.exp(-entropies.detach() / self.sequence_soft_entropy_temperature)
        js_weight = torch.exp(-local_js / self.sequence_soft_js_temperature)
        weights = entropy_weight * js_weight * selected_mask.to(dtype=entropies.dtype)
        weights = torch.where(finite, weights, torch.zeros_like(weights))
        selected = int((weights > 0.0).sum().item())
        rejected = int(selected_mask.sum().item()) - selected
        mean_weight = None if selected == 0 else float(weights[weights > 0.0].mean().detach().cpu().item())
        return weights, selected, rejected, mean_weight

    def _memory_ready(self) -> bool:
        return (
            self.sequence_memory_matrix is not None
            and self.sequence_memory_batches >= self.sequence_memory_warmup_batches
        )

    def _sequence_memory_drift(
        self,
        logits: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> float | None:
        if self.sequence_memory_matrix is None:
            return None
        transition = self._soft_transition_matrix(logits.detach(), valid_mask)
        drift = (transition - self.sequence_memory_matrix.to(device=transition.device)).square().sum().sqrt()
        return float(drift.detach().cpu().item())

    def _record_sequence_memory(
        self,
        logits: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> None:
        transition = self._soft_transition_matrix(logits.detach(), valid_mask)
        with torch.no_grad():
            if self.sequence_memory_matrix is None:
                self.sequence_memory_matrix = transition.detach().clone()
            else:
                memory = self.sequence_memory_matrix.to(device=transition.device, dtype=transition.dtype)
                memory.mul_(1.0 - self.sequence_memory_momentum).add_(
                    transition.detach(),
                    alpha=self.sequence_memory_momentum,
                )
                self.sequence_memory_matrix = memory.detach().clone()
            self.sequence_memory_batches += 1

    def _sequence_teacher_kl(
        self,
        logits: torch.Tensor,
        valid_mask: torch.Tensor | None,
        selected_mask: torch.Tensor,
        class_balance: bool = False,
    ) -> torch.Tensor | None:
        if self.sequence_teacher_weight <= 0.0 or not self._memory_ready():
            return None
        if self.sequence_memory_matrix is None:
            return None
        probs = torch.softmax(logits.detach(), dim=-1)
        log_probs_flat = torch.log_softmax(flatten_valid_logits(logits, valid_mask), dim=-1)
        memory = self.sequence_memory_matrix.to(device=logits.device, dtype=logits.dtype)
        teacher_chunks: list[torch.Tensor] = []
        if probs.ndim == 2:
            sequences = [probs if valid_mask is None else probs[valid_mask.to(device=probs.device, dtype=torch.bool).reshape(-1)]]
        elif probs.ndim == 3:
            if valid_mask is None:
                mask = torch.ones(probs.shape[:-1], device=probs.device, dtype=torch.bool)
            else:
                mask = valid_mask.to(device=probs.device, dtype=torch.bool)
            sequences = [probs[index][mask[index]] for index in range(probs.shape[0])]
        else:
            raise ValueError(f"Unsupported logits shape for sequence teacher: {tuple(logits.shape)}")
        for sequence in sequences:
            if sequence.shape[0] == 0:
                continue
            prior = torch.zeros_like(sequence)
            counts = torch.zeros(sequence.shape[0], 1, device=sequence.device, dtype=sequence.dtype)
            if sequence.shape[0] >= 2:
                prior[1:] += sequence[:-1] @ memory
                counts[1:] += 1
                prior[:-1] += sequence[1:] @ memory.t()
                counts[:-1] += 1
            prior = torch.where(counts > 0, prior / counts.clamp_min(1.0), sequence)
            teacher = sequence * prior.clamp_min(torch.finfo(sequence.dtype).tiny)
            teacher = teacher / teacher.sum(dim=-1, keepdim=True).clamp_min(torch.finfo(sequence.dtype).tiny)
            teacher_chunks.append(teacher)
        if not teacher_chunks:
            return None
        teacher_flat = torch.cat(teacher_chunks, dim=0).detach()
        if teacher_flat.shape != log_probs_flat.shape:
            raise ValueError(
                f"teacher shape {tuple(teacher_flat.shape)} does not match logits shape {tuple(log_probs_flat.shape)}"
            )
        selected = selected_mask & torch.isfinite(teacher_flat).all(dim=-1)
        if int(selected.sum().item()) == 0:
            return None
        tiny = torch.finfo(teacher_flat.dtype).tiny
        per_epoch = (
            teacher_flat[selected]
            * (teacher_flat[selected].clamp_min(tiny).log() - log_probs_flat[selected])
        ).sum(dim=-1)
        if not class_balance:
            return per_epoch.mean()
        classes = teacher_flat[selected].argmax(dim=-1)
        return self._class_balanced_mean(per_epoch, classes)

    @staticmethod
    def _class_balanced_mean(values: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
        if values.ndim != 1 or classes.ndim != 1:
            raise ValueError("values and classes must be one-dimensional for class-balanced mean.")
        if values.shape != classes.shape:
            raise ValueError("values and classes must have matching shapes for class-balanced mean.")
        if values.numel() == 0:
            raise ValueError("Cannot compute class-balanced mean with no values.")
        chunks = []
        for class_index in torch.unique(classes.detach()):
            mask = classes == class_index
            if bool(mask.any().item()):
                chunks.append(values[mask].mean())
        if not chunks:
            return values.mean()
        return torch.stack(chunks).mean()

    @staticmethod
    def _class_balanced_weighted_mean(
        values: torch.Tensor,
        weights: torch.Tensor,
        classes: torch.Tensor,
    ) -> torch.Tensor:
        if values.ndim != 1 or weights.ndim != 1 or classes.ndim != 1:
            raise ValueError("values, weights, and classes must be one-dimensional.")
        if values.shape != weights.shape or values.shape != classes.shape:
            raise ValueError("values, weights, and classes must have matching shapes.")
        chunks = []
        for class_index in torch.unique(classes.detach()):
            mask = (classes == class_index) & (weights > 0.0)
            if bool(mask.any().item()):
                denom = weights[mask].sum().clamp_min(torch.finfo(weights.dtype).tiny)
                chunks.append((values[mask] * weights[mask]).sum() / denom)
        if not chunks:
            denom = weights.sum().clamp_min(torch.finfo(weights.dtype).tiny)
            return (values * weights).sum() / denom
        return torch.stack(chunks).mean()

    def _probe_gain_and_drift(
        self,
        logits_pre: torch.Tensor,
        logits_post: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> tuple[float, float, float, float]:
        pre = flatten_valid_logits(logits_pre, valid_mask)
        post = flatten_valid_logits(logits_post, valid_mask)
        if pre.shape != post.shape or pre.shape[0] == 0:
            raise ValueError("Probe predictions must contain matching valid epochs.")
        entropy_pre = softmax_entropy(pre).mean()
        entropy_post = softmax_entropy(post).mean()
        if self.probe_drift_metric == "js":
            prob_pre = torch.softmax(pre, dim=-1)
            prob_post = torch.softmax(post, dim=-1)
            midpoint = 0.5 * (prob_pre + prob_post)
            tiny = torch.finfo(prob_pre.dtype).tiny
            kl_pre = (prob_pre * (prob_pre.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())).sum(dim=-1)
            kl_post = (prob_post * (prob_post.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())).sum(dim=-1)
            drift = (0.5 * (kl_pre + kl_post)).mean()
        else:
            transition_pre = self._soft_transition_matrix(logits_pre, valid_mask)
            transition_post = self._soft_transition_matrix(logits_post, valid_mask)
            drift = (transition_pre - transition_post).square().sum().sqrt()
        return (
            float(entropy_pre.item()),
            float(entropy_post.item()),
            float((entropy_pre - entropy_post).item()),
            float(drift.item()),
        )

    def _sequence_consistency_penalty(
        self,
        logits_current: torch.Tensor,
        logits_reference: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.sequence_consistency_metric != "transition":
            raise RuntimeError(f"Unsupported sequence consistency metric: {self.sequence_consistency_metric}")
        current = self._soft_transition_matrix(logits_current, valid_mask)
        reference = self._soft_transition_matrix(logits_reference.detach(), valid_mask)
        return (current - reference).square().sum()

    @torch.enable_grad()
    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.episodic:
            self.reset()

        set_target_bn_stat_updates_enabled(self.model, True)
        outputs = None
        steps_completed = 0
        last_entropy: float | None = None
        batch_entropy_all: float | None = None
        valid_examples = 0
        gate_selected_examples = 0
        gate_rejected_examples = 0
        reason = "no_steps"
        updated = False
        overconfidence_blocked = False
        self.last_pre_update_outputs = None
        probe_buffer_size = 0 if self.probe_buffer is None else len(self.probe_buffer)
        probe_ready = bool(
            self.probe_buffer is not None and probe_buffer_size >= self.probe_min_sequences
        )
        probe_entropy_pre: float | None = None
        probe_entropy_post: float | None = None
        probe_gain: float | None = None
        probe_drift: float | None = None
        probe_ratio: float | None = None
        probe_would_accept: bool | None = None
        probe_candidate_accepted: bool | None = None
        probe_rolled_back = False
        sequence_consistency_loss_value: float | None = None
        sequence_selected_examples = 0
        sequence_rejected_examples = 0
        sequence_mean_weight: float | None = None
        sequence_memory_ready = self._memory_ready()
        sequence_memory_drift: float | None = None
        sequence_teacher_loss_value: float | None = None
        probe_batch = (
            None
            if not probe_ready or self.probe_buffer is None
            else self.probe_buffer.batch(
                device=x.device,
                max_sequences=self.probe_eval_sequences,
            )
        )
        epoch_gate_result: BufferedEpochGateResult | None = None
        epoch_gate_entropies: torch.Tensor | None = None
        epoch_gate_classes: torch.Tensor | None = None
        for _ in range(self.steps_per_batch):
            outputs = self.model(x)
            set_target_bn_stat_updates_enabled(self.model, False)
            if self.last_pre_update_outputs is None:
                self.last_pre_update_outputs = outputs.detach()
            gate = apply_entropy_gate(
                outputs,
                valid_mask,
                entropy_margin=self.entropy_margin,
            )
            valid_examples = gate.valid_examples
            gate_selected_examples = gate.selected_examples
            gate_rejected_examples = gate.rejected_examples
            self.gate_valid_count += valid_examples
            if valid_examples == 0:
                reason = "no_valid_examples"
                break
            if (gate.enabled or self.min_batch_entropy is not None) and not gate.all_finite:
                reason = "nonfinite_entropy"
                self.optimizer.zero_grad(set_to_none=True)
                break
            if self.epoch_entropy_buffer is not None and not gate.all_finite:
                reason = "nonfinite_entropy"
                self.optimizer.zero_grad(set_to_none=True)
                break
            if self.epoch_entropy_buffer is not None and epoch_gate_result is None:
                epoch_gate_entropies = gate.entropies.detach()
                epoch_gate_classes = gate.valid_logits.detach().argmax(dim=-1)
                epoch_gate_result = self.epoch_entropy_buffer.select(
                    epoch_gate_entropies,
                    epoch_gate_classes,
                )
            batch_entropy_all = float(gate.entropies.mean().detach().cpu().item())
            if (
                self.min_batch_entropy is not None
                and batch_entropy_all < self.min_batch_entropy
            ):
                reason = "batch_entropy_below_min"
                overconfidence_blocked = True
                self.overconfidence_skip_count += 1
                self.optimizer.zero_grad(set_to_none=True)
                break
            selected_mask = gate.selected_mask
            if epoch_gate_result is not None:
                selected_mask = selected_mask & epoch_gate_result.selected_mask
            gate_selected_examples = int(selected_mask.sum().item())
            gate_rejected_examples = valid_examples - gate_selected_examples
            self.gate_selected_count += gate_selected_examples
            if gate_selected_examples == 0:
                reason = "no_gate_selected_examples"
                break
            if self.sequence_memory_mode == "gate":
                sequence_memory_ready = self._memory_ready()
                if sequence_memory_ready:
                    sequence_memory_drift = self._sequence_memory_drift(outputs, valid_mask)
                    if (
                        sequence_memory_drift is not None
                        and self.sequence_memory_threshold is not None
                        and sequence_memory_drift > self.sequence_memory_threshold
                    ):
                        reason = "sequence_memory_drift_above_threshold"
                        self.optimizer.zero_grad(set_to_none=True)
                        break
            sequence_selection, sequence_selected_examples, sequence_rejected_examples, sequence_mean_weight = (
                self._sequence_entropy_weights(
                    outputs,
                    valid_mask,
                    gate.entropies,
                    selected_mask,
                )
            )
            if sequence_selected_examples < self.sequence_min_selected_examples:
                reason = "sequence_no_selected_examples"
                self.optimizer.zero_grad(set_to_none=True)
                break
            if sequence_selection.dtype == torch.bool:
                if self.class_balanced_entropy:
                    predicted_classes = gate.valid_logits.detach().argmax(dim=-1)
                    entropy_loss = self._class_balanced_mean(
                        gate.entropies[sequence_selection],
                        predicted_classes[sequence_selection],
                    )
                else:
                    entropy_loss = gate.entropies[sequence_selection].mean()
                teacher_selected_mask = sequence_selection
            else:
                weights = sequence_selection.to(device=gate.entropies.device, dtype=gate.entropies.dtype)
                weight_sum = weights.sum()
                if not torch.isfinite(weight_sum) or float(weight_sum.detach().cpu().item()) <= 0.0:
                    reason = "sequence_zero_weight"
                    self.optimizer.zero_grad(set_to_none=True)
                    break
                if self.class_balanced_entropy:
                    predicted_classes = gate.valid_logits.detach().argmax(dim=-1)
                    entropy_loss = self._class_balanced_weighted_mean(
                        gate.entropies,
                        weights,
                        predicted_classes,
                    )
                else:
                    entropy_loss = (gate.entropies * weights).sum() / weight_sum
                teacher_selected_mask = weights > 0.0
            loss = entropy_loss
            teacher_loss = self._sequence_teacher_kl(
                outputs,
                valid_mask,
                teacher_selected_mask,
                class_balance=self.class_balanced_teacher,
            )
            if teacher_loss is not None:
                sequence_teacher_loss_value = float(teacher_loss.detach().cpu().item())
                loss = loss + self.sequence_teacher_weight * teacher_loss
            if self.sequence_consistency_weight > 0.0:
                if self.sequence_reference_model is None:
                    raise RuntimeError("sequence_reference_model is missing while sequence consistency is enabled.")
                with torch.no_grad():
                    reference_outputs = self.sequence_reference_model(x)
                sequence_loss = self._sequence_consistency_penalty(
                    outputs,
                    reference_outputs,
                    valid_mask,
                )
                sequence_consistency_loss_value = float(sequence_loss.detach().cpu().item())
                loss = loss + self.sequence_consistency_weight * sequence_loss
            if self.l2sp_weight > 0.0:
                loss = loss + self.l2sp_weight * self._l2sp_penalty()
            last_entropy = float(entropy_loss.detach().cpu().item())
            if not torch.isfinite(loss):
                reason = "nonfinite_loss"
                self.optimizer.zero_grad(set_to_none=True)
                break
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not self._gradients_are_finite():
                reason = "nonfinite_gradient"
                self.optimizer.zero_grad(set_to_none=True)
                break
            if self.gradient_clip_norm is not None:
                nn.utils.clip_grad_norm_(self._adapted_parameters, self.gradient_clip_norm)
            parameter_snapshot = None
            optimizer_snapshot = None
            probe_logits_pre = None
            if probe_batch is not None:
                with torch.no_grad():
                    probe_logits_pre = self.model(probe_batch.x)
                if self.probe_gate_mode == "gate":
                    parameter_snapshot = [
                        parameter.detach().clone() for parameter in self._optimizer_parameters()
                    ]
                    optimizer_snapshot = deepcopy(self.optimizer.state_dict())
            self.optimizer.step()
            self.probe_candidate_count += int(probe_batch is not None)

            accept_candidate = True
            if probe_batch is not None and probe_logits_pre is not None:
                with torch.no_grad():
                    probe_logits_post = self.model(probe_batch.x)
                (
                    probe_entropy_pre,
                    probe_entropy_post,
                    probe_gain,
                    probe_drift,
                ) = self._probe_gain_and_drift(
                    probe_logits_pre,
                    probe_logits_post,
                    probe_batch.valid_mask,
                )
                probe_ratio = probe_gain / (probe_drift + self.probe_ratio_epsilon)
                if self.probe_acceptance_rule == "gain_ratio":
                    probe_would_accept = bool(
                        probe_gain >= 0.0 and probe_ratio >= self.probe_acceptance_threshold
                    )
                elif self.probe_acceptance_rule == "max_drift_entropy_gain":
                    probe_would_accept = bool(
                        probe_gain >= 0.0 and probe_drift <= self.probe_acceptance_threshold
                    )
                elif self.probe_acceptance_rule == "max_gain":
                    if self.probe_gain_threshold is None:
                        raise RuntimeError("probe_gain_threshold is required for max_gain probe rule.")
                    probe_would_accept = bool(probe_gain <= self.probe_gain_threshold)
                elif self.probe_acceptance_rule == "max_drift_max_gain":
                    if self.probe_gain_threshold is None:
                        raise RuntimeError("probe_gain_threshold is required for max_drift_max_gain probe rule.")
                    probe_would_accept = bool(
                        probe_drift <= self.probe_acceptance_threshold
                        and probe_gain <= self.probe_gain_threshold
                    )
                else:
                    probe_would_accept = bool(probe_drift <= self.probe_acceptance_threshold)
                self.probe_would_reject_count += int(not probe_would_accept)
                accept_candidate = (
                    True if self.probe_gate_mode == "shadow" else probe_would_accept
                )
                probe_candidate_accepted = accept_candidate
                if not accept_candidate:
                    if parameter_snapshot is None or optimizer_snapshot is None:
                        raise RuntimeError("Probe rejection requires a candidate state snapshot.")
                    with torch.no_grad():
                        for parameter, value in zip(self._optimizer_parameters(), parameter_snapshot):
                            parameter.copy_(value)
                    self.optimizer.load_state_dict(optimizer_snapshot)
                    self.optimizer.zero_grad(set_to_none=True)
                    self.probe_reject_count += 1
                    probe_rolled_back = True
                    reason = "probe_rejected"
                else:
                    self.probe_accept_count += 1
                    reason = (
                        "updated_probe_shadow"
                        if self.probe_gate_mode == "shadow"
                        else "updated_probe_accepted"
                    )
            else:
                reason = "updated_probe_warmup" if self.probe_buffer is not None else "updated"

            if accept_candidate:
                self.update_count += 1
                steps_completed += 1
                updated = True

        if (
            self.epoch_entropy_buffer is not None
            and epoch_gate_entropies is not None
            and epoch_gate_classes is not None
        ):
            self.epoch_entropy_buffer.record(epoch_gate_entropies, epoch_gate_classes)
        if self.probe_buffer is not None:
            self.probe_buffer.record(x, valid_mask)
        if (
            (self.sequence_memory_mode != "off" or self.sequence_teacher_weight > 0.0)
            and self.last_pre_update_outputs is not None
        ):
            self._record_sequence_memory(self.last_pre_update_outputs, valid_mask)
            sequence_memory_ready = self._memory_ready()

        self.last_epoch_gate_entropies = epoch_gate_entropies
        self.last_epoch_gate_classes = epoch_gate_classes
        self.last_epoch_gate_ready_mask = (
            None if epoch_gate_result is None else epoch_gate_result.ready_mask.detach()
        )
        self.last_epoch_gate_selected_mask = (
            None if epoch_gate_result is None else epoch_gate_result.selected_mask.detach()
        )
        if epoch_gate_result is None or epoch_gate_classes is None:
            self.last_epoch_gate_thresholds = None
        else:
            threshold_values = torch.full_like(epoch_gate_entropies, float("nan"))
            for class_index, threshold in epoch_gate_result.thresholds.items():
                threshold_values[epoch_gate_classes == class_index] = threshold
            self.last_epoch_gate_thresholds = threshold_values

        if outputs is None:
            outputs = self.model(x)
        elif updated and self.prediction_timing == "post_update":
            # Re-run the same unlabeled batch with the adapted affine parameters.
            with torch.no_grad():
                outputs = self.model(x)
        self.last_step = TentStepState(
            entropy=last_entropy,
            batch_entropy_all=batch_entropy_all,
            valid_examples=valid_examples,
            gate_selected_examples=gate_selected_examples,
            gate_rejected_examples=gate_rejected_examples,
            updated=updated,
            reason=reason,
            steps_completed=steps_completed,
            overconfidence_blocked=overconfidence_blocked,
            epoch_gate_frozen_examples=(
                0 if epoch_gate_result is None else epoch_gate_result.frozen_examples
            ),
            epoch_gate_ready_examples=(
                0 if epoch_gate_result is None else epoch_gate_result.ready_examples
            ),
            epoch_gate_history_size=(
                0 if epoch_gate_result is None else sum(epoch_gate_result.history_sizes.values())
            ),
            epoch_gate_ready_classes=(
                0 if epoch_gate_result is None else len(epoch_gate_result.thresholds)
            ),
            epoch_gate_thresholds=(
                {} if epoch_gate_result is None else epoch_gate_result.thresholds
            ),
            epoch_gate_history_sizes=(
                {} if epoch_gate_result is None else epoch_gate_result.history_sizes
            ),
            epoch_gate_frozen_counts=(
                {} if epoch_gate_result is None else epoch_gate_result.frozen_counts
            ),
            probe_buffer_size=probe_buffer_size,
            probe_ready=probe_ready,
            probe_entropy_pre=probe_entropy_pre,
            probe_entropy_post=probe_entropy_post,
            probe_gain=probe_gain,
            probe_drift=probe_drift,
            probe_ratio=probe_ratio,
            probe_would_accept=probe_would_accept,
            probe_candidate_accepted=probe_candidate_accepted,
            probe_rolled_back=probe_rolled_back,
            sequence_consistency_loss=sequence_consistency_loss_value,
            sequence_selected_examples=sequence_selected_examples,
            sequence_rejected_examples=sequence_rejected_examples,
            sequence_mean_weight=sequence_mean_weight,
            sequence_memory_ready=sequence_memory_ready,
            sequence_memory_batches=self.sequence_memory_batches,
            sequence_memory_drift=sequence_memory_drift,
            sequence_teacher_loss=sequence_teacher_loss_value,
        )
        return outputs

    def reset(self) -> None:
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)
        self.update_count = 0
        self.gate_valid_count = 0
        self.gate_selected_count = 0
        self.overconfidence_skip_count = 0
        self.probe_candidate_count = 0
        self.probe_accept_count = 0
        self.probe_reject_count = 0
        self.probe_would_reject_count = 0
        self.sequence_memory_matrix = None
        self.sequence_memory_batches = 0
        self.last_pre_update_outputs = None
        if self.probe_buffer is not None:
            self.probe_buffer.reset()
        self.last_epoch_gate_entropies = None
        self.last_epoch_gate_classes = None
        self.last_epoch_gate_ready_mask = None
        self.last_epoch_gate_selected_mask = None
        self.last_epoch_gate_thresholds = None
        if self.epoch_entropy_buffer is not None:
            self.epoch_entropy_buffer.reset()
        self.last_step = TentStepState(
            entropy=None,
            batch_entropy_all=None,
            valid_examples=0,
            gate_selected_examples=0,
            gate_rejected_examples=0,
            updated=False,
            reason="reset",
            steps_completed=0,
            overconfidence_blocked=False,
            epoch_gate_frozen_examples=0,
            epoch_gate_ready_examples=0,
            epoch_gate_history_size=0,
            epoch_gate_ready_classes=0,
            epoch_gate_thresholds={},
            epoch_gate_history_sizes={},
            epoch_gate_frozen_counts={},
            probe_buffer_size=0,
            probe_ready=False,
            probe_entropy_pre=None,
            probe_entropy_post=None,
            probe_gain=None,
            probe_drift=None,
            probe_ratio=None,
            probe_would_accept=None,
            probe_candidate_accepted=None,
            probe_rolled_back=False,
            sequence_consistency_loss=None,
            sequence_selected_examples=0,
            sequence_rejected_examples=0,
            sequence_mean_weight=None,
            sequence_memory_ready=False,
            sequence_memory_batches=0,
            sequence_memory_drift=None,
            sequence_teacher_loss=None,
        )

    def epoch_gate_info(self) -> dict[str, object]:
        gate = self.epoch_entropy_buffer
        if gate is None:
            return {
                "epoch_gate_enabled": False,
                "epoch_gate_freeze_fraction": None,
                "epoch_gate_history_window": None,
                "epoch_gate_min_history": None,
                "epoch_gate_history_sizes": {},
                "epoch_gate_observed_counts": {},
                "epoch_gate_ready_observed_counts": {},
                "epoch_gate_frozen_counts": {},
                "epoch_gate_frozen_examples": 0,
                "epoch_gate_ready_examples": 0,
                "epoch_gate_freeze_rate_ready": None,
            }
        frozen = int(sum(gate.frozen_counts.values()))
        ready = int(sum(gate.ready_observed_counts.values()))
        return {
            "epoch_gate_enabled": gate.enabled,
            "epoch_gate_freeze_fraction": gate.freeze_fraction,
            "epoch_gate_history_window": gate.history_window,
            "epoch_gate_min_history": gate.min_history,
            "epoch_gate_history_sizes": gate.history_sizes(),
            "epoch_gate_observed_counts": dict(sorted(gate.observed_counts.items())),
            "epoch_gate_ready_observed_counts": dict(sorted(gate.ready_observed_counts.items())),
            "epoch_gate_frozen_counts": dict(sorted(gate.frozen_counts.items())),
            "epoch_gate_frozen_examples": frozen,
            "epoch_gate_ready_examples": ready,
            "epoch_gate_freeze_rate_ready": None if ready == 0 else float(frozen / ready),
        }

    def probe_gate_info(self) -> dict[str, object]:
        buffer = self.probe_buffer
        return {
            "probe_gate_mode": self.probe_gate_mode,
            "probe_gate_enabled": self.probe_gate_mode == "gate",
            "probe_shadow_enabled": self.probe_gate_mode == "shadow",
            "probe_acceptance_threshold": self.probe_acceptance_threshold,
            "probe_gain_threshold": self.probe_gain_threshold,
            "probe_acceptance_rule": self.probe_acceptance_rule,
            "probe_drift_metric": self.probe_drift_metric,
            "probe_buffer_capacity_sequences": (
                None if buffer is None else buffer.capacity_sequences
            ),
            "probe_samples_per_batch": None if buffer is None else buffer.samples_per_batch,
            "probe_min_sequences": self.probe_min_sequences,
            "probe_eval_sequences": self.probe_eval_sequences,
            "probe_candidate_updates": self.probe_candidate_count,
            "probe_accepted_updates": self.probe_accept_count,
            "probe_rejected_updates": self.probe_reject_count,
            "probe_would_reject_updates": self.probe_would_reject_count,
            "probe_acceptance_rate": (
                None
                if self.probe_candidate_count == 0
                else float(self.probe_accept_count / self.probe_candidate_count)
            ),
            "sequence_consistency_weight": self.sequence_consistency_weight,
            "sequence_consistency_metric": self.sequence_consistency_metric,
            "sequence_weighting_mode": self.sequence_weighting_mode,
            "sequence_entropy_quantile": self.sequence_entropy_quantile,
            "sequence_js_threshold": self.sequence_js_threshold,
            "sequence_soft_entropy_temperature": self.sequence_soft_entropy_temperature,
            "sequence_soft_js_temperature": self.sequence_soft_js_temperature,
            "sequence_min_selected_examples": self.sequence_min_selected_examples,
            "sequence_memory_mode": self.sequence_memory_mode,
            "sequence_memory_threshold": self.sequence_memory_threshold,
            "sequence_memory_momentum": self.sequence_memory_momentum,
            "sequence_memory_warmup_batches": self.sequence_memory_warmup_batches,
            "sequence_memory_batches": self.sequence_memory_batches,
            "sequence_teacher_weight": self.sequence_teacher_weight,
            "class_balanced_entropy": self.class_balanced_entropy,
            "class_balanced_teacher": self.class_balanced_teacher,
        }
