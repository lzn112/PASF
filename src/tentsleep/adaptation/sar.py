from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from .gating import apply_entropy_gate, softmax_entropy, transition_consistency_penalty
from .tent import collect_bn_affine_params, configure_model_for_bn_stats


def update_ema(ema: float | None, new_value: float, *, momentum: float = 0.9) -> float:
    if ema is None:
        return float(new_value)
    return float(momentum * ema + (1.0 - momentum) * new_value)


class SAMOptimizer(torch.optim.Optimizer):
    """Minimal SAM optimizer used by SAR."""

    def __init__(
        self,
        params,
        base_optimizer,
        rho: float = 0.05,
        adaptive: bool = False,
        **kwargs,
    ) -> None:
        if rho < 0.0:
            raise ValueError(f"Invalid rho, should be non-negative: {rho}")
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, *, zero_grad: bool = False) -> None:
        grad_norm = self._grad_norm()
        grad_norm_value = float(grad_norm.detach().cpu().item())
        for group in self.param_groups:
            if not math.isfinite(grad_norm_value) or grad_norm_value == 0.0:
                scale = 0.0
            else:
                scale = float(group["rho"]) / (grad_norm_value + 1e-12)
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                self.state[parameter]["old_p"] = parameter.data.clone()
                direction = torch.pow(parameter, 2) if group["adaptive"] else 1.0
                parameter.add_(direction * parameter.grad * scale)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, *, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for parameter in group["params"]:
                state = self.state.get(parameter, {})
                if "old_p" in state:
                    parameter.data = state["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def cancel_step(self, *, zero_grad: bool = False) -> None:
        for group in self.param_groups:
            for parameter in group["params"]:
                state = self.state.get(parameter, {})
                if "old_p" in state:
                    parameter.data = state["old_p"]
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):  # pragma: no cover - not used by SAR
        raise NotImplementedError("Use first_step and second_step explicitly for SAM-based SAR updates.")

    def _grad_norm(self) -> torch.Tensor:
        reference_param = None
        pieces = []
        for group in self.param_groups:
            for parameter in group["params"]:
                reference_param = parameter if reference_param is None else reference_param
                if parameter.grad is None:
                    continue
                direction = torch.abs(parameter) if group["adaptive"] else 1.0
                pieces.append((direction * parameter.grad).norm(p=2))
        if reference_param is None:
            return torch.tensor(0.0)
        if not pieces:
            return torch.zeros((), device=reference_param.device)
        return torch.norm(torch.stack([piece.to(reference_param.device) for piece in pieces]), p=2)

    def load_state_dict(self, state_dict) -> None:
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups


def configure_model_for_sar(model: nn.Module, *, bn_affine_only: bool = True) -> nn.Module:
    if not bn_affine_only:
        raise ValueError("SAR in this project only supports BatchNorm affine adaptation.")
    return configure_model_for_bn_stats(model, affine_trainable=True)


@dataclass(frozen=True)
class SARStepState:
    entropy_before_update: float | None
    entropy_after_first_step: float | None
    ema: float | None
    valid_examples: int
    reliable_examples_first: int
    reliable_examples_second: int
    updated: bool
    reason: str
    steps_completed: int
    recovery_reset: bool
    sequence_consistency_loss_first: float | None
    sequence_consistency_loss_second: float | None


class SARAdapter(nn.Module):
    """Subject-reset SAR wrapper for online entropy minimization."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: SAMOptimizer,
        *,
        margin_e0: float | None,
        reset_constant_em: float,
        steps_per_batch: int = 1,
        episodic: bool = False,
        sequence_consistency_weight: float = 0.0,
        sequence_consistency_metric: str = "transition",
        prediction_timing: str = "post_update",
    ) -> None:
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        if margin_e0 is not None and margin_e0 <= 0.0:
            raise ValueError("margin_e0 must be positive when provided.")
        self.margin_e0 = None if margin_e0 is None else float(margin_e0)
        self.reset_constant_em = float(reset_constant_em)
        self.steps_per_batch = int(steps_per_batch)
        self.episodic = bool(episodic)
        if sequence_consistency_weight < 0.0:
            raise ValueError("sequence_consistency_weight must be non-negative.")
        if sequence_consistency_metric not in {"transition"}:
            raise ValueError("sequence_consistency_metric must be 'transition'.")
        if prediction_timing not in {"pre_update", "post_update"}:
            raise ValueError("prediction_timing must be 'pre_update' or 'post_update'.")
        self.sequence_consistency_weight = float(sequence_consistency_weight)
        self.sequence_consistency_metric = sequence_consistency_metric
        self.prediction_timing = prediction_timing
        self.sequence_reference_model: nn.Module | None = None
        if self.sequence_consistency_weight > 0.0:
            self.sequence_reference_model = deepcopy(model)
            self.sequence_reference_model.eval()
            for parameter in self.sequence_reference_model.parameters():
                parameter.requires_grad_(False)
        self.model_state = deepcopy(model.state_dict())
        self.optimizer_state = deepcopy(optimizer.state_dict())
        self.ema: float | None = None
        self.update_count = 0
        self.recovery_count = 0
        self.last_step = SARStepState(
            entropy_before_update=None,
            entropy_after_first_step=None,
            ema=None,
            valid_examples=0,
            reliable_examples_first=0,
            reliable_examples_second=0,
            updated=False,
            reason="not_run",
            steps_completed=0,
            recovery_reset=False,
            sequence_consistency_loss_first=None,
            sequence_consistency_loss_second=None,
        )

    @staticmethod
    def _flatten_valid_entropy(
        logits: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, int]:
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
        return selected, int(selected.numel())

    def _gradients_are_finite(self) -> bool:
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    return False
        return True

    def _restore_initial_state(self, *, clear_counters: bool) -> None:
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)
        self.ema = None
        if clear_counters:
            self.update_count = 0
            self.recovery_count = 0

    @torch.enable_grad()
    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.episodic:
            self.reset()

        outputs = None
        reason = "no_steps"
        steps_completed = 0
        updated = False
        recovery_reset = False
        valid_examples = 0
        reliable_examples_first = 0
        reliable_examples_second = 0
        entropy_before_update: float | None = None
        entropy_after_first_step: float | None = None
        sequence_consistency_loss_first: float | None = None
        sequence_consistency_loss_second: float | None = None

        for _ in range(self.steps_per_batch):
            outputs = self.model(x)
            reference_outputs = None
            if self.sequence_consistency_weight > 0.0:
                if self.sequence_reference_model is None:
                    raise RuntimeError("sequence_reference_model is missing while sequence consistency is enabled.")
                with torch.no_grad():
                    reference_outputs = self.sequence_reference_model(x)
            gate_first = apply_entropy_gate(
                outputs,
                valid_mask,
                entropy_margin=self.margin_e0,
            )
            entropy_vector = gate_first.entropies
            valid_examples = gate_first.valid_examples
            if valid_examples == 0:
                reason = "no_valid_examples"
                break
            if gate_first.enabled and not gate_first.all_finite:
                reason = "nonfinite_entropy_first"
                self.optimizer.zero_grad(set_to_none=True)
                break

            reliable_mask_first = gate_first.selected_mask
            reliable_examples_first = gate_first.selected_examples
            if reliable_examples_first == 0:
                reason = "no_gate_selected_examples_first"
                break

            loss = entropy_vector[reliable_mask_first].mean()
            entropy_before_update = float(loss.detach().cpu().item())
            if self.sequence_consistency_weight > 0.0:
                if reference_outputs is None:
                    raise RuntimeError("reference_outputs are missing while sequence consistency is enabled.")
                sequence_loss_first = transition_consistency_penalty(
                    outputs,
                    reference_outputs,
                    valid_mask,
                )
                sequence_consistency_loss_first = float(sequence_loss_first.detach().cpu().item())
                loss = loss + self.sequence_consistency_weight * sequence_loss_first
            if not torch.isfinite(loss):
                reason = "nonfinite_loss_first"
                self.optimizer.zero_grad(set_to_none=True)
                break

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not self._gradients_are_finite():
                reason = "nonfinite_gradient_first"
                self.optimizer.zero_grad(set_to_none=True)
                break
            self.optimizer.first_step(zero_grad=True)

            outputs_second = self.model(x)
            gate_second = apply_entropy_gate(
                outputs_second,
                valid_mask,
                entropy_margin=self.margin_e0,
            )
            entropy_vector_second = gate_second.entropies
            valid_examples_second = gate_second.valid_examples
            if valid_examples_second != valid_examples:
                self.optimizer.cancel_step(zero_grad=True)
                raise RuntimeError(
                    f"Valid-example count changed during SAR update: {valid_examples_second} vs {valid_examples}"
                )
            if gate_second.enabled and not gate_second.all_finite:
                self.optimizer.cancel_step(zero_grad=True)
                reason = "nonfinite_entropy_second"
                break
            entropy_after_first = entropy_vector_second[reliable_mask_first]
            if entropy_after_first.numel() == 0:
                self.optimizer.cancel_step(zero_grad=True)
                reason = "no_reliable_examples_after_first_step"
                break

            entropy_after_first_step = float(entropy_after_first.mean().detach().cpu().item())
            reliable_mask_second = gate_second.selected_mask[reliable_mask_first]
            reliable_examples_second = int(reliable_mask_second.sum().item())
            if reliable_examples_second == 0:
                self.optimizer.cancel_step(zero_grad=True)
                reason = "no_gate_selected_examples_second"
                break

            loss_second = entropy_after_first[reliable_mask_second].mean()
            if self.sequence_consistency_weight > 0.0:
                if reference_outputs is None:
                    raise RuntimeError("reference_outputs are missing while sequence consistency is enabled.")
                sequence_loss_second = transition_consistency_penalty(
                    outputs_second,
                    reference_outputs,
                    valid_mask,
                )
                sequence_consistency_loss_second = float(sequence_loss_second.detach().cpu().item())
                loss_second = loss_second + self.sequence_consistency_weight * sequence_loss_second
            if not torch.isfinite(loss_second):
                self.optimizer.cancel_step(zero_grad=True)
                reason = "nonfinite_loss_second"
                break

            self.ema = update_ema(self.ema, float(loss_second.detach().cpu().item()))
            loss_second.backward()
            if not self._gradients_are_finite():
                self.optimizer.cancel_step(zero_grad=True)
                reason = "nonfinite_gradient_second"
                break
            self.optimizer.second_step(zero_grad=True)
            self.update_count += 1
            steps_completed += 1
            updated = True
            reason = "updated"

            if self.ema is not None and self.ema < self.reset_constant_em:
                self._restore_initial_state(clear_counters=False)
                self.recovery_count += 1
                recovery_reset = True
                reason = "updated_then_recovered"

        if outputs is None:
            outputs = self.model(x)
        elif updated and self.prediction_timing == "post_update":
            with torch.no_grad():
                outputs = self.model(x)
        self.last_step = SARStepState(
            entropy_before_update=entropy_before_update,
            entropy_after_first_step=entropy_after_first_step,
            ema=self.ema,
            valid_examples=valid_examples,
            reliable_examples_first=reliable_examples_first,
            reliable_examples_second=reliable_examples_second,
            updated=updated,
            reason=reason,
            steps_completed=steps_completed,
            recovery_reset=recovery_reset,
            sequence_consistency_loss_first=sequence_consistency_loss_first,
            sequence_consistency_loss_second=sequence_consistency_loss_second,
        )
        return outputs

    def reset(self) -> None:
        self._restore_initial_state(clear_counters=True)
        self.last_step = SARStepState(
            entropy_before_update=None,
            entropy_after_first_step=None,
            ema=None,
            valid_examples=0,
            reliable_examples_first=0,
            reliable_examples_second=0,
            updated=False,
            reason="reset",
            steps_completed=0,
            recovery_reset=False,
            sequence_consistency_loss_first=None,
            sequence_consistency_loss_second=None,
        )
