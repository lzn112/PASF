from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from .gating import apply_entropy_gate, flatten_valid_logits, transition_consistency_penalty
from .tent import configure_model_for_tent


def configure_model_for_eata(model: nn.Module, bn_affine_only: bool = True) -> nn.Module:
    """EATA uses the same BatchNorm-only adaptation setup as Tent in this project."""
    return configure_model_for_tent(model, bn_affine_only=bn_affine_only)


def update_model_probs(
    current_model_probs: torch.Tensor | None,
    new_probs: torch.Tensor,
    *,
    momentum: float,
) -> torch.Tensor | None:
    if new_probs.numel() == 0:
        return None if current_model_probs is None else current_model_probs.detach()
    mean_probs = new_probs.detach().mean(dim=0)
    if current_model_probs is None:
        return mean_probs
    return momentum * current_model_probs.detach() + (1.0 - momentum) * mean_probs


@dataclass(frozen=True)
class EATAStepState:
    entropy: float | None
    valid_examples: int
    reliable_examples: int
    selected_examples: int
    updated: bool
    reason: str
    steps_completed: int
    fisher_penalty: float
    sequence_consistency_loss: float | None


class EATAAdapter(nn.Module):
    """Sequence-aware EATA wrapper with entropy and redundancy filtering."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        fishers: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
        fisher_alpha: float = 50.0,
        steps_per_batch: int = 1,
        episodic: bool = False,
        entropy_margin: float | None = None,
        redundancy_margin: float = 0.05,
        probs_momentum: float = 0.9,
        sequence_consistency_weight: float = 0.0,
        sequence_consistency_metric: str = "transition",
        prediction_timing: str = "post_update",
    ) -> None:
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.fishers = fishers
        self.fisher_alpha = float(fisher_alpha)
        self.steps_per_batch = int(steps_per_batch)
        self.episodic = bool(episodic)
        self.entropy_margin = float(entropy_margin) if entropy_margin is not None else None
        self.redundancy_margin = float(redundancy_margin)
        self.probs_momentum = float(probs_momentum)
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
        self.current_model_probs: torch.Tensor | None = None
        self.update_count = 0
        self.reliable_count = 0
        self.selected_count = 0
        self.last_step = EATAStepState(
            entropy=None,
            valid_examples=0,
            reliable_examples=0,
            selected_examples=0,
            updated=False,
            reason="not_run",
            steps_completed=0,
            fisher_penalty=0.0,
            sequence_consistency_loss=None,
        )

    @staticmethod
    def _flatten_valid_logits(logits: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        return flatten_valid_logits(logits, valid_mask)

    def _gradients_are_finite(self) -> bool:
        for group in self.optimizer.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                    return False
        return True

    def _fisher_penalty(self) -> torch.Tensor:
        if not self.fishers:
            return torch.zeros((), device=next(self.model.parameters()).device)
        penalty = None
        for name, parameter in self.model.named_parameters():
            fisher_item = self.fishers.get(name) if self.fishers is not None else None
            if fisher_item is None:
                continue
            fisher, reference = fisher_item
            term = (fisher * (parameter - reference) ** 2).sum()
            penalty = term if penalty is None else penalty + term
        if penalty is None:
            return torch.zeros((), device=next(self.model.parameters()).device)
        return penalty * self.fisher_alpha

    @torch.enable_grad()
    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.episodic:
            self.reset()

        outputs = None
        steps_completed = 0
        last_entropy: float | None = None
        fisher_penalty_value = 0.0
        sequence_consistency_loss_value: float | None = None
        last_valid = 0
        last_reliable = 0
        last_selected = 0
        updated = False
        reason = "no_steps"

        for _ in range(self.steps_per_batch):
            outputs = self.model(x)
            gate = apply_entropy_gate(
                outputs,
                valid_mask,
                entropy_margin=self.entropy_margin,
            )
            last_valid = gate.valid_examples
            if last_valid == 0:
                reason = "no_valid_examples"
                break
            if gate.enabled and not gate.all_finite:
                reason = "nonfinite_entropy"
                self.optimizer.zero_grad(set_to_none=True)
                break

            margin = self.entropy_margin
            last_reliable = gate.selected_examples
            self.reliable_count += last_reliable
            if last_reliable == 0:
                reason = "no_gate_selected_examples"
                break

            reliable_logits = gate.selected_logits
            reliable_entropies = gate.selected_entropies
            reliable_probs = torch.softmax(reliable_logits, dim=-1)
            selected_mask = torch.ones(
                reliable_probs.shape[0],
                dtype=torch.bool,
                device=reliable_probs.device,
            )
            if self.current_model_probs is not None and reliable_probs.numel() > 0:
                cosine = F.cosine_similarity(
                    self.current_model_probs.unsqueeze(0),
                    reliable_probs,
                    dim=1,
                )
                selected_mask = torch.abs(cosine) < self.redundancy_margin

            last_selected = int(selected_mask.sum().item())
            self.selected_count += last_selected
            selected_probs = reliable_probs[selected_mask]
            self.current_model_probs = update_model_probs(
                self.current_model_probs,
                selected_probs,
                momentum=self.probs_momentum,
            )
            if last_selected == 0:
                reason = "all_redundant_examples"
                break

            selected_entropies = reliable_entropies[selected_mask]
            coeff = (
                torch.exp(float(margin) - selected_entropies.detach())
                if margin is not None
                else torch.ones_like(selected_entropies)
            )
            entropy_loss = (selected_entropies * coeff).mean()
            last_entropy = float(entropy_loss.detach().cpu().item())
            if not torch.isfinite(entropy_loss):
                reason = "nonfinite_loss"
                self.optimizer.zero_grad(set_to_none=True)
                break

            fisher_penalty = self._fisher_penalty()
            fisher_penalty_value = float(fisher_penalty.detach().cpu().item())
            loss = entropy_loss + fisher_penalty
            if self.sequence_consistency_weight > 0.0:
                if self.sequence_reference_model is None:
                    raise RuntimeError("sequence_reference_model is missing while sequence consistency is enabled.")
                with torch.no_grad():
                    reference_outputs = self.sequence_reference_model(x)
                sequence_loss = transition_consistency_penalty(
                    outputs,
                    reference_outputs,
                    valid_mask,
                )
                sequence_consistency_loss_value = float(sequence_loss.detach().cpu().item())
                loss = loss + self.sequence_consistency_weight * sequence_loss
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
            self.optimizer.step()
            self.update_count += 1
            steps_completed += 1
            updated = True
            reason = "updated"

        if outputs is None:
            outputs = self.model(x)
        elif updated and self.prediction_timing == "post_update":
            with torch.no_grad():
                outputs = self.model(x)

        self.last_step = EATAStepState(
            entropy=last_entropy,
            valid_examples=last_valid,
            reliable_examples=last_reliable,
            selected_examples=last_selected,
            updated=updated,
            reason=reason,
            steps_completed=steps_completed,
            fisher_penalty=fisher_penalty_value,
            sequence_consistency_loss=sequence_consistency_loss_value,
        )
        return outputs

    def reset(self) -> None:
        self.model.load_state_dict(self.model_state)
        self.optimizer.load_state_dict(self.optimizer_state)
        self.current_model_probs = None
        self.update_count = 0
        self.reliable_count = 0
        self.selected_count = 0
        self.last_step = EATAStepState(
            entropy=None,
            valid_examples=0,
            reliable_examples=0,
            selected_examples=0,
            updated=False,
            reason="reset",
            steps_completed=0,
            fisher_penalty=0.0,
            sequence_consistency_loss=None,
        )
