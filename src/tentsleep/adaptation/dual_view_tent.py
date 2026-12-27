from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn

from .gating import flatten_valid_logits
from .tent import set_target_bn_stat_updates_enabled


@dataclass(frozen=True)
class DualViewTentStepState:
    entropy: float | None
    consistency_js: float | None
    anchor_kl: float | None
    total_loss: float | None
    valid_examples: int
    updated: bool
    reason: str
    steps_completed: int


class DualViewTentAdapter(nn.Module):
    """Tent update over raw and PASF views with a shared adapted model.

    The predictive entropy is minimized on a probability mixture of the two
    views. A Jensen-Shannon term discourages view-specific decisions, while an
    optional frozen-source KL term anchors the raw branch.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        *,
        source_anchor: nn.Module | None = None,
        steps_per_batch: int = 1,
        prediction_timing: str = "post_update",
        fusion_pasf_weight: float = 0.5,
        consistency_weight: float = 0.5,
        anchor_weight: float = 0.0,
        gradient_clip_norm: float | None = None,
    ) -> None:
        super().__init__()
        if steps_per_batch < 1:
            raise ValueError("steps_per_batch must be >= 1")
        if prediction_timing not in {"pre_update", "post_update"}:
            raise ValueError("prediction_timing must be 'pre_update' or 'post_update'")
        if not 0.0 <= fusion_pasf_weight <= 1.0:
            raise ValueError("fusion_pasf_weight must be in [0, 1]")
        if consistency_weight < 0.0 or anchor_weight < 0.0:
            raise ValueError("consistency_weight and anchor_weight must be non-negative")
        if anchor_weight > 0.0 and source_anchor is None:
            raise ValueError("source_anchor is required when anchor_weight is positive")
        if gradient_clip_norm is not None and gradient_clip_norm <= 0.0:
            raise ValueError("gradient_clip_norm must be positive when provided")
        self.model = model
        self.optimizer = optimizer
        self.source_anchor = source_anchor
        if self.source_anchor is not None:
            self.source_anchor.eval()
            for parameter in self.source_anchor.parameters():
                parameter.requires_grad_(False)
        self.steps_per_batch = int(steps_per_batch)
        self.prediction_timing = prediction_timing
        self.fusion_pasf_weight = float(fusion_pasf_weight)
        self.consistency_weight = float(consistency_weight)
        self.anchor_weight = float(anchor_weight)
        self.gradient_clip_norm = gradient_clip_norm
        self._parameters = list(
            dict.fromkeys(
                parameter
                for group in optimizer.param_groups
                for parameter in group["params"]
            )
        )
        if not self._parameters:
            raise ValueError("optimizer contains no parameters")
        self.model_state = deepcopy(model.state_dict())
        self.optimizer_state = deepcopy(optimizer.state_dict())
        self.update_count = 0
        self.last_raw_outputs: torch.Tensor | None = None
        self.last_pasf_outputs: torch.Tensor | None = None
        self.last_step = self._empty_state("not_run")

    @staticmethod
    def _empty_state(reason: str) -> DualViewTentStepState:
        return DualViewTentStepState(
            entropy=None,
            consistency_js=None,
            anchor_kl=None,
            total_loss=None,
            valid_examples=0,
            updated=False,
            reason=reason,
            steps_completed=0,
        )

    @staticmethod
    def _js_divergence(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        midpoint = 0.5 * (p + q)
        tiny = torch.finfo(p.dtype).tiny
        kl_p = (p * (p.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())).sum(dim=-1)
        kl_q = (q * (q.clamp_min(tiny).log() - midpoint.clamp_min(tiny).log())).sum(dim=-1)
        return 0.5 * (kl_p + kl_q)

    def _loss_terms(
        self,
        raw_logits: torch.Tensor,
        pasf_logits: torch.Tensor,
        raw_x: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
        raw_valid = flatten_valid_logits(raw_logits, valid_mask)
        pasf_valid = flatten_valid_logits(pasf_logits, valid_mask)
        if raw_valid.shape != pasf_valid.shape:
            raise ValueError("raw and PASF logits must contain the same valid epochs")
        valid_examples = int(raw_valid.shape[0])
        if valid_examples == 0:
            raise ValueError("dual-view batch contains no valid epochs")
        raw_probs = torch.softmax(raw_valid, dim=-1)
        pasf_probs = torch.softmax(pasf_valid, dim=-1)
        mixed = (
            (1.0 - self.fusion_pasf_weight) * raw_probs
            + self.fusion_pasf_weight * pasf_probs
        )
        tiny = torch.finfo(mixed.dtype).tiny
        entropy = -(mixed * mixed.clamp_min(tiny).log()).sum(dim=-1).mean()
        consistency = self._js_divergence(raw_probs, pasf_probs).mean()
        anchor_loss = None
        if self.anchor_weight > 0.0:
            if self.source_anchor is None:
                raise RuntimeError("source anchor is unavailable")
            with torch.no_grad():
                anchor_logits = self.source_anchor(raw_x)
                anchor_probs = torch.softmax(
                    flatten_valid_logits(anchor_logits, valid_mask), dim=-1
                )
            raw_log_probs = torch.log_softmax(raw_valid, dim=-1)
            anchor_loss = (
                anchor_probs
                * (anchor_probs.clamp_min(tiny).log() - raw_log_probs)
            ).sum(dim=-1).mean()
        return entropy, consistency, anchor_loss, valid_examples

    @staticmethod
    def _fused_logits(
        raw_logits: torch.Tensor,
        pasf_logits: torch.Tensor,
        pasf_weight: float,
    ) -> torch.Tensor:
        mixed = (
            (1.0 - pasf_weight) * torch.softmax(raw_logits, dim=-1)
            + pasf_weight * torch.softmax(pasf_logits, dim=-1)
        )
        return mixed.clamp_min(torch.finfo(mixed.dtype).tiny).log()

    def _gradients_are_finite(self) -> bool:
        return all(
            parameter.grad is None or torch.isfinite(parameter.grad).all()
            for parameter in self._parameters
        )

    @torch.enable_grad()
    def forward(
        self,
        raw_x: torch.Tensor,
        pasf_x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if raw_x.shape != pasf_x.shape:
            raise ValueError("raw_x and pasf_x must have identical shapes")
        first_raw = None
        first_pasf = None
        entropy_value = None
        consistency_value = None
        anchor_value = None
        total_value = None
        valid_examples = 0
        steps_completed = 0
        reason = "no_steps"
        updated = False
        for _ in range(self.steps_per_batch):
            set_target_bn_stat_updates_enabled(self.model, True)
            raw_logits = self.model(raw_x)
            pasf_logits = self.model(pasf_x)
            set_target_bn_stat_updates_enabled(self.model, False)
            if first_raw is None:
                first_raw = raw_logits.detach()
                first_pasf = pasf_logits.detach()
            try:
                entropy, consistency, anchor_loss, valid_examples = self._loss_terms(
                    raw_logits, pasf_logits, raw_x, valid_mask
                )
            except ValueError:
                reason = "no_valid_examples"
                break
            loss = entropy + self.consistency_weight * consistency
            if anchor_loss is not None:
                loss = loss + self.anchor_weight * anchor_loss
            if not torch.isfinite(loss):
                reason = "nonfinite_loss"
                break
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not self._gradients_are_finite():
                self.optimizer.zero_grad(set_to_none=True)
                reason = "nonfinite_gradient"
                break
            if self.gradient_clip_norm is not None:
                nn.utils.clip_grad_norm_(self._parameters, self.gradient_clip_norm)
            self.optimizer.step()
            self.update_count += 1
            steps_completed += 1
            updated = True
            reason = "updated"
            entropy_value = float(entropy.detach().cpu().item())
            consistency_value = float(consistency.detach().cpu().item())
            anchor_value = (
                None if anchor_loss is None else float(anchor_loss.detach().cpu().item())
            )
            total_value = float(loss.detach().cpu().item())

        if self.prediction_timing == "post_update" and updated:
            with torch.no_grad():
                raw_outputs = self.model(raw_x)
                pasf_outputs = self.model(pasf_x)
        else:
            raw_outputs = first_raw
            pasf_outputs = first_pasf
        if raw_outputs is None or pasf_outputs is None:
            with torch.no_grad():
                raw_outputs = self.model(raw_x)
                pasf_outputs = self.model(pasf_x)
        self.last_raw_outputs = raw_outputs.detach()
        self.last_pasf_outputs = pasf_outputs.detach()
        self.last_step = DualViewTentStepState(
            entropy=entropy_value,
            consistency_js=consistency_value,
            anchor_kl=anchor_value,
            total_loss=total_value,
            valid_examples=valid_examples,
            updated=updated,
            reason=reason,
            steps_completed=steps_completed,
        )
        return self._fused_logits(
            raw_outputs,
            pasf_outputs,
            self.fusion_pasf_weight,
        )

    def reset(self) -> None:
        self.model.load_state_dict(self.model_state, strict=True)
        self.optimizer.load_state_dict(self.optimizer_state)
        self.update_count = 0
        self.last_raw_outputs = None
        self.last_pasf_outputs = None
        self.last_step = self._empty_state("reset")
