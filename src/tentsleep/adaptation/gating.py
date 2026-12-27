from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np
import torch


def softmax_entropy(logits: torch.Tensor, *, class_dim: int = -1) -> torch.Tensor:
    """Return entropy along the class axis for epoch or sequence logits."""
    prob = torch.softmax(logits, dim=class_dim)
    log_prob = torch.log_softmax(logits, dim=class_dim)
    return -(prob * log_prob).sum(dim=class_dim)


def soft_transition_matrix(
    logits: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Return a target-only soft transition matrix from adjacent valid epochs."""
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
        raise ValueError(f"Unsupported logits shape for transition matrix: {tuple(logits.shape)}")
    if transitions == 0:
        return matrix
    return matrix / float(transitions)


def transition_consistency_penalty(
    logits_current: torch.Tensor,
    logits_reference: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Squared drift between current and reference soft sleep-stage transitions."""
    current = soft_transition_matrix(logits_current, valid_mask)
    reference = soft_transition_matrix(logits_reference.detach(), valid_mask)
    return (current - reference).square().sum()


@dataclass(frozen=True)
class EntropyGateResult:
    valid_logits: torch.Tensor
    entropies: torch.Tensor
    selected_mask: torch.Tensor
    enabled: bool
    entropy_margin: float | None
    all_finite: bool

    @property
    def valid_examples(self) -> int:
        return int(self.valid_logits.shape[0])

    @property
    def selected_examples(self) -> int:
        return int(self.selected_mask.sum().item())

    @property
    def rejected_examples(self) -> int:
        return self.valid_examples - self.selected_examples

    @property
    def selected_logits(self) -> torch.Tensor:
        return self.valid_logits[self.selected_mask]

    @property
    def selected_entropies(self) -> torch.Tensor:
        return self.entropies[self.selected_mask]


@dataclass(frozen=True)
class BufferedEpochGateResult:
    """Decision made from history that predates the current batch."""

    selected_mask: torch.Tensor
    ready_mask: torch.Tensor
    thresholds: dict[int, float]
    history_sizes: dict[int, int]
    frozen_counts: dict[int, int]

    @property
    def frozen_examples(self) -> int:
        return int((~self.selected_mask).sum().item())

    @property
    def ready_examples(self) -> int:
        return int(self.ready_mask.sum().item())


class ClassConditionalEntropyBuffer:
    """Rolling per-predicted-class entropy reference for causal epoch gating.

    The current batch is scored against earlier batches only. Call :meth:`record`
    after the update decision so an epoch never contributes to its own threshold.
    """

    def __init__(
        self,
        *,
        freeze_fraction: float,
        history_window: int = 512,
        min_history: int = 64,
    ) -> None:
        if not 0.0 <= freeze_fraction < 1.0:
            raise ValueError("freeze_fraction must satisfy 0 <= fraction < 1.")
        if history_window < 1:
            raise ValueError("history_window must be >= 1.")
        if min_history < 1:
            raise ValueError("min_history must be >= 1.")
        if min_history > history_window:
            raise ValueError("min_history must not exceed history_window.")
        self.freeze_fraction = float(freeze_fraction)
        self.history_window = int(history_window)
        self.min_history = int(min_history)
        self._history: dict[int, deque[float]] = {}
        self.observed_counts: dict[int, int] = {}
        self.ready_observed_counts: dict[int, int] = {}
        self.frozen_counts: dict[int, int] = {}

    @property
    def enabled(self) -> bool:
        return self.freeze_fraction > 0.0

    def _class_history(self, class_index: int) -> deque[float]:
        if class_index not in self._history:
            self._history[class_index] = deque(maxlen=self.history_window)
        return self._history[class_index]

    def history_sizes(self) -> dict[int, int]:
        return {class_index: len(values) for class_index, values in sorted(self._history.items())}

    def select(
        self,
        entropies: torch.Tensor,
        predicted_classes: torch.Tensor,
    ) -> BufferedEpochGateResult:
        if entropies.ndim != 1 or predicted_classes.ndim != 1:
            raise ValueError("entropies and predicted_classes must both be one-dimensional.")
        if entropies.shape != predicted_classes.shape:
            raise ValueError("entropies and predicted_classes must have the same shape.")
        selected = torch.ones_like(entropies, dtype=torch.bool)
        ready = torch.zeros_like(entropies, dtype=torch.bool)
        thresholds: dict[int, float] = {}
        history_sizes: dict[int, int] = {}
        frozen_counts: dict[int, int] = {}
        if entropies.numel() == 0:
            return BufferedEpochGateResult(selected, ready, thresholds, history_sizes, frozen_counts)

        entropy_values = entropies.detach().cpu().numpy().astype(float, copy=False)
        class_values = predicted_classes.detach().cpu().numpy().astype(int, copy=False)
        for class_index in np.unique(class_values):
            class_index = int(class_index)
            positions_np = np.flatnonzero(class_values == class_index)
            positions = torch.as_tensor(positions_np, device=entropies.device, dtype=torch.long)
            history = self._class_history(class_index)
            history_sizes[class_index] = len(history)
            count = int(len(positions_np))
            self.observed_counts[class_index] = self.observed_counts.get(class_index, 0) + count
            if not self.enabled or len(history) < self.min_history:
                frozen_counts[class_index] = 0
                continue
            threshold = float(np.quantile(np.asarray(history, dtype=float), self.freeze_fraction))
            thresholds[class_index] = threshold
            ready[positions] = True
            class_selected = entropies[positions] >= threshold
            selected[positions] = class_selected
            frozen = int((~class_selected).sum().item())
            frozen_counts[class_index] = frozen
            self.ready_observed_counts[class_index] = self.ready_observed_counts.get(class_index, 0) + count
            self.frozen_counts[class_index] = self.frozen_counts.get(class_index, 0) + frozen
        return BufferedEpochGateResult(selected, ready, thresholds, history_sizes, frozen_counts)

    def record(
        self,
        entropies: torch.Tensor,
        predicted_classes: torch.Tensor,
    ) -> None:
        if entropies.ndim != 1 or predicted_classes.ndim != 1:
            raise ValueError("entropies and predicted_classes must both be one-dimensional.")
        if entropies.shape != predicted_classes.shape:
            raise ValueError("entropies and predicted_classes must have the same shape.")
        entropy_values = entropies.detach().cpu().numpy().astype(float, copy=False)
        class_values = predicted_classes.detach().cpu().numpy().astype(int, copy=False)
        for entropy, class_index in zip(entropy_values, class_values):
            if np.isfinite(entropy):
                self._class_history(int(class_index)).append(float(entropy))

    def reset(self) -> None:
        self._history.clear()
        self.observed_counts.clear()
        self.ready_observed_counts.clear()
        self.frozen_counts.clear()


def flatten_valid_logits(
    logits: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Flatten valid epoch logits while preserving the final class dimension."""
    if logits.ndim == 2:
        if valid_mask is None:
            return logits
        mask = valid_mask.to(device=logits.device, dtype=torch.bool).reshape(-1)
        if mask.numel() != logits.shape[0]:
            raise ValueError(
                f"valid_mask has {mask.numel()} elements but logits has batch size {logits.shape[0]}"
            )
        return logits[mask]
    if logits.ndim == 3:
        flattened = logits.reshape(-1, logits.shape[-1])
        if valid_mask is None:
            return flattened
        mask = valid_mask.to(device=logits.device, dtype=torch.bool)
        if mask.shape != logits.shape[:-1]:
            raise ValueError(
                f"valid_mask shape {tuple(mask.shape)} does not match logits shape {tuple(logits.shape[:-1])}"
            )
        return flattened[mask.reshape(-1)]
    raise ValueError(f"Unsupported logits shape for entropy gating: {tuple(logits.shape)}")


def apply_entropy_gate(
    logits: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    entropy_margin: float | None,
) -> EntropyGateResult:
    """Select valid low-entropy epochs; ``None`` disables the entropy threshold."""
    if entropy_margin is not None and entropy_margin <= 0.0:
        raise ValueError("entropy_margin must be positive when provided.")
    valid_logits = flatten_valid_logits(logits, valid_mask)
    entropies = softmax_entropy(valid_logits, class_dim=-1)
    all_finite = bool(torch.isfinite(entropies).all().item())
    if entropy_margin is None:
        selected_mask = torch.ones_like(entropies, dtype=torch.bool)
    else:
        selected_mask = entropies < float(entropy_margin)
    return EntropyGateResult(
        valid_logits=valid_logits,
        entropies=entropies,
        selected_mask=selected_mask,
        enabled=entropy_margin is not None,
        entropy_margin=None if entropy_margin is None else float(entropy_margin),
        all_finite=all_finite,
    )
