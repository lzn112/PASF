from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ProbeBatch:
    x: torch.Tensor
    valid_mask: torch.Tensor | None


class RollingSequenceProbeBuffer:
    """Small causal CPU cache of earlier target sequences for update validation."""

    def __init__(self, *, capacity_sequences: int = 8, samples_per_batch: int = 1) -> None:
        if capacity_sequences < 1:
            raise ValueError("capacity_sequences must be >= 1.")
        if samples_per_batch < 1:
            raise ValueError("samples_per_batch must be >= 1.")
        if samples_per_batch > capacity_sequences:
            raise ValueError("samples_per_batch must not exceed capacity_sequences.")
        self.capacity_sequences = int(capacity_sequences)
        self.samples_per_batch = int(samples_per_batch)
        self._sequences: deque[ProbeBatch] = deque(maxlen=self.capacity_sequences)

    def __len__(self) -> int:
        return len(self._sequences)

    def record(self, x: torch.Tensor, valid_mask: torch.Tensor | None) -> None:
        if x.ndim < 2:
            raise ValueError("Probe inputs must have a batch dimension.")
        if valid_mask is not None and valid_mask.shape[0] != x.shape[0]:
            raise ValueError("Probe valid_mask and x must have the same batch dimension.")
        if x.shape[0] == 0:
            return
        if valid_mask is None:
            eligible = torch.arange(x.shape[0], device=x.device)
        else:
            flattened = valid_mask.to(dtype=torch.bool).reshape(valid_mask.shape[0], -1)
            eligible = torch.nonzero(flattened.any(dim=1), as_tuple=False).reshape(-1)
        if eligible.numel() == 0:
            return
        count = min(self.samples_per_batch, int(eligible.numel()))
        if count == 1:
            selected = eligible[:1]
        else:
            positions = torch.linspace(0, eligible.numel() - 1, steps=count, device=eligible.device)
            selected = eligible[positions.round().long()]
        for index in selected.tolist():
            cached_x = x[index : index + 1].detach().to(device="cpu").clone()
            cached_mask = (
                None
                if valid_mask is None
                else valid_mask[index : index + 1].detach().to(device="cpu", dtype=torch.bool).clone()
            )
            self._sequences.append(ProbeBatch(cached_x, cached_mask))

    def batch(
        self,
        *,
        device: torch.device,
        max_sequences: int,
    ) -> ProbeBatch | None:
        if max_sequences < 1:
            raise ValueError("max_sequences must be >= 1.")
        if not self._sequences:
            return None
        selected = list(self._sequences)[-max_sequences:]
        shapes = {tuple(item.x.shape[1:]) for item in selected}
        if len(shapes) != 1:
            raise ValueError("Cached probe sequences must share non-batch dimensions.")
        x = torch.cat([item.x for item in selected], dim=0).to(device=device)
        masks = [item.valid_mask for item in selected]
        if all(mask is None for mask in masks):
            valid_mask = None
        elif any(mask is None for mask in masks):
            raise ValueError("Cached probe sequences cannot mix missing and present masks.")
        else:
            valid_mask = torch.cat([mask for mask in masks if mask is not None], dim=0).to(device=device)
        return ProbeBatch(x=x, valid_mask=valid_mask)

    def reset(self) -> None:
        self._sequences.clear()
