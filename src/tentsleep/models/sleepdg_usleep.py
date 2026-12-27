from __future__ import annotations

from itertools import combinations
from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from .usleep_standard import USleepStandard


class SleepDGUSleep(nn.Module):
    """U-Sleep port of SleepDG's multi-level domain-alignment objective.

    The official SleepDG implementation aligns (1) the mean/covariance of
    epoch features and (2) the within-sequence epoch-relation matrix across
    source domains, while also reconstructing standardized input epochs.  This
    wrapper keeps those three training objectives but uses the project's
    single-EEG U-Sleep backbone so architecture and input modality remain
    controlled in LODO comparisons.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        num_classes: int,
        input_samples: int,
        n_periods: int,
        alignment_weight: float = 1.0,
        reconstruction_weight: float = 1.0,
        **usleep_kwargs: Any,
    ) -> None:
        super().__init__()
        if alignment_weight < 0 or reconstruction_weight < 0:
            raise ValueError("SleepDG loss weights must be non-negative.")
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.input_samples = int(input_samples)
        self.n_periods = int(n_periods)
        self.alignment_weight = float(alignment_weight)
        self.reconstruction_weight = float(reconstruction_weight)
        self.backbone = USleepStandard(
            in_channels=in_channels,
            num_classes=num_classes,
            input_samples=input_samples,
            n_periods=n_periods,
            **usleep_kwargs,
        )

        decoder_channels = int(self.backbone.dense_classifier[0].in_channels)
        self.reconstruction_head = nn.Conv1d(
            decoder_channels,
            self.in_channels,
            kernel_size=1,
            bias=True,
        )
        self._bottom_features: torch.Tensor | None = None
        self._decoder_features: torch.Tensor | None = None
        self._bottom_hook = self.backbone.bottom.register_forward_hook(self._capture_bottom)
        self._decoder_hook = self.backbone.dense_classifier.register_forward_pre_hook(
            self._capture_decoder
        )

    def _capture_bottom(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        # Preserve one feature vector per sleep epoch, matching SleepDG's
        # (batch, sequence, feature) representation.
        pooled = F.adaptive_avg_pool1d(output, self.n_periods)
        self._bottom_features = pooled.transpose(1, 2).contiguous()

    def _capture_decoder(
        self,
        _module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
    ) -> None:
        self._decoder_features = inputs[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    @staticmethod
    def _pairwise_epoch_distribution_loss(
        domain_features: list[torch.Tensor],
    ) -> torch.Tensor:
        if len(domain_features) < 2:
            return domain_features[0].new_zeros(()) if domain_features else torch.tensor(0.0)

        statistics: list[tuple[torch.Tensor, torch.Tensor]] = []
        for features in domain_features:
            mean = features.mean(dim=0)
            centered = features - mean
            covariance = centered.transpose(0, 1) @ centered
            covariance = covariance / max(1, features.shape[0] - 1)
            statistics.append((mean, covariance))

        loss = domain_features[0].new_zeros(())
        for left, right in combinations(range(len(statistics)), 2):
            mean_left, covariance_left = statistics[left]
            mean_right, covariance_right = statistics[right]
            loss = loss + (mean_left - mean_right).square().mean()
            loss = loss + (covariance_left - covariance_right).square().mean()
        return loss

    @staticmethod
    def _mean_relation_matrix(
        features: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        normalized = F.normalize(features, p=2, dim=-1, eps=1e-8)
        relations = normalized @ normalized.transpose(1, 2)
        pair_mask = valid_mask.unsqueeze(2) & valid_mask.unsqueeze(1)
        weights = pair_mask.to(relations.dtype)
        count = weights.sum(dim=0)
        mean_relation = (relations * weights).sum(dim=0) / count.clamp_min(1.0)
        return mean_relation, count > 0

    @classmethod
    def multi_level_alignment_loss(
        cls,
        features: torch.Tensor,
        domains: Sequence[str],
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        if features.ndim != 3:
            raise ValueError(f"Expected SleepDG features (B, P, D), got {features.shape}")
        if valid_mask.shape != features.shape[:2]:
            raise ValueError("valid_mask must match the batch and sequence feature dimensions.")
        if len(domains) != features.shape[0]:
            raise ValueError("One source-domain label is required per sequence.")

        ordered_domains = list(dict.fromkeys(str(domain) for domain in domains))
        flat_by_domain: list[torch.Tensor] = []
        relations: list[tuple[torch.Tensor, torch.Tensor]] = []
        for domain in ordered_domains:
            indices = [index for index, value in enumerate(domains) if str(value) == domain]
            index_tensor = torch.tensor(indices, dtype=torch.long, device=features.device)
            selected_features = features.index_select(0, index_tensor)
            selected_mask = valid_mask.index_select(0, index_tensor)
            flattened = selected_features[selected_mask]
            # A covariance estimate needs at least two valid epochs.
            if flattened.shape[0] < 2:
                continue
            flat_by_domain.append(flattened)
            relations.append(cls._mean_relation_matrix(selected_features, selected_mask))

        if len(flat_by_domain) < 2:
            zero = features.new_zeros(())
            return zero, zero, zero, len(flat_by_domain)

        epoch_loss = cls._pairwise_epoch_distribution_loss(flat_by_domain)
        relation_loss = features.new_zeros(())
        for left, right in combinations(range(len(relations)), 2):
            left_relation, left_valid = relations[left]
            right_relation, right_valid = relations[right]
            shared = left_valid & right_valid
            if bool(shared.any()):
                relation_loss = relation_loss + (
                    left_relation[shared] - right_relation[shared]
                ).square().mean()
        return epoch_loss + relation_loss, epoch_loss, relation_loss, len(flat_by_domain)

    def _reconstruction_loss(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self._decoder_features is None:
            raise RuntimeError("SleepDG decoder feature hook did not observe a forward pass.")
        reconstruction = self.reconstruction_head(self._decoder_features)
        target = x.permute(0, 2, 1, 3).reshape(
            x.shape[0], self.in_channels, self.n_periods * self.input_samples
        )
        sample_mask = valid_mask[:, None, :, None].expand(
            -1, self.in_channels, -1, self.input_samples
        ).reshape_as(target)
        weights = sample_mask.to(target.dtype)
        count = weights.sum(dim=-1, keepdim=True).clamp_min(1.0)
        mean = (target * weights).sum(dim=-1, keepdim=True) / count
        centered = (target - mean) * weights
        variance = centered.square().sum(dim=-1, keepdim=True) / count
        standardized = centered / variance.clamp_min(1e-8).sqrt()
        squared_error = (reconstruction - standardized).square() * weights
        return squared_error.sum() / weights.sum().clamp_min(1.0)

    def compute_training_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        criterion: nn.Module,
        *,
        batch: dict[str, Any],
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, float | int]]:
        logits = self(x)
        classification_loss = (
            criterion(logits, y)
            if logits.ndim == 2
            else criterion(logits.transpose(1, 2), y)
        )
        if self._bottom_features is None:
            raise RuntimeError("SleepDG bottleneck feature hook did not observe a forward pass.")

        valid_mask = batch.get("valid_mask")
        if isinstance(valid_mask, torch.Tensor):
            valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)
        else:
            valid_mask = torch.ones(
                self._bottom_features.shape[:2], dtype=torch.bool, device=x.device
            )
        domains = batch.get("domain")
        if not isinstance(domains, (list, tuple)):
            raise ValueError("SleepDG training batches must contain source-domain labels.")

        alignment, epoch_alignment, relation_alignment, domain_count = (
            self.multi_level_alignment_loss(self._bottom_features, domains, valid_mask)
        )
        reconstruction = self._reconstruction_loss(x, valid_mask)
        loss = (
            classification_loss
            + self.alignment_weight * alignment
            + self.reconstruction_weight * reconstruction
        )
        metrics: dict[str, float | int] = {
            "classification_loss": float(classification_loss.detach().cpu().item()),
            "epoch_alignment_loss": float(epoch_alignment.detach().cpu().item()),
            "relation_alignment_loss": float(relation_alignment.detach().cpu().item()),
            "reconstruction_loss": float(reconstruction.detach().cpu().item()),
            "aligned_domains": int(domain_count),
        }
        return logits, loss, metrics

