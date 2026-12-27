from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn

from tentsleep.models import USleepStandard


@dataclass(frozen=True)
class MaskSyncConfig:
    """Hyperparameters for individual, source-free MaskSync adaptation."""

    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    adapt_epochs: int = 1
    mask_ratio: float = 0.1
    mask_block_size: int = 300
    alpha_ema: float = 0.995
    gamma_ssm: float = 1.0
    temperature: float = 0.1
    feature_loss_weight: float = 2.0
    tv_loss_weight: float = 1.0
    memory_momentum: float = 0.9

    def validate(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        if self.adapt_epochs < 0:
            raise ValueError("adapt_epochs must be >= 0")
        if not 0.0 < self.mask_ratio <= 1.0:
            raise ValueError("mask_ratio must be in (0, 1]")
        if self.mask_block_size < 1:
            raise ValueError("mask_block_size must be >= 1")
        if not 0.0 <= self.alpha_ema <= 1.0:
            raise ValueError("alpha_ema must be in [0, 1]")
        if not 0.0 <= self.gamma_ssm <= 1.0:
            raise ValueError("gamma_ssm must be in [0, 1]")
        if self.temperature <= 0:
            raise ValueError("temperature must be > 0")
        if self.feature_loss_weight < 0 or self.tv_loss_weight < 0:
            raise ValueError("loss weights must be >= 0")
        if not 0.0 <= self.memory_momentum < 1.0:
            raise ValueError("memory_momentum must be in [0, 1)")


@dataclass
class MaskSyncEpochStats:
    epoch: int
    batches: int
    valid_epochs: int
    loss: float
    retrieval_entropy: float
    feature_consistency: float
    temporal_variation: float

    def to_dict(self) -> dict[str, int | float]:
        return asdict(self)


class _USleepFeatureCapture:
    """Capture one compact pre-sequence-classifier feature per sleep epoch."""

    def __init__(self, model: USleepStandard) -> None:
        self.model = model
        self.value: torch.Tensor | None = None
        self.handle = model.dense_classifier.register_forward_hook(self._hook)

    def _hook(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        # dense_classifier is still at sample resolution. Pool exactly as the
        # model does so each of the P output positions has one D-vector.
        pooled = F.avg_pool1d(
            output,
            kernel_size=self.model.input_samples,
            stride=self.model.input_samples,
        )
        self.value = pooled.transpose(1, 2).contiguous()  # (B, P, D)

    def pop(self) -> torch.Tensor:
        if self.value is None:
            raise RuntimeError("MaskSync feature hook did not observe a model forward pass")
        value = self.value
        self.value = None
        return value

    def close(self) -> None:
        self.handle.remove()


def _freeze_usleep_classifier(model: USleepStandard) -> list[nn.Parameter]:
    """Freeze the U-Sleep classifier while returning feature-extractor params."""

    classifier_prefixes = ("dense_classifier.", "sequence_conv_1.", "sequence_conv_2.")
    trainable: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        is_classifier = name.startswith(classifier_prefixes)
        parameter.requires_grad_(not is_classifier)
        if not is_classifier:
            trainable.append(parameter)
    if not trainable:
        raise RuntimeError("MaskSync found no trainable feature-extractor parameters")
    return trainable


class MaskSyncAdapter:
    """Patient-wise Mean-Teacher adaptation with time masking and prototypes.

    This is a U-Sleep-compatible port of ``MaskSync-Sleep.py``. The classifier
    is frozen; only the feature extractor is optimized. The caller must create
    one adapter per subject to preserve the individual-reset protocol.
    """

    def __init__(
        self,
        source_model: nn.Module,
        *,
        num_classes: int,
        device: torch.device,
        config: MaskSyncConfig,
    ) -> None:
        config.validate()
        if not isinstance(source_model, USleepStandard):
            raise TypeError(
                "MaskSync currently supports the repository's USleepStandard checkpoints; "
                f"got {type(source_model).__name__}"
            )
        self.device = device
        self.num_classes = int(num_classes)
        self.config = config
        self.student = deepcopy(source_model).to(device)
        trainable = _freeze_usleep_classifier(self.student)
        self.teacher = deepcopy(self.student).to(device)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.optimizer = torch.optim.Adam(
            trainable,
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
        self.student_capture = _USleepFeatureCapture(self.student)
        self.teacher_capture = _USleepFeatureCapture(self.teacher)
        self.memory_bank: torch.Tensor | None = None
        self.trainable_parameters = int(sum(parameter.numel() for parameter in trainable))
        self.frozen_classifier_parameters = int(
            sum(parameter.numel() for parameter in self.student.parameters() if not parameter.requires_grad)
        )

    def close(self) -> None:
        self.student_capture.close()
        self.teacher_capture.close()

    @staticmethod
    def _normalized_features(features: torch.Tensor) -> torch.Tensor:
        standardized = F.layer_norm(features.float(), (features.shape[-1],))
        return F.normalize(standardized, p=2, dim=-1)

    def apply_time_mask(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected MaskSync input (B, P, C, T), got {tuple(x.shape)}")
        if valid_mask.shape != x.shape[:2]:
            raise ValueError(
                f"valid_mask must have shape {tuple(x.shape[:2])}, got {tuple(valid_mask.shape)}"
            )
        signal_length = int(x.shape[-1])
        block_size = min(self.config.mask_block_size, signal_length)
        num_blocks = max(1, int(signal_length * self.config.mask_ratio / block_size))
        num_blocks = min(num_blocks, max(1, signal_length // block_size))
        positions = torch.arange(signal_length, device=x.device).view(1, 1, signal_length)
        time_mask = torch.zeros((*x.shape[:2], signal_length), dtype=torch.bool, device=x.device)
        max_start = max(0, signal_length - block_size)
        for _ in range(num_blocks):
            starts = torch.randint(0, max_start + 1, x.shape[:2], device=x.device)
            time_mask |= (positions >= starts.unsqueeze(-1)) & (
                positions < (starts + block_size).unsqueeze(-1)
            )
        time_mask &= valid_mask.bool().unsqueeze(-1)
        return x.masked_fill(time_mask.unsqueeze(2), 0.0)

    @torch.no_grad()
    def _prototype_pass(self, loader: Iterable[dict[str, Any]]) -> torch.Tensor:
        self.teacher.eval()
        feature_sum: torch.Tensor | None = None
        probability_sum = torch.zeros(self.num_classes, device=self.device, dtype=torch.float32)
        for batch in loader:
            x = batch["x"].to(self.device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(self.device, non_blocking=True).bool()
            logits = self.teacher(x)
            features = self._normalized_features(self.teacher_capture.pop())
            flat_mask = valid_mask.reshape(-1)
            valid_features = features.reshape(-1, features.shape[-1])[flat_mask]
            valid_probs = logits.float().softmax(dim=-1).reshape(-1, self.num_classes)[flat_mask]
            if valid_features.numel() == 0:
                continue
            weighted = valid_probs.transpose(0, 1) @ valid_features
            feature_sum = weighted if feature_sum is None else feature_sum + weighted
            probability_sum += valid_probs.sum(dim=0)
        if feature_sum is None:
            raise RuntimeError("Cannot build MaskSync memory bank from an empty subject")
        prototypes = feature_sum / probability_sum.clamp_min(1e-8).unsqueeze(1)
        return F.normalize(prototypes, p=2, dim=1)

    @torch.no_grad()
    def build_memory_bank(self, loader: Iterable[dict[str, Any]]) -> None:
        self.memory_bank = self._prototype_pass(loader)

    @torch.no_grad()
    def update_memory_bank(self, loader: Iterable[dict[str, Any]]) -> None:
        new_bank = self._prototype_pass(loader)
        if self.memory_bank is None:
            self.memory_bank = new_bank
            return
        momentum = self.config.memory_momentum
        self.memory_bank = F.normalize(
            momentum * self.memory_bank + (1.0 - momentum) * new_bank,
            p=2,
            dim=1,
        )

    @torch.no_grad()
    def _update_teacher_ema(self) -> None:
        alpha = self.config.alpha_ema
        for student_parameter, teacher_parameter in zip(
            self.student.parameters(), self.teacher.parameters()
        ):
            teacher_parameter.lerp_(student_parameter, 1.0 - alpha)
        for student_buffer, teacher_buffer in zip(
            self.student.buffers(), self.teacher.buffers()
        ):
            if teacher_buffer.is_floating_point():
                teacher_buffer.lerp_(student_buffer, 1.0 - alpha)
            else:
                teacher_buffer.copy_(student_buffer)

    @torch.no_grad()
    def _stabilize_student(self) -> None:
        gamma = self.config.gamma_ssm
        if gamma >= 1.0:
            return
        for student_parameter, teacher_parameter in zip(
            self.student.parameters(), self.teacher.parameters()
        ):
            student_parameter.lerp_(teacher_parameter, 1.0 - gamma)
        for student_buffer, teacher_buffer in zip(
            self.student.buffers(), self.teacher.buffers()
        ):
            if student_buffer.is_floating_point():
                student_buffer.lerp_(teacher_buffer, 1.0 - gamma)
            else:
                student_buffer.copy_(teacher_buffer)

    def train_epoch(
        self,
        loader: Iterable[dict[str, Any]],
        *,
        epoch: int,
    ) -> MaskSyncEpochStats:
        if self.memory_bank is None:
            raise RuntimeError("build_memory_bank must be called before MaskSync training")
        self.student.train()
        self.teacher.eval()
        totals = {
            "loss": 0.0,
            "retrieval_entropy": 0.0,
            "feature_consistency": 0.0,
            "temporal_variation": 0.0,
        }
        batches = 0
        valid_epochs = 0
        for batch in loader:
            x = batch["x"].to(self.device, non_blocking=True)
            valid_mask = batch["valid_mask"].to(self.device, non_blocking=True).bool()
            flat_mask = valid_mask.reshape(-1)
            valid_count = int(flat_mask.sum().item())
            if valid_count == 0:
                continue
            masked_x = self.apply_time_mask(x, valid_mask)
            self.optimizer.zero_grad(set_to_none=True)
            with torch.no_grad():
                _ = self.teacher(x)
                teacher_features = self._normalized_features(self.teacher_capture.pop()).detach()
            _ = self.student(masked_x)
            student_features = self._normalized_features(self.student_capture.pop())

            flat_student = student_features.reshape(-1, student_features.shape[-1])[flat_mask]
            flat_teacher = teacher_features.reshape(-1, teacher_features.shape[-1])[flat_mask]
            similarities = flat_student @ self.memory_bank.transpose(0, 1)
            retrieval_probs = (similarities / self.config.temperature).softmax(dim=1)
            retrieval_entropy = -(
                retrieval_probs * retrieval_probs.clamp_min(1e-8).log()
            ).sum(dim=1).mean()
            feature_consistency = 1.0 - F.cosine_similarity(
                flat_teacher, flat_student, dim=1
            ).mean()

            sequence_probs = torch.zeros(
                (*valid_mask.shape, self.num_classes),
                device=self.device,
                dtype=retrieval_probs.dtype,
            )
            sequence_probs.reshape(-1, self.num_classes)[flat_mask] = retrieval_probs
            adjacent_mask = valid_mask[:, 1:] & valid_mask[:, :-1]
            if adjacent_mask.any():
                adjacent_diff = (
                    sequence_probs[:, 1:] - sequence_probs[:, :-1]
                ).abs().sum(dim=-1)
                temporal_variation = adjacent_diff[adjacent_mask].mean()
            else:
                temporal_variation = retrieval_probs.new_zeros(())

            loss = (
                retrieval_entropy
                + self.config.feature_loss_weight * feature_consistency
                + self.config.tv_loss_weight * temporal_variation
            )
            loss.backward()
            self.optimizer.step()
            self._update_teacher_ema()

            totals["loss"] += float(loss.detach().item())
            totals["retrieval_entropy"] += float(retrieval_entropy.detach().item())
            totals["feature_consistency"] += float(feature_consistency.detach().item())
            totals["temporal_variation"] += float(temporal_variation.detach().item())
            batches += 1
            valid_epochs += valid_count
        if batches == 0:
            raise RuntimeError("MaskSync did not receive any valid target epochs")
        self._stabilize_student()
        return MaskSyncEpochStats(
            epoch=int(epoch),
            batches=batches,
            valid_epochs=valid_epochs,
            loss=totals["loss"] / batches,
            retrieval_entropy=totals["retrieval_entropy"] / batches,
            feature_consistency=totals["feature_consistency"] / batches,
            temporal_variation=totals["temporal_variation"] / batches,
        )

    def adapt(self, loader: Iterable[dict[str, Any]]) -> list[MaskSyncEpochStats]:
        if self.config.adapt_epochs == 0:
            return []
        self.build_memory_bank(loader)
        history: list[MaskSyncEpochStats] = []
        for epoch in range(1, self.config.adapt_epochs + 1):
            history.append(self.train_epoch(loader, epoch=epoch))
            # Updating after the final epoch cannot affect predictions and only
            # adds a full target pass, so retain it only between training epochs.
            if epoch < self.config.adapt_epochs:
                self.update_memory_bank(loader)
        return history

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.teacher.eval()
        logits = self.teacher(x.to(self.device, non_blocking=True))
        # Consume the hook value so the capture cannot accidentally be reused.
        _ = self.teacher_capture.pop()
        return logits


__all__ = ["MaskSyncAdapter", "MaskSyncConfig", "MaskSyncEpochStats"]
