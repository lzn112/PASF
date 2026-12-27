from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class SFUIDAConfig:
    """Single-channel port of the two-stage AAAI 2025 SF-UIDA mechanism."""

    ssl_epochs: int = 5
    finetune_epochs: int = 10
    ssl_learning_rate: float = 1e-7
    finetune_learning_rate: float = 1e-7
    weight_decay: float = 3e-4
    beta1: float = 0.5
    beta2: float = 0.99
    contrast_temperature: float = 0.1
    amplitude_jitter: float = 0.1
    noise_std: float = 0.01
    sequence_confidence_threshold: float = 0.8
    sequence_confident_fraction: float = 0.75
    epoch_confidence_threshold: float = 0.9
    teacher_momentum: float = 0.996
    gradient_clip_norm: float = 5.0
    seed: int = 42

    def validate(self) -> None:
        if self.ssl_epochs < 0 or self.finetune_epochs < 0:
            raise ValueError("SF-UIDA epoch counts must be >= 0")
        if self.ssl_learning_rate <= 0 or self.finetune_learning_rate <= 0:
            raise ValueError("SF-UIDA learning rates must be > 0")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        if not 0.0 <= self.beta1 < 1.0 or not 0.0 <= self.beta2 < 1.0:
            raise ValueError("Adam beta values must be in [0, 1)")
        if self.contrast_temperature <= 0:
            raise ValueError("contrast_temperature must be > 0")
        if self.amplitude_jitter < 0 or self.noise_std < 0:
            raise ValueError("view augmentation magnitudes must be >= 0")
        for name, value in (
            ("sequence_confidence_threshold", self.sequence_confidence_threshold),
            ("sequence_confident_fraction", self.sequence_confident_fraction),
            ("epoch_confidence_threshold", self.epoch_confidence_threshold),
            ("teacher_momentum", self.teacher_momentum),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be > 0")


@dataclass
class SFUIDAEpochStats:
    stage: str
    epoch: int
    batches: int
    valid_epochs: int
    selected_epochs: int
    updates: int
    skipped_updates: int
    loss: float
    learning_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _CachedBatch:
    x: torch.Tensor
    valid_mask: torch.Tensor


class _ProjectionCapture:
    def __init__(self, model: nn.Module) -> None:
        projection = getattr(model, "projection", None)
        if not isinstance(projection, nn.Linear):
            raise TypeError("Single-channel SF-UIDA requires a linear projection layer")
        self.value: torch.Tensor | None = None
        self.handle = projection.register_forward_hook(self._hook)

    def _hook(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        if output.ndim != 3:
            raise ValueError(f"Expected projected sequence features (B,P,D), got {tuple(output.shape)}")
        self.value = output

    def pop(self) -> torch.Tensor:
        if self.value is None:
            raise RuntimeError("SF-UIDA projection hook did not observe a forward pass")
        value = self.value
        self.value = None
        return value

    def close(self) -> None:
        self.handle.remove()


class SFUIDAAdapter:
    """Subject-reset, label-free single-channel SF-UIDA reimplementation.

    The official implementation uses EEG/EOG channel-reversal views.  A
    single-channel recording has no non-trivial channel reversal, so this port
    uses weak amplitude/noise views while retaining the two defining stages:
    sequential cross-view representation adaptation and EMA-teacher selective
    pseudo-label fine-tuning.
    """

    def __init__(
        self,
        source_model: nn.Module,
        *,
        num_classes: int,
        device: torch.device,
        config: SFUIDAConfig,
    ) -> None:
        config.validate()
        if str(getattr(source_model, "model_name", "")).lower() != "sleepband_official_1eeg":
            raise TypeError("Single-channel SF-UIDA currently requires OfficialSleepBand1EEG")
        self.config = config
        self.device = device
        self.num_classes = int(num_classes)
        self.student = deepcopy(source_model).to(device)
        self.teacher = deepcopy(source_model).to(device)
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)
        self.teacher.eval()
        self.capture = _ProjectionCapture(self.student)
        self._cached_batches: list[_CachedBatch] = []

    def close(self) -> None:
        self.capture.close()

    def cache_target(self, loader: Iterable[dict[str, Any]]) -> None:
        batches: list[_CachedBatch] = []
        valid_epochs = 0
        for batch in loader:
            if "x" not in batch or "valid_mask" not in batch:
                raise KeyError("SF-UIDA batches must contain x and valid_mask")
            x = batch["x"].detach().cpu().clone()
            valid_mask = batch["valid_mask"].detach().cpu().bool().clone()
            if x.ndim != 4 or valid_mask.shape != x.shape[:2]:
                raise ValueError("SF-UIDA expects x=(B,P,C,T) and valid_mask=(B,P)")
            batches.append(_CachedBatch(x=x, valid_mask=valid_mask))
            valid_epochs += int(valid_mask.sum().item())
        if not batches or valid_epochs == 0:
            raise RuntimeError("SF-UIDA received no valid target epochs")
        self._cached_batches = batches

    def _weak_view(self, x: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        epoch_scale = x.detach().float().std(dim=-1, keepdim=True).clamp_min(1e-6)
        amplitude = 1.0 + (
            2.0 * torch.rand((*x.shape[:2], 1, 1), device=x.device) - 1.0
        ) * self.config.amplitude_jitter
        noise = torch.randn_like(x) * epoch_scale * self.config.noise_std
        augmented = x * amplitude + noise
        return augmented * valid_mask[:, :, None, None].to(dtype=augmented.dtype)

    def _cross_view_loss(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        flat_mask = valid_mask.reshape(-1)
        left_valid = F.normalize(left.reshape(-1, left.shape[-1])[flat_mask].float(), dim=1)
        right_valid = F.normalize(right.reshape(-1, right.shape[-1])[flat_mask].float(), dim=1)
        if left_valid.shape[0] < 2:
            return left_valid.sum() * 0.0
        similarities = left_valid @ right_valid.transpose(0, 1)
        similarities = similarities / self.config.contrast_temperature
        labels = torch.arange(similarities.shape[0], device=similarities.device)
        return 0.5 * (
            F.cross_entropy(similarities, labels)
            + F.cross_entropy(similarities.transpose(0, 1), labels)
        )

    def _run_ssl_stage(self) -> list[SFUIDAEpochStats]:
        classifier = getattr(self.student, "classifier")
        for parameter in classifier.parameters():
            parameter.requires_grad_(False)
        ssl_parameters = [parameter for parameter in self.student.parameters() if parameter.requires_grad]
        optimizer = torch.optim.Adam(
            ssl_parameters,
            lr=self.config.ssl_learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            weight_decay=self.config.weight_decay,
        )
        history: list[SFUIDAEpochStats] = []
        for epoch in range(1, self.config.ssl_epochs + 1):
            torch.manual_seed(self.config.seed + epoch)
            self.student.train()
            order = torch.randperm(len(self._cached_batches)).tolist()
            total_loss = 0.0
            valid_epochs = 0
            updates = 0
            skipped = 0
            for batch_index in order:
                batch = self._cached_batches[batch_index]
                x = batch.x.to(self.device, non_blocking=True)
                valid_mask = batch.valid_mask.to(self.device, non_blocking=True)
                view = self._weak_view(x, valid_mask)
                optimizer.zero_grad(set_to_none=True)
                _ = self.student(x, valid_mask=valid_mask)
                source_features = self.capture.pop()
                _ = self.student(view, valid_mask=valid_mask)
                view_features = self.capture.pop()
                loss = self._cross_view_loss(source_features, view_features, valid_mask)
                valid_epochs += int(valid_mask.sum().item())
                if not bool(torch.isfinite(loss).item()):
                    skipped += 1
                    continue
                loss.backward()
                nn.utils.clip_grad_norm_(ssl_parameters, self.config.gradient_clip_norm)
                optimizer.step()
                post_step = getattr(self.student, "post_optimizer_step", None)
                if callable(post_step):
                    post_step()
                total_loss += float(loss.detach().item())
                updates += 1
            history.append(
                SFUIDAEpochStats(
                    stage="sequential_cross_view_contrast",
                    epoch=epoch,
                    batches=len(order),
                    valid_epochs=valid_epochs,
                    selected_epochs=valid_epochs,
                    updates=updates,
                    skipped_updates=skipped,
                    loss=total_loss / max(1, updates),
                    learning_rate=self.config.ssl_learning_rate,
                )
            )
        for parameter in classifier.parameters():
            parameter.requires_grad_(True)
        return history

    def _selection_mask(
        self,
        teacher_logits: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        probabilities = teacher_logits.float().softmax(dim=-1)
        confidence, pseudo_labels = probabilities.max(dim=-1)
        sequence_threshold = torch.ceil(
            valid_mask.sum(dim=1).float() * self.config.sequence_confident_fraction
        ).long()
        confident_per_sequence = (
            (confidence >= self.config.sequence_confidence_threshold) & valid_mask
        ).sum(dim=1)
        qualifying_sequences = confident_per_sequence >= sequence_threshold
        selected = valid_mask & qualifying_sequences[:, None]
        if not bool(selected.any().item()):
            selected = valid_mask & (confidence >= self.config.epoch_confidence_threshold)
        return selected, pseudo_labels

    @torch.no_grad()
    def _update_teacher(self) -> None:
        momentum = self.config.teacher_momentum
        for teacher_parameter, student_parameter in zip(
            self.teacher.parameters(), self.student.parameters()
        ):
            teacher_parameter.mul_(momentum).add_(student_parameter, alpha=1.0 - momentum)
        for teacher_buffer, student_buffer in zip(self.teacher.buffers(), self.student.buffers()):
            teacher_buffer.copy_(student_buffer)

    def _run_finetune_stage(self) -> list[SFUIDAEpochStats]:
        parameters = list(self.student.parameters())
        optimizer = torch.optim.Adam(
            parameters,
            lr=self.config.finetune_learning_rate,
            betas=(self.config.beta1, self.config.beta2),
            weight_decay=self.config.weight_decay,
        )
        history: list[SFUIDAEpochStats] = []
        for epoch in range(1, self.config.finetune_epochs + 1):
            torch.manual_seed(self.config.seed + self.config.ssl_epochs + epoch)
            self.student.train()
            self.teacher.eval()
            order = torch.randperm(len(self._cached_batches)).tolist()
            total_loss = 0.0
            valid_epochs = 0
            selected_epochs = 0
            updates = 0
            skipped = 0
            for batch_index in order:
                batch = self._cached_batches[batch_index]
                x = batch.x.to(self.device, non_blocking=True)
                valid_mask = batch.valid_mask.to(self.device, non_blocking=True)
                with torch.no_grad():
                    teacher_logits = self.teacher(x, valid_mask=valid_mask)
                    selected, pseudo_labels = self._selection_mask(teacher_logits, valid_mask)
                valid_epochs += int(valid_mask.sum().item())
                selected_count = int(selected.sum().item())
                selected_epochs += selected_count
                if selected_count == 0:
                    skipped += 1
                    continue
                optimizer.zero_grad(set_to_none=True)
                student_logits = self.student(x, valid_mask=valid_mask)
                _ = self.capture.pop()
                loss = F.cross_entropy(student_logits[selected], pseudo_labels[selected])
                if not bool(torch.isfinite(loss).item()):
                    skipped += 1
                    continue
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, self.config.gradient_clip_norm)
                optimizer.step()
                post_step = getattr(self.student, "post_optimizer_step", None)
                if callable(post_step):
                    post_step()
                self._update_teacher()
                total_loss += float(loss.detach().item())
                updates += 1
            history.append(
                SFUIDAEpochStats(
                    stage="ema_teacher_pseudolabel_finetune",
                    epoch=epoch,
                    batches=len(order),
                    valid_epochs=valid_epochs,
                    selected_epochs=selected_epochs,
                    updates=updates,
                    skipped_updates=skipped,
                    loss=total_loss / max(1, updates),
                    learning_rate=self.config.finetune_learning_rate,
                )
            )
        return history

    def adapt(self, loader: Iterable[dict[str, Any]]) -> list[SFUIDAEpochStats]:
        self.cache_target(loader)
        history = self._run_ssl_stage()
        history.extend(self._run_finetune_stage())
        return history

    @torch.no_grad()
    def predict(self, x: torch.Tensor, valid_mask: torch.Tensor | None = None) -> torch.Tensor:
        self.student.eval()
        if valid_mask is not None:
            valid_mask = valid_mask.to(self.device, non_blocking=True)
        logits = self.student(x.to(self.device, non_blocking=True), valid_mask=valid_mask)
        _ = self.capture.pop()
        return logits


__all__ = ["SFUIDAAdapter", "SFUIDAConfig", "SFUIDAEpochStats"]
