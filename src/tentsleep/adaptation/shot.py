from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass
from typing import Any, Iterable

import torch
import torch.nn.functional as F
from torch import nn

from tentsleep.models import USleepStandard
from .gating import transition_consistency_penalty


@dataclass(frozen=True)
class SHOTConfig:
    """Hyperparameters for individual, source-free SHOT adaptation."""

    feature_learning_rate: float = 1e-3
    bottleneck_learning_rate: float = 1e-2
    weight_decay: float = 1e-3
    momentum: float = 0.9
    adapt_epochs: int = 15
    pseudo_label_weight: float = 0.3
    pseudo_label_mode: str = "cluster"
    pseudo_confidence_threshold: float = 0.0
    information_max_weight: float = 1.0
    marginal_entropy_weight: float = 1.0
    source_consistency_weight: float = 0.0
    cluster_rounds: int = 2
    scheduler_gamma: float = 10.0
    scheduler_power: float = 0.75
    gradient_clip_norm: float = 5.0
    sequence_consistency_weight: float = 0.0
    sequence_consistency_metric: str = "transition"
    stable_model_mode: bool = False
    epsilon: float = 1e-5
    seed: int = 42

    def validate(self) -> None:
        if self.feature_learning_rate <= 0 or self.bottleneck_learning_rate <= 0:
            raise ValueError("SHOT learning rates must be > 0")
        if self.weight_decay < 0:
            raise ValueError("weight_decay must be >= 0")
        if not 0.0 <= self.momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        if self.adapt_epochs < 0:
            raise ValueError("adapt_epochs must be >= 0")
        if self.pseudo_label_weight < 0 or self.information_max_weight < 0:
            raise ValueError("SHOT loss weights must be >= 0")
        if self.marginal_entropy_weight < 0 or self.source_consistency_weight < 0:
            raise ValueError("SHOT regularization weights must be >= 0")
        if self.pseudo_label_mode not in {"cluster", "teacher"}:
            raise ValueError("pseudo_label_mode must be 'cluster' or 'teacher'")
        if not 0.0 <= self.pseudo_confidence_threshold <= 1.0:
            raise ValueError("pseudo_confidence_threshold must be in [0, 1]")
        if self.cluster_rounds < 1:
            raise ValueError("cluster_rounds must be >= 1")
        if self.scheduler_gamma < 0 or self.scheduler_power < 0:
            raise ValueError("scheduler parameters must be >= 0")
        if self.gradient_clip_norm <= 0:
            raise ValueError("gradient_clip_norm must be > 0")
        if self.sequence_consistency_weight < 0:
            raise ValueError("sequence_consistency_weight must be >= 0")
        if self.sequence_consistency_metric not in {"transition"}:
            raise ValueError("sequence_consistency_metric must be 'transition'")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be > 0")


@dataclass
class SHOTEpochStats:
    epoch: int
    batches: int
    valid_epochs: int
    confident_epochs: int
    updates: int
    skipped_updates: int
    loss: float
    pseudo_label_loss: float
    conditional_entropy: float
    marginal_entropy: float
    information_max_loss: float
    source_consistency_loss: float | None
    sequence_consistency_loss: float | None
    pseudo_label_counts: list[int]
    active_classes: list[int]
    feature_learning_rate: float
    bottleneck_learning_rate: float
    skip_reason: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _CachedTargetBatch:
    x: torch.Tensor
    valid_mask: torch.Tensor


class _USleepFeatureCapture:
    """Capture one dense-bottleneck feature vector per sleep epoch."""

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
        pooled = F.avg_pool1d(
            output,
            kernel_size=self.model.input_samples,
            stride=self.model.input_samples,
        )
        self.value = pooled.transpose(1, 2).contiguous()

    def pop(self) -> torch.Tensor:
        if self.value is None:
            raise RuntimeError("SHOT feature hook did not observe a model forward pass")
        value = self.value
        self.value = None
        return value

    def close(self) -> None:
        self.handle.remove()


class _SleepBandFeatureCapture:
    """Capture the projected per-epoch representation before classification."""

    def __init__(self, model: nn.Module) -> None:
        projection = getattr(model, "projection", None)
        if not isinstance(projection, nn.Linear):
            raise TypeError("SleepBand SHOT requires a linear projection bottleneck")
        self.value: torch.Tensor | None = None
        self.handle = projection.register_forward_hook(self._hook)

    def _hook(
        self,
        _module: nn.Module,
        _inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        if output.ndim != 3:
            raise ValueError(f"Expected SleepBand features (B,P,D), got {tuple(output.shape)}")
        self.value = output

    def pop(self) -> torch.Tensor:
        if self.value is None:
            raise RuntimeError("SHOT feature hook did not observe a model forward pass")
        value = self.value
        self.value = None
        return value

    def close(self) -> None:
        self.handle.remove()


def _configure_usleep_for_shot(
    model: USleepStandard,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Freeze the temporal class hypothesis and return feature/bottleneck groups."""

    feature_parameters: list[nn.Parameter] = []
    bottleneck_parameters: list[nn.Parameter] = []
    classifier_prefixes = ("sequence_conv_1.", "sequence_conv_2.")
    for name, parameter in model.named_parameters():
        if name.startswith(classifier_prefixes):
            parameter.requires_grad_(False)
        elif name.startswith("dense_classifier."):
            parameter.requires_grad_(True)
            bottleneck_parameters.append(parameter)
        else:
            parameter.requires_grad_(True)
            feature_parameters.append(parameter)
    if not feature_parameters:
        raise RuntimeError("SHOT found no trainable U-Sleep feature parameters")
    if not bottleneck_parameters:
        raise RuntimeError("SHOT found no trainable U-Sleep bottleneck parameters")
    return feature_parameters, bottleneck_parameters


def _is_sleepband_model(model: nn.Module) -> bool:
    return str(getattr(model, "model_name", "")).lower() == "sleepband_official_1eeg"


def _configure_sleepband_for_shot(
    model: nn.Module,
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Freeze the class hypothesis and adapt stem/sequence plus projection."""

    feature_parameters: list[nn.Parameter] = []
    bottleneck_parameters: list[nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if name.startswith("classifier."):
            parameter.requires_grad_(False)
        elif name.startswith("projection."):
            parameter.requires_grad_(True)
            bottleneck_parameters.append(parameter)
        else:
            parameter.requires_grad_(True)
            feature_parameters.append(parameter)
    if not feature_parameters or not bottleneck_parameters:
        raise RuntimeError("SHOT found incomplete SleepBand feature/bottleneck parameter groups")
    return feature_parameters, bottleneck_parameters


class SHOTAdapter:
    """Individual offline source-free adaptation for one target subject.

    The source temporal classifier is kept fixed. Only target signals and their
    validity masks are cached; target labels are neither accepted nor retained.
    """

    def __init__(
        self,
        source_model: nn.Module,
        *,
        num_classes: int,
        device: torch.device,
        config: SHOTConfig,
    ) -> None:
        config.validate()
        if not isinstance(source_model, USleepStandard) and not _is_sleepband_model(source_model):
            raise TypeError(
                "SHOT currently supports USleepStandard and OfficialSleepBand1EEG checkpoints; "
                f"got {type(source_model).__name__}"
            )
        self.device = device
        self.num_classes = int(num_classes)
        self.config = config
        self.model = deepcopy(source_model).to(device)
        self.sequence_reference_model: nn.Module | None = None
        if (
            config.sequence_consistency_weight > 0.0
            or config.source_consistency_weight > 0.0
            or config.pseudo_label_mode == "teacher"
        ):
            self.sequence_reference_model = deepcopy(source_model).to(device)
            self.sequence_reference_model.eval()
            for parameter in self.sequence_reference_model.parameters():
                parameter.requires_grad_(False)
        if isinstance(self.model, USleepStandard):
            feature_parameters, bottleneck_parameters = _configure_usleep_for_shot(self.model)
            self._classifier_prefixes = ("sequence_conv_1.", "sequence_conv_2.")
            self.capture = _USleepFeatureCapture(self.model)
        else:
            feature_parameters, bottleneck_parameters = _configure_sleepband_for_shot(self.model)
            self._classifier_prefixes = ("classifier.",)
            self.capture = _SleepBandFeatureCapture(self.model)
        self._trainable_parameters = feature_parameters + bottleneck_parameters
        self.optimizer = torch.optim.SGD(
            [
                {
                    "params": feature_parameters,
                    "lr": config.feature_learning_rate,
                    "lr0": config.feature_learning_rate,
                    "group_name": "feature",
                },
                {
                    "params": bottleneck_parameters,
                    "lr": config.bottleneck_learning_rate,
                    "lr0": config.bottleneck_learning_rate,
                    "group_name": "bottleneck",
                },
            ],
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            nesterov=config.momentum > 0,
        )
        self._cached_batches: list[_CachedTargetBatch] = []
        self._pseudo_labels: list[torch.Tensor] = []
        self.last_pseudo_label_counts = [0 for _ in range(self.num_classes)]
        self.last_active_classes: list[int] = []
        self._classifier_anchor = {
            name: parameter.detach().cpu().clone()
            for name, parameter in self.model.named_parameters()
            if name.startswith(self._classifier_prefixes)
        }
        self.trainable_parameters = int(
            sum(parameter.numel() for parameter in self._trainable_parameters)
        )
        self.frozen_classifier_parameters = int(
            sum(parameter.numel() for parameter in self.model.parameters() if not parameter.requires_grad)
        )

    def close(self) -> None:
        self.capture.close()

    def cache_target(self, loader: Iterable[dict[str, Any]]) -> None:
        """Cache only signals and masks in the loader's stable sequence order."""

        cached: list[_CachedTargetBatch] = []
        valid_epochs = 0
        for batch in loader:
            if "x" not in batch or "valid_mask" not in batch:
                raise KeyError("SHOT batches must contain x and valid_mask")
            x = batch["x"].detach().cpu().clone()
            valid_mask = batch["valid_mask"].detach().cpu().bool().clone()
            if x.ndim != 4:
                raise ValueError(f"Expected SHOT input (B, P, C, T), got {tuple(x.shape)}")
            if valid_mask.shape != x.shape[:2]:
                raise ValueError(
                    f"valid_mask must have shape {tuple(x.shape[:2])}, got {tuple(valid_mask.shape)}"
                )
            valid_epochs += int(valid_mask.sum().item())
            cached.append(_CachedTargetBatch(x=x, valid_mask=valid_mask))
        if not cached or valid_epochs == 0:
            raise RuntimeError("SHOT did not receive any valid target epochs")
        self._cached_batches = cached
        self._pseudo_labels = []

    @torch.no_grad()
    def obtain_pseudo_labels(self) -> tuple[list[torch.Tensor], dict[str, Any]]:
        """Build cluster-refined or confidence-filtered teacher pseudo-labels."""

        if not self._cached_batches:
            raise RuntimeError("cache_target must be called before obtaining SHOT pseudo-labels")
        self.model.eval()
        feature_frames: list[torch.Tensor] = []
        probability_frames: list[torch.Tensor] = []
        for batch in self._cached_batches:
            x = batch.x.to(self.device, non_blocking=True)
            valid_mask = batch.valid_mask.to(self.device, non_blocking=True)
            flat_mask = valid_mask.reshape(-1)
            if self.config.pseudo_label_mode == "teacher":
                if self.sequence_reference_model is None:
                    raise RuntimeError("teacher pseudo labels require a frozen source model")
                logits = self.sequence_reference_model(x)
            else:
                logits = self.model(x)
                features = self.capture.pop().float()
                feature_frames.append(
                    features.reshape(-1, features.shape[-1])[flat_mask].cpu()
                )
            probability_frames.append(
                logits.float().softmax(dim=-1).reshape(-1, self.num_classes)[flat_mask].cpu()
            )

        probabilities = torch.cat(probability_frames, dim=0)
        predictions = probabilities.argmax(dim=1)
        initial_counts = torch.bincount(predictions, minlength=self.num_classes)
        active_classes = torch.nonzero(initial_counts > 0, as_tuple=False).flatten()
        if active_classes.numel() == 0:
            raise RuntimeError("SHOT pseudo-label initialization produced no active classes")

        if self.config.pseudo_label_mode == "cluster":
            features = torch.cat(feature_frames, dim=0)
            augmented = torch.cat(
                (features, torch.ones((features.shape[0], 1), dtype=features.dtype)), dim=1
            )
            normalized_features = F.normalize(augmented, p=2, dim=1)
            affinities = probabilities
            refined = predictions
            for _ in range(self.config.cluster_rounds):
                centroids = affinities.transpose(0, 1) @ normalized_features
                denominators = affinities.sum(dim=0).clamp_min(self.config.epsilon).unsqueeze(1)
                centroids = F.normalize(centroids / denominators, p=2, dim=1)
                similarities = normalized_features @ centroids[active_classes].transpose(0, 1)
                refined = active_classes[similarities.argmax(dim=1)]
                affinities = F.one_hot(refined, num_classes=self.num_classes).float()
            feature_dim = int(features.shape[1])
        else:
            # Individual sleep recordings have strong and legitimate label shift.
            # Retaining confident source-teacher labels avoids the centroid step
            # inventing an approximately uniform five-stage distribution.
            refined = predictions
            feature_dim = 0

        confidence = probabilities.max(dim=1).values
        selected = confidence >= self.config.pseudo_confidence_threshold
        selected_refined = refined[selected]

        pseudo_batches: list[torch.Tensor] = []
        offset = 0
        for batch in self._cached_batches:
            pseudo = torch.full(batch.valid_mask.shape, -100, dtype=torch.long)
            count = int(batch.valid_mask.sum().item())
            batch_labels = refined[offset : offset + count].clone()
            batch_selected = selected[offset : offset + count]
            batch_labels[~batch_selected] = -100
            pseudo[batch.valid_mask] = batch_labels
            pseudo_batches.append(pseudo)
            offset += count
        if offset != int(refined.numel()):
            raise RuntimeError("SHOT pseudo-label reconstruction did not consume every valid epoch")

        refined_counts = torch.bincount(selected_refined, minlength=self.num_classes)
        self._pseudo_labels = pseudo_batches
        self.last_pseudo_label_counts = [int(value) for value in refined_counts.tolist()]
        self.last_active_classes = [int(value) for value in active_classes.tolist()]
        return [value.clone() for value in pseudo_batches], {
            "valid_epochs": int(refined.numel()),
            "confident_epochs": int(selected.sum().item()),
            "confidence_coverage": float(selected.float().mean().item()),
            "initial_counts": [int(value) for value in initial_counts.tolist()],
            "pseudo_label_counts": list(self.last_pseudo_label_counts),
            "active_classes": list(self.last_active_classes),
            "feature_dim": feature_dim,
        }

    def _set_scheduled_learning_rates(self, update_index: int, total_updates: int) -> None:
        progress = float(update_index) / float(max(1, total_updates))
        decay = (1.0 + self.config.scheduler_gamma * progress) ** (
            -self.config.scheduler_power
        )
        for group in self.optimizer.param_groups:
            group["lr"] = float(group["lr0"]) * decay

    def _gradients_are_finite(self) -> bool:
        return all(
            parameter.grad is None or bool(torch.isfinite(parameter.grad).all().item())
            for parameter in self._trainable_parameters
        )

    def _current_learning_rates(self) -> tuple[float, float]:
        rates = {str(group["group_name"]): float(group["lr"]) for group in self.optimizer.param_groups}
        return rates["feature"], rates["bottleneck"]

    def train_epoch(
        self,
        *,
        epoch: int,
        update_offset: int,
        total_updates: int,
    ) -> SHOTEpochStats:
        if not self._pseudo_labels:
            raise RuntimeError("obtain_pseudo_labels must be called before SHOT training")
        if self.config.stable_model_mode:
            # Gradients remain enabled in eval mode.  This freezes BatchNorm
            # running statistics and disables dropout, which is substantially
            # safer for subject-wise adaptation with only 1--3 batches/night.
            self.model.eval()
        else:
            self.model.train()
        generator = torch.Generator().manual_seed(self.config.seed + int(epoch))
        batch_order = torch.randperm(len(self._cached_batches), generator=generator).tolist()
        totals = {
            "loss": 0.0,
            "pseudo_label_loss": 0.0,
            "conditional_entropy": 0.0,
            "marginal_entropy": 0.0,
            "information_max_loss": 0.0,
            "source_consistency_loss": 0.0,
            "sequence_consistency_loss": 0.0,
        }
        batches = 0
        valid_epochs = 0
        confident_epochs = 0
        updates = 0
        skip_counts = {"non_finite_loss": 0, "non_finite_gradient": 0}
        for local_index, batch_index in enumerate(batch_order, start=1):
            batch = self._cached_batches[batch_index]
            x = batch.x.to(self.device, non_blocking=True)
            valid_mask = batch.valid_mask.to(self.device, non_blocking=True)
            pseudo = self._pseudo_labels[batch_index].to(self.device, non_blocking=True)
            flat_mask = valid_mask.reshape(-1)
            valid_count = int(flat_mask.sum().item())
            if valid_count == 0:
                continue
            global_update = update_offset + local_index
            self._set_scheduled_learning_rates(global_update, total_updates)
            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(x)
            _ = self.capture.pop()
            valid_logits = logits.reshape(-1, self.num_classes)[flat_mask]
            valid_pseudo = pseudo.reshape(-1)[flat_mask]
            confident_mask = valid_pseudo != -100
            confident_count = int(confident_mask.sum().item())
            if confident_count > 0:
                pseudo_label_loss = F.cross_entropy(
                    valid_logits[confident_mask], valid_pseudo[confident_mask]
                )
            else:
                pseudo_label_loss = valid_logits.sum() * 0.0
            probabilities = valid_logits.float().softmax(dim=1)
            conditional_entropy = -(
                probabilities * probabilities.clamp_min(self.config.epsilon).log()
            ).sum(dim=1).mean()
            mean_probability = probabilities.mean(dim=0)
            marginal_entropy = -(
                mean_probability * mean_probability.clamp_min(self.config.epsilon).log()
            ).sum()
            information_max_loss = (
                self.config.information_max_weight * conditional_entropy
                - self.config.marginal_entropy_weight * marginal_entropy
            )
            loss = (
                self.config.pseudo_label_weight * pseudo_label_loss
                + information_max_loss
            )
            source_consistency_loss = None
            if self.config.source_consistency_weight > 0.0:
                if self.sequence_reference_model is None:
                    raise RuntimeError("source consistency requires a frozen source model")
                with torch.no_grad():
                    reference_logits_for_kl = self.sequence_reference_model(x)
                    reference_probabilities = (
                        reference_logits_for_kl.float()
                        .softmax(dim=-1)
                        .reshape(-1, self.num_classes)[flat_mask]
                    )
                source_consistency_loss = F.kl_div(
                    valid_logits.float().log_softmax(dim=1),
                    reference_probabilities,
                    reduction="batchmean",
                )
                loss = loss + self.config.source_consistency_weight * source_consistency_loss
            sequence_consistency_loss = None
            if self.config.sequence_consistency_weight > 0.0:
                if self.sequence_reference_model is None:
                    raise RuntimeError("sequence_reference_model is missing while sequence consistency is enabled.")
                with torch.no_grad():
                    reference_logits = self.sequence_reference_model(x)
                sequence_consistency_loss = transition_consistency_penalty(
                    logits,
                    reference_logits,
                    valid_mask,
                )
                loss = loss + self.config.sequence_consistency_weight * sequence_consistency_loss
            batches += 1
            valid_epochs += valid_count
            confident_epochs += confident_count
            if not bool(torch.isfinite(loss).item()):
                skip_counts["non_finite_loss"] += 1
                continue
            loss.backward()
            if not self._gradients_are_finite():
                skip_counts["non_finite_gradient"] += 1
                self.optimizer.zero_grad(set_to_none=True)
                continue
            nn.utils.clip_grad_norm_(self._trainable_parameters, self.config.gradient_clip_norm)
            self.optimizer.step()
            post_step = getattr(self.model, "post_optimizer_step", None)
            if callable(post_step):
                post_step()
            updates += 1
            totals["loss"] += float(loss.detach().item())
            totals["pseudo_label_loss"] += float(pseudo_label_loss.detach().item())
            totals["conditional_entropy"] += float(conditional_entropy.detach().item())
            totals["marginal_entropy"] += float(marginal_entropy.detach().item())
            totals["information_max_loss"] += float(information_max_loss.detach().item())
            if source_consistency_loss is not None:
                totals["source_consistency_loss"] += float(
                    source_consistency_loss.detach().item()
                )
            if sequence_consistency_loss is not None:
                totals["sequence_consistency_loss"] += float(sequence_consistency_loss.detach().item())
        if batches == 0:
            raise RuntimeError("SHOT did not receive any valid target batches")
        denominator = max(1, updates)
        feature_lr, bottleneck_lr = self._current_learning_rates()
        skip_reason = ";".join(
            f"{name}:{count}" for name, count in skip_counts.items() if count > 0
        )
        return SHOTEpochStats(
            epoch=int(epoch),
            batches=batches,
            valid_epochs=valid_epochs,
            confident_epochs=confident_epochs,
            updates=updates,
            skipped_updates=int(sum(skip_counts.values())),
            loss=totals["loss"] / denominator,
            pseudo_label_loss=totals["pseudo_label_loss"] / denominator,
            conditional_entropy=totals["conditional_entropy"] / denominator,
            marginal_entropy=totals["marginal_entropy"] / denominator,
            information_max_loss=totals["information_max_loss"] / denominator,
            source_consistency_loss=(
                None
                if self.config.source_consistency_weight == 0.0
                else totals["source_consistency_loss"] / denominator
            ),
            sequence_consistency_loss=(
                None
                if self.config.sequence_consistency_weight == 0.0
                else totals["sequence_consistency_loss"] / denominator
            ),
            pseudo_label_counts=list(self.last_pseudo_label_counts),
            active_classes=list(self.last_active_classes),
            feature_learning_rate=feature_lr,
            bottleneck_learning_rate=bottleneck_lr,
            skip_reason=skip_reason,
        )

    def assert_frozen_classifier_unchanged(self) -> None:
        current = dict(self.model.named_parameters())
        changed = [
            name
            for name, anchor in self._classifier_anchor.items()
            if not torch.equal(anchor, current[name].detach().cpu())
        ]
        if changed:
            raise RuntimeError(f"SHOT changed frozen classifier parameters: {changed}")

    def adapt(self, loader: Iterable[dict[str, Any]]) -> list[SHOTEpochStats]:
        self.cache_target(loader)
        if self.config.adapt_epochs == 0:
            self.assert_frozen_classifier_unchanged()
            return []
        history: list[SHOTEpochStats] = []
        batches_per_epoch = len(self._cached_batches)
        total_updates = self.config.adapt_epochs * batches_per_epoch
        for epoch in range(1, self.config.adapt_epochs + 1):
            self.obtain_pseudo_labels()
            history.append(
                self.train_epoch(
                    epoch=epoch,
                    update_offset=(epoch - 1) * batches_per_epoch,
                    total_updates=total_updates,
                )
            )
        self.assert_frozen_classifier_unchanged()
        return history

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        logits = self.model(x.to(self.device, non_blocking=True))
        _ = self.capture.pop()
        return logits


__all__ = ["SHOTAdapter", "SHOTConfig", "SHOTEpochStats"]
