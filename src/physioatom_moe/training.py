from __future__ import annotations

import copy
import inspect
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


class BandwiseFourierAugmentor(nn.Module):
    """Single-EEG adaptation of SleepBand's band-wise Fourier augmentation."""

    def __init__(
        self,
        *,
        sampling_rate: int = 100,
        phase_jitter_std: float = 0.02,
        mask_probability: float = 0.05,
        max_mix: float = 0.5,
    ) -> None:
        super().__init__()
        self.sampling_rate = int(sampling_rate)
        self.phase_jitter_std = float(phase_jitter_std)
        self.mask_probability = float(mask_probability)
        self.max_mix = float(max_mix)
        self.bands = ((0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (11.0, 16.0), (13.0, 30.0))

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 4 or x.shape[2] != 1:
            raise ValueError(f"Expected single-EEG input (B,P,1,T), got {tuple(x.shape)}")
        batch, periods, channels, samples = x.shape
        if valid_mask is None:
            valid_mask = torch.ones((batch, periods), device=x.device, dtype=torch.bool)
        elif valid_mask.shape != (batch, periods):
            raise ValueError(
                f"Expected valid_mask shape {(batch, periods)}, got {tuple(valid_mask.shape)}"
            )
        else:
            valid_mask = valid_mask.to(device=x.device, dtype=torch.bool)
        flat = x.reshape(batch * periods, channels, samples)
        flat_valid = valid_mask.reshape(-1)
        spectrum = torch.fft.rfft(flat, dim=-1)
        amplitude = torch.sqrt(spectrum.real.square() + spectrum.imag.square() + 1e-12)
        phase = torch.atan2(spectrum.imag, spectrum.real)
        frequencies = torch.fft.rfftfreq(samples, d=1.0 / self.sampling_rate).to(x.device)
        # Preserve frequencies outside the augmented bands.  Starting from an
        # all-zero spectrum silently removed DC and every component above 30 Hz.
        augmented = spectrum.clone()
        reference = amplitude.clone()

        valid_indices = torch.nonzero(flat_valid, as_tuple=False).squeeze(1)
        paired_indices = torch.arange(batch * periods, device=x.device)
        if valid_indices.numel() > 1:
            paired_indices[valid_indices] = valid_indices[
                torch.randperm(valid_indices.numel(), device=x.device)
            ]

        for low, high in self.bands:
            indices = torch.nonzero((frequencies >= low) & (frequencies <= high), as_tuple=False).squeeze(1)
            if indices.numel() == 0:
                continue
            band_amplitude = amplitude[:, 0].index_select(-1, indices)
            band_phase = phase[:, 0].index_select(-1, indices)
            paired = reference[paired_indices, 0].index_select(-1, indices)
            mixing = torch.rand(batch * periods, 1, device=x.device, dtype=x.dtype) * self.max_mix
            mixed = (1.0 - mixing) * band_amplitude + mixing * paired
            if self.mask_probability > 0:
                mixed = mixed * (torch.rand_like(mixed) > self.mask_probability)
            jittered_phase = band_phase + torch.randn_like(band_phase) * self.phase_jitter_std
            augmented[:, 0, indices] = torch.complex(
                mixed * torch.cos(jittered_phase),
                mixed * torch.sin(jittered_phase),
            )

        result = torch.fft.irfft(augmented, n=samples, dim=-1)
        # Invalid positions are structural padding, not augmentation samples.
        # Preserve them exactly so downstream automatic mask inference remains
        # reliable and they cannot leak artificial content into attention.
        result[~flat_valid] = flat[~flat_valid]
        return result.reshape(batch, periods, channels, samples)


class MeanTeacherTrainingModel(nn.Module):
    """Train-time SleepBand recipe with student-only, unchanged inference.

    The wrapped student's forward method remains the public inference path.  The
    teacher and augmentation are used only by ``compute_training_loss``.
    """

    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module | None = None,
        *,
        sampling_rate: int = 100,
        teacher_momentum: float = 0.999,
        consistency_temperature: float = 10.0,
        consistency_weight: float = 2.0,
        teacher_init_copy: bool = True,
        phase_jitter_std: float = 0.02,
        mask_probability: float = 0.05,
        max_mix: float = 0.5,
    ) -> None:
        super().__init__()
        if not 0.0 <= teacher_momentum < 1.0:
            raise ValueError("teacher_momentum must be in [0, 1).")
        if consistency_temperature <= 0 or consistency_weight < 0:
            raise ValueError("Consistency temperature must be positive and weight non-negative.")
        self.student = student
        self.teacher = copy.deepcopy(student) if teacher is None else teacher
        # A Mean Teacher must begin as the same function as its student.  When
        # callers provide a separately constructed teacher, leaving its random
        # initialization intact turns the early consistency target into noise;
        # the high EMA momentum then preserves that noise for many updates.
        if teacher_init_copy:
            self.teacher.load_state_dict(self.student.state_dict())
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)
        self.augmentor = BandwiseFourierAugmentor(
            sampling_rate=sampling_rate,
            phase_jitter_std=phase_jitter_std,
            mask_probability=mask_probability,
            max_mix=max_mix,
        )
        self.teacher_momentum = float(teacher_momentum)
        self.consistency_temperature = float(consistency_temperature)
        self.consistency_weight = float(consistency_weight)
        self.model_name = str(getattr(student, "model_name", student.__class__.__name__.lower()))

    @staticmethod
    def _forward_network(
        network: nn.Module,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        parameters = inspect.signature(network.forward).parameters
        if "valid_mask" in parameters:
            return network(x, valid_mask=valid_mask)
        return network(x)

    def train(self, mode: bool = True):
        super().train(mode)
        # The teacher is an EMA target.  Its BatchNorm buffers must not be
        # mutated by no-grad forward passes between EMA updates.
        self.teacher.eval()
        return self

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self._forward_network(self.student, x, valid_mask)

    def _consistency_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        valid_mask: torch.Tensor,
    ) -> torch.Tensor:
        temperature = self.consistency_temperature
        student_log_probability = F.log_softmax(student_logits / temperature, dim=-1)
        teacher_probability = F.softmax(teacher_logits / temperature, dim=-1)
        per_epoch = F.kl_div(
            student_log_probability,
            teacher_probability,
            reduction="none",
        ).sum(dim=-1)
        selected = per_epoch[valid_mask]
        if selected.numel() == 0:
            return per_epoch.sum() * 0.0
        return temperature**2 * selected.mean()

    def compute_training_loss(
        self,
        x: torch.Tensor,
        y: torch.Tensor,
        criterion: nn.Module,
        *,
        batch: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        valid = y >= 0
        if batch is not None and isinstance(batch.get("valid_mask"), torch.Tensor):
            valid = batch["valid_mask"].to(device=x.device, dtype=torch.bool)
        augmented = self.augmentor(x, valid_mask=valid)
        student_original = self._forward_network(self.student, x, valid)
        student_augmented = self._forward_network(self.student, augmented, valid)
        supervised_original = criterion(student_original.transpose(1, 2), y)
        supervised_augmented = criterion(student_augmented.transpose(1, 2), y)
        supervised = 0.5 * (supervised_original + supervised_augmented)

        with torch.no_grad():
            teacher_original = self._forward_network(self.teacher, x, valid)
            teacher_augmented = self._forward_network(self.teacher, augmented, valid)
        consistency = 0.5 * (
            self._consistency_loss(student_original, teacher_augmented, valid)
            + self._consistency_loss(student_augmented, teacher_original, valid)
        )
        total = supervised + self.consistency_weight * consistency
        return student_original, total, {
            "supervised_loss": supervised.detach(),
            "consistency_loss": consistency.detach(),
        }

    @torch.no_grad()
    def post_optimizer_step(self) -> None:
        student_post_step = getattr(self.student, "post_optimizer_step", None)
        if callable(student_post_step):
            student_post_step()
        momentum = self.teacher_momentum
        for student_parameter, teacher_parameter in zip(self.student.parameters(), self.teacher.parameters()):
            teacher_parameter.mul_(momentum).add_(student_parameter, alpha=1.0 - momentum)
        student_buffers = dict(self.student.named_buffers())
        teacher_buffers = dict(self.teacher.named_buffers())
        if student_buffers.keys() != teacher_buffers.keys():
            raise RuntimeError("Student and teacher buffer structures do not match.")
        for name, student_buffer in student_buffers.items():
            teacher_buffer = teacher_buffers[name]
            if torch.is_floating_point(teacher_buffer):
                teacher_buffer.mul_(momentum).add_(student_buffer, alpha=1.0 - momentum)
            else:
                teacher_buffer.copy_(student_buffer)

    def forward_with_analysis(self, x: torch.Tensor):
        return self.student.forward_with_analysis(x)

    @torch.no_grad()
    def extract_analysis(self, x: torch.Tensor, *, move_to_cpu: bool = True):
        return self.student.extract_analysis(x, move_to_cpu=move_to_cpu)

    def reconstruct_logits(self, analysis: dict[str, Any]) -> torch.Tensor:
        return self.student.reconstruct_logits(analysis)

    def mask_atom_contributions(self, analysis: dict[str, Any], atom_indices):
        return self.student.mask_atom_contributions(analysis, atom_indices)

    def atom_metadata(self):
        return self.student.atom_metadata()

    def _global_weights(self):
        return self.student._global_weights()


__all__ = ["BandwiseFourierAugmentor", "MeanTeacherTrainingModel"]
