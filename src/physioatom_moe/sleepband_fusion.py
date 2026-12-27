from __future__ import annotations

from typing import Any, Iterable

import torch
from torch import nn
from torch.nn import functional as F

from .atoms import ATOM_SPECS, GROUP_NAMES, STAGE_NAMES, PhysioAtomBank, SharedAtomTokenizer
from .model import GateOnlyAtomAttention
from .sleepband_baseline import SpectralIntegration1d


def _inverse_sigmoid(value: float) -> float:
    value = min(max(float(value), 1e-6), 1.0 - 1e-6)
    return float(torch.logit(torch.tensor(value)).item())


def _floor_softmax(logits: torch.Tensor, *, dim: int, floor_mass: float) -> torch.Tensor:
    probability = torch.softmax(logits, dim=dim)
    if floor_mass <= 0.0:
        return probability
    count = logits.shape[dim]
    return (1.0 - floor_mass) * probability + floor_mass / count


class PhysioAtomSleepBandFusion(nn.Module):
    """SleepBand-style classifier with an explicit physiological-atom fusion gate.

    The constrained PhysioAtom bank is retained, but its full response maps are
    integrated by the same depthwise-temporal/pointwise-channel pattern used by
    the SleepBand baseline.  Before that integration, a hierarchical gate assigns
    branch, physiological-group, and within-group atom weights.  The resulting 26
    effective weights sum to one for every epoch and are physically applied to the
    response maps, so they are faithful *input fusion gains*.  They are not an
    exact decomposition of the nonlinear classifier logits.
    """

    model_name = "physioatom_sleepband_fusion"
    num_atoms = 26
    num_spectral_atoms = 18
    num_morphology_atoms = 8
    num_branches = 2
    num_groups = 8

    def __init__(
        self,
        *,
        in_channels: int = 1,
        num_classes: int = 5,
        input_samples: int = 3000,
        n_periods: int = 20,
        sampling_rate: int = 100,
        expert_dim: int = 128,
        atom_kernel_size: int = 801,
        pooled_bins: int = 120,
        gate_heads: int = 4,
        gate_layers: int = 1,
        gate_ffn_dim: int | None = None,
        d_model: int = 512,
        transformer_layers: int = 1,
        transformer_heads: int = 8,
        dropout: float = 0.1,
        floor_mass: float = 0.02,
        initial_dynamic_strength: float = 0.1,
        epoch_chunk_size: int | None = 32,
        response_curve_bins: int = 120,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if in_channels != 1:
            raise ValueError("PhysioAtomSleepBandFusion supports one EEG channel.")
        if num_classes != len(STAGE_NAMES):
            raise ValueError(f"Expected {len(STAGE_NAMES)} classes ordered as {STAGE_NAMES}.")
        if expert_dim % gate_heads != 0:
            raise ValueError("expert_dim must be divisible by gate_heads.")
        if d_model % transformer_heads != 0:
            raise ValueError("d_model must be divisible by transformer_heads.")
        if not 0.0 <= floor_mass < 1.0:
            raise ValueError("floor_mass must be in [0, 1).")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.input_samples = int(input_samples)
        self.n_periods = int(n_periods)
        self.sampling_rate = int(sampling_rate)
        self.expert_dim = int(expert_dim)
        self.d_model = int(d_model)
        self.floor_mass = float(floor_mass)
        self.epoch_chunk_size = epoch_chunk_size
        self.response_curve_bins = int(response_curve_bins)
        self.eps = float(eps)

        self.atom_bank = PhysioAtomBank(
            sampling_rate=sampling_rate,
            kernel_size=atom_kernel_size,
            eps=eps,
        )
        # The shared tokenizer is used only to estimate auditable fusion weights.
        # The classification path receives the unpooled amplitude-preserving maps.
        self.gate_tokenizer = SharedAtomTokenizer(
            expert_dim=expert_dim,
            pooled_bins=pooled_bins,
            use_absolute_amplitude=True,
            eps=eps,
        )
        self.atom_identity = nn.Parameter(torch.empty(self.num_atoms, expert_dim))
        nn.init.normal_(self.atom_identity, std=0.02)
        self.gate_attention = GateOnlyAtomAttention(
            expert_dim,
            num_heads=gate_heads,
            num_layers=gate_layers,
            ffn_dim=int(gate_ffn_dim or 2 * expert_dim),
            dropout=dropout,
        )

        self.global_branch_logits = nn.Parameter(torch.zeros(self.num_branches))
        self.global_group_logits = nn.Parameter(torch.zeros(self.num_groups))
        self.global_atom_logits = nn.Parameter(torch.zeros(self.num_atoms))
        self.branch_gate_score = nn.Linear(expert_dim, 1, bias=False)
        self.group_gate_score = nn.Linear(expert_dim, 1, bias=False)
        self.atom_gate_score = nn.Linear(expert_dim, 1, bias=False)
        raw_dynamic = _inverse_sigmoid(initial_dynamic_strength)
        self.raw_lambda_branch = nn.Parameter(torch.tensor(raw_dynamic))
        self.raw_lambda_group = nn.Parameter(torch.tensor(raw_dynamic))
        self.raw_lambda_atom = nn.Parameter(torch.tensor(raw_dynamic))

        branch_index = [0 if spec.branch == "spectral" else 1 for spec in ATOM_SPECS]
        group_index = [GROUP_NAMES.index(spec.group) for spec in ATOM_SPECS]
        self.register_buffer("atom_branch_index", torch.tensor(branch_index, dtype=torch.long))
        self.register_buffer("atom_group_index", torch.tensor(group_index, dtype=torch.long))
        branch_membership = torch.zeros(self.num_branches, self.num_atoms)
        group_membership = torch.zeros(self.num_groups, self.num_atoms)
        for atom, (branch, group) in enumerate(zip(branch_index, group_index)):
            branch_membership[branch, atom] = 1.0
            group_membership[group, atom] = 1.0
        self.register_buffer(
            "branch_membership",
            branch_membership / branch_membership.sum(dim=1, keepdim=True),
        )
        self.register_buffer(
            "group_membership",
            group_membership / group_membership.sum(dim=1, keepdim=True),
        )

        channels = (64, 128, 256, d_model)
        blocks: list[nn.Module] = []
        current = self.num_atoms
        for index, output in enumerate(channels):
            blocks.extend(
                [
                    SpectralIntegration1d(
                        current,
                        output,
                        kernel_size=49 if index == 0 else 9,
                        stride=6 if index == 0 else 1,
                    ),
                    nn.BatchNorm1d(output),
                    nn.GELU(),
                    nn.MaxPool1d(9, stride=2, padding=4),
                ]
            )
            if index == 0:
                blocks.append(nn.Dropout(dropout))
            current = output
        self.epoch_encoder = nn.Sequential(*blocks)
        self.epoch_pool = nn.AdaptiveAvgPool1d(1)

        self.position = nn.Parameter(torch.empty(1, n_periods, d_model).normal_(std=0.02))
        sequence_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=transformer_heads,
            dim_feedforward=d_model,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.sequence_encoder = nn.TransformerEncoder(sequence_layer, num_layers=transformer_layers)
        self.sequence_norm = nn.LayerNorm(d_model, eps=1e-6)
        self.projection = nn.Linear(d_model, d_model)
        self.classifier = nn.Linear(d_model, num_classes)

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4 or x.shape[2] != self.in_channels or x.shape[-1] != self.input_samples:
            raise ValueError(
                f"Expected (B,P,{self.in_channels},{self.input_samples}), got {tuple(x.shape)}"
            )
        if x.shape[1] != self.n_periods:
            raise ValueError(f"Expected {self.n_periods} periods, got {x.shape[1]}")
        if not x.is_floating_point():
            raise TypeError("Input EEG must be floating point.")

    def _branchwise_group_softmax(self, logits: torch.Tensor, *, floor: bool) -> torch.Tensor:
        result = torch.zeros_like(logits)
        for indices in (slice(0, 6), slice(6, 8)):
            values = logits[..., indices]
            result[..., indices] = (
                _floor_softmax(values, dim=-1, floor_mass=self.floor_mass)
                if floor
                else torch.softmax(values, dim=-1)
            )
        return result

    def _groupwise_atom_softmax(self, logits: torch.Tensor, *, floor: bool) -> torch.Tensor:
        result = torch.zeros_like(logits)
        for group in range(self.num_groups):
            indices = torch.nonzero(self.atom_group_index == group, as_tuple=False).squeeze(1)
            values = logits.index_select(-1, indices)
            probability = (
                _floor_softmax(values, dim=-1, floor_mass=self.floor_mass)
                if floor
                else torch.softmax(values, dim=-1)
            )
            result.index_copy_(-1, indices, probability)
        return result

    def _global_weights(self) -> dict[str, torch.Tensor]:
        branch = torch.softmax(self.global_branch_logits, dim=-1)
        group = self._branchwise_group_softmax(self.global_group_logits, floor=False)
        inner = self._groupwise_atom_softmax(self.global_atom_logits, floor=False)
        effective = (
            branch.index_select(-1, self.atom_branch_index)
            * group.index_select(-1, self.atom_group_index)
            * inner
        )
        return {
            "global_branch_weights": branch,
            "global_group_weights": group,
            "global_inner_weights": inner,
            "global_effective_weights": effective,
        }

    def _fusion_weights(self, tokens: torch.Tensor) -> dict[str, torch.Tensor]:
        batch, periods = tokens.shape[:2]
        atoms = tokens.reshape(batch * periods, self.num_atoms, self.expert_dim)
        context = self.gate_attention(atoms).reshape(batch, periods, self.num_atoms, self.expert_dim)
        group_context = torch.einsum("ga,bpad->bpgd", self.group_membership, context)
        branch_context = torch.einsum("ra,bpad->bprd", self.branch_membership, context)

        atom_residual = self.atom_gate_score(context).squeeze(-1)
        group_residual = self.group_gate_score(group_context).squeeze(-1)
        branch_residual = self.branch_gate_score(branch_context).squeeze(-1)
        global_weights = self._global_weights()

        lambda_branch = torch.sigmoid(self.raw_lambda_branch)
        lambda_group = torch.sigmoid(self.raw_lambda_group)
        lambda_atom = torch.sigmoid(self.raw_lambda_atom)
        branch = _floor_softmax(
            torch.log(global_weights["global_branch_weights"].clamp_min(self.eps))[None, None]
            + lambda_branch * torch.tanh(branch_residual),
            dim=-1,
            floor_mass=self.floor_mass,
        )
        group = self._branchwise_group_softmax(
            torch.log(global_weights["global_group_weights"].clamp_min(self.eps))[None, None]
            + lambda_group * torch.tanh(group_residual),
            floor=True,
        )
        inner = self._groupwise_atom_softmax(
            torch.log(global_weights["global_inner_weights"].clamp_min(self.eps))[None, None]
            + lambda_atom * torch.tanh(atom_residual),
            floor=True,
        )
        effective = (
            branch.index_select(-1, self.atom_branch_index)
            * group.index_select(-1, self.atom_group_index)
            * inner
        )
        return {
            **global_weights,
            "dynamic_branch_weights": branch,
            "dynamic_group_weights": group,
            "dynamic_inner_weights": inner,
            "dynamic_effective_weights": effective,
            # A value of one means the same amplitude as uniform 1/26 fusion.
            "atom_fusion_gain": self.num_atoms * effective,
            "lambda_branch": lambda_branch,
            "lambda_group": lambda_group,
            "lambda_atom": lambda_atom,
            "gate_context": context,
        }

    def _extract_atom_maps(self, epochs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kernels = self.atom_bank.build_kernels(dtype=epochs.dtype, device=epochs.device)
        chunk_size = self.epoch_chunk_size or epochs.shape[0]
        maps: list[torch.Tensor] = []
        tokens: list[torch.Tensor] = []
        amplitudes: list[torch.Tensor] = []
        for start in range(0, epochs.shape[0], chunk_size):
            chunk = epochs[start : start + chunk_size]
            spectral, morphology, raw_spectral, raw_morphology = self.atom_bank.responses_with_amplitude(
                chunk,
                kernels=kernels,
            )
            amplitude = self.gate_tokenizer.amplitude_features(raw_spectral, raw_morphology)
            token = self.gate_tokenizer(
                spectral,
                morphology,
                amplitude_features=amplitude,
            )
            spectral_map = torch.log1p(raw_spectral.clamp_min(0.0))
            morphology_map = torch.sign(raw_morphology) * torch.log1p(raw_morphology.abs())
            maps.append(torch.cat((spectral_map, morphology_map), dim=1))
            tokens.append(token)
            amplitudes.append(amplitude)
        return torch.cat(maps), torch.cat(tokens), torch.cat(amplitudes)

    @staticmethod
    def _mask_vector(
        atom_indices: Iterable[int] | torch.Tensor | None,
        *,
        device: torch.device,
        dtype: torch.dtype,
        num_atoms: int,
    ) -> torch.Tensor | None:
        if atom_indices is None:
            return None
        mask = torch.ones(num_atoms, device=device, dtype=dtype)
        indices = torch.as_tensor(list(atom_indices), device=device, dtype=torch.long)
        mask.index_fill_(0, indices, 0.0)
        return mask

    def _forward_impl(
        self,
        x: torch.Tensor,
        *,
        include_analysis: bool,
        atom_mask: Iterable[int] | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        self._validate_input(x)
        batch, periods = x.shape[:2]
        epochs = x.reshape(batch * periods, 1, self.input_samples)
        atom_maps, gate_tokens, amplitude_features = self._extract_atom_maps(epochs)
        gate_tokens = gate_tokens.reshape(batch, periods, self.num_atoms, self.expert_dim)
        gate_tokens = gate_tokens + self.atom_identity[None, None]
        fusion = self._fusion_weights(gate_tokens)
        gain = fusion["atom_fusion_gain"].reshape(batch * periods, self.num_atoms, 1)
        mask = self._mask_vector(
            atom_mask,
            device=x.device,
            dtype=x.dtype,
            num_atoms=self.num_atoms,
        )
        if mask is not None:
            gain = gain * mask[None, :, None]
        weighted_maps = atom_maps * gain

        epoch_embedding = self.epoch_pool(self.epoch_encoder(weighted_maps)).squeeze(-1)
        sequence = epoch_embedding.reshape(batch, periods, self.d_model) + self.position
        sequence = self.sequence_norm(self.sequence_encoder(sequence))
        logits = self.classifier(self.projection(sequence))
        if not include_analysis:
            return logits, {}

        center_frequencies = torch.full(
            (self.num_atoms,),
            torch.nan,
            dtype=x.dtype,
            device=x.device,
        )
        center_frequencies[: self.num_spectral_atoms] = self.atom_bank.center_frequencies().to(x.dtype)
        raw_curves = F.adaptive_avg_pool1d(atom_maps, self.response_curve_bins)
        weighted_curves = F.adaptive_avg_pool1d(weighted_maps, self.response_curve_bins)
        analysis: dict[str, Any] = {
            "logits": logits,
            **fusion,
            "atom_response_curves": raw_curves.reshape(
                batch, periods, self.num_atoms, self.response_curve_bins
            ),
            "weighted_atom_response_curves": weighted_curves.reshape(
                batch, periods, self.num_atoms, self.response_curve_bins
            ),
            "atom_amplitude_features": amplitude_features.reshape(batch, periods, self.num_atoms, 4),
            "amplitude_feature_names": (
                "log_rms",
                "log_abs_mean",
                "log_abs_max",
                "log_peak_to_peak",
            ),
            "epoch_embedding": epoch_embedding.reshape(batch, periods, self.d_model),
            "sequence_embedding": sequence,
            "center_frequencies_hz": center_frequencies,
            "atom_durations_sec": self.atom_bank.atom_durations().to(x.dtype),
            "atom_branch_index": self.atom_branch_index,
            "atom_group_index": self.atom_group_index,
            "exact_logit_decomposition": False,
            "explanation_type": "hierarchical_input_fusion_gate",
        }
        return logits, analysis

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self._forward_impl(x, include_analysis=False)
        return logits

    def forward_with_analysis(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        return self._forward_impl(x, include_analysis=True)

    def forward_with_atom_mask(
        self,
        x: torch.Tensor,
        atom_indices: Iterable[int] | torch.Tensor,
    ) -> torch.Tensor:
        logits, _ = self._forward_impl(x, include_analysis=False, atom_mask=atom_indices)
        return logits

    @torch.no_grad()
    def extract_analysis(self, x: torch.Tensor, *, move_to_cpu: bool = True) -> dict[str, Any]:
        _, analysis = self._forward_impl(x, include_analysis=True)
        if not move_to_cpu:
            return analysis
        return {
            key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for key, value in analysis.items()
        }

    @staticmethod
    def reconstruct_logits(analysis: dict[str, Any]) -> torch.Tensor:
        # Compatibility only.  The flag prevents this from being reported as an
        # additive reconstruction by analysis code.
        return analysis["logits"]

    @staticmethod
    def mask_atom_contributions(
        analysis: dict[str, Any],
        atom_indices: Iterable[int] | torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "Fusion weights are faithful input gains but not additive logit contributions. "
            "Use forward_with_atom_mask(x, atom_indices) for causal occlusion."
        )

    def atom_metadata(self) -> list[dict[str, Any]]:
        frequencies = self.atom_bank.center_frequencies().detach().cpu().tolist()
        durations = self.atom_bank.atom_durations().detach().cpu().tolist()
        metadata: list[dict[str, Any]] = []
        for index, spec in enumerate(ATOM_SPECS):
            metadata.append(
                {
                    "atom_index": index,
                    "atom_id": spec.atom_id,
                    "branch": spec.branch,
                    "group": spec.group,
                    "order": spec.order,
                    "frequency_min_hz": spec.frequency_min_hz,
                    "frequency_max_hz": spec.frequency_max_hz,
                    "center_frequency_hz": frequencies[index] if spec.branch == "spectral" else None,
                    "duration_anchor_sec": spec.duration_anchor_sec,
                    "duration_sec": durations[index],
                    "derivative_order": spec.derivative_order,
                }
            )
        return metadata


__all__ = ["PhysioAtomSleepBandFusion"]
