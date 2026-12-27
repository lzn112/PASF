from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .atoms import (
    ATOM_SPECS,
    BRANCH_NAMES,
    GROUP_NAMES,
    STAGE_NAMES,
    PhysioAtomBank,
    SharedAtomTokenizer,
)


def _inverse_sigmoid(value: float) -> float:
    if not 0.0 < value < 1.0:
        raise ValueError("inverse sigmoid requires a value in (0, 1)")
    return math.log(value / (1.0 - value))


def _inverse_softplus(value: float) -> float:
    if value <= 0:
        raise ValueError("inverse softplus requires a positive value")
    return math.log(math.expm1(value))


def _floor_softmax(logits: torch.Tensor, *, dim: int, floor_mass: float) -> torch.Tensor:
    size = logits.shape[dim]
    probabilities = torch.softmax(logits, dim=dim)
    return (1.0 - floor_mass) * probabilities + floor_mass / size


class RelativeSelfAttentionBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        num_heads: int,
        ffn_dim: int,
        dropout: float,
        max_relative_position: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.dropout = nn.Dropout(dropout)
        self.max_relative_position = int(max_relative_position)
        self.relative_bias = nn.Parameter(torch.zeros(2 * self.max_relative_position + 1))

    def _attention_bias(self, length: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        position = torch.arange(length, device=device)
        relative = position[None, :] - position[:, None]
        relative = relative.clamp(-self.max_relative_position, self.max_relative_position)
        index = relative + self.max_relative_position
        return self.relative_bias[index].to(dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(x)
        bias = self._attention_bias(x.shape[1], device=x.device, dtype=x.dtype)
        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=bias,
            need_weights=False,
        )
        x = x + self.dropout(attended)
        return x + self.dropout(self.ffn(self.norm2(x)))


class SharedTemporalEncoder(nn.Module):
    def __init__(
        self,
        dim: int,
        *,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_dim: int = 128,
        dropout: float = 0.1,
        max_relative_position: int = 8,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [
                RelativeSelfAttentionBlock(
                    dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                    max_relative_position=max_relative_position,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return self.norm(x)


class GateOnlyAtomAttentionBlock(nn.Module):
    """One identity-preserving Transformer block over physiological atoms."""

    def __init__(self, dim: int, *, num_heads: int, ffn_dim: int, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, atoms: torch.Tensor) -> torch.Tensor:
        normalized = self.norm1(atoms)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        atoms = atoms + self.dropout(attended)
        return atoms + self.dropout(self.ffn(self.norm2(atoms)))


class GateOnlyAtomAttention(nn.Module):
    """Cross-atom Transformer used only for gates, never for local evidence."""

    def __init__(
        self,
        dim: int,
        *,
        num_heads: int,
        num_layers: int,
        ffn_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("gate_layers must be at least 1")
        self.blocks = nn.ModuleList(
            [
                GateOnlyAtomAttentionBlock(
                    dim,
                    num_heads=num_heads,
                    ffn_dim=ffn_dim,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_norm = nn.LayerNorm(dim)

    def forward(self, atoms: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            atoms = block(atoms)
        return self.output_norm(atoms)


class PhysioAtomMoE(nn.Module):
    """Interpretable sleep staging as an exact mixture of 26 physiological atoms.

    The public training interface is ``forward(x) -> logits``. Use
    :meth:`forward_with_analysis` or :meth:`extract_analysis` to obtain the exact
    atom weights, evidence, and additive contributions.
    """

    model_name = "physioatom_moe"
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
        n_periods: int = 35,
        sampling_rate: int = 100,
        expert_dim: int = 64,
        atom_kernel_size: int = 801,
        pooled_bins: int = 120,
        temporal_layers: int = 2,
        temporal_heads: int = 4,
        temporal_ffn_dim: int = 128,
        gate_heads: int = 4,
        gate_layers: int = 1,
        gate_ffn_dim: int | None = None,
        dropout: float = 0.1,
        relative_position_limit: int = 8,
        floor_mass: float = 0.02,
        initial_dynamic_strength: float = 0.1,
        initial_evidence_scale: float = 5.0,
        use_absolute_amplitude: bool = False,
        use_evidence_strength: bool = False,
        initial_evidence_strength: float = 1.0,
        epoch_chunk_size: int | None = 64,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if in_channels != 1:
            raise ValueError("PhysioAtomMoE is intentionally defined for a single EEG channel.")
        if num_classes != len(STAGE_NAMES):
            raise ValueError(f"Expected {len(STAGE_NAMES)} classes ordered as {STAGE_NAMES}.")
        if not 0.0 <= floor_mass < 1.0:
            raise ValueError("floor_mass must be in [0, 1).")
        if expert_dim % temporal_heads != 0 or expert_dim % gate_heads != 0:
            raise ValueError("expert_dim must be divisible by temporal_heads and gate_heads.")

        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.input_samples = int(input_samples)
        self.n_periods = int(n_periods)
        self.sampling_rate = int(sampling_rate)
        self.expert_dim = int(expert_dim)
        self.floor_mass = float(floor_mass)
        self.use_absolute_amplitude = bool(use_absolute_amplitude)
        self.use_evidence_strength = bool(use_evidence_strength)
        self.epoch_chunk_size = epoch_chunk_size
        self.eps = float(eps)

        self.atom_bank = PhysioAtomBank(
            sampling_rate=sampling_rate,
            kernel_size=atom_kernel_size,
            eps=eps,
        )
        self.tokenizer = SharedAtomTokenizer(
            expert_dim=expert_dim,
            pooled_bins=pooled_bins,
            use_absolute_amplitude=use_absolute_amplitude,
            eps=eps,
        )
        self.atom_identity = nn.Parameter(torch.empty(self.num_atoms, expert_dim))
        nn.init.normal_(self.atom_identity, std=0.02)
        self.temporal_encoder = SharedTemporalEncoder(
            expert_dim,
            num_layers=temporal_layers,
            num_heads=temporal_heads,
            ffn_dim=temporal_ffn_dim,
            dropout=dropout,
            max_relative_position=relative_position_limit,
        )
        self.gate_attention = GateOnlyAtomAttention(
            expert_dim,
            num_heads=gate_heads,
            num_layers=gate_layers,
            ffn_dim=int(gate_ffn_dim or 2 * expert_dim),
            dropout=dropout,
        )
        self.evidence_strength_head = nn.Linear(expert_dim, num_classes)
        nn.init.zeros_(self.evidence_strength_head.weight)
        nn.init.constant_(
            self.evidence_strength_head.bias,
            _inverse_softplus(initial_evidence_strength),
        )

        self.global_branch_logits = nn.Parameter(torch.zeros(num_classes, self.num_branches))
        self.global_group_logits = nn.Parameter(torch.zeros(num_classes, self.num_groups))
        self.global_atom_logits = nn.Parameter(torch.zeros(num_classes, self.num_atoms))

        self.gate_stage_vectors = nn.Parameter(torch.empty(num_classes, expert_dim))
        self.evidence_stage_vectors = nn.Parameter(torch.empty(num_classes, expert_dim))
        nn.init.normal_(self.gate_stage_vectors, std=0.02)
        nn.init.normal_(self.evidence_stage_vectors, std=0.02)
        self.branch_gate_projection = nn.Linear(expert_dim, expert_dim, bias=False)
        self.group_gate_projection = nn.Linear(expert_dim, expert_dim, bias=False)
        self.atom_gate_projection = nn.Linear(expert_dim, expert_dim, bias=False)

        raw_dynamic = _inverse_sigmoid(initial_dynamic_strength)
        self.raw_lambda_branch = nn.Parameter(torch.tensor(raw_dynamic, dtype=torch.float32))
        self.raw_lambda_group = nn.Parameter(torch.tensor(raw_dynamic, dtype=torch.float32))
        self.raw_lambda_atom = nn.Parameter(torch.tensor(raw_dynamic, dtype=torch.float32))
        self.raw_evidence_scale = nn.Parameter(
            torch.tensor(_inverse_softplus(initial_evidence_scale), dtype=torch.float32)
        )
        self.class_bias = nn.Parameter(torch.zeros(num_classes))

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

    def _validate_input(self, x: torch.Tensor) -> None:
        if x.ndim != 4:
            raise ValueError(f"Expected input (B,P,C,T), got {tuple(x.shape)}")
        if x.shape[2] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channel, got {x.shape[2]}")
        if x.shape[3] != self.input_samples:
            raise ValueError(f"Expected {self.input_samples} samples per epoch, got {x.shape[3]}")
        if x.shape[1] < 1:
            raise ValueError("At least one epoch is required.")
        if not x.is_floating_point():
            raise TypeError("Input EEG must be a floating-point tensor.")

    def _tokenize_epochs(
        self,
        epochs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        kernels = self.atom_bank.build_kernels(dtype=epochs.dtype, device=epochs.device)
        chunk_size = self.epoch_chunk_size or epochs.shape[0]
        tokens: list[torch.Tensor] = []
        amplitude_batches: list[torch.Tensor] = []
        for start in range(0, epochs.shape[0], chunk_size):
            chunk = epochs[start : start + chunk_size]
            if self.use_absolute_amplitude:
                spectral, morphology, raw_spectral, raw_morphology = self.atom_bank.responses_with_amplitude(
                    chunk,
                    kernels=kernels,
                )
                amplitude = self.tokenizer.amplitude_features(raw_spectral, raw_morphology)
                amplitude_batches.append(amplitude)
                tokens.append(
                    self.tokenizer(
                        spectral,
                        morphology,
                        amplitude_features=amplitude,
                    )
                )
            else:
                spectral, morphology = self.atom_bank.responses(chunk, kernels=kernels)
                tokens.append(self.tokenizer(spectral, morphology))
        amplitude_features = torch.cat(amplitude_batches, dim=0) if amplitude_batches else None
        return torch.cat(tokens, dim=0), amplitude_features

    def _encode_atoms(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        batch_size, periods = x.shape[:2]
        epochs = x.reshape(batch_size * periods, self.in_channels, self.input_samples)
        token, amplitude_features = self._tokenize_epochs(epochs)
        token = token.reshape(batch_size, periods, self.num_atoms, self.expert_dim)
        if amplitude_features is not None:
            amplitude_features = amplitude_features.reshape(batch_size, periods, self.num_atoms, 4)
        token = token + self.atom_identity[None, None]
        sequences = token.permute(0, 2, 1, 3).reshape(
            batch_size * self.num_atoms,
            periods,
            self.expert_dim,
        )
        encoded = self.temporal_encoder(sequences)
        encoded = encoded.reshape(batch_size, self.num_atoms, periods, self.expert_dim).permute(0, 2, 1, 3)
        return encoded, amplitude_features

    def _groupwise_softmax(self, logits: torch.Tensor, *, floor: bool) -> torch.Tensor:
        result = torch.zeros_like(logits)
        for group in range(self.num_groups):
            indices = torch.nonzero(self.atom_group_index == group, as_tuple=False).squeeze(1)
            group_logits = logits.index_select(-1, indices)
            if floor:
                probabilities = _floor_softmax(group_logits, dim=-1, floor_mass=self.floor_mass)
            else:
                probabilities = torch.softmax(group_logits, dim=-1)
            result.index_copy_(-1, indices, probabilities)
        return result

    def _branchwise_group_softmax(self, logits: torch.Tensor, *, floor: bool) -> torch.Tensor:
        result = torch.zeros_like(logits)
        spectral = logits[..., :6]
        morphology = logits[..., 6:]
        softmax = lambda value: _floor_softmax(value, dim=-1, floor_mass=self.floor_mass) if floor else torch.softmax(value, dim=-1)
        result[..., :6] = softmax(spectral)
        result[..., 6:] = softmax(morphology)
        return result

    def _global_weights(self) -> dict[str, torch.Tensor]:
        branch = torch.softmax(self.global_branch_logits, dim=-1)
        group = self._branchwise_group_softmax(self.global_group_logits, floor=False)
        inner = self._groupwise_softmax(self.global_atom_logits, floor=False)
        atom_branch = branch.index_select(-1, self.atom_branch_index)
        atom_group = group.index_select(-1, self.atom_group_index)
        effective = atom_branch * atom_group * inner
        return {
            "global_branch_weights": branch,
            "global_group_weights": group,
            "global_inner_weights": inner,
            "global_effective_weights": effective,
        }

    def _gate_residuals(
        self,
        encoded: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, periods = encoded.shape[:2]
        atoms = encoded.reshape(batch_size * periods, self.num_atoms, self.expert_dim)
        context = self.gate_attention(atoms).reshape(batch_size, periods, self.num_atoms, self.expert_dim)
        stage = F.normalize(self.gate_stage_vectors, dim=-1, eps=self.eps)

        atom_features = F.normalize(self.atom_gate_projection(context), dim=-1, eps=self.eps)
        atom_residual = torch.einsum("bpad,kd->bpka", atom_features, stage)

        group_features = torch.einsum("ga,bpad->bpgd", self.group_membership, context)
        group_features = F.normalize(self.group_gate_projection(group_features), dim=-1, eps=self.eps)
        group_residual = torch.einsum("bpgd,kd->bpkg", group_features, stage)

        branch_features = torch.einsum("ra,bpad->bprd", self.branch_membership, context)
        branch_features = F.normalize(self.branch_gate_projection(branch_features), dim=-1, eps=self.eps)
        branch_residual = torch.einsum("bprd,kd->bpkr", branch_features, stage)
        return branch_residual, group_residual, atom_residual, context

    def _dynamic_weights(
        self,
        encoded: torch.Tensor,
        global_weights: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        branch_residual, group_residual, atom_residual, context = self._gate_residuals(encoded)
        lambda_branch = torch.sigmoid(self.raw_lambda_branch)
        lambda_group = torch.sigmoid(self.raw_lambda_group)
        lambda_atom = torch.sigmoid(self.raw_lambda_atom)

        branch_base = torch.log(global_weights["global_branch_weights"].clamp_min(self.eps))[None, None]
        dynamic_branch = _floor_softmax(
            branch_base + lambda_branch * torch.tanh(branch_residual),
            dim=-1,
            floor_mass=self.floor_mass,
        )

        group_base = torch.log(global_weights["global_group_weights"].clamp_min(self.eps))[None, None]
        dynamic_group = self._branchwise_group_softmax(
            group_base + lambda_group * torch.tanh(group_residual),
            floor=True,
        )

        atom_base = torch.log(global_weights["global_inner_weights"].clamp_min(self.eps))[None, None]
        dynamic_inner = self._groupwise_softmax(
            atom_base + lambda_atom * torch.tanh(atom_residual),
            floor=True,
        )
        atom_branch = dynamic_branch.index_select(-1, self.atom_branch_index)
        atom_group = dynamic_group.index_select(-1, self.atom_group_index)
        effective = atom_branch * atom_group * dynamic_inner
        return {
            "dynamic_branch_weights": dynamic_branch,
            "dynamic_group_weights": dynamic_group,
            "dynamic_inner_weights": dynamic_inner,
            "dynamic_effective_weights": effective,
            "branch_residual": branch_residual,
            "group_residual": group_residual,
            "atom_residual": atom_residual,
            "gate_context": context,
            "lambda_branch": lambda_branch,
            "lambda_group": lambda_group,
            "lambda_atom": lambda_atom,
        }

    def _evidence(self, encoded: torch.Tensor) -> torch.Tensor:
        atom_features = F.normalize(encoded, dim=-1, eps=self.eps)
        stage_features = F.normalize(self.evidence_stage_vectors, dim=-1, eps=self.eps)
        similarity = torch.einsum("bpad,kd->bpka", atom_features, stage_features)
        scale = F.softplus(self.raw_evidence_scale) + self.eps
        return scale * torch.tanh(similarity)

    def _evidence_strength(self, gate_context: torch.Tensor) -> torch.Tensor:
        if not self.use_evidence_strength:
            return gate_context.new_ones((*gate_context.shape[:2], self.num_classes))
        pooled_context = gate_context.mean(dim=2)
        return F.softplus(self.evidence_strength_head(pooled_context)) + self.eps

    def _forward_impl(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        self._validate_input(x)
        encoded, amplitude_features = self._encode_atoms(x)
        global_weights = self._global_weights()
        dynamic = self._dynamic_weights(encoded, global_weights)
        evidence = self._evidence(encoded)
        evidence_strength = self._evidence_strength(dynamic["gate_context"])
        contribution = dynamic["dynamic_effective_weights"] * evidence * evidence_strength[..., None]
        logits = self.class_bias[None, None] + contribution.sum(dim=-1)

        center_frequencies = torch.full(
            (self.num_atoms,),
            torch.nan,
            dtype=x.dtype,
            device=x.device,
        )
        center_frequencies[: self.num_spectral_atoms] = self.atom_bank.center_frequencies().to(x.dtype)
        analysis: dict[str, Any] = {
            "logits": logits,
            "exact_logit_decomposition": True,
            "explanation_type": "exact_additive_atom_contributions",
            "encoded_atoms": encoded,
            **global_weights,
            **dynamic,
            "atom_evidence": evidence,
            "evidence_strength": evidence_strength,
            "atom_contribution": contribution,
            "center_frequencies_hz": center_frequencies,
            "atom_durations_sec": self.atom_bank.atom_durations().to(x.dtype),
            "atom_branch_index": self.atom_branch_index,
            "atom_group_index": self.atom_group_index,
            "class_bias": self.class_bias,
            "evidence_scale": F.softplus(self.raw_evidence_scale) + self.eps,
        }
        if amplitude_features is not None:
            analysis["atom_amplitude_features"] = amplitude_features
            analysis["amplitude_feature_names"] = (
                "log_rms",
                "log_abs_mean",
                "log_abs_max",
                "log_peak_to_peak",
            )
        return logits, analysis

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits, _ = self._forward_impl(x)
        return logits

    def forward_with_analysis(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        return self._forward_impl(x)

    @torch.no_grad()
    def extract_analysis(self, x: torch.Tensor, *, move_to_cpu: bool = True) -> dict[str, Any]:
        _, analysis = self._forward_impl(x)
        if not move_to_cpu:
            return analysis
        return {
            key: value.detach().cpu() if isinstance(value, torch.Tensor) else value
            for key, value in analysis.items()
        }

    @staticmethod
    def reconstruct_logits(analysis: dict[str, Any]) -> torch.Tensor:
        contribution = analysis["atom_contribution"]
        class_bias = analysis["class_bias"]
        return class_bias[None, None] + contribution.sum(dim=-1)

    @staticmethod
    def mask_atom_contributions(
        analysis: dict[str, Any],
        atom_indices: list[int] | tuple[int, ...] | torch.Tensor,
    ) -> torch.Tensor:
        contribution = analysis["atom_contribution"].clone()
        contribution[..., atom_indices] = 0.0
        return analysis["class_bias"][None, None] + contribution.sum(dim=-1)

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


class PhysioAtomTransformerClassifier(PhysioAtomMoE):
    """Black-box control: a CLS token directly classifies fused atom tokens.

    The physiological atom bank, amplitude-aware tokenizer, and per-atom temporal
    encoder are identical to :class:`PhysioAtomMoE`.  Only the final decision
    mechanism changes: the cross-atom Transformer receives a learned CLS token
    and its output is mapped directly to the five stage logits.  This is an
    intentional accuracy control and does not provide an exact atom-additive
    decomposition.
    """

    model_name = "physioatom_transformer_classifier"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.classifier_token = nn.Parameter(torch.empty(1, 1, self.expert_dim))
        nn.init.normal_(self.classifier_token, std=0.02)
        self.classifier_dropout = nn.Dropout(float(kwargs.get("dropout", 0.1)))
        self.classifier_head = nn.Linear(self.expert_dim, self.num_classes)

        # These parameters belong only to the exact additive PhysioAtom head.
        # Freezing them keeps the parameter count and optimizer honest for the
        # direct-classification control while reusing the common implementation.
        additive_parameters: list[nn.Parameter] = [
            self.global_branch_logits,
            self.global_group_logits,
            self.global_atom_logits,
            self.gate_stage_vectors,
            self.evidence_stage_vectors,
            self.raw_lambda_branch,
            self.raw_lambda_group,
            self.raw_lambda_atom,
            self.raw_evidence_scale,
            self.class_bias,
        ]
        additive_modules = (
            self.branch_gate_projection,
            self.group_gate_projection,
            self.atom_gate_projection,
            self.evidence_strength_head,
        )
        for parameter in additive_parameters:
            parameter.requires_grad_(False)
        for module in additive_modules:
            module.requires_grad_(False)

    def _forward_impl(self, x: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        self._validate_input(x)
        encoded, amplitude_features = self._encode_atoms(x)
        batch_size, periods = encoded.shape[:2]
        atoms = encoded.reshape(batch_size * periods, self.num_atoms, self.expert_dim)
        classifier_token = self.classifier_token.expand(batch_size * periods, -1, -1)
        fused = self.gate_attention(torch.cat((classifier_token, atoms), dim=1))
        classifier_embedding = fused[:, 0].reshape(batch_size, periods, self.expert_dim)
        logits = self.classifier_head(self.classifier_dropout(classifier_embedding))
        analysis: dict[str, Any] = {
            "logits": logits,
            "encoded_atoms": encoded,
            "classifier_embedding": classifier_embedding,
            "fused_atom_context": fused[:, 1:].reshape(
                batch_size,
                periods,
                self.num_atoms,
                self.expert_dim,
            ),
        }
        if amplitude_features is not None:
            analysis["atom_amplitude_features"] = amplitude_features
            analysis["amplitude_feature_names"] = (
                "log_rms",
                "log_abs_mean",
                "log_abs_max",
                "log_peak_to_peak",
            )
        return logits, analysis

    @staticmethod
    def reconstruct_logits(analysis: dict[str, Any]) -> torch.Tensor:
        return analysis["logits"]

    @staticmethod
    def mask_atom_contributions(
        analysis: dict[str, Any],
        atom_indices: list[int] | tuple[int, ...] | torch.Tensor,
    ) -> torch.Tensor:
        raise NotImplementedError(
            "The direct Transformer classifier has no exact additive atom contributions; "
            "use input-level atom ablation instead."
        )


__all__ = ["PhysioAtomMoE", "PhysioAtomTransformerClassifier"]
