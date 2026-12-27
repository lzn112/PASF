from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from .atoms import ATOM_SPECS, BRANCH_NAMES, GROUP_NAMES, STAGE_NAMES


def _numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _per_epoch_strings(
    values: Sequence[str] | np.ndarray | None,
    *,
    batch_size: int,
    periods: int,
    prefix: str,
) -> np.ndarray:
    if values is None:
        base = np.asarray([f"{prefix}_{index}" for index in range(batch_size)], dtype=object)
        return np.repeat(base[:, None], periods, axis=1)
    array = np.asarray(values, dtype=object)
    if array.shape == (batch_size,):
        return np.repeat(array[:, None], periods, axis=1)
    if array.shape == (batch_size, periods):
        return array
    raise ValueError(f"Expected {prefix} identifiers shaped ({batch_size},) or ({batch_size},{periods}).")


def _stage_name(stage_id: int) -> str:
    return STAGE_NAMES[stage_id] if 0 <= stage_id < len(STAGE_NAMES) else str(stage_id)


def analysis_to_long_dataframe(
    analysis: dict[str, Any],
    true_labels: torch.Tensor | np.ndarray,
    *,
    source_domain: str,
    target_domain: str,
    seed: int,
    subject_ids: Sequence[str] | np.ndarray | None = None,
    record_ids: Sequence[str] | np.ndarray | None = None,
    epoch_indices: torch.Tensor | np.ndarray | None = None,
) -> pd.DataFrame:
    """Export one row per subject/epoch/candidate-stage/atom.

    A batch with shape ``(B,P)`` produces exactly ``B * P * 5 * 26`` rows.
    """
    logits = _numpy(analysis["logits"])
    evidence = _numpy(analysis["atom_evidence"])
    contribution = _numpy(analysis["atom_contribution"])
    dynamic_effective = _numpy(analysis["dynamic_effective_weights"])
    dynamic_branch = _numpy(analysis["dynamic_branch_weights"])
    dynamic_group = _numpy(analysis["dynamic_group_weights"])
    dynamic_inner = _numpy(analysis["dynamic_inner_weights"])
    global_effective = _numpy(analysis["global_effective_weights"])
    global_branch = _numpy(analysis["global_branch_weights"])
    global_group = _numpy(analysis["global_group_weights"])
    global_inner = _numpy(analysis["global_inner_weights"])
    center_frequency = _numpy(analysis["center_frequencies_hz"])
    duration = _numpy(analysis["atom_durations_sec"])
    evidence_strength = _numpy(analysis.get("evidence_strength", np.ones(logits.shape)))
    amplitude_features = analysis.get("atom_amplitude_features")
    amplitude_features = _numpy(amplitude_features) if amplitude_features is not None else None
    labels = _numpy(true_labels).astype(np.int64, copy=False)

    if logits.ndim != 3:
        raise ValueError(f"Expected logits=(B,P,K), got {logits.shape}")
    batch_size, periods, num_classes = logits.shape
    num_atoms = evidence.shape[-1]
    if labels.shape != (batch_size, periods):
        raise ValueError(f"Expected true_labels={(batch_size, periods)}, got {labels.shape}")
    if num_classes != len(STAGE_NAMES) or num_atoms != len(ATOM_SPECS):
        raise ValueError("Analysis dimensions do not match the fixed 5-stage/26-atom schema.")

    subjects = _per_epoch_strings(subject_ids, batch_size=batch_size, periods=periods, prefix="subject")
    records = _per_epoch_strings(record_ids, batch_size=batch_size, periods=periods, prefix="record")
    if epoch_indices is None:
        epoch_array = np.repeat(np.arange(periods, dtype=np.int64)[None], batch_size, axis=0)
    else:
        epoch_array = _numpy(epoch_indices).astype(np.int64, copy=False)
        if epoch_array.shape != (batch_size, periods):
            raise ValueError(f"Expected epoch_indices={(batch_size, periods)}, got {epoch_array.shape}")

    b_idx = np.repeat(np.arange(batch_size), periods * num_classes * num_atoms)
    p_idx = np.tile(np.repeat(np.arange(periods), num_classes * num_atoms), batch_size)
    k_idx = np.tile(np.repeat(np.arange(num_classes), num_atoms), batch_size * periods)
    a_idx = np.tile(np.arange(num_atoms), batch_size * periods * num_classes)
    branch_index = np.asarray([0 if spec.branch == "spectral" else 1 for spec in ATOM_SPECS])
    group_index = np.asarray([GROUP_NAMES.index(spec.group) for spec in ATOM_SPECS])
    selected_branch = branch_index[a_idx]
    selected_group = group_index[a_idx]

    predictions = logits.argmax(axis=-1)
    true_flat = labels[b_idx, p_idx]
    predicted_flat = predictions[b_idx, p_idx]
    valid = (true_flat >= 0) & (true_flat < num_classes)
    frame = pd.DataFrame(
        {
            "source_domain": source_domain,
            "target_domain": target_domain,
            "seed": int(seed),
            "subject_id": subjects[b_idx, p_idx],
            "record_id": records[b_idx, p_idx],
            "epoch_index": epoch_array[b_idx, p_idx],
            "true_stage_id": true_flat,
            "true_stage": [_stage_name(int(value)) for value in true_flat],
            "predicted_stage_id": predicted_flat,
            "predicted_stage": [STAGE_NAMES[int(value)] for value in predicted_flat],
            "candidate_stage_id": k_idx,
            "candidate_stage": [STAGE_NAMES[int(value)] for value in k_idx],
            "prediction_correct": valid & (true_flat == predicted_flat),
            "atom_index": a_idx,
            "atom_id": [ATOM_SPECS[index].atom_id for index in a_idx],
            "atom_branch": [ATOM_SPECS[index].branch for index in a_idx],
            "atom_group": [ATOM_SPECS[index].group for index in a_idx],
            "atom_order": [ATOM_SPECS[index].order for index in a_idx],
            "center_frequency_hz": center_frequency[a_idx],
            "duration_sec": duration[a_idx],
            "global_branch_weight": global_branch[k_idx, selected_branch],
            "global_group_weight": global_group[k_idx, selected_group],
            "global_inner_weight": global_inner[k_idx, a_idx],
            "global_effective_weight": global_effective[k_idx, a_idx],
            "dynamic_branch_weight": dynamic_branch[b_idx, p_idx, k_idx, selected_branch],
            "dynamic_group_weight": dynamic_group[b_idx, p_idx, k_idx, selected_group],
            "dynamic_inner_weight": dynamic_inner[b_idx, p_idx, k_idx, a_idx],
            "dynamic_effective_weight": dynamic_effective[b_idx, p_idx, k_idx, a_idx],
            "atom_evidence": evidence[b_idx, p_idx, k_idx, a_idx],
            "stage_evidence_strength": evidence_strength[b_idx, p_idx, k_idx],
            "atom_contribution": contribution[b_idx, p_idx, k_idx, a_idx],
        }
    )
    if amplitude_features is not None:
        frame["atom_log_rms"] = amplitude_features[b_idx, p_idx, a_idx, 0]
        frame["atom_log_abs_mean"] = amplitude_features[b_idx, p_idx, a_idx, 1]
        frame["atom_log_abs_max"] = amplitude_features[b_idx, p_idx, a_idx, 2]
        frame["atom_log_peak_to_peak"] = amplitude_features[b_idx, p_idx, a_idx, 3]
    return frame


@torch.no_grad()
def atom_parameter_dataframe(
    model: Any,
    *,
    source_domain: str,
    seed: int,
) -> pd.DataFrame:
    """Export learned atom parameters and the five global effective weights."""
    metadata = model.atom_metadata()
    global_weights = model._global_weights()["global_effective_weights"].detach().cpu().numpy()
    rows: list[dict[str, Any]] = []
    for atom, item in enumerate(metadata):
        row = {
            "source_domain": source_domain,
            "seed": int(seed),
            **item,
        }
        for stage, name in enumerate(STAGE_NAMES):
            row[f"global_weight_{name}"] = float(global_weights[stage, atom])
        rows.append(row)
    return pd.DataFrame(rows)


def fusion_analysis_to_long_dataframe(
    analysis: dict[str, Any],
    true_labels: torch.Tensor | np.ndarray,
    *,
    subject_ids: Sequence[str] | np.ndarray | None = None,
    record_ids: Sequence[str] | np.ndarray | None = None,
    epoch_indices: torch.Tensor | np.ndarray | None = None,
) -> pd.DataFrame:
    """Export one row per epoch/atom for the SleepBand-style fusion model.

    These weights are class-agnostic input gains.  The output deliberately uses
    ``fusion_*`` names rather than ``contribution`` to prevent nonlinear gate
    weights from being mistaken for an exact logit decomposition.
    """
    logits = _numpy(analysis["logits"])
    effective = _numpy(analysis["dynamic_effective_weights"])
    gain = _numpy(analysis["atom_fusion_gain"])
    branch = _numpy(analysis["dynamic_branch_weights"])
    group = _numpy(analysis["dynamic_group_weights"])
    inner = _numpy(analysis["dynamic_inner_weights"])
    center_frequency = _numpy(analysis["center_frequencies_hz"])
    duration = _numpy(analysis["atom_durations_sec"])
    amplitude = _numpy(analysis["atom_amplitude_features"])
    labels = _numpy(true_labels).astype(np.int64, copy=False)
    if logits.ndim != 3:
        raise ValueError(f"Expected logits=(B,P,K), got {logits.shape}")
    batch_size, periods, _ = logits.shape
    if effective.shape != (batch_size, periods, len(ATOM_SPECS)):
        raise ValueError("Fusion weights do not match the fixed 26-atom schema.")
    if labels.shape != (batch_size, periods):
        raise ValueError(f"Expected true_labels={(batch_size, periods)}, got {labels.shape}")

    subjects = _per_epoch_strings(subject_ids, batch_size=batch_size, periods=periods, prefix="subject")
    records = _per_epoch_strings(record_ids, batch_size=batch_size, periods=periods, prefix="record")
    if epoch_indices is None:
        epochs = np.repeat(np.arange(periods, dtype=np.int64)[None], batch_size, axis=0)
    else:
        epochs = _numpy(epoch_indices).astype(np.int64, copy=False)
        if epochs.shape != (batch_size, periods):
            raise ValueError(f"Expected epoch_indices={(batch_size, periods)}, got {epochs.shape}")

    b_idx = np.repeat(np.arange(batch_size), periods * len(ATOM_SPECS))
    p_idx = np.tile(np.repeat(np.arange(periods), len(ATOM_SPECS)), batch_size)
    a_idx = np.tile(np.arange(len(ATOM_SPECS)), batch_size * periods)
    branch_index = np.asarray([0 if spec.branch == "spectral" else 1 for spec in ATOM_SPECS])
    group_index = np.asarray([GROUP_NAMES.index(spec.group) for spec in ATOM_SPECS])
    predictions = logits.argmax(axis=-1)
    frame = pd.DataFrame(
        {
            "subject_id": subjects[b_idx, p_idx],
            "record_id": records[b_idx, p_idx],
            "epoch_index": epochs[b_idx, p_idx],
            "true_stage_id": labels[b_idx, p_idx],
            "true_stage": [_stage_name(int(value)) for value in labels[b_idx, p_idx]],
            "predicted_stage_id": predictions[b_idx, p_idx],
            "predicted_stage": [STAGE_NAMES[int(value)] for value in predictions[b_idx, p_idx]],
            "atom_index": a_idx,
            "atom_id": [ATOM_SPECS[index].atom_id for index in a_idx],
            "atom_branch": [ATOM_SPECS[index].branch for index in a_idx],
            "atom_group": [ATOM_SPECS[index].group for index in a_idx],
            "center_frequency_hz": center_frequency[a_idx],
            "duration_sec": duration[a_idx],
            "fusion_branch_weight": branch[b_idx, p_idx, branch_index[a_idx]],
            "fusion_group_weight": group[b_idx, p_idx, group_index[a_idx]],
            "fusion_inner_weight": inner[b_idx, p_idx, a_idx],
            "fusion_effective_weight": effective[b_idx, p_idx, a_idx],
            "fusion_gain_vs_uniform": gain[b_idx, p_idx, a_idx],
            "atom_log_rms": amplitude[b_idx, p_idx, a_idx, 0],
            "atom_log_abs_mean": amplitude[b_idx, p_idx, a_idx, 1],
            "atom_log_abs_max": amplitude[b_idx, p_idx, a_idx, 2],
            "atom_log_peak_to_peak": amplitude[b_idx, p_idx, a_idx, 3],
        }
    )
    return frame


def _ordinal_rank(values: torch.Tensor) -> torch.Tensor:
    order = values.argsort(dim=-1)
    ranks = torch.empty_like(order, dtype=values.dtype)
    base = torch.arange(values.shape[-1], device=values.device, dtype=values.dtype)
    base = base.expand_as(values)
    ranks.scatter_(-1, order, base)
    return ranks


@torch.no_grad()
def fusion_occlusion_fidelity(
    model: Any,
    x: torch.Tensor,
    *,
    top_k: int = 5,
) -> dict[str, torch.Tensor]:
    """Compare learned fusion weights with causal leave-one-atom-out effects.

    A high fusion weight is explanatory only when masking the corresponding
    response channel also lowers the original predicted-class probability.  The
    returned Spearman correlation and top-k overlap quantify that agreement per
    epoch; they do not assume that attention itself is causal.
    """
    target = model.student if hasattr(model, "student") else model
    if not hasattr(target, "forward_with_atom_mask"):
        raise TypeError("Model does not expose forward_with_atom_mask().")
    logits, analysis = target.forward_with_analysis(x)
    probability = logits.softmax(dim=-1)
    predicted = probability.argmax(dim=-1, keepdim=True)
    baseline = probability.gather(-1, predicted).squeeze(-1)
    drops: list[torch.Tensor] = []
    for atom in range(len(ATOM_SPECS)):
        masked_probability = target.forward_with_atom_mask(x, [atom]).softmax(dim=-1)
        selected = masked_probability.gather(-1, predicted).squeeze(-1)
        drops.append(baseline - selected)
    probability_drop = torch.stack(drops, dim=-1)
    weights = analysis["dynamic_effective_weights"]
    weight_rank = _ordinal_rank(weights)
    drop_rank = _ordinal_rank(probability_drop)
    weight_centered = weight_rank - weight_rank.mean(dim=-1, keepdim=True)
    drop_centered = drop_rank - drop_rank.mean(dim=-1, keepdim=True)
    denominator = (
        weight_centered.square().sum(dim=-1).sqrt()
        * drop_centered.square().sum(dim=-1).sqrt()
    ).clamp_min(1e-8)
    spearman = (weight_centered * drop_centered).sum(dim=-1) / denominator
    k = max(1, min(int(top_k), len(ATOM_SPECS)))
    weight_top = weights.topk(k, dim=-1).indices
    drop_top = probability_drop.topk(k, dim=-1).indices
    overlap = (weight_top[..., :, None] == drop_top[..., None, :]).any(dim=-1).float().mean(dim=-1)
    return {
        "baseline_predicted_probability": baseline,
        "predicted_stage": predicted.squeeze(-1),
        "fusion_weights": weights,
        "occlusion_probability_drop": probability_drop,
        "weight_occlusion_spearman": spearman,
        "top_k_overlap": overlap,
    }


__all__ = [
    "analysis_to_long_dataframe",
    "atom_parameter_dataframe",
    "fusion_analysis_to_long_dataframe",
    "fusion_occlusion_fidelity",
]
