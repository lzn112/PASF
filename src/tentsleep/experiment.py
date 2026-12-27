from __future__ import annotations

import json
import random
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from tentsleep.adaptation import TentAdapter, configure_model_for_tent
from tentsleep.config import ExperimentConfig
from tentsleep.data import build_dataloaders
from tentsleep.metrics import compute_metrics
from tentsleep.models import build_model
from tentsleep.train import (
    evaluate_model,
    load_checkpoint,
    pick_device,
    save_checkpoint,
    train_source_model,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_with_tent(
    source_model: torch.nn.Module,
    target_loader,
    cfg: ExperimentConfig,
    device: torch.device,
) -> dict:
    model = deepcopy(source_model).to(device)
    configure_model_for_tent(model, bn_affine_only=cfg.tent.bn_affine_only)
    params = [param for param in model.parameters() if param.requires_grad]
    if not params:
        raise RuntimeError("Tent has no trainable parameters. Check whether the model contains BatchNorm.")
    optimizer = torch.optim.Adam(params, lr=cfg.tent.learning_rate)
    adapter = TentAdapter(
        model=model,
        optimizer=optimizer,
        steps_per_batch=cfg.tent.steps_per_batch,
        episodic=cfg.tent.episodic,
    )

    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    for batch in target_loader:
        x = batch["x"].to(device)
        y = batch["y"].to(device)
        with torch.enable_grad():
            logits = adapter(x)
        pred = logits.argmax(dim=1)
        y_true.append(y.cpu().numpy())
        y_pred.append(pred.detach().cpu().numpy())

    metrics = compute_metrics(
        y_true=np.concatenate(y_true),
        y_pred=np.concatenate(y_pred),
        num_classes=cfg.model.num_classes,
    )
    return metrics.to_dict()


def run_experiment(cfg: ExperimentConfig) -> dict:
    set_seed(cfg.experiment.seed)
    output_dir = cfg.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    device = pick_device(cfg.training.device)
    loaders = build_dataloaders(cfg)
    model = build_model(cfg.model, in_channels=cfg.data.input_channels).to(device)

    checkpoint_path = cfg.resolve_path(cfg.training.checkpoint_path) if cfg.training.checkpoint_path else None
    if checkpoint_path is not None and checkpoint_path.exists():
        model = load_checkpoint(model, checkpoint_path, device)
        source_val_metrics = evaluate_model(model, loaders["source_val"], device, cfg.model.num_classes)
    else:
        model, source_val_metrics = train_source_model(model, loaders["source_train"], loaders["source_val"], cfg)
        checkpoint_path = output_dir / "source_model.pt"
        save_checkpoint(model, checkpoint_path)

    source_only_metrics = evaluate_model(model, loaders["target_test"], device, cfg.model.num_classes)

    results = {
        "experiment_name": cfg.experiment.name,
        "device": str(device),
        "checkpoint_path": str(checkpoint_path),
        "source_val": source_val_metrics.to_dict(),
        "target_source_only": source_only_metrics.to_dict(),
    }

    if cfg.tent.enabled:
        results["target_tent"] = evaluate_with_tent(model, loaders["target_test"], cfg, device)

    with (output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)

    return results


