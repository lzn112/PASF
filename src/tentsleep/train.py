from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from tentsleep.config import ExperimentConfig
from tentsleep.metrics import MetricBundle, compute_metrics


def pick_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if name == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def run_inference(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            x = batch["x"].to(device)
            y = batch["y"].to(device)
            logits = model(x)
            pred = logits.argmax(dim=1)
            y_true.append(y.cpu().numpy())
            y_pred.append(pred.cpu().numpy())
    return np.concatenate(y_true), np.concatenate(y_pred)


def evaluate_model(model: nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> MetricBundle:
    y_true, y_pred = run_inference(model, loader, device)
    return compute_metrics(y_true, y_pred, num_classes=num_classes)


def train_source_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cfg: ExperimentConfig,
) -> tuple[nn.Module, MetricBundle]:
    device = pick_device(cfg.training.device)
    model = model.to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg.training.learning_rate,
        weight_decay=cfg.training.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    best_metric = -1.0
    best_state = None

    for epoch in range(cfg.training.epochs):
        model.train()
        epoch_losses: list[float] = []
        progress = tqdm(train_loader, desc=f"train epoch {epoch + 1}/{cfg.training.epochs}", leave=False)
        for batch in progress:
            x = batch["x"].to(device)
            y = batch["y"].to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()

            epoch_losses.append(float(loss.item()))
            progress.set_postfix(loss=f"{np.mean(epoch_losses):.4f}")

        val_metrics = evaluate_model(model, val_loader, device, cfg.model.num_classes)
        if val_metrics.macro_f1 > best_metric:
            best_metric = val_metrics.macro_f1
            best_state = {k: v.detach().cpu() for k, v in model.state_dict().items()}

    if best_state is None:
        raise RuntimeError("Training completed without a valid best checkpoint.")

    model.load_state_dict(best_state)
    final_val = evaluate_model(model, val_loader, device, cfg.model.num_classes)
    return model, final_val


def save_checkpoint(model: nn.Module, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(model: nn.Module, path: Path, device: torch.device) -> nn.Module:
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    return model
