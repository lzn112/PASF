"""Tent-focused sleep staging research scaffold."""

from __future__ import annotations

__all__ = ["ExperimentConfig", "load_experiment_config"]


def __getattr__(name: str):
    if name in __all__:
        from .config import ExperimentConfig, load_experiment_config

        exports = {
            "ExperimentConfig": ExperimentConfig,
            "load_experiment_config": load_experiment_config,
        }
        return exports[name]
    raise AttributeError(f"module 'tentsleep' has no attribute {name!r}")
