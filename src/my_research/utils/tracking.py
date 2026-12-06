"""Обвязка mlflow: трекинг в sqlite, артефакты локально в outputs/mlartifacts."""

import os
from pathlib import Path

import mlflow
from omegaconf import OmegaConf

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")


def setup_mlflow(cfg):
    """Подключает трекинг и эксперимент из cfg.mlflow."""
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    if mlflow.get_experiment_by_name(cfg.mlflow.experiment) is None:
        root = (Path(cfg.paths.outputs) / "mlartifacts").resolve()
        mlflow.create_experiment(cfg.mlflow.experiment, artifact_location=str(root))
    mlflow.set_experiment(cfg.mlflow.experiment)


def flatten_params(cfg):
    """Конфиг в плоский словарь параметров для mlflow (секцию hydra не пишем)."""
    flat = {}

    def walk(section, prefix):
        for key, value in section.items():
            if isinstance(value, dict):
                walk(value, prefix + key + ".")
            else:
                flat[prefix + key] = "null" if value is None else value

    resolved = OmegaConf.to_container(cfg, resolve=True)
    resolved.pop("hydra", None)
    walk(resolved, "")
    return flat
