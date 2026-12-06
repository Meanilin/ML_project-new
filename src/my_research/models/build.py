"""Собирает оценщик и препроцессор из hydra-конфига (configs/model/*.yaml)."""

from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression

from my_research.features.build import build_preprocessor


def build_model(cfg):
    name = cfg.model.name
    params = dict(cfg.model.params)
    if name == "logreg":
        return LogisticRegression(**params)
    if name == "lgbm":
        return LGBMClassifier(**params)
    raise ValueError(f"Неизвестная модель: {name!r}")


def build_preprocessor_from_cfg(cfg):
    """Препроцессор под набор признаков."""
    if cfg.model.name == "lgbm":
        return None
    return build_preprocessor(
        feature_set=cfg.features.name,
        include_route=cfg.features.get("include_route", False),
        include_year=cfg.features.get("include_year", False),
        include_lags=cfg.features.get("include_lags", False),
    )
