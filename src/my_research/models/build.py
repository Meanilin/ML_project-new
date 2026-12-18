"""Собирает оценщик и препроцессор из hydra-конфига (configs/model/*.yaml)."""

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from xgboost import XGBClassifier

from my_research.features.build import (
    PairTargetEncoder,
    build_preprocessor,
    preprocessor_kwargs,
)

# Модели, которые едят сырые признаки (в т.ч. pandas category) — препроцессор не нужен.
RAW_FEATURE_MODELS = {"lgbm", "catboost", "xgboost", "histgb"}

# HistGradientBoosting (sklearn) не берёт категориальные признаки с кардинальностью > 255.
LIMITED_CARDINALITY_MODELS = {"histgb"}

# Параметр числа потоков у моделей, которые управляют им сами; histgb и
# линейные модели берут потоки из OpenMP (compute.n_threads для них задаёт
# threadpoolctl в scripts/train.py).
THREAD_PARAM = {
    "lgbm": "num_threads", "xgboost": "n_jobs", "catboost": "thread_count",
    "random_forest": "n_jobs", "extra_trees": "n_jobs",
}


def build_model(cfg, params=None, cat_features=None):
    """Оценщик из cfg.model; params переопределяют/дополняют model.params.

    compute.n_threads, если задан, перекрывает число потоков модели: нужно,
    когда на одной машине работают несколько процессов (иначе каждый
    захватывает все ядра и они мешают друг другу).
    """
    merged = dict(cfg.model.params)
    if params:
        merged.update(params)
    n_threads = cfg.get("compute", {}).get("n_threads", None)
    if n_threads and cfg.model.name in THREAD_PARAM:
        merged[THREAD_PARAM[cfg.model.name]] = int(n_threads)
    name = cfg.model.name
    if name == "logreg":
        return LogisticRegression(**merged)
    if name == "sgd":
        return SGDClassifier(**merged)
    if name == "lgbm":
        return LGBMClassifier(**merged)
    if name == "catboost":
        if cat_features:
            merged.setdefault("cat_features", list(cat_features))
        return CatBoostClassifier(**merged)
    if name == "xgboost":
        return XGBClassifier(**merged)
    if name == "histgb":
        return HistGradientBoostingClassifier(**merged)
    if name == "extra_trees":
        return ExtraTreesClassifier(**merged)
    if name == "random_forest":
        return RandomForestClassifier(**merged)
    raise ValueError(f"Неизвестная модель: {name!r}")


def build_preprocessor_from_cfg(cfg):
    """Препроцессор под набор признаков; деревья на сырых признаках — None.

    Исключение: L8 на сырой модели — только PairTargetEncoder (fit на
    train-фолде, transform добавляет te_* колонки, остальное пропускает).
    """
    if cfg.model.name in RAW_FEATURE_MODELS:
        if cfg.features.get("include_oof_encoding", False):
            return PairTargetEncoder()
        return None
    return build_preprocessor(**preprocessor_kwargs(cfg))