"""Полный набор до-вылетных признаков и препроцессор.

Дубликаты не тянем: AIRLINE / AIRLINE_DOT / DOT_CODE эквивалентны AIRLINE_CODE,
а всё, что происходит во время и после рейса, вырезается ещё в data.flights.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from my_research.features.cyclical import cyc_transformer
from my_research.features.lags import LAG_FEATURES, add_lag_features
from my_research.features.route import add_route_features
from my_research.features.temporal import add_temporal_features

# Период циклического кодирования на каждый признак: один источник и списка, и периодов.
CYC_PERIODS = {
    "dep_hour": 24, "weekday": 7, "month": 12, "day_of_year": 365, "arr_hour": 24,
}
CYC_FEATURES = list(CYC_PERIODS)

LOG_NUMERIC_FEATURES = ["DISTANCE", "CRS_ELAPSED_TIME", "planned_speed"]

NUMERIC_FEATURES = [
    "year", "day",
    "dep_minute", "dep_minutes", "arr_minute", "arr_minutes",
    "is_weekend", "is_overnight", "same_state", "FL_NUMBER",
] + LOG_NUMERIC_FEATURES

CATEGORICAL_FEATURES = [
    "AIRLINE_CODE", "ORIGIN", "DEST",
    "origin_city", "dest_city", "origin_state", "dest_state",
]

HIGH_CARDINALITY_FEATURES = ["route"]

ALL_FEATURES = (
    CYC_FEATURES + NUMERIC_FEATURES + CATEGORICAL_FEATURES
    + HIGH_CARDINALITY_FEATURES + LAG_FEATURES
)
_LAG_SET = set(LAG_FEATURES)


def frame_kwargs(cfg):
    """Аргументы build_feature_frame из конфига — единственное место с дефолтами флагов."""
    return {
        "feature_set": cfg.features.name,
        "include_lags": cfg.features.get("include_lags", False),
    }


def preprocessor_kwargs(cfg):
    """Аргументы build_preprocessor из конфига; флаги совпадают с frame_kwargs."""
    return {
        "feature_set": cfg.features.name,
        "include_route": cfg.features.get("include_route", False),
        "include_year": cfg.features.get("include_year", False),
        "include_lags": cfg.features.get("include_lags", False),
    }


def build_feature_frame(df, feature_set="full", include_lags=False):
    """Готовый к модели фрейм признаков.

    - 'full' — все признаки
    - 'baseline' — базовый набор из EDA
    - include_lags — добавить лаг-признаки
    """
    if feature_set == "full":
        out = add_route_features(add_temporal_features(df))
        if include_lags:
            out = add_lag_features(out)
        cols = ALL_FEATURES if include_lags else [c for c in ALL_FEATURES if c not in _LAG_SET]
        return out[cols].copy()
    if feature_set == "baseline":
        out = add_temporal_features(df)
        return pd.DataFrame({
            "hour": out["dep_hour"],
            "weekday": out["weekday"],
            "month": out["month"],
            "DISTANCE": out["DISTANCE"],
            "AIRLINE_CODE": out["AIRLINE_CODE"],
        })
    raise ValueError(f"Неизвестный набор признаков: {feature_set!r}")


def build_preprocessor(feature_set="full", include_route=False,
                       include_year=False, include_lags=False):
    """Препроцессор для линейных моделей; флаги должны совпадать с build_feature_frame."""
    if feature_set == "baseline":
        return ColumnTransformer([
            ("cyc", cyc_transformer(), ["hour", "weekday", "month"]),
            ("airline", OneHotEncoder(handle_unknown="ignore"), ["AIRLINE_CODE"]),
        ])
    if feature_set != "full":
        raise ValueError(f"Неизвестный набор признаков: {feature_set!r}")

    plain_num = [c for c in NUMERIC_FEATURES if c not in LOG_NUMERIC_FEATURES]
    if not include_year:
        plain_num = [c for c in plain_num if c != "year"]
    if include_lags:
        plain_num = plain_num + LAG_FEATURES
    cats = CATEGORICAL_FEATURES + (HIGH_CARDINALITY_FEATURES if include_route else [])

    return ColumnTransformer(
        [
            ("cyc", cyc_transformer(tuple(CYC_PERIODS[c] for c in CYC_FEATURES)), CYC_FEATURES),
            (
                "num_log",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("log1p", FunctionTransformer(np.log1p)),
                    ("scale", StandardScaler()),
                ]),
                LOG_NUMERIC_FEATURES,
            ),
            (
                "num",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                plain_num,
            ),
            ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
        ],
        remainder="drop",
    )