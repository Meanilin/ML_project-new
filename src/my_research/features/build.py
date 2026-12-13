"""Полный набор до-вылетных признаков и препроцессор.

Дубликаты не тянем: AIRLINE / AIRLINE_DOT / DOT_CODE эквивалентны AIRLINE_CODE,
а всё, что происходит во время и после рейса, вырезается ещё в data.flights.

Семейства L1–L11 (outputs/feature_research/coverage_tree.md) — за флагами;
при всех флагах False набор совпадает с L0. L8 (OOF target-encoding) не
материализуется во фрейме: трансформер fit только на train-фолде.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from my_research.features.cyclical import cyc_transformer
from my_research.features.lags import (
    FLIGHT_LAG_FEATURES,
    LAG_FEATURES,
    LONG_LAG_FEATURES,
    ROUTE_LAG_FEATURES,
    SEASONAL_LAG_FEATURES,
    SHORT_LAG_FEATURES,
    add_lag_features,
)
from my_research.features.route import (
    DEST_CONGESTION_FEATURES,
    ORIGIN_CONGESTION_FEATURES,
    RELATION_CATEGORICAL_FEATURES,
    RELATION_FEATURES,
    RELATION_NUMERIC_FEATURES,
    add_dest_congestion,
    add_origin_congestion,
    add_route_features,
)
from my_research.features.temporal import (
    CALENDAR_CATEGORICAL_FEATURES,
    CALENDAR_FEATURES,
    CALENDAR_NUMERIC_FEATURES,
    HOLIDAY_FEATURES,
    add_temporal_features,
)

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

# Семейства L1–L7, L9–L11: колонки фрейма по флагам (порядок детерминирован).
FAMILY_FEATURES = {
    "include_short_lags": SHORT_LAG_FEATURES,
    "include_long_lags": LONG_LAG_FEATURES,
    "include_route_lags": ROUTE_LAG_FEATURES,
    "include_seasonal_lags": SEASONAL_LAG_FEATURES,
    "include_dest_congestion": DEST_CONGESTION_FEATURES,
    "include_relations": RELATION_FEATURES,
    "include_calendar": CALENDAR_FEATURES,
    "include_origin_congestion": ORIGIN_CONGESTION_FEATURES,
    "include_flight_history": FLIGHT_LAG_FEATURES,
    "include_holidays": HOLIDAY_FEATURES,
}
LAG_FAMILY_FLAGS = (
    "include_short_lags", "include_long_lags",
    "include_route_lags", "include_seasonal_lags",
    "include_flight_history",
)

# L8: пары ключей и выходной колонки OOF target-encoding.
OOF_KEYS = (("AIRLINE_CODE", "ORIGIN"), ("ORIGIN", "dep_hour"))
OOF_FEATURES = ["te_airline_origin", "te_origin_hour"]
OOF_FEATURE_BY_KEY = dict(zip(OOF_KEYS, OOF_FEATURES, strict=True))


class PairTargetEncoder(BaseEstimator, TransformerMixin):
    """L8: target-encoding пар колонок со сглаживанием к среднему y train-фолда.

    fit_transform (вызывается Pipeline на train) строит OOF-значения для
    обучающих строк 5-фолдовым StratifiedKFold внутри train; transform
    (валидация/тест) использует маппинг, fit на всём train-фолде. Вне
    train-фолда маппинг не считается.
    """

    def __init__(self, keys=OOF_KEYS, smoothing=20.0, n_splits=5, random_state=42):
        self.keys = keys
        self.smoothing = smoothing
        self.n_splits = n_splits
        self.random_state = random_state

    @staticmethod
    def _key_strings(X, key):
        out = X[key[0]].astype(str)
        for col in key[1:]:
            out = out + "|" + X[col].astype(str)
        return out

    def _mapping(self, X, y_arr):
        global_mean = float(np.mean(y_arr)) if len(y_arr) else 0.0
        maps = []
        for key in self.keys:
            tmp = pd.DataFrame({"k": self._key_strings(X, key).to_numpy(), "y": y_arr})
            agg = tmp.groupby("k", sort=False)["y"].agg(["sum", "count"])
            smoothed = (agg["sum"] + self.smoothing * global_mean) / (
                agg["count"] + self.smoothing
            )
            maps.append((smoothed.to_dict(), global_mean))
        return maps, global_mean

    def _apply(self, X, maps):
        out = X.copy()
        for key, pair, name in zip(
            self.keys, maps, OOF_FEATURES[: len(self.keys)], strict=True
        ):
            values, global_mean = pair
            out[name] = (
                self._key_strings(X, key).map(values).fillna(global_mean).astype(float)
            )
        return out

    def fit(self, X, y=None):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("PairTargetEncoder требует pandas DataFrame")
        y_arr = np.asarray(y, dtype=float)
        self.maps_, self.global_mean_ = self._mapping(X, y_arr)
        self.feature_names_in_ = np.array(list(X.columns), dtype=object)
        return self

    def transform(self, X):
        if not isinstance(X, pd.DataFrame):
            raise TypeError("PairTargetEncoder требует pandas DataFrame")
        return self._apply(X, self.maps_)

    def fit_transform(self, X, y=None):
        y_arr = np.asarray(y, dtype=float)
        out = X.copy()
        for name in OOF_FEATURES[: len(self.keys)]:
            out[name] = float(np.mean(y_arr)) if len(y_arr) else 0.0
        _, counts = np.unique(y_arr, return_counts=True)
        n_splits = int(min(self.n_splits, counts.min())) if len(counts) else 0
        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                 random_state=self.random_state)
            for tr_idx, va_idx in cv.split(X, y_arr):
                maps, _ = self._mapping(X.iloc[tr_idx], y_arr[tr_idx])
                filled = self._apply(X.iloc[va_idx], maps)
                for name in OOF_FEATURES[: len(self.keys)]:
                    out.loc[X.index[va_idx], name] = filled[name].to_numpy()
        self.fit(X, y_arr)
        return out


def _flag_kwargs(cfg):
    return {
        "include_short_lags": bool(cfg.features.get("include_short_lags", False)),
        "include_long_lags": bool(cfg.features.get("include_long_lags", False)),
        "include_route_lags": bool(cfg.features.get("include_route_lags", False)),
        "include_seasonal_lags": bool(cfg.features.get("include_seasonal_lags", False)),
        "include_dest_congestion": bool(cfg.features.get("include_dest_congestion", False)),
        "include_relations": bool(cfg.features.get("include_relations", False)),
        "include_calendar": bool(cfg.features.get("include_calendar", False)),
        "include_origin_congestion": bool(cfg.features.get("include_origin_congestion", False)),
        "include_flight_history": bool(cfg.features.get("include_flight_history", False)),
        "include_holidays": bool(cfg.features.get("include_holidays", False)),
        "include_oof_encoding": bool(cfg.features.get("include_oof_encoding", False)),
    }


def frame_kwargs(cfg):
    """Аргументы build_feature_frame из конфига — единственное место с дефолтами флагов."""
    return {
        "feature_set": cfg.features.name,
        "include_lags": cfg.features.get("include_lags", False),
        **_flag_kwargs(cfg),
    }


def preprocessor_kwargs(cfg):
    """Аргументы build_preprocessor из конфига; флаги совпадают с frame_kwargs."""
    return {
        "feature_set": cfg.features.name,
        "include_route": cfg.features.get("include_route", False),
        "include_year": cfg.features.get("include_year", False),
        "include_lags": cfg.features.get("include_lags", False),
        **_flag_kwargs(cfg),
    }


def build_feature_frame(df, feature_set="full", include_lags=False,
                        include_short_lags=False, include_long_lags=False,
                        include_route_lags=False, include_seasonal_lags=False,
                        include_dest_congestion=False, include_relations=False,
                        include_calendar=False, include_oof_encoding=False,
                        include_origin_congestion=False, include_flight_history=False,
                        include_holidays=False):
    """Готовый к модели фрейм признаков.

    - 'full' — все признаки
    - 'baseline' — базовый набор из EDA
    - include_lags — добавить базовые лаг-признаки L0
    - include_*_lags / include_dest_congestion / include_relations /
      include_calendar — семейства L1–L7; include_origin_congestion /
      include_flight_history / include_holidays — L9–L11 (лаг-колонки
      строятся и при include_lags=False, для контроля в feature_research)
    - include_oof_encoding — L8: колонок во фрейме нет, их добавляет
      PairTargetEncoder внутри препроцессора/пайплайна на train-фолде
    """
    if feature_set == "full":
        out = add_temporal_features(
            df, include_calendar=include_calendar, include_holidays=include_holidays
        )
        out = add_route_features(out, include_relations=include_relations)
        if include_dest_congestion:
            out = add_dest_congestion(out)
        if include_origin_congestion:
            out = add_origin_congestion(out)
        lag_flags = {
            "include_short_lags": include_short_lags,
            "include_long_lags": include_long_lags,
            "include_route_lags": include_route_lags,
            "include_seasonal_lags": include_seasonal_lags,
            "include_flight_history": include_flight_history,
        }
        if include_lags or any(lag_flags.values()):
            out = add_lag_features(
                out,
                include_short_lags=include_short_lags,
                include_long_lags=include_long_lags,
                include_route_lags=include_route_lags,
                include_seasonal_lags=include_seasonal_lags,
                include_flight_history=include_flight_history,
            )
        cols = list(ALL_FEATURES) if include_lags else [
            c for c in ALL_FEATURES if c not in _LAG_SET
        ]
        enabled = {
            "include_short_lags": include_short_lags,
            "include_long_lags": include_long_lags,
            "include_route_lags": include_route_lags,
            "include_seasonal_lags": include_seasonal_lags,
            "include_dest_congestion": include_dest_congestion,
            "include_relations": include_relations,
            "include_calendar": include_calendar,
            "include_origin_congestion": include_origin_congestion,
            "include_flight_history": include_flight_history,
            "include_holidays": include_holidays,
        }
        for flag, feats in FAMILY_FEATURES.items():
            if enabled[flag]:
                cols += feats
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
                       include_year=False, include_lags=False,
                       include_short_lags=False, include_long_lags=False,
                       include_route_lags=False, include_seasonal_lags=False,
                       include_dest_congestion=False, include_relations=False,
                       include_calendar=False, include_oof_encoding=False,
                       include_origin_congestion=False, include_flight_history=False,
                       include_holidays=False):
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
    fam_lags = [
        SHORT_LAG_FEATURES if include_short_lags else [],
        LONG_LAG_FEATURES if include_long_lags else [],
        ROUTE_LAG_FEATURES if include_route_lags else [],
        SEASONAL_LAG_FEATURES if include_seasonal_lags else [],
        FLIGHT_LAG_FEATURES if include_flight_history else [],
    ]
    for feats in fam_lags:
        plain_num = plain_num + feats
    if include_dest_congestion:
        plain_num = plain_num + DEST_CONGESTION_FEATURES
    if include_origin_congestion:
        plain_num = plain_num + ORIGIN_CONGESTION_FEATURES
    if include_relations:
        plain_num = plain_num + RELATION_NUMERIC_FEATURES
    if include_calendar:
        plain_num = plain_num + CALENDAR_NUMERIC_FEATURES
    if include_holidays:
        plain_num = plain_num + HOLIDAY_FEATURES
    if include_oof_encoding:
        plain_num = plain_num + OOF_FEATURES
    cats = CATEGORICAL_FEATURES + (HIGH_CARDINALITY_FEATURES if include_route else [])
    if include_relations:
        cats = cats + RELATION_CATEGORICAL_FEATURES
    if include_calendar:
        cats = cats + CALENDAR_CATEGORICAL_FEATURES

    cols = ColumnTransformer(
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
    if include_oof_encoding:
        return Pipeline([("te", PairTargetEncoder()), ("cols", cols)])
    return cols


__all__ = [
    "ALL_FEATURES",
    "CALENDAR_CATEGORICAL_FEATURES",
    "CALENDAR_FEATURES",
    "CALENDAR_NUMERIC_FEATURES",
    "CATEGORICAL_FEATURES",
    "CYC_FEATURES",
    "CYC_PERIODS",
    "DEST_CONGESTION_FEATURES",
    "FAMILY_FEATURES",
    "FLIGHT_LAG_FEATURES",
    "HIGH_CARDINALITY_FEATURES",
    "HOLIDAY_FEATURES",
    "LAG_FAMILY_FLAGS",
    "LAG_FEATURES",
    "LOG_NUMERIC_FEATURES",
    "LONG_LAG_FEATURES",
    "NUMERIC_FEATURES",
    "OOF_FEATURES",
    "OOF_FEATURE_BY_KEY",
    "OOF_KEYS",
    "ORIGIN_CONGESTION_FEATURES",
    "PairTargetEncoder",
    "RELATION_CATEGORICAL_FEATURES",
    "RELATION_FEATURES",
    "RELATION_NUMERIC_FEATURES",
    "ROUTE_LAG_FEATURES",
    "SEASONAL_LAG_FEATURES",
    "SHORT_LAG_FEATURES",
    "build_feature_frame",
    "build_preprocessor",
    "frame_kwargs",
    "preprocessor_kwargs",
]
