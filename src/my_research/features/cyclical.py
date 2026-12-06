import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Периоды по умолчанию: hour / weekday / month.
CYC_PERIODS = (24, 7, 12)


def cyc_features(X, periods=CYC_PERIODS):
    """Каждую колонку превращает в пару (sin, cos) — колонок на выходе вдвое больше."""
    X = np.asarray(X, dtype=float)
    periods = np.asarray(periods, dtype=float)
    if X.shape[1] != len(periods):
        raise ValueError(
            f"ожидалось {len(periods)} колонок (по одной на период), получено {X.shape[1]}"
        )
    angles = 2 * np.pi * X / periods
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1)


def cyc_transformer(periods=CYC_PERIODS):
    """Кодирование + масштабирование."""
    return Pipeline([
        ("cyc", FunctionTransformer(cyc_features, kw_args={"periods": tuple(periods)})),
        ("scaler", StandardScaler()),
    ])
