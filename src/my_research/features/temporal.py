"""Признаки из плановых полей: FL_DATE, CRS_DEP_TIME, CRS_ARR_TIME."""

import pandas as pd


def _hhmm_to_minutes(s):
    return (s // 100) * 60 + (s % 100)


def add_temporal_features(df):
    """Календарь и плановые времена вылета/прилёта."""
    out = df.copy()
    fl_date = pd.to_datetime(out["FL_DATE"])

    out["year"] = fl_date.dt.year
    out["month"] = fl_date.dt.month
    out["day"] = fl_date.dt.day
    out["weekday"] = fl_date.dt.dayofweek
    out["day_of_year"] = fl_date.dt.dayofyear
    out["is_weekend"] = (out["weekday"] >= 5).astype(int)

    out["dep_hour"] = (out["CRS_DEP_TIME"] // 100) % 24
    out["dep_minute"] = out["CRS_DEP_TIME"] % 100
    out["dep_minutes"] = _hhmm_to_minutes(out["CRS_DEP_TIME"])

    arr_minutes = _hhmm_to_minutes(out["CRS_ARR_TIME"])
    out["arr_hour"] = (arr_minutes // 60) % 24
    out["arr_minute"] = arr_minutes % 60
    out["arr_minutes"] = arr_minutes
    out["is_overnight"] = (arr_minutes < out["dep_minutes"]).astype(int)
    return out
