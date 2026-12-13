"""Признаки из плановых полей: FL_DATE, CRS_DEP_TIME, CRS_ARR_TIME."""

import pandas as pd

# L7: календарные расширения (за флагом include_calendar в build.py).
CALENDAR_FEATURES = ["week_of_year", "quarter", "dep_hour_weekday"]
CALENDAR_NUMERIC_FEATURES = ["week_of_year", "quarter"]
CALENDAR_CATEGORICAL_FEATURES = ["dep_hour_weekday"]


def _hhmm_to_minutes(s):
    return (s // 100) * 60 + (s % 100)


def add_temporal_features(df, include_calendar=False):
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
    out["is_overnight"] = (out["dep_minutes"] > arr_minutes).astype(int)
    if include_calendar:
        out["week_of_year"] = fl_date.dt.isocalendar().week.astype(int)
        out["quarter"] = fl_date.dt.quarter
        out["dep_hour_weekday"] = (
            out["dep_hour"].astype(str) + "_" + out["weekday"].astype(str)
        )
    return out