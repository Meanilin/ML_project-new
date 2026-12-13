"""Признаки из плановых полей: FL_DATE, CRS_DEP_TIME, CRS_ARR_TIME."""

import numpy as np
import pandas as pd

# L7: календарные расширения (за флагом include_calendar в build.py).
CALENDAR_FEATURES = ["week_of_year", "quarter", "dep_hour_weekday"]
CALENDAR_NUMERIC_FEATURES = ["week_of_year", "quarter"]
CALENDAR_CATEGORICAL_FEATURES = ["dep_hour_weekday"]

# L11: праздники США — федеральные, правило-вычислимые, без внешних данных
# (закрывает лист X2 из coverage_tree). Пики задержек вокруг
# Thanksgiving/July 4th модель должна знать заранее.
HOLIDAY_FEATURES = ["is_holiday", "days_to_nearest_holiday"]
_DAYS_TO_HOLIDAY_CAP = 15  # дальше 15 дней праздник уже не «рядом»
_JUNETEENTH_YEAR = 2021    # федеральный праздник с 17.06.2021


def _nth_weekday(year, month, weekday, n):
    """n-й заданный день недели месяца (weekday: 0=пн)."""
    first = pd.Timestamp(year, month, 1)
    offset = (weekday - first.day_of_week) % 7
    return first + pd.Timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year, month, weekday):
    last = pd.Timestamp(year, month, 1) + pd.offsets.MonthEnd(0)
    offset = (last.day_of_week - weekday) % 7
    return last - pd.Timedelta(days=offset)


def _observed(date):
    """Правило OPM: суббота → пятница до, воскресенье → понедельник после."""
    if date.day_of_week == 5:
        return date - pd.Timedelta(days=1)
    if date.day_of_week == 6:
        return date + pd.Timedelta(days=1)
    return date


def _federal_holidays(years):
    """Сортированные np.datetime64[D] федеральных праздников.

    Для фиксированных дат берём и саму дату, и observed-перенос: спрос
    живёт вокруг фактической даты, выходные операции — вокруг переноса.
    """
    days = set()
    for year in years:
        days.add(_nth_weekday(year, 1, 0, 3))               # MLK Day: 3-й пн января
        days.add(_nth_weekday(year, 2, 0, 3))               # Presidents' Day: 3-й пн февраля
        days.add(_last_weekday(year, 5, 0))                 # Memorial Day: последний пн мая
        days.add(_nth_weekday(year, 9, 0, 1))              # Labor Day: 1-й пн сентября
        days.add(_nth_weekday(year, 11, 3, 4))              # Thanksgiving: 4-й чт ноября
        for month, day in ((1, 1), (7, 4), (12, 25)):
            actual = pd.Timestamp(year, month, day)
            days.add(actual)                               # фактическая дата
            days.add(_observed(actual))                    # перенос (совпадает — если в будни)
        if year >= _JUNETEENTH_YEAR:
            actual = pd.Timestamp(year, 6, 19)
            days.add(actual)
            days.add(_observed(actual))
    return np.asarray(sorted(days), dtype="datetime64[D]")


def _days_to_nearest(dates, holidays):
    """Число дней до ближайшего праздника (0, если сам праздник)."""
    x = np.asarray(dates, dtype="datetime64[ns]").astype("datetime64[D]")
    idx = np.searchsorted(holidays, x)
    left = holidays[np.clip(idx - 1, 0, len(holidays) - 1)]
    right = holidays[np.clip(idx, 0, len(holidays) - 1)]
    dist = np.minimum(
        np.abs((x - left).astype("timedelta64[D]").astype(int)),
        np.abs((right - x).astype("timedelta64[D]").astype(int)),
    )
    return dist


def _hhmm_to_minutes(s):
    return (s // 100) * 60 + (s % 100)


def add_temporal_features(df, include_calendar=False, include_holidays=False):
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
    if include_holidays:
        years = range(int(fl_date.dt.year.min()) - 1, int(fl_date.dt.year.max()) + 2)
        holidays = _federal_holidays(years)
        dist = _days_to_nearest(fl_date, holidays)
        out["is_holiday"] = (dist == 0).astype(int)
        out["days_to_nearest_holiday"] = np.minimum(dist, _DAYS_TO_HOLIDAY_CAP)
    return out