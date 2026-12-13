import pandas as pd

# Колонки, которые становятся известны только во время или после рейса — это утечка.
POST_DEPARTURE_COLUMNS = [
    "TAXI_OUT", "TAXI_IN",
    "WHEELS_OFF", "WHEELS_ON",
    "ARR_TIME", "ELAPSED_TIME", "AIR_TIME",
    "ARR_DELAY", "CANCELLED",
    "DIVERTED", "DELAY_DUE_CARRIER",
    "DELAY_DUE_WEATHER", "DELAY_DUE_NAS",
    "DELAY_DUE_SECURITY", "DELAY_DUE_LATE_AIRCRAFT",
    "CANCELLATION_CODE",
]

TARGET = "delayed"
DELAY_THRESHOLD_MIN = 15.0


def load_flights(path, usecols=None):
    """Читает сырой CSV, FL_DATE переводит в дату; usecols — lean-чтение."""
    return pd.read_csv(path, parse_dates=["FL_DATE"], usecols=usecols)


def drop_post_departure(df):
    """Убирает колонки, неизвестные до вылета."""
    return df.drop(columns=[c for c in POST_DEPARTURE_COLUMNS if c in df.columns])


def add_target(df, threshold_min=DELAY_THRESHOLD_MIN):
    """Оставляет состоявшиеся рейсы и ставит таргет: задержка больше порога."""
    flown = df[df.DEP_DELAY.notna()].copy()
    flown[TARGET] = (flown.DEP_DELAY > threshold_min).astype(int)
    return flown


def prepare_flights(path, threshold_min=DELAY_THRESHOLD_MIN, usecols=None):
    """Полная загрузка: CSV, убрать утечки, таргет."""
    return add_target(drop_post_departure(load_flights(path, usecols)), threshold_min)
