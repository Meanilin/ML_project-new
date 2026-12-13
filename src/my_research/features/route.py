"""Маршрут, города/штаты, плановая скорость, перегрузка, отношения."""

import numpy as np
import pandas as pd

# L5/L6/L9 за флагами в build.py.
DEST_CONGESTION_FEATURES = ["dest_congestion_60m"]
RELATION_FEATURES = ["planned_buffer_min", "is_short_haul", "distance_band"]
RELATION_NUMERIC_FEATURES = ["planned_buffer_min", "is_short_haul"]
RELATION_CATEGORICAL_FEATURES = ["distance_band"]
# L9: плановая загруженность аэропорта вылета в ±60 мин от своего CRS_DEP.
ORIGIN_CONGESTION_FEATURES = [
    "origin_dep_congestion_60m", "origin_arr_congestion_60m",
]
_DISTANCE_BANDS = ["lt250", "250_500", "500_1000", "1000_2000", "gt2000"]


def _parse_city(col):
    """'Город и штат."""
    parts = col.str.rsplit(", ", n=1, expand=True)
    return pd.DataFrame({
        "city": parts[0].str.strip(),
        "state": parts[1].str.strip(),
    })


def _hhmm_minutes(t):
    t = t.astype("int64")
    return (t // 100) * 60 + (t % 100)


def _count_query(ev, key, query_ts, allow_exact):
    """Кумулятивное число событий по ключу на query_ts (merge_asof, backward)."""
    left = pd.DataFrame({"key": key.to_numpy(), "t": query_ts.to_numpy()})
    left = left.sort_values("t", kind="mergesort")
    merged = pd.merge_asof(
        left, ev, on="t", by="key", direction="backward", allow_exact_matches=allow_exact,
    )
    merged.index = left.index
    return merged["n"].sort_index()


def _schedule_count(events, key, query_ts, window_min, exclude_self):
    """Число событий в ±window_min от query_ts по накопительным суммам."""
    hi = _count_query(events, key, query_ts + pd.Timedelta(minutes=window_min), True)
    lo = _count_query(events, key, query_ts - pd.Timedelta(minutes=window_min), False)
    count = hi.fillna(0.0) - lo.fillna(0.0) - float(exclude_self)
    return count.clip(lower=0.0).to_numpy()


def add_dest_congestion(df):
    """L5: число плановых прилётов в DEST в ±60 мин от своего CRS_ARR (без себя).

    Используется только расписание (CRS_ARR_TIME), известное до вылета, —
    фактических времён нет. Ночной прилёт относится к следующему дню.
    """
    out = df.copy()
    fl_date = pd.to_datetime(out["FL_DATE"])
    dep_minutes = _hhmm_minutes(out["CRS_DEP_TIME"])
    arr_minutes = _hhmm_minutes(out["CRS_ARR_TIME"])
    arr_ts = fl_date + pd.to_timedelta(arr_minutes, unit="m")
    arr_ts = arr_ts + pd.to_timedelta(
        np.where(dep_minutes > arr_minutes, 1, 0), unit="D"
    )

    ev = pd.DataFrame({"key": out["DEST"].to_numpy(), "t": arr_ts.to_numpy()})
    ev = ev.sort_values(["key", "t"], kind="mergesort")
    ev["n"] = ev.groupby("key", sort=False).cumcount() + 1.0
    ev = ev.sort_values("t", kind="mergesort")

    out["dest_congestion_60m"] = _schedule_count(
        ev, out["DEST"], arr_ts, window_min=60, exclude_self=True
    )
    return out


def add_origin_congestion(df):
    """L9: плановая загруженность ORIGIN в ±60 мин от своего CRS_DEP.

    dep — плановые вылеты из ORIGIN (без себя), arr — плановые прилёты в
    ORIGIN (прилетают другие рейсы; свой рейс в них не входит). Как и L5,
    только расписание: CRS_DEP_TIME / CRS_ARR_TIME известны до вылета.
    """
    out = df.copy()
    fl_date = pd.to_datetime(out["FL_DATE"])
    dep_minutes = _hhmm_minutes(out["CRS_DEP_TIME"])
    arr_minutes = _hhmm_minutes(out["CRS_ARR_TIME"])
    dep_ts = fl_date + pd.to_timedelta(dep_minutes, unit="m")
    # прилёт у вылетающих ночью может быть на следующие сутки
    arr_ts = fl_date + pd.to_timedelta(arr_minutes, unit="m") + pd.to_timedelta(
        np.where(dep_minutes > arr_minutes, 1, 0), unit="D"
    )

    def events(key_col, ts):
        ev = pd.DataFrame({"key": out[key_col].to_numpy(), "t": ts.to_numpy()})
        ev = ev.sort_values(["key", "t"], kind="mergesort")
        ev["n"] = ev.groupby("key", sort=False).cumcount() + 1.0
        return ev.sort_values("t", kind="mergesort")

    # вылеты из ORIGIN — события с key=ORIGIN; прилёты в ORIGIN — события
    # с key=DEST у других строк (наш рейс вылетает, а не прилетает)
    dep_ev = events("ORIGIN", dep_ts)
    arr_ev = events("DEST", arr_ts)
    out["origin_dep_congestion_60m"] = _schedule_count(
        dep_ev, out["ORIGIN"], dep_ts, window_min=60, exclude_self=True
    )
    out["origin_arr_congestion_60m"] = _schedule_count(
        arr_ev, out["ORIGIN"], dep_ts, window_min=60, exclude_self=False
    )
    return out


def add_route_features(df, include_relations=False):
    """Добавляет маршрут, город/штат и плановую скорость."""
    out = df.copy()
    out["route"] = out["ORIGIN"] + "-" + out["DEST"]

    origin = _parse_city(out["ORIGIN_CITY"])
    dest = _parse_city(out["DEST_CITY"])
    out["origin_city"] = origin["city"].to_numpy()
    out["origin_state"] = origin["state"].to_numpy()
    out["dest_city"] = dest["city"].to_numpy()
    out["dest_state"] = dest["state"].to_numpy()
    out["same_state"] = (out["origin_state"] == out["dest_state"]).astype(int)

    out["planned_speed"] = np.where(
        out["CRS_ELAPSED_TIME"] > 0,
        out["DISTANCE"] / (out["CRS_ELAPSED_TIME"] / 60),
        np.nan,
    )
    if include_relations:
        # 7.5 миль/мин = 450 mph: буфер = плановое время минус время в пути при 450 mph.
        out["planned_buffer_min"] = out["CRS_ELAPSED_TIME"] - out["DISTANCE"] / 7.5
        out["is_short_haul"] = (500 > out["DISTANCE"]).astype(int)
        dist = out["DISTANCE"]
        out["distance_band"] = np.select(
            [250 > dist, 500 > dist, 1000 > dist, 2000 > dist],
            _DISTANCE_BANDS[:4],
            default=_DISTANCE_BANDS[4],
        )
    return out
