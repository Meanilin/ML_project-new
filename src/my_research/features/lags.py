"""Лаг-признаки: недавняя история задержек, известная к плановому вылету.

Собственный вылет исключён из своей истории: ранний вылет (фактическое
время раньше планового) иначе попадал бы в собственное окно — а его исход
и есть таргет (ранний вылет не бывает задержкой >15 мин).
"""

import pandas as pd

from my_research.data.flights import DELAY_THRESHOLD_MIN

_LAG_KEYS = {
    "origin": "ORIGIN",
    "dest": "DEST",
    "airline": "AIRLINE_CODE",
    "route": "route",
    "fl_number": "_service_key",
}
_WINDOWS = {
    "1h": pd.Timedelta(hours=1),
    "3h": pd.Timedelta(hours=3),
    "6h": pd.Timedelta(hours=6),
    "24h": pd.Timedelta(hours=24),
    "7d": pd.Timedelta(days=7),
    "30d": pd.Timedelta(days=30),
}
# Сезонные окна: тот же час вчера и тот же час прошл. недели (ширина 1ч).
_SEASONAL_BOUNDS = {
    "yesterday": (pd.Timedelta(hours=25), pd.Timedelta(hours=24)),
    "lastweek": (pd.Timedelta(hours=169), pd.Timedelta(hours=168)),
}

LAG_FEATURES = [
    "lag_origin_rate_1h",
    "lag_origin_flights_1h",
    "lag_origin_rate_24h",
    "lag_origin_flights_24h",
    "lag_origin_mean_delay_24h",
    "lag_dest_rate_24h",
    "lag_airline_rate_24h",
]

# L1: окна 3h/6h для origin + flights/mean 24h для dest/airline.
SHORT_LAG_FEATURES = [
    "lag_origin_rate_3h", "lag_origin_flights_3h", "lag_origin_mean_delay_3h",
    "lag_origin_rate_6h", "lag_origin_flights_6h", "lag_origin_mean_delay_6h",
    "lag_dest_flights_24h", "lag_dest_mean_delay_24h",
    "lag_airline_flights_24h", "lag_airline_mean_delay_24h",
]

# L2: длинные окна 7d/30d для origin/dest/airline.
LONG_LAG_FEATURES = [
    f"lag_{p}_{m}_{w}"
    for p in ("origin", "dest", "airline")
    for w in ("7d", "30d")
    for m in ("rate", "flights", "mean_delay")
]

# L3: маршрут, окно 30d.
ROUTE_LAG_FEATURES = [
    "lag_route_rate_30d", "lag_route_flights_30d", "lag_route_mean_delay_30d",
]

# L4: сезонность — тот же час вчера / прошл. неделю.
SEASONAL_LAG_FEATURES = [
    f"lag_{p}_rate_samehour_{s}"
    for p in ("origin", "dest", "airline")
    for s in ("yesterday", "lastweek")
] + [
    "lag_origin_flights_samehour_yesterday",
    "lag_origin_flights_samehour_lastweek",
]

# L10: история номера рейса (AIRLINE_CODE+FL_NUMBER, сервис авиакомпании):
# хронически опаздывающие номера; окно сутки почти пустое, поэтому от 7d.
FLIGHT_LAG_FEATURES = [
    f"lag_fl_number_{m}_{w}"
    for w in ("7d", "30d")
    for m in ("rate", "flights", "mean_delay")
]


def _hhmm_minutes(t):
    t = t.astype("int64")
    return (t // 100) * 60 + (t % 100)


def _cumulative_table(events, key):
    """Накопительные суммы по событиям в разрезе ключа, отсортированы по времени."""
    ev = pd.concat(
        [key.rename("key").reset_index(drop=True), events.reset_index(drop=True)], axis=1
    )
    ev = ev.sort_values(["key", "t"], kind="mergesort")
    grp = ev.groupby("key", sort=False)
    cum = pd.DataFrame({
        "delayed": grp["delayed"].cumsum(),
        "delay": grp["delay"].cumsum(),
        "n": grp.cumcount() + 1.0,
    })
    cum["t"] = ev["t"].to_numpy()
    cum["key"] = ev["key"].to_numpy()
    return cum.sort_values("t", kind="mergesort")


def _query_cumulative(cum, key, query_ts):
    """Накопительные значения строго до query_ts (allow_exact_matches=False)."""
    left = pd.DataFrame({"key": key.to_numpy(), "t": query_ts.to_numpy()})
    left = left.sort_values("t", kind="mergesort")
    merged = pd.merge_asof(
        left, cum, on="t", by="key", direction="backward", allow_exact_matches=False,
    )
    merged.index = left.index
    return merged[["n", "delayed", "delay"]].sort_index()


def _cumulative_before(events, key, query_ts):
    """Накопительные по событиям строго до времени запроса."""
    return _query_cumulative(_cumulative_table(events, key), key, query_ts)


def _diff(hi, lo, col):
    return (hi[col] - lo[col]).fillna(hi[col])


def _window_stats(hi, lo):
    """(n, delayed, delay) в окне (lo, hi], границы — накопительные на границах."""
    return (
        _diff(hi, lo, "n"),
        _diff(hi, lo, "delayed"),
        _diff(hi, lo, "delay"),
    )


def _stats_at(cum, key, crs_ts, hi, delta):
    lo = _query_cumulative(cum, key, crs_ts - delta)
    return _window_stats(hi, lo)


def _stats_between(cum, key, crs_ts, older_delta, newer_delta):
    upper = _query_cumulative(cum, key, crs_ts - newer_delta)
    lower = _query_cumulative(cum, key, crs_ts - older_delta)
    return _window_stats(upper, lower)


def add_lag_features(df, threshold_min=DELAY_THRESHOLD_MIN, include_short_lags=False,
                     include_long_lags=False, include_route_lags=False,
                     include_seasonal_lags=False, include_flight_history=False):
    """Добавляет колонки LAG_FEATURES и включённых семейств L1–L4, L10.

    Семейства за флагами; при всех флагах False результат совпадает с L0.
    Для L3 нужна колонка route (строится в route.add_route_features),
    для L10 — AIRLINE_CODE и FL_NUMBER. Собственное событие рейса из его
    окон исключено (см. докстринг модуля).
    """
    out = df.copy()
    crs_ts = pd.to_datetime(out["FL_DATE"]) + pd.to_timedelta(
        _hhmm_minutes(out["CRS_DEP_TIME"]), unit="m"
    )
    act_ts = crs_ts + pd.to_timedelta(out["DEP_DELAY"], unit="m")

    events = pd.DataFrame({
        "t": act_ts.to_numpy(),
        "delayed": (out["DEP_DELAY"] > threshold_min).astype(float).to_numpy(),
        "delay": out["DEP_DELAY"].astype(float).to_numpy(),
    })
    own_delayed = events["delayed"].to_numpy()
    own_delay = events["delay"].to_numpy()

    def _excl_self(stats, lo, hi):
        """(n, delayed, delay) окна [lo, hi) без собственного события рейса.

        Ранний вылет (act < crs) попадает в собственные окна истории,
        хотя на момент прогноза собственного вылета ещё не было; вычитаем
        его вклад. Поздние и ровно в срок в окно не попадают (окно строго
        до планового времени), для них own_in = 0.
        """
        n, delayed, delay = stats
        own_in = ((act_ts >= lo) & (act_ts < hi)).to_numpy().astype(float)
        return (
            n - own_in,
            delayed - own_in * own_delayed,
            delay - own_in * own_delay,
        )

    prefixes = ["origin", "dest", "airline"]
    if include_route_lags:
        prefixes.append("route")
    if include_flight_history:
        # один номер без авиакомпании не идентифицирует сервис (номера совпадают)
        out["_service_key"] = (
            out["AIRLINE_CODE"].astype(str) + "_" + out["FL_NUMBER"].astype(str)
        )
        prefixes.append("fl_number")

    for prefix in prefixes:
        key = out[_LAG_KEYS[prefix]]
        cum = _cumulative_table(events, key)
        hi = _query_cumulative(cum, key, crs_ts)

        def stats_at(delta, _cum=cum, _key=key, _hi=hi):
            stats = _stats_at(_cum, _key, crs_ts, _hi, delta)
            return _excl_self(stats, crs_ts - delta, crs_ts)

        def stats_between(older_delta, newer_delta, _cum=cum, _key=key):
            stats = _stats_between(_cum, _key, crs_ts, older_delta, newer_delta)
            return _excl_self(stats, crs_ts - older_delta, crs_ts - newer_delta)

        if prefix != "fl_number":
            n24, delayed24, delay24 = stats_at(_WINDOWS["24h"])
            out[f"lag_{prefix}_rate_24h"] = (delayed24 / n24).to_numpy()
        if prefix == "origin":
            n1, delayed1, _ = stats_at(_WINDOWS["1h"])
            out["lag_origin_rate_1h"] = (delayed1 / n1).to_numpy()
            out["lag_origin_flights_1h"] = n1.fillna(0.0).to_numpy()
            out["lag_origin_flights_24h"] = n24.fillna(0.0).to_numpy()
            out["lag_origin_mean_delay_24h"] = (delay24 / n24).to_numpy()

        if include_short_lags and prefix == "origin":
            for w in ("3h", "6h"):
                n, delayed, delay = stats_at(_WINDOWS[w])
                out[f"lag_origin_rate_{w}"] = (delayed / n).to_numpy()
                out[f"lag_origin_flights_{w}"] = n.fillna(0.0).to_numpy()
                out[f"lag_origin_mean_delay_{w}"] = (delay / n).to_numpy()
        if include_short_lags and prefix in ("dest", "airline"):
            out[f"lag_{prefix}_flights_24h"] = n24.fillna(0.0).to_numpy()
            out[f"lag_{prefix}_mean_delay_24h"] = (delay24 / n24).to_numpy()

        if include_long_lags and prefix in ("origin", "dest", "airline"):
            for w in ("7d", "30d"):
                n, delayed, delay = stats_at(_WINDOWS[w])
                out[f"lag_{prefix}_rate_{w}"] = (delayed / n).to_numpy()
                out[f"lag_{prefix}_flights_{w}"] = n.fillna(0.0).to_numpy()
                out[f"lag_{prefix}_mean_delay_{w}"] = (delay / n).to_numpy()

        if include_route_lags and prefix == "route":
            n, delayed, delay = stats_at(_WINDOWS["30d"])
            out["lag_route_rate_30d"] = (delayed / n).to_numpy()
            out["lag_route_flights_30d"] = n.fillna(0.0).to_numpy()
            out["lag_route_mean_delay_30d"] = (delay / n).to_numpy()

        if include_flight_history and prefix == "fl_number":
            for w in ("7d", "30d"):
                n, delayed, delay = stats_at(_WINDOWS[w])
                out[f"lag_fl_number_rate_{w}"] = (delayed / n).to_numpy()
                out[f"lag_fl_number_flights_{w}"] = n.fillna(0.0).to_numpy()
                out[f"lag_fl_number_mean_delay_{w}"] = (delay / n).to_numpy()

        if include_seasonal_lags and prefix in ("origin", "dest", "airline"):
            for name, (older, newer) in _SEASONAL_BOUNDS.items():
                n, delayed, _ = stats_between(older, newer)
                out[f"lag_{prefix}_rate_samehour_{name}"] = (delayed / n).to_numpy()
                if prefix == "origin":
                    out[f"lag_origin_flights_samehour_{name}"] = n.fillna(0.0).to_numpy()

    if include_flight_history:
        out = out.drop(columns=["_service_key"])
    return out
