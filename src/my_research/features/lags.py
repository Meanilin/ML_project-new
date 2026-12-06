"""Лаг-признаки: недавняя история задержек, известная к плановому вылету."""

import pandas as pd

from my_research.data.flights import DELAY_THRESHOLD_MIN

_LAG_KEYS = {
    "origin": "ORIGIN",
    "dest": "DEST",
    "airline": "AIRLINE_CODE",
}
_WINDOWS = {
    "1h": pd.Timedelta(hours=1),
    "24h": pd.Timedelta(hours=24),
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


def _hhmm_minutes(t):
    t = t.astype("int64")
    return (t // 100) * 60 + (t % 100)


def _cumulative_before(events, key, query_ts):
    """Накопительные по событиям строго до времени запроса."""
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

    left = pd.DataFrame({"key": key.to_numpy(), "t": query_ts.to_numpy()})
    left = left.sort_values("t", kind="mergesort")
    merged = pd.merge_asof(
        left, cum.sort_values("t", kind="mergesort"),
        on="t", by="key", direction="backward", allow_exact_matches=False,
    )
    merged.index = left.index
    return merged[["n", "delayed", "delay"]].sort_index()


def _diff(hi, lo, col):
    return (hi[col] - lo[col]).fillna(hi[col])


def add_lag_features(df, threshold_min=DELAY_THRESHOLD_MIN):
    """Добавляет колонки LAG_FEATURES."""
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

    for prefix, key_col in _LAG_KEYS.items():
        key = out[key_col]
        hi = _cumulative_before(events, key, crs_ts)
        lo = {"24h": _cumulative_before(events, key, crs_ts - _WINDOWS["24h"])}
        if prefix == "origin":
            lo["1h"] = _cumulative_before(events, key, crs_ts - _WINDOWS["1h"])

        n24 = _diff(hi, lo["24h"], "n")
        out[f"lag_{prefix}_rate_24h"] = (_diff(hi, lo["24h"], "delayed") / n24).to_numpy()

        if prefix == "origin":
            n1 = _diff(hi, lo["1h"], "n")
            out["lag_origin_rate_1h"] = (_diff(hi, lo["1h"], "delayed") / n1).to_numpy()
            out["lag_origin_flights_1h"] = n1.fillna(0.0).to_numpy()
            out["lag_origin_flights_24h"] = n24.fillna(0.0).to_numpy()
            out["lag_origin_mean_delay_24h"] = (_diff(hi, lo["24h"], "delay") / n24).to_numpy()

    return out
