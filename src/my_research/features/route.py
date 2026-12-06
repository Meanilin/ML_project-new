"""Маршрут, города/штаты, плановая скорость."""

import numpy as np
import pandas as pd


def _parse_city(col):
    """'Город и штат."""
    parts = col.str.rsplit(", ", n=1, expand=True)
    return pd.DataFrame({
        "city": parts[0].str.strip(),
        "state": parts[1].str.strip(),
    })


def add_route_features(df):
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
    return out
