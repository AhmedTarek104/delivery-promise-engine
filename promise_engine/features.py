"""Features known at the moment of purchase.

Every history feature for an order placed on day D uses only events dated before D.
"""
import numpy as np
import pandas as pd

CATEGORICAL = ["customer_state", "seller_state", "category"]
NUMERIC = [
    "distance_km", "same_state", "n_items", "n_sellers", "price", "freight", "weight_g", "volume_cm3",
    "weekday", "hour",
    "seller_handling_all", "seller_handling_28d", "seller_shipments",
    "route_transit_all", "route_transit_28d", "network_transit_14d", "network_handling_14d",
    "seller_open_orders", "network_open_orders",
]
FEATURES = NUMERIC + CATEGORICAL
PRIOR_WEIGHT = 10.0


def _asof(cum, days, keys, lag):
    """Cumulative (sum, count) per key over events dated before `days - lag`."""
    left = pd.DataFrame({"key": keys.to_numpy(), "day": (days - pd.Timedelta(days=lag)).to_numpy(),
                         "pos": np.arange(len(days))}).sort_values("day", kind="stable")
    out = pd.merge_asof(left, cum, on="day", by="key", allow_exact_matches=False).sort_values("pos")
    return out["s"].fillna(0).to_numpy(), out["n"].fillna(0).to_numpy()


def history_mean(event_key, event_day, value, keys, days, window=None, prior=None):
    """Mean of past values per key, shrunk toward `prior`. Returns (mean, count)."""
    ev = pd.DataFrame({"key": event_key.to_numpy(), "day": event_day.to_numpy(), "v": value.to_numpy()}).dropna()
    daily = ev.groupby(["key", "day"])["v"].agg(["sum", "size"]).reset_index().sort_values("day", kind="stable")
    daily["s"], daily["n"] = daily.groupby("key")["sum"].cumsum(), daily.groupby("key")["size"].cumsum()
    cum = daily[["key", "day", "s", "n"]]
    s, n = _asof(cum, days, keys, 0)
    if window:
        s0, n0 = _asof(cum, days, keys, window)
        s, n = s - s0, n - n0
    if prior is None:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(n > 0, s / np.maximum(n, 1), np.nan), n
    return (s + PRIOR_WEIGHT * prior) / (n + PRIOR_WEIGHT), n


def open_orders(df, keys):
    """Orders placed before day D and not yet delivered before day D, per key."""
    one = pd.Series(1.0, index=df.index)
    placed = history_mean(keys, df.day, one, keys, df.day)[1]
    done = df.delivered.notna()
    arrived = history_mean(keys[done], df.delivered[done].dt.normalize(), one[done], keys, df.day)[1]
    return placed - arrived


def build_features(df):
    out = df.copy()
    network = pd.Series("all", index=df.index)
    ship_day, arrive_day = df.shipped.dt.normalize(), df.delivered.dt.normalize()
    handling = np.log1p((df.shipped - df.purchased).dt.total_seconds() / 86400)
    transit = np.log1p((df.delivered - df.shipped).dt.total_seconds() / 86400)

    g_hand, _ = history_mean(network, ship_day, handling, network, df.day)
    g_tran, _ = history_mean(network, arrive_day, transit, network, df.day)
    g_hand, g_tran = np.nan_to_num(g_hand, nan=1.0), np.nan_to_num(g_tran, nan=2.0)

    out["network_handling_14d"], _ = history_mean(network, ship_day, handling, network, df.day, 14, g_hand)
    out["network_transit_14d"], _ = history_mean(network, arrive_day, transit, network, df.day, 14, g_tran)
    out["seller_handling_all"], out["seller_shipments"] = history_mean(
        df.seller_id, ship_day, handling, df.seller_id, df.day, None, g_hand)
    out["seller_handling_28d"], _ = history_mean(
        df.seller_id, ship_day, handling, df.seller_id, df.day, 28, out["seller_handling_all"].to_numpy())
    out["route_transit_all"], _ = history_mean(df.route, arrive_day, transit, df.route, df.day, None, g_tran)
    out["route_transit_28d"], _ = history_mean(
        df.route, arrive_day, transit, df.route, df.day, 28, out["route_transit_all"].to_numpy())
    out["seller_open_orders"] = open_orders(df, df.seller_id)
    out["network_open_orders"] = open_orders(df, network)

    out["same_state"] = (df.seller_state == df.customer_state).astype(int)
    out["weekday"], out["hour"] = df.purchased.dt.weekday, df.purchased.dt.hour
    for col in CATEGORICAL:
        out[col] = out[col].astype("category")
    return out
