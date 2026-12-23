"""Part 2: when an order ships, estimate whether it will miss its promised date."""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier

from .features import history_mean

STATES = ["customer_state", "seller_state"]
WARNING_FEATURES = [
    "days_left", "days_used", "ship_weekday", "network_transit_14d", "network_transit_7d",
    "route_transit_all", "route_transit_21d", "network_late_14d", "route_late_28d", "slack",
    "distance_km", "same_state", "n_items", "price", "freight", "weight_g", "volume_cm3",
    "olist_days", "seller_handling_all",
] + STATES
PARAMS = dict(n_estimators=300, learning_rate=0.04, num_leaves=31, min_child_samples=60, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.7, random_state=7, n_jobs=3, verbose=-1)
PRIOR_LATE_RATE = 0.07


def build_warning_features(df):
    """One row per shipped order. History uses only events dated before the shipping day."""
    d = df[df.shipped.notna()].copy()
    d["ship_day"], d["due"] = d.shipped.dt.normalize(), d.olist_date.dt.normalize()
    arrived = d.delivered.dt.normalize()
    network = pd.Series("all", index=d.index)
    transit = np.log1p((d.delivered - d.shipped).dt.total_seconds() / 86400)
    late = (arrived > d.due).astype(float).where(arrived.notna())

    d["days_left"], d["days_used"] = (d.due - d.ship_day).dt.days, (d.ship_day - d.day).dt.days
    d["ship_weekday"] = d.shipped.dt.weekday
    overall = np.nan_to_num(history_mean(network, arrived, transit, network, d.ship_day)[0], nan=2.0)
    for name, window in (("network_transit_14d", 14), ("network_transit_7d", 7)):
        d[name] = history_mean(network, arrived, transit, network, d.ship_day, window, overall)[0]
    d["route_transit_all"] = history_mean(d.route, arrived, transit, d.route, d.ship_day, None, overall)[0]
    d["route_transit_21d"] = history_mean(
        d.route, arrived, transit, d.route, d.ship_day, 21, d.route_transit_all.to_numpy())[0]
    d["network_late_14d"] = history_mean(network, arrived, late, network, d.ship_day, 14, PRIOR_LATE_RATE)[0]
    d["route_late_28d"] = history_mean(
        d.route, arrived, late, d.route, d.ship_day, 28, d.network_late_14d.to_numpy())[0]
    # Days to spare if the parcel moves at the route's recent speed.
    d["slack"] = d.days_left - np.expm1(d.route_transit_21d)
    return d


def known_outcome(d, as_of):
    """Shipped orders whose promised date has passed, labelled with what was known on `as_of`."""
    past = d[(d.ship_day < as_of) & (d.due < as_of)]
    late = past.delivered.isna() | (past.delivered >= as_of) | (past.delivered.dt.normalize() > past.due)
    return past, late.astype(int)


def fit_warning(train, late):
    return LGBMClassifier(**PARAMS).fit(train[WARNING_FEATURES], late, categorical_feature=STATES)


def capture(score, late, share):
    """Follow up the riskiest `share` of shipments: (share of late orders caught, precision)."""
    order = np.argsort(-np.asarray(score), kind="stable")[: int(share * len(score))]
    hits = np.asarray(late)[order].sum()
    return float(hits / np.asarray(late).sum()), float(hits / len(order))
