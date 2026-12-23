"""Part 1: choose the delivery date to promise when the order is placed."""
import numpy as np
from lightgbm import LGBMRegressor

from .features import CATEGORICAL, FEATURES

PARAMS = dict(objective="quantile", alpha=0.9, n_estimators=250, learning_rate=0.05,
              num_leaves=31, min_child_samples=80, subsample=0.8, subsample_freq=1,
              colsample_bytree=0.8, random_state=7, n_jobs=3, verbose=-1)


def delivered_by(df, as_of):
    """Orders whose delivery was already recorded before `as_of`."""
    return df[df.delivered.notna() & (df.delivered < as_of)]


def fit(train):
    model = LGBMRegressor(**PARAMS)
    return model.fit(train[FEATURES], np.log1p(train.actual_days), categorical_feature=CATEGORICAL)


def base_days(model, df):
    """Slow-case delivery time in days for each order."""
    return np.expm1(model.predict(df[FEATURES]))


def multiplier(actual_days, base, target):
    """Multiplier that would have kept `target` of the recent orders on time."""
    return float(np.quantile(np.asarray(actual_days) / np.maximum(base, 0.5), target))


def to_promise(days):
    """Promises are whole days; round up."""
    return np.maximum(np.ceil(np.asarray(days, dtype=float) - 1e-9), 1).astype(int)
