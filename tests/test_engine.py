import unittest

import numpy as np
import pandas as pd

from promise_engine.backtest import matched_promise, route_table
from promise_engine.features import build_features, history_mean, open_orders
from promise_engine.model import delivered_by, multiplier, to_promise
from promise_engine.warning import build_warning_features, capture, known_outcome

D = pd.Timestamp


def orders(n=240, seed=0):
    rng = np.random.default_rng(seed)
    bought = D("2018-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 60 * 24, n)), unit="h")
    shipped = bought + pd.to_timedelta(rng.integers(6, 96, n), unit="h")
    delivered = shipped + pd.to_timedelta(rng.integers(24, 400, n), unit="h")
    seller, cust = rng.choice(["SP", "PR"], n), rng.choice(["SP", "RJ", "MA"], n)
    df = pd.DataFrame({
        "purchased": bought, "shipped": shipped, "delivered": delivered, "seller_id": rng.choice(list("abcd"), n),
        "seller_state": seller, "customer_state": cust, "category": "toys", "n_items": 1, "n_sellers": 1,
        "price": 50.0, "freight": 10.0, "weight_g": 500.0, "volume_cm3": 900.0, "distance_km": 300.0})
    df["route"], df["day"] = df.seller_state + ">" + df.customer_state, df.purchased.dt.normalize()
    df["olist_date"] = df.day + pd.Timedelta(days=12)
    df["actual_days"], df["olist_days"] = (df.delivered.dt.normalize() - df.day).dt.days, 12
    return df


class NoLookAhead(unittest.TestCase):
    """Changing the future must not change any feature of an earlier order."""

    def check(self, build, day_col):
        cut, before = D("2018-02-01"), orders()
        after = before.copy()
        late = after.delivered >= cut
        after.loc[late, "delivered"] += pd.Timedelta(days=90)
        after.loc[after.shipped >= cut, "shipped"] += pd.Timedelta(days=1)
        a, b = build(before), build(after)
        # Rows on or before the cut-off day, excluding the outcome columns themselves.
        rows = a.index[(a[day_col] <= cut) & (before.loc[a.index, "shipped"] < cut)]
        cols = [c for c in a.columns if c not in ("delivered", "actual_days", "shipped")]
        pd.testing.assert_frame_equal(a.loc[rows, cols], b.loc[rows, cols])

    def test_purchase_features(self):
        self.check(build_features, "day")

    def test_shipping_features(self):
        self.check(lambda d: build_warning_features(build_features(d)), "ship_day")


class History(unittest.TestCase):
    def test_same_day_events_are_excluded(self):
        key, day = pd.Series(["a", "a", "a"]), pd.Series(pd.to_datetime(["2018-01-01", "2018-01-02", "2018-01-03"]))
        mean, count = history_mean(key, day, pd.Series([1.0, 3.0, 100.0]), key, day)
        self.assertTrue(np.isnan(mean[0]))
        self.assertEqual(list(mean[1:]), [1.0, 2.0])
        self.assertEqual(list(count), [0, 1, 2])

    def test_window_drops_old_events(self):
        key, day = pd.Series(["a", "a", "a"]), pd.Series(pd.to_datetime(["2018-01-01", "2018-01-20", "2018-01-25"]))
        mean, _ = history_mean(key, day, pd.Series([9.0, 2.0, 0.0]), key, day, window=10)
        self.assertEqual(mean[2], 2.0)

    def test_open_orders_counts_undelivered(self):
        df = pd.DataFrame({"day": pd.to_datetime(["2018-01-01", "2018-01-02", "2018-01-05"]),
                           "delivered": pd.to_datetime(["2018-01-03", None, None])})
        self.assertEqual(list(open_orders(df, pd.Series(["s"] * 3))), [0, 1, 1])


class Decisions(unittest.TestCase):
    def test_promise_rounds_up_and_is_at_least_a_day(self):
        self.assertEqual(list(to_promise([0.2, 4.0, 4.1])), [1, 4, 5])

    def test_multiplier_reaches_target(self):
        actual, base = np.arange(1, 101), np.full(100, 10.0)
        self.assertAlmostEqual((actual <= base * multiplier(actual, base, 0.9)).mean(), 0.9, delta=0.02)

    def test_only_past_deliveries_are_used(self):
        self.assertTrue((delivered_by(orders(), D("2018-02-01")).delivered < D("2018-02-01")).all())

    def test_open_overdue_order_counts_as_late(self):
        d = build_warning_features(build_features(orders()))
        d.loc[d.index[0], "delivered"] = pd.NaT
        past, late = known_outcome(d, D("2018-03-20"))
        self.assertEqual(late.loc[d.index[0]], 1)
        self.assertTrue((past.due < D("2018-03-20")).all())

    def test_capture(self):
        self.assertEqual(capture([0.9, 0.8, 0.1, 0.0], [1, 0, 1, 0], 0.5), (0.5, 0.5))

    def test_matched_promise_interpolates_and_refuses_to_extrapolate(self):
        curve = pd.DataFrame({"avg_promise_days": [20.0, 10.0], "late_pct": [5.0, 15.0]})
        self.assertEqual(matched_promise(curve, 10.0), 15.0)
        self.assertIsNone(matched_promise(curve, 2.0))

    def test_route_table_needs_enough_orders(self):
        table, overall = route_table(pd.DataFrame({"route": ["x"] * 60 + ["y"] * 3, "actual_days": range(63)}))
        self.assertEqual(list(table.index), ["x"])
        self.assertEqual(len(overall), table.shape[1])


if __name__ == "__main__":
    unittest.main()
