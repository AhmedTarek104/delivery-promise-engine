"""Uncertainty, stability, regional fairness and review impact for the 2018 test months."""
import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import TARGETS, matched_promise

ROOT = Path(__file__).resolve().parent.parent
MIN_STATE_ORDERS = 300


def curve(actual, promises, weights=None):
    late = actual[:, None] > promises
    return pd.DataFrame({"avg_promise_days": np.average(promises, axis=0, weights=weights),
                         "late_pct": 100 * np.average(late, axis=0, weights=weights)})


def weekly_bootstrap(df, runs=1000, seed=7):
    """95% interval for days saved at Olist's late rate, resampling whole weeks of orders."""
    week = ((df.day - df.day.min()).dt.days // 7).to_numpy()
    cols = [f"model_{t}" for t in TARGETS]
    actual, olist, model = df.actual_days.to_numpy(), df.olist_days.to_numpy(), df[cols].to_numpy()
    weeks = np.unique(week)
    # Weekly sums are enough to rebuild every resampled average.
    n = np.array([(week == w).sum() for w in weeks])
    o_days = np.array([olist[week == w].sum() for w in weeks])
    o_late = np.array([(actual > olist)[week == w].sum() for w in weeks])
    m_days = np.array([model[week == w].sum(0) for w in weeks])
    m_late = np.array([(actual[:, None] > model)[week == w].sum(0) for w in weeks])
    rng, saved = np.random.default_rng(seed), []
    for _ in range(runs):
        i = rng.integers(0, len(weeks), len(weeks))
        total = n[i].sum()
        c = pd.DataFrame({"avg_promise_days": m_days[i].sum(0) / total, "late_pct": 100 * m_late[i].sum(0) / total})
        m = matched_promise(c, 100 * o_late[i].sum() / total)
        if m is not None:
            saved.append(o_days[i].sum() / total - m)
    lo, hi = np.percentile(saved, [2.5, 97.5])
    return round(float(lo), 2), round(float(hi), 2), len(saved)


def matched_plan(df, late_pct):
    """Per-order promises blended between the two targets either side of `late_pct`."""
    cols = [f"model_{t}" for t in TARGETS]
    c = curve(df.actual_days.to_numpy(), df[cols].to_numpy())
    return cols[int((c.late_pct - late_pct).abs().idxmin())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "olist.db"))
    args = ap.parse_args()
    df = pd.read_pickle(ROOT / "outputs" / "test_promises.pkl")
    olist_late = 100 * (df.actual_days > df.olist_days).mean()
    cols = [f"model_{t}" for t in TARGETS]
    c = curve(df.actual_days.to_numpy(), df[cols].to_numpy())
    matched = matched_promise(c, olist_late)
    lo, hi, runs = weekly_bootstrap(df)
    closest = matched_plan(df, olist_late)

    late = pd.DataFrame({"state": df.customer_state.astype(str), "month": df.day.dt.strftime("%Y-%m"),
                         "olist_late": df.actual_days > df.olist_days, "olist_days": df.olist_days,
                         "model_late": df.actual_days > df[closest], "model_days": df[closest]})

    def table(key):
        g = late.groupby(key)
        t = g.mean(numeric_only=True)
        t[["olist_late", "model_late"]] *= 100
        return t.assign(orders=g.size()).round(2).reset_index()

    states = table("state")
    states = states[states.orders >= MIN_STATE_ORDERS].sort_values("orders", ascending=False)
    with sqlite3.connect(f"file:{args.db}?mode=ro", uri=True) as con:
        reviews = pd.read_sql_query("SELECT order_id, AVG(review_score) AS stars FROM order_reviews GROUP BY order_id", con)
    r = df.merge(reviews, on="order_id")
    gap = r.actual_days - r.olist_days
    bins = [-np.inf, -15, -8, -4, -1, 0, 3, 7, 14, np.inf]
    labels = ["15+ early", "8 to 14 early", "4 to 7 early", "1 to 3 early", "on the day",
              "1 to 3 late", "4 to 7 late", "8 to 14 late", "15+ late"]
    stars = r.groupby(pd.cut(gap, bins, labels=labels), observed=True).stars.agg(["mean", "size"]).round(2)

    result = {
        "orders": len(df), "olist_avg_promise": round(float(df.olist_days.mean()), 2), "late_pct": round(olist_late, 2),
        "model_avg_promise_same_late_rate": matched,
        "days_saved": round(float(df.olist_days.mean()) - matched, 2), "days_saved_95ci": [lo, hi],
        "bootstrap_runs_used": runs, "closest_target": closest,
        "months": table("month").to_dict("records"), "states": states.to_dict("records"),
        "stars_by_delay": [{"delay": k, "stars": v["mean"], "orders": int(v["size"])} for k, v in stars.iterrows()],
    }
    (ROOT / "outputs" / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in result.items() if not isinstance(v, list) or k == "days_saved_95ci"})
    print(table("month").to_string(index=False)); print(states.to_string(index=False)); print(stars)


if __name__ == "__main__":
    main()
