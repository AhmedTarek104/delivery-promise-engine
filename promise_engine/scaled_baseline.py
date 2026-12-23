"""Could a simple weekly correction of Olist's own dates match the model?

Each week, every Olist promise is multiplied by one factor (or moved by one number of days)
learned only from orders already delivered. Several learning windows are tried, so the
baseline does not lose because of one unlucky setting.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import PERIODS, TARGETS, days_ago, matched_promise
from .data import load_orders
from .model import delivered_by, multiplier, to_promise

ROOT = Path(__file__).resolve().parent.parent
WINDOWS = [(63, 28), (35, 14), (120, 28), (180, 28)]   # orders placed this many days ago


def adjusted(promised, past, target, kind):
    if kind == "factor":
        return to_promise(promised * multiplier(past.actual_days, past.olist_days, target))
    return to_promise(promised + np.quantile(past.actual_days - past.olist_days, target))


def matched_days(df, period, window, kind):
    """Average promise at Olist's own late rate."""
    start, end = map(pd.Timestamp, PERIODS[period])
    parts = []
    for month in pd.date_range(start, end, freq="MS", inclusive="left"):
        month_end = month + pd.offsets.MonthBegin(1)
        for week in pd.date_range(month, month_end, freq="7D", inclusive="left"):
            now = df[(df.day >= week) & (df.day < min(days_ago(week, -7), month_end)) & df.delivered.notna()]
            past = delivered_by(df[(df.day >= days_ago(week, window[0])) & (df.day < days_ago(week, window[1]))], week)
            parts.append(pd.DataFrame({"actual": now.actual_days, "olist": now.olist_days,
                                       **{t: adjusted(now.olist_days, past, t, kind) for t in TARGETS}}))
    res = pd.concat(parts)
    curve = pd.DataFrame({"avg_promise_days": [res[t].mean() for t in TARGETS],
                          "late_pct": [100 * (res.actual > res[t]).mean() for t in TARGETS]})
    return matched_promise(curve, 100 * (res.actual > res.olist).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(ROOT / "data" / "olist.db"))
    df = load_orders(ap.parse_args().db)
    rows = [{"adjustment": kind, "orders_placed_days_ago": list(window),
             **{period: matched_days(df, period, window, kind) for period in PERIODS}}
            for kind in ("factor", "days added") for window in WINDOWS]
    (ROOT / "outputs" / "scaled_baseline.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
