"""Rolling backtest. Models are refitted every month and never see later events.

Design choices used the development months only. The test months are not a clean first look:
an earlier, worse version was also run over them, so its overall result was known before the
design was fixed.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from .data import load_orders
from .features import build_features
from .model import base_days, delivered_by, fit, multiplier, to_promise
from .warning import build_warning_features, capture, fit_warning, known_outcome, WARNING_FEATURES

TARGETS = [0.80, 0.85, 0.90, 0.92, 0.94, 0.95, 0.96, 0.97, 0.98, 0.99]
PERIODS = {"development": ("2017-09-01", "2018-01-01"), "test": ("2018-01-01", "2018-09-01")}
CAL_START, CAL_END = 63, 28      # calibrate on orders placed 63 to 28 days ago
ROUTE_HISTORY = 180
MIN_ROUTE_ORDERS = 50
POLICIES = ("route", "scaled", "model")
SHARES = [0.05, 0.10, 0.20]


def days_ago(day, n):
    return day - pd.Timedelta(days=n)


def route_table(hist):
    """Simple alternative: percentiles of recent delivery days on each state-to-state route."""
    grouped = hist.groupby("route").actual_days
    return grouped.quantile(TARGETS).unstack()[grouped.size() >= MIN_ROUTE_ORDERS], hist.actual_days.quantile(TARGETS)


def promise_month(df, month):
    month_end = month + pd.offsets.MonthBegin(1)
    model = fit(delivered_by(df[df.day < days_ago(month, CAL_START)], month))
    block = df[(df.day >= days_ago(month, CAL_START)) & (df.day < month_end)].copy()
    block["base"] = base_days(model, block)
    parts = []
    for week in pd.date_range(month, month_end, freq="7D", inclusive="left"):
        cur = block[(block.day >= week) & (block.day < min(days_ago(week, -7), month_end))].copy()
        if cur.empty:
            continue
        end = days_ago(week, CAL_END)
        cal = delivered_by(block[(block.day >= days_ago(week, CAL_START)) & (block.day < end)], week)
        table, overall = route_table(delivered_by(df[(df.day >= days_ago(week, ROUTE_HISTORY)) & (df.day < end)], week))
        for t in TARGETS:
            cur[f"model_{t}"] = to_promise(cur.base * multiplier(cal.actual_days, cal.base, t))
            # Simple baseline: Olist's own promise times one factor, learned from the same past orders.
            cur[f"scaled_{t}"] = to_promise(cur.olist_days * multiplier(cal.actual_days, cal.olist_days, t))
            cur[f"route_{t}"] = to_promise(cur.route.map(table[t]).astype(float).fillna(overall[t]))
        parts.append(cur)
    out = pd.concat(parts)
    return out[out.delivered.notna()]


def warning_month(shipped, month):
    model = fit_warning(*known_outcome(shipped, month))
    end = month + pd.offsets.MonthBegin(1)
    cur = shipped[(shipped.ship_day >= month) & (shipped.ship_day < end) & shipped.delivered.notna()].copy()
    cur = cur[cur.days_left >= 0]          # already overdue at shipping: no prediction needed
    cur["risk"] = model.predict_proba(cur[WARNING_FEATURES])[:, 1]
    cur["late"] = (cur.delivered.dt.normalize() > cur.due).astype(int)
    return cur


def score(actual, promise):
    late = actual > promise
    return {"avg_promise_days": round(float(promise.mean()), 2), "late_pct": round(100 * float(late.mean()), 2)}


def matched_promise(curve, late_pct):
    """Average promise at a given late rate, read off a policy's curve by interpolation."""
    c = curve.sort_values("late_pct")
    if not c.late_pct.min() <= late_pct <= c.late_pct.max():
        return None
    return round(float(np.interp(late_pct, c.late_pct, c.avg_promise_days)), 2)


def summarise_promise(res):
    rows = [{"policy": "olist", "target": None, **score(res.actual_days, res.olist_days)}]
    rows += [{"policy": p, "target": t, **score(res.actual_days, res[f"{p}_{t}"])}
             for p in POLICIES for t in TARGETS]
    return pd.DataFrame(rows)


def summarise_warning(res):
    out = {"shipments": len(res), "late_pct": round(100 * res.late.mean(), 2)}
    for name, risk in (("days_left_rule", -res.days_left), ("route_speed_rule", -res.slack), ("model", res.risk)):
        out[name] = {"auc": round(roc_auc_score(res.late, risk), 3)}
        for share in SHARES:
            caught, precision = capture(risk, res.late, share)
            out[name][f"top_{int(share * 100)}pct"] = {"caught": round(caught, 3), "precision": round(precision, 3)}
    return out


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(root / "data" / "olist.db"))
    ap.add_argument("--period", choices=PERIODS, default="development")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()

    start, end = map(pd.Timestamp, PERIODS[args.period])
    months = list(pd.date_range(start, end, freq="MS", inclusive="left"))
    df = build_features(load_orders(args.db))
    shipped = build_warning_features(df)
    stops = [m + pd.offsets.MonthBegin(1) for m in months]
    with ProcessPoolExecutor(args.workers) as pool:
        promises = pool.map(promise_month, [df[df.day < s] for s in stops], months)
        warnings = pool.map(warning_month, [shipped[shipped.ship_day < s] for s in stops], months)
        promises, warnings = pd.concat(promises), pd.concat(warnings)

    table = summarise_promise(promises)
    olist = table.iloc[0]
    result = {
        "period": args.period, "from": str(start.date()), "to": str(days_ago(end, 1).date()),
        "orders": len(promises), "median_actual_days": float(promises.actual_days.median()),
        "olist": {"avg_promise_days": olist.avg_promise_days, "late_pct": olist.late_pct},
        "promise_at_olist_late_rate": {
            p: matched_promise(table[table.policy == p], olist.late_pct) for p in POLICIES},
        "curves": {p: table[table.policy == p].drop(columns="policy").to_dict("records") for p in POLICIES},
        "warning": summarise_warning(warnings),
    }
    out = root / "outputs"
    out.mkdir(exist_ok=True)
    (out / f"{args.period}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    promises.drop(columns=["seller_lat", "seller_lng", "customer_lat", "customer_lng"]).to_pickle(out / f"{args.period}_promises.pkl")
    warnings.to_pickle(out / f"{args.period}_warnings.pkl")
    print(table.to_string(index=False))
    print(json.dumps({k: result[k] for k in ("orders", "promise_at_olist_late_rate", "warning")}, indent=1))


if __name__ == "__main__":
    main()
