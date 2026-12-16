"""Experiments to improve the AI algos: pooled cross-market training, risk-based sizing, two-sided positions.

Walk-forward by calendar year: to trade year Y, models train only on periods that ENDED before 1 Jan Y.
Usage: python lab/improve.py DATA_DIR
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from run_factory import ASSETS, market  # noqa: E402
from run_varswap import forecasts, load  # noqa: E402

from roughcv.lab.factory import FEATURES, build_table, sharpe  # noqa: E402

GROUPS = {"Indices": 0, "Commodities": 1, "Stocks": 2}


def pooled_table(d):
    mkt = market(d)
    rows = []
    for sym, name, group, price, vol in ASSETS:
        df = load(d, price, vol, "VIX3M" if sym == "SPX" else None)
        rough, naive, Hs, nus = forecasts(df)
        t = build_table(df, rough, naive, Hs, nus, mkt=mkt)
        t["sym"], t["grp"] = sym, GROUPS[group]
        t["prem_rough_rel"] = t["prem_rough"] / t["iv"]
        t["prem_naive_rel"] = t["prem_naive"] / t["iv"]
        t["iv_rel_vix"] = t["iv"] / t["vix"]
        t["y"] = t["pnl"] / t["iv"]          # P&L per vol point of strike: comparable across markets
        rows.append(t)
    T = pd.concat(rows)
    T.index.name = "entry"
    return T.reset_index().sort_values("entry").reset_index(drop=True)


def run(T, start_year=2001):
    from sklearn.ensemble import HistGradientBoostingRegressor
    feats = FEATURES + ["grp", "prem_rough_rel", "prem_naive_rel", "iv_rel_vix"]
    T = T.copy()
    T["exit"] = pd.to_datetime(T["exit"])
    for v in ("long", "two_sided", "risk_sized", "risk_two_sided"):
        T[v] = np.nan
    for Y in range(start_year, T["entry"].max().year + 1):
        cut = pd.Timestamp(f"{Y}-01-01")
        tr, te = T[T["exit"] < cut], T[(T["entry"] >= cut) & (T["entry"] < pd.Timestamp(f"{Y + 1}-01-01"))]
        if len(tr) < 120 or not len(te):
            continue
        X, y = tr[feats], tr["y"].to_numpy()
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20,
                                          random_state=0).fit(X, y)
        # risk model: expected size of the move (absolute P&L), to scale positions down when risk is high
        r = HistGradientBoostingRegressor(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20,
                                          random_state=0).fit(X, np.abs(y))
        p, rk = m.predict(te[feats]), np.maximum(r.predict(te[feats]), 1e-3)
        sc = np.std(y)
        ref = np.median(np.abs(y))
        T.loc[te.index, "long"] = np.clip(p / sc, 0, 1)
        T.loc[te.index, "two_sided"] = np.clip(p / sc, -0.5, 1)
        T.loc[te.index, "risk_sized"] = np.clip(p / sc * ref / rk, 0, 1)
        T.loc[te.index, "risk_two_sided"] = np.clip(p / sc * ref / rk, -0.5, 1)
    return T.dropna(subset=["long"])


def report(T, fac=None):
    out = {}
    for sym in T["sym"].unique():
        t = T[T["sym"] == sym]
        r = {"always short": (sharpe(t["pnl"]), float(t["pnl"].min()))}
        for v in ("long", "two_sided", "risk_sized", "risk_two_sided"):
            pnl = t[v] * t["pnl"]
            r["pooled " + v] = (sharpe(pnl), float(pnl.min()))
        if fac and sym in fac:
            e = pd.Series(fac[sym]["models"]["ensemble"]["curve"]["pnl"], index=pd.to_datetime(fac[sym]["models"]["ensemble"]["curve"]["exit"]))
            e = e[e.index >= t["exit"].min()]
            r["per-market ensemble (current)"] = (sharpe(e), float(e.min()))
        out[sym] = r
    # equal-weight portfolio by month
    pf = {}
    for v in ("always", "long", "two_sided", "risk_sized", "risk_two_sided"):
        pnl = T["pnl"] * (1.0 if v == "always" else T[v])
        s = pnl.groupby([T["exit"].dt.to_period("M"), T["sym"]]).sum().groupby(level=0).mean()
        pf[v] = (sharpe(s), float(s.min()))
    return out, pf


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "lab_data"
    T = run(pooled_table(d))
    fac = None
    if os.path.exists(os.path.join(d, "factory_results.json")):
        fac = json.load(open(os.path.join(d, "factory_results.json"))).get("assets")
    out, pf = report(T, fac)
    for s, r in out.items():
        print(s.ljust(5), "  ".join(f"{k}: {v[0]:.2f}/{v[1]:.0f}" for k, v in r.items()))
    print("PORTFOLIO", "  ".join(f"{k}: {v[0]:.2f}/{v[1]:.0f}" for k, v in pf.items()))
