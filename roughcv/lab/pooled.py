"""Pooled cross-market model: one gradient-boosted model learns from every market at once, with risk-based sizing.

Targets are P&L per vol point of strike, so markets are comparable. A second model predicts the size of the move
(absolute P&L) and positions shrink when it is large. Walk-forward by calendar year: to trade year Y the models see
only periods that ended before 1 Jan Y. Long-only (selling vol or standing aside): buying vol lost money in every
market we tested.
"""
import numpy as np
import pandas as pd

from .factory import FEATURES

EXTRA = ["grp", "prem_rough_rel", "prem_naive_rel", "iv_rel_vix"]
GROUPS = {"Indices": 0, "Commodities": 1, "Stocks": 2}


def prepare(t, group):
    t = t.copy()
    t["grp"] = GROUPS.get(group, 3)
    t["prem_rough_rel"] = t["prem_rough"] / t["iv"]
    t["prem_naive_rel"] = t["prem_naive"] / t["iv"]
    t["iv_rel_vix"] = t["iv"] / t["vix"]
    t["y"] = t["pnl"] / t["iv"]
    return t


def _fit(tr):
    from sklearn.ensemble import HistGradientBoostingRegressor
    kw = dict(max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20, random_state=0)
    X, y = tr[FEATURES + EXTRA], tr["y"].to_numpy()
    return (HistGradientBoostingRegressor(**kw).fit(X, y), HistGradientBoostingRegressor(**kw).fit(X, np.abs(y)),
            float(np.std(y)) or 1.0, float(np.median(np.abs(y))))


def _size(models, X):
    m, r, sc, ref = models
    return np.clip(m.predict(X) / sc * ref / np.maximum(r.predict(X), 1e-3), 0, 1)


def pooled_positions(tables, start_year=2001):
    """tables: dict sym -> (prepared table, prepared table with today's row). Returns (dict sym -> Series of
    out-of-sample positions by entry date, dict sym -> today's position)."""
    T = pd.concat([t.assign(sym=s) for s, (t, _) in tables.items()])
    T.index.name = "entry"
    T = T.reset_index()
    T["exit"] = pd.to_datetime(T["exit"])
    T["pos"] = np.nan
    for Y in range(start_year, T["entry"].max().year + 1):
        cut = pd.Timestamp(f"{Y}-01-01")
        tr = T[T["exit"] < cut]
        te = T[(T["entry"] >= cut) & (T["entry"] < pd.Timestamp(f"{Y + 1}-01-01"))]
        if len(tr) < 120 or not len(te):
            continue
        T.loc[te.index, "pos"] = _size(_fit(tr), te[FEATURES + EXTRA])
    out = {s: g.set_index("entry")["pos"].dropna() for s, g in T.groupby("sym")}
    models = _fit(T.dropna(subset=["y"]))
    today = {s: float(_size(models, tt.iloc[[-1]][FEATURES + EXTRA])[0]) for s, (_, tt) in tables.items()}
    return out, today
