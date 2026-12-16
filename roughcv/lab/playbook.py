"""Published volatility strategies, as fixed rules (nothing is fitted, so nothing can be overfitted).

Each rule maps the features known at a trade's entry to a short-variance position in [0, 1]. Thresholds that need a
level use only past rows (expanding quantiles). Learning mode then weights them by their realised P&L.

Sources (rules are our simplified readings, not the papers' exact strategies):
- Carr and Wu (2009), Variance risk premiums: selling variance earns a premium on average.
- Bollerslev, Tauchen and Zhou (2009): implied minus expected variance predicts returns -> sell when the premium is positive.
- Moreira and Muir (2017), Volatility-managed portfolios: scale exposure by the inverse of forecast variance.
- Park (2015), vol-of-vol (VVIX) predicts tail risk -> stand aside when VVIX is in its top fifth.
- Cboe SKEW / tail-risk literature -> stand aside when SKEW is in its top fifth.
- Moskowitz, Ooi and Pedersen (2012), time-series momentum -> sell vol only when the underlying's 12-month trend is up.
- Bank QIS drawdown control -> pause after a losing quarter of short-vol P&L.
- Koijen, Moskowitz, Pedersen and Vrugt (2018), Carry -> sell vol in the markets with the richest premium (cross-section).
"""
import numpy as np
import pandas as pd

NAMES = {
    "vrp timing": "Paper: VRP timing (Bollerslev-Tauchen-Zhou)",
    "vol managed": "Paper: vol-managed (Moreira-Muir)",
    "vvix guard": "Paper: vol-of-vol guard (VVIX)",
    "skew guard": "Paper: tail-risk guard (SKEW)",
    "trend": "Paper: trend filter (time-series momentum)",
    "drawdown control": "Bank QIS: drawdown control",
    "carry rank": "Paper: cross-market carry (Koijen et al.)",
}


def _past_q(s, q, min_n=36):
    return s.expanding(min_n).quantile(q).shift(1)


def rules(table):
    """dict rule -> Series of positions indexed like `table` (the last row may be today's, with no P&L yet)."""
    t = table
    out = {"vrp timing": (t["prem_rough"] > 0).astype(float)}
    v = t["rough_fc"] ** 2
    out["vol managed"] = (v.expanding(36).median().shift(1) / v).clip(0, 1).fillna(1.0)
    vv = t["vvix"]
    out["vvix guard"] = pd.Series(np.where(vv > _past_q(vv, 0.8), 0.0, 1.0), index=t.index)
    sk = t["skew"] if "skew" in t else pd.Series(np.nan, index=t.index)
    out["skew guard"] = pd.Series(np.where(sk > _past_q(sk, 0.8), 0.0, 1.0), index=t.index)
    out["trend"] = (t["ret_12m"].fillna(0) > 0).astype(float)
    last3 = t["pnl"].shift(1).rolling(3, min_periods=1).sum()   # trades are back to back: the previous one closed at entry
    out["drawdown control"] = (last3.fillna(0) >= 0).astype(float)
    return out


def carry_rank(tables, top=0.5):
    """tables: dict sym -> table. Sell vol in the top `top` share of markets by relative premium at each entry."""
    rel = pd.DataFrame({s: t["prem_rough"] / t["iv"] for s, t in tables.items()}).sort_index().ffill(limit=30)
    rank = rel.rank(axis=1, pct=True)
    return {s: (rank[s].reindex(t.index) > 1 - top).astype(float) for s, t in tables.items()}
