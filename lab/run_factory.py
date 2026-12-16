"""Run the AI strategy factory on every asset with an implied-vol index (walk-forward) and save the results.

Usage: python lab/run_factory.py DATA_DIR   (Yahoo CSVs named by ticker without ^, e.g. GSPC.csv, VIX.csv)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from run_varswap import forecasts, load, rd  # noqa: E402

from roughcv.lab import playbook  # noqa: E402
from roughcv.lab.pooled import pooled_positions, prepare  # noqa: E402
from roughcv.lab.factory import EXPERTS, build_table, deflated_sharpe, latest_decision, sharpe, walk_forward  # noqa: E402

# symbol, name, group, price file, implied-vol index file (all Cboe vol indices via Yahoo)
ASSETS = [("SPX", "S&P 500", "Indices", "GSPC", "VIX"), ("NDX", "Nasdaq 100", "Indices", "NDX", "VXN"),
          ("DJI", "Dow Jones", "Indices", "DJI", "VXD"), ("GLD", "Gold", "Commodities", "GLD", "GVZ"),
          ("USO", "Crude oil", "Commodities", "USO", "OVX"), ("AAPL", "Apple", "Stocks", "AAPL", "VXAPL"),
          ("AMZN", "Amazon", "Stocks", "AMZN", "VXAZN"), ("GOOG", "Alphabet", "Stocks", "GOOG", "VXGOG")]
TICKERS = {"GSPC": "^GSPC", "VIX": "^VIX", "VIX3M": "^VIX3M", "VIX9D": "^VIX9D", "VVIX": "^VVIX", "NDX": "^NDX",
           "VXN": "^VXN", "DJI": "^DJI", "VXD": "^VXD", "GLD": "GLD", "GVZ": "^GVZ", "USO": "USO", "OVX": "^OVX",
           "AAPL": "AAPL", "VXAPL": "^VXAPL", "AMZN": "AMZN", "VXAZN": "^VXAZN", "GOOG": "GOOG", "VXGOG": "^VXGOG", "SKEW": "^SKEW"}


def market(d):
    m = pd.DataFrame({"vix": rd(d, "VIX")["Close"]})
    for c, f in (("vix3m", "VIX3M"), ("vix9d", "VIX9D"), ("vvix", "VVIX"), ("skew", "SKEW")):
        try:
            m[c] = rd(d, f)["Close"]
        except FileNotFoundError:
            m[c] = np.nan
    return m


def prep_asset(d, sym, price, vol, mkt):
    df = load(d, price, vol, "VIX3M" if sym == "SPX" else None)
    rough, naive, Hs, nus = forecasts(df)
    return (build_table(df, rough, naive, Hs, nus, mkt=mkt),
            build_table(df, rough, naive, Hs, nus, include_today=True, mkt=mkt))


def run_asset(table, table_today, pooled=None, pooled_today=None, carry=None):
    extra = {k: v for k, v in playbook.rules(table_today).items()}       # published strategies, fixed rules
    if carry is not None:
        extra["carry rank"] = carry
    if pooled is not None:
        extra["pooled"] = pooled
    res, tri = walk_forward(table, extra=extra)
    oos = [t["pnl"].mean() / t["pnl"].std(ddof=1) for t in res.values() if t["pnl"].std(ddof=1) > 0]
    n_models, sr_var = len(res), float(np.var(oos))
    out = {"n_decisions": len(table), "test_period": [str(res["gbm"]["entry"].iloc[0].date()), str(res["gbm"]["exit"].iloc[-1])[:10]],
           "rules_tried_per_search": tri["n_trials"], "models": {}}
    for k, t in res.items():
        p = t["pnl"].to_numpy()
        eq = np.cumsum(p)
        out["models"][k] = {"sharpe": round(sharpe(p), 2), "mean_pnl": round(float(p.mean()), 2),
                            "worst": round(float(p.min()), 1), "max_drawdown": round(float(np.max(np.maximum.accumulate(eq) - eq)), 1),
                            "avg_position": round(float(t["position"].mean()), 2),
                            "deflated_sharpe_prob": round(deflated_sharpe(p, n_models, sr_var), 3),
                            "curve": {"exit": [str(x)[:10] for x in t["exit"]], "equity": np.round(eq, 2).tolist(),
                                      "pos": np.round(t["position"].to_numpy(), 2).tolist(), "pnl": np.round(p, 2).tolist()}}
    ph = {k: res[k]["pnl"].to_numpy() for k in EXPERTS if k in res}
    ph["flat"] = np.zeros(len(res["gbm"]))
    today = {k: float(v.iloc[-1]) for k, v in extra.items() if k != "pooled" and len(v)}
    if pooled_today is not None:
        today["pooled"] = pooled_today
    out["today"] = latest_decision(table_today, pnl_hist=ph, extra_today=today)
    return out


def portfolio(assets, models=None):
    """Equal-weight portfolio across assets, by calendar month of exit (only assets trading that month)."""
    out = {}
    models = models or [m for m in next(iter(assets.values()))["models"] if all(m in a["models"] for a in assets.values())]
    for m in models:
        frames = [pd.Series(a["models"][m]["curve"]["pnl"], index=pd.to_datetime(a["models"][m]["curve"]["exit"]).to_period("M"))
                  .groupby(level=0).sum() for a in assets.values()]
        s = pd.concat(frames, axis=1).sort_index().mean(axis=1)
        p = s.to_numpy()
        eq = np.cumsum(p)
        out[m] = {"sharpe": round(sharpe(p), 2), "worst": round(float(p.min()), 1),
                  "max_drawdown": round(float(np.max(np.maximum.accumulate(eq) - eq)), 1),
                  "curve": {"exit": [str(x) + "-28" for x in s.index], "equity": np.round(eq, 2).tolist()}}
    return out


def main(d):
    mkt = market(d)
    assets, tabs, groups = {}, {}, {}
    for sym, name, group, price, vol in ASSETS:
        if not (os.path.exists(f"{d}/{price}.csv") and os.path.exists(f"{d}/{vol}.csv")):
            continue
        try:
            tabs[sym] = prep_asset(d, sym, price, vol, mkt)
            groups[sym] = group
        except Exception as e:
            print(sym, "failed:", type(e).__name__, e)
    try:   # one model trained on all markets at once, with risk-based sizing
        pooled, pooled_today = pooled_positions({s: (prepare(t, groups[s]), prepare(tt, groups[s])) for s, (t, tt) in tabs.items()})
    except Exception as e:
        print("pooled failed:", type(e).__name__, e)
        pooled, pooled_today = {}, {}
    carry = playbook.carry_rank({s: tt for s, (_, tt) in tabs.items()})
    for sym, name, group, price, vol in ASSETS:
        if sym not in tabs:
            continue
        try:
            a = run_asset(*tabs[sym], pooled.get(sym), pooled_today.get(sym), carry.get(sym))
        except Exception as e:  # one asset must not stop the rest
            print(sym, "failed:", type(e).__name__, e)
            continue
        a.update(name=name, group=group, implied_index="^" + vol)
        assets[sym] = a
        m = a["models"]
        print(f"{sym:5s} {a['test_period']}  " + "  ".join(f"{k} {m[k]['sharpe']:.2f}/{m[k]['worst']:.0f}" for k in m))
    out = dict(assets["SPX"]) if "SPX" in assets else {}
    out["assets"] = assets
    out["portfolio"] = portfolio(assets)
    print("portfolio", {k: (v["sharpe"], v["worst"]) for k, v in out["portfolio"].items()})
    json.dump(out, open(os.path.join(d, "factory_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lab_data")
