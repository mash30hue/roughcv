"""Live track record ("learning mode" ledger).

Every daily run appends each market's AI decisions, and scores any decision whose month has finished with the
same variance-swap accounting as the backtest. Only positions and P&L are stored, never prices or quotes.
"""
import json
import math
import urllib.request

import numpy as np

URL = "https://raw.githubusercontent.com/mash30hue/roughcv/live-data/live/out/lab/ledger.json"


def fetch_previous(url=URL):
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            return json.load(r)
    except Exception:
        return {"entries": []}


def score(df, date, positions, horizon=21, cost_vol=0.5):
    """Realised P&L of each model's position opened at `date` (None if the month is not over yet)."""
    idx = df.index.searchsorted(np.datetime64(date))
    if idx >= len(df) or str(df.index[idx].date()) != date or idx + horizon >= len(df):
        return None
    close, K = df["close"].to_numpy(float), float(df["vix"].iloc[idx])
    r = np.diff(np.log(close[idx:idx + horizon + 1]))
    rv = math.sqrt(252.0 / horizon * np.sum(r ** 2)) * 100
    out = {}
    for k, p in positions.items():
        Keff = K - cost_vol * np.sign(p) if p else K
        out[k] = round(float(p * (Keff ** 2 - rv ** 2) / (2 * K)), 2)
    return {"exit": str(df.index[idx + horizon].date()), "pnl": out}


def update(prev, factory, load_df):
    """prev: previous ledger; factory: run_factory results; load_df(sym) -> DataFrame[close, vix]."""
    entries = prev.get("entries", [])
    where = {(e["symbol"], e["date"]): i for i, e in enumerate(entries)}
    for sym, a in factory.get("assets", {}).items():
        t = a.get("today") or {}
        if not t.get("date"):
            continue
        i = where.get((sym, t["date"]))
        if i is None:
            entries.append({"symbol": sym, "date": t["date"], "positions": t["positions"]})
        elif "pnl" not in entries[i]:   # intraday runs refresh the day's decision until the close is in
            entries[i]["positions"] = t["positions"]
    cache = {}
    for e in entries:
        if "pnl" in e:
            continue
        try:
            df = cache.setdefault(e["symbol"], load_df(e["symbol"]))
            s = score(df, e["date"], e["positions"])
        except Exception:
            s = None
        if s:
            e.update(s)
    closed = [e for e in entries if "pnl" in e]
    stats = {}
    for m in (closed[0]["pnl"] if closed else {}):
        p = np.array([e["pnl"][m] for e in closed if m in e["pnl"]])
        stats[m] = {"n": int(len(p)), "total": round(float(p.sum()), 2), "hit_rate": round(float((p > 0).mean()), 2)}
    return {"started": entries[0]["date"] if entries else None, "open": len(entries) - len(closed),
            "closed": len(closed), "live_stats": stats, "entries": entries[-2000:]}
