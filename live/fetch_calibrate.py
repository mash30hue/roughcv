"""Delayed-data demo: calibrate rough Bergomi to today's index option smile.

Runs on a schedule in GitHub Actions (see .github/workflows/live.yml) and writes
live/out/<symbol>.json with the fitted parameters, the fitted smile per maturity
and market implied vols computed from mid quotes.  Sources are free, delayed and
unofficial (Yahoo Finance via yfinance for SPX; the NSE website option chain
for NIFTY and BANKNIFTY), so the output is for demonstration only.  Raw bid/ask
prices are not written out.

Usage: python live/fetch_calibrate.py SPX NIFTY BANKNIFTY
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sys
import time
import traceback

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.calibrate import black_iv, calibrate  # noqa: E402
from roughcv.surrogate import default  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "out")
TARGET_T = (0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5)   # maturities to pick (years), nearest available
MAX_PER_EXPIRY = 30
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"


def pick_expiries(expiries, now):
    """expiries: list of (label, datetime).  Choose the nearest to each target T in [0.1, 2]."""
    cand = [(lab, (d - now).total_seconds() / (365.25 * 86400)) for lab, d in expiries]
    cand = [(lab, T) for lab, T in cand if 0.1 <= T <= 2.0]
    chosen = []
    for t in TARGET_T:
        if not cand:
            break
        lab, T = min(cand, key=lambda c: abs(math.log(c[1] / t)))
        if (lab, T) not in chosen and abs(math.log(T / t)) < 0.35:
            chosen.append((lab, T))
    return sorted(chosen, key=lambda c: c[1])


def smile_from_chain(K, cb, ca, pb, pa, T, cl=None, pl=None):
    """Strike arrays with call/put bid/ask (NaN if missing) -> forward, discount, OTM quotes.

    Forward and discount factor from put-call parity on near-the-money strikes:
    C - P = D (F - K), a straight line in K (least squares on mids)."""
    live = (np.isfinite(cb) & (cb > 0) & np.isfinite(ca) & (ca >= cb)).sum() >= 5
    if not live and cl is not None:
        # market closed (no bids): use last traded prices, marked by a wide spread
        cb, ca, pb, pa = cl, cl, pl, pl
    cm, pm = 0.5 * (cb + ca), 0.5 * (pb + pa)
    ok = np.isfinite(cm) & np.isfinite(pm) & (cm > 0) & (pm > 0)
    if ok.sum() < 3:
        raise ValueError("not enough strikes with both call and put prices for put-call parity")
    Kk, y = K[ok], (cm - pm)[ok]
    # use the strikes where |C - P| is smallest (closest to the money)
    near = np.argsort(np.abs(y))[: max(3, min(10, len(y)))]
    A = np.column_stack([np.ones(len(near)), -Kk[near]])
    (a, D), *_ = np.linalg.lstsq(A, y[near], rcond=None)
    if not 0.8 < D <= 1.05:
        D = 1.0
        a = np.median(y[near] + Kk[near])
    F = a / D
    quotes = []
    for i in range(len(K)):
        put = K[i] < F
        b, s = (pb[i], pa[i]) if put else (cb[i], ca[i])
        if not (np.isfinite(b) and np.isfinite(s)) or b <= 0 or s < b or (s - b) > 0.5 * (s + b):
            continue
        mid = 0.5 * (b + s)
        iv = black_iv(mid, F, K[i], T, D, "put" if put else "call")
        if not np.isfinite(iv):
            continue
        ivb = black_iv(b, F, K[i], T, D, "put" if put else "call")
        iva = black_iv(s, F, K[i], T, D, "put" if put else "call")
        half = 0.5 * (iva - ivb) if np.isfinite(ivb) and np.isfinite(iva) else 0.01
        if not live:
            half = 0.01
        quotes.append({"T": T, "K": float(K[i]), "iv": float(iv), "spread": float(max(half, 0.0025))})
    # thin to at most MAX_PER_EXPIRY strikes, evenly in log-moneyness
    if len(quotes) > MAX_PER_EXPIRY:
        idx = np.unique(np.linspace(0, len(quotes) - 1, MAX_PER_EXPIRY).round().astype(int))
        quotes = [quotes[j] for j in idx]
    return F, D, quotes, ("bid/ask mid" if live else "last traded (market closed)")


def fetch_spx():
    import yfinance as yf
    tk = yf.Ticker("^SPX")
    now = dt.datetime.now(dt.timezone.utc)
    exps = [(e, dt.datetime.strptime(e, "%Y-%m-%d").replace(hour=21, tzinfo=dt.timezone.utc)) for e in tk.options]
    spot = float(tk.history(period="5d")["Close"].iloc[-1])
    out, last_trade = [], None
    for lab, T in pick_expiries(exps, now):
        ch = tk.option_chain(lab)
        try:
            last_trade = max(last_trade or ch.calls["lastTradeDate"].max(), ch.calls["lastTradeDate"].max())
        except Exception:
            pass
        c = ch.calls.set_index("strike")[["bid", "ask", "lastPrice"]]
        p = ch.puts.set_index("strike")[["bid", "ask", "lastPrice"]]
        j = c.add_suffix("_c").join(p.add_suffix("_p"), how="inner").sort_index()
        j = j[(j.index > 0.5 * spot) & (j.index < 1.5 * spot)]
        K = j.index.to_numpy(float)
        cols = [j[col].to_numpy(float) for col in ("bid_c", "ask_c", "bid_p", "ask_p", "lastPrice_c", "lastPrice_p")]
        try:
            out.append((lab, T, *smile_from_chain(K, *cols[:4], T, cols[4], cols[5])))
        except ValueError as e:
            print("skip", lab, e, "| strikes", len(K), "call bid>0", int((cols[0] > 0).sum()), "put bid>0", int((cols[2] > 0).sum()),
                  "call last>0", int((cols[4] > 0).sum()), "put last>0", int((cols[5] > 0).sum()), "calls", len(c), "puts", len(p))
        time.sleep(0.5)
    return {"symbol": "SPX", "name": "S&P 500 index options", "source": "Yahoo Finance via yfinance (delayed, unofficial)",
            "spot": spot, "currency": "USD",
            "data_time": last_trade.strftime("%Y-%m-%d %H:%M UTC") if last_trade is not None else None}, out


def fetch_nse(symbol):
    """NSE moved its site to nseindia.in (2026): contract info lists expiries, option-chain-v3 gives one expiry."""
    import requests
    base = "https://www.nseindia.in"
    s = requests.Session()
    s.headers.update({"User-Agent": UA, "Accept": "*/*", "Accept-Language": "en-GB,en-US;q=0.9,en;q=0.8",
                      "X-Requested-With": "XMLHttpRequest", "Referer": base + "/option-chain"})
    s.get(base + "/option-chain", timeout=20)

    def get(path, **params):
        r = s.get(base + "/api" + path, params=params, timeout=20)
        try:
            return r.json()
        except ValueError:
            raise RuntimeError(f"NSE returned non-JSON (HTTP {r.status_code}) for {path}: likely blocked")
    info = get("/option-chain-contract-info", symbol=symbol)
    ist = dt.timezone(dt.timedelta(hours=5, minutes=30))
    now = dt.datetime.now(dt.timezone.utc)
    exps = [(e, dt.datetime.strptime(e, "%d-%b-%Y").replace(hour=15, minute=30, tzinfo=ist)) for e in info["expiryDates"]]
    out, spot, stamp = [], None, None

    def num(d, *names):
        for n in names:
            v = d.get(n)
            if v not in (None, "", "-"):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
        return np.nan
    for lab, T in pick_expiries(exps, now):
        js = get("/option-chain-v3", type="Indices", symbol=symbol, expiry=lab)
        rec = js.get("records", js)
        spot = spot or num(rec, "underlyingValue")
        stamp = stamp or rec.get("timestamp") or js.get("timestamp")
        rows = rec.get("data") or js.get("filtered", {}).get("data") or []
        rows = [x for x in rows if "CE" in x and "PE" in x]
        rows.sort(key=lambda x: float(x["strikePrice"]))
        if not rows:
            continue
        spot = spot if np.isfinite(spot or np.nan) else num(rows[0]["CE"], "underlyingValue")
        K = np.array([float(x["strikePrice"]) for x in rows])
        g = lambda side, *f: np.array([num(x[side], *f) for x in rows])
        keep = (K > 0.6 * spot) & (K < 1.4 * spot)
        arr = [a[keep] for a in (K, g("CE", "buyPrice1", "bidprice", "bidPrice"), g("CE", "sellPrice1", "askPrice", "askprice"),
                                 g("PE", "buyPrice1", "bidprice", "bidPrice"), g("PE", "sellPrice1", "askPrice", "askprice"),
                                 g("CE", "lastPrice"), g("PE", "lastPrice"))]
        try:
            out.append((lab, T, *smile_from_chain(*arr[:5], T, arr[5], arr[6])))
        except ValueError as e:
            print("skip", lab, e)
        time.sleep(0.7)
    if spot is None or not np.isfinite(spot):
        raise RuntimeError("no underlying value in NSE response")
    names = {"NIFTY": "NIFTY 50 index options", "BANKNIFTY": "NIFTY Bank index options"}
    return {"symbol": symbol, "name": names.get(symbol, symbol), "source": "NSE website option chain (delayed, unofficial)",
            "spot": spot, "currency": "INR", "data_time": (stamp + " IST") if stamp else None}, out


def run(symbol):
    meta, slices = fetch_spx() if symbol == "SPX" else fetch_nse(symbol)
    quotes, forwards = [], {}
    for lab, T, F, D, q, qtype in slices:
        quotes += q
        forwards[T] = F
    if len({q["T"] for q in quotes}) < 2:
        raise ValueError("fewer than two usable maturities")
    S0 = meta["spot"]
    fit = calibrate(quotes, S0=S0, forwards=forwards, xi_mode="per_maturity")
    sg = default()
    p = fit["params"]
    mats = []
    for lab, T, F, D, q, qtype in slices:
        key = f"{T:g}"
        if key not in p["xi"]:
            continue
        xi = p["xi"][key]
        zg = np.linspace(sg.z_range[0] * 0.9, sg.z_range[1] * 0.9, 41)
        X = np.column_stack([np.tile([p["H"], min(max(p["eta"], 0.5), 3.0), p["rho"], xi, T], (len(zg), 1)), zg])
        m, s = sg.predict_rows(X)
        hw = sg.half_width(X, s, 95)
        used = [x for x in fit["quotes"] if x["T"] == T and "model_iv" in x]
        mats.append({"expiry": lab, "T": T, "forward": F,
                     "model": {"moneyness": (np.exp(zg * math.sqrt(xi * T))).round(5).tolist(),
                               "iv": m.round(5).tolist(), "band95": hw.round(5).tolist()},
                     "market": {"moneyness": [round(x["K"] / F, 5) for x in used],
                                "iv": [round(x["market_iv"], 5) for x in used]},
                     "rmse_vol_pts": float(np.sqrt(np.mean([x["residual_vol_pts"] ** 2 for x in used]))) if used else None})
    return {**meta, "as_of_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
            "params": p, "stderr": fit["stderr"], "H_interval95": fit["H_interval95"],
            "rmse_vol_pts": fit["rmse_vol_pts"], "n_quotes_used": fit["n_quotes_used"], "warnings": fit["warnings"],
            "fit_ms": round(fit["fit_ms"]), "maturities": mats,
            "quote_type": sorted({sl[5] for sl in slices})[0] if slices else None,
            "note": "Delayed, unofficial data for demonstration only. Not investment advice."}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    status = {}
    for sym in sys.argv[1:] or ["SPX", "NIFTY", "BANKNIFTY"]:
        try:
            res = run(sym)
            with open(os.path.join(OUT, f"{sym.lower()}.json"), "w") as f:
                json.dump(res, f, separators=(",", ":"))
            status[sym] = f"ok ({res['n_quotes_used']} quotes, {len(res['maturities'])} maturities)"
        except Exception as e:  # keep the previous file; report the failure
            traceback.print_exc()
            status[sym] = f"failed: {type(e).__name__}: {e}"[:300]
        print(sym, status[sym], flush=True)
    with open(os.path.join(OUT, "status.json"), "w") as f:
        json.dump({"as_of_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "status": status}, f)
