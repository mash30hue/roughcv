"""Delayed-data demo: calibrate rough Bergomi to today's index option smile.

Runs on a schedule in GitHub Actions (see .github/workflows/live.yml) and writes
live/out/<symbol>.json with the fitted parameters, the fitted smile per maturity
and market implied vols computed from mid quotes.  Sources are free and
unofficial: Yahoo Finance via yfinance (delayed) for US-listed index and ETF
options, and Deribit's public API for bitcoin and ether options.  Output is for
demonstration only; raw bid/ask prices are not written out.

Usage: python live/fetch_calibrate.py SPX NDX EFA EEM GLD SLV USO BTC ETH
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


def pick_expiries(expiries, now, targets=TARGET_T):
    """expiries: list of (label, datetime).  Choose the nearest to each target T in [0.1, 2]."""
    cand = [(lab, (d - now).total_seconds() / (365.25 * 86400)) for lab, d in expiries]
    cand = [(lab, T) for lab, T in cand if 0.1 <= T <= 2.0]
    chosen = []
    for t in targets:
        if not cand:
            break
        lab, T = min(cand, key=lambda c: abs(math.log(c[1] / t)))
        if (lab, T) not in chosen and abs(math.log(T / t)) < 0.35:
            chosen.append((lab, T))
    return sorted(chosen, key=lambda c: c[1])


def smile_from_chain(K, cb, ca, pb, pa, T, cl=None, pl=None):
    """Strike arrays with call/put bid/ask (NaN if missing), optional last prices ->
    forward, discount, out-of-the-money quotes, quote type.

    Per strike, the price is the bid/ask mid when the market is two-sided, else the last
    trade (markets closed or illiquid), which gets a wider error (1 vol pt).
    Forward and discount factor from put-call parity on near-the-money strikes:
    C - P = D (F - K), a straight line in K (least squares)."""
    nan = np.full(len(K), np.nan)
    cl = nan if cl is None else cl
    pl = nan if pl is None else pl
    two_c = np.isfinite(cb) & np.isfinite(ca) & (cb > 0) & (ca >= cb) & ((ca - cb) <= 0.5 * (ca + cb))
    two_p = np.isfinite(pb) & np.isfinite(pa) & (pb > 0) & (pa >= pb) & ((pa - pb) <= 0.5 * (pa + pb))
    cm = np.where(two_c, 0.5 * (cb + ca), np.where(cl > 0, cl, np.nan))
    pm = np.where(two_p, 0.5 * (pb + pa), np.where(pl > 0, pl, np.nan))
    ok = np.isfinite(cm) & np.isfinite(pm)
    if ok.sum() < 3:
        raise ValueError("not enough strikes with both call and put prices for put-call parity")
    Kk, y = K[ok], (cm - pm)[ok]
    near = np.argsort(np.abs(y))[: max(3, min(10, len(y)))]
    A = np.column_stack([np.ones(len(near)), -Kk[near]])
    (a, D), *_ = np.linalg.lstsq(A, y[near], rcond=None)
    if not 0.8 < D <= 1.05:
        D = 1.0
        a = np.median(y[near] + Kk[near])
    F = a / D
    quotes, n_mid = [], 0
    for i in range(len(K)):
        put = K[i] < F
        price, two, b, s_ = (pm[i], two_p[i], pb[i], pa[i]) if put else (cm[i], two_c[i], cb[i], ca[i])
        if not np.isfinite(price) or price <= 0:
            continue
        kind = "put" if put else "call"
        iv = black_iv(price, F, K[i], T, D, kind)
        if not np.isfinite(iv):
            continue
        half = 0.01
        if two:
            ivb, iva = black_iv(b, F, K[i], T, D, kind), black_iv(s_, F, K[i], T, D, kind)
            if np.isfinite(ivb) and np.isfinite(iva):
                half = max(0.5 * (iva - ivb), 0.0025)
            n_mid += 1
        quotes.append({"T": T, "K": float(K[i]), "iv": float(iv), "spread": float(half)})
    if len(quotes) > MAX_PER_EXPIRY:
        idx = np.unique(np.linspace(0, len(quotes) - 1, MAX_PER_EXPIRY).round().astype(int))
        quotes = [quotes[j] for j in idx]
    kind = "bid/ask mid" if n_mid >= 0.8 * max(len(quotes), 1) else ("last traded (market closed)" if n_mid <= 0.2 * max(len(quotes), 1) else "mixed mid and last traded")
    return F, D, quotes, kind


YAHOO = {  # symbol -> (Yahoo ticker, display name, group)
    "SPX": ("^SPX", "S&P 500 index options", "World indices"),
    "NDX": ("^NDX", "Nasdaq-100 index options", "World indices"),
    "EFA": ("EFA", "MSCI EAFE ETF options (Europe, Japan, Asia-Pacific)", "World indices"),
    "EEM": ("EEM", "MSCI Emerging Markets ETF options", "World indices"),
    "GLD": ("GLD", "Gold (SPDR Gold Shares ETF options)", "Commodities"),
    "SLV": ("SLV", "Silver (iShares Silver Trust ETF options)", "Commodities"),
    "USO": ("USO", "Crude oil (United States Oil Fund ETF options)", "Commodities"),
}
CRYPTO = {"BTC": "Bitcoin options", "ETH": "Ether options"}


def fetch_yahoo(sym):
    import yfinance as yf
    tk = yf.Ticker(YAHOO[sym][0])
    now = dt.datetime.now(dt.timezone.utc)
    exps = [(e, dt.datetime.strptime(e, "%Y-%m-%d").replace(hour=21, tzinfo=dt.timezone.utc)) for e in tk.options]
    spot = float(tk.history(period="5d")["Close"].iloc[-1])
    out, last_trade = [], None
    for lab, T in pick_expiries(exps, now):
        ch = tk.option_chain(lab)
        try:
            lt = ch.calls["lastTradeDate"].max()
            last_trade = lt if last_trade is None else max(last_trade, lt)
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
            print("skip", lab, e, "| strikes", len(K), flush=True)
        time.sleep(0.5)
    try:
        dtime = last_trade.strftime("%Y-%m-%d %H:%M UTC") if last_trade is not None else None
    except Exception:
        dtime = None
    return {"symbol": sym, "name": YAHOO[sym][1], "group": YAHOO[sym][2],
            "source": "Yahoo Finance via yfinance (delayed, unofficial)" + ("; ETF options are American-style" if not YAHOO[sym][0].startswith("^") else ""),
            "spot": spot, "currency": "USD", "data_time": dtime}, out


def fetch_deribit(cur):
    """Deribit public API: all listed options in one call.  Prices are in coin; the
    underlying of each expiry is its futures price, used as the forward."""
    import requests
    r = requests.get("https://www.deribit.com/api/v2/public/get_book_summary_by_currency",
                     params={"currency": cur, "kind": "option"}, timeout=30, headers={"User-Agent": "roughcv-demo"})
    r.raise_for_status()
    rows = r.json()["result"]
    now = dt.datetime.now(dt.timezone.utc)
    by_exp = {}
    for x in rows:
        try:
            _, e, k, cp = x["instrument_name"].split("-")
        except ValueError:
            continue
        by_exp.setdefault(e, []).append((float(k), cp, x))
    exps = [(e, dt.datetime.strptime(e, "%d%b%y").replace(hour=8, tzinfo=dt.timezone.utc)) for e in by_exp]
    out, spot, stamp = [], None, 0
    # Crypto variance is ~4x equity variance: keeping maturities <= 0.5y lets the exact clock change scale by up to 4,
    # so the model reaches ~80% vols (with 0.75y the scale capped at 2.6 and xi sat on the edge of its range).
    for lab, T in pick_expiries(exps, now, targets=(0.05, 0.1, 0.2, 0.35, 0.5)):
        xs = by_exp[lab]
        F = float(np.median([x["underlying_price"] for _, _, x in xs if x.get("underlying_price")]))
        quotes = []
        for K, cp, x in sorted(xs, key=lambda t: t[0]):
            put = cp == "P"
            if put != (K < F):
                continue  # out-of-the-money side only
            b, a = x.get("bid_price"), x.get("ask_price")
            stamp = max(stamp, x.get("creation_timestamp") or 0)
            if not b or not a or b <= 0 or a < b or (a - b) > 0.5 * (a + b):
                continue
            kind = "put" if put else "call"
            iv = black_iv(0.5 * (a + b) * F, F, K, T, 1.0, kind)
            ivb, iva = black_iv(b * F, F, K, T, 1.0, kind), black_iv(a * F, F, K, T, 1.0, kind)
            if not np.isfinite(iv):
                continue
            half = 0.5 * (iva - ivb) if np.isfinite(ivb) and np.isfinite(iva) else 0.02
            quotes.append({"T": T, "K": K, "iv": float(iv), "spread": float(max(half, 0.0025))})
        if len(quotes) > MAX_PER_EXPIRY:
            idx = np.unique(np.linspace(0, len(quotes) - 1, MAX_PER_EXPIRY).round().astype(int))
            quotes = [quotes[j] for j in idx]
        if len(quotes) >= 5:
            out.append((lab, T, F, 1.0, quotes, "bid/ask mid"))
            spot = spot or F
    t = dt.datetime.fromtimestamp(stamp / 1000, dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC") if stamp else None
    return {"symbol": cur, "name": CRYPTO[cur], "group": "Crypto", "source": "Deribit public API (live, unofficial)",
            "spot": spot, "currency": "USD", "data_time": t}, out


def run(symbol):
    meta, slices = fetch_deribit(symbol) if symbol in CRYPTO else fetch_yahoo(symbol)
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
        X = np.column_stack([np.tile([p["H"], p["eta"], p["rho"], xi, T], (len(zg), 1)), zg])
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
            "note": "Free, unofficial data for demonstration only. Not investment advice."}


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    status = {}
    for sym in sys.argv[1:] or [*YAHOO, *CRYPTO]:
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
