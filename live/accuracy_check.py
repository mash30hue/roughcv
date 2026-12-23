"""Daily public accuracy check of the instant AI models against exact reference pricers.

Each day draws fresh random parameter sets (seeded by the date, so anyone can reproduce a day's check)
inside each model's trained range and compares the AI's implied vols and 95% bands with:
  rough Bergomi           conditional Monte Carlo, hybrid scheme with 1,024 steps (roughcv.audit.mc_smile, 20k paths)
  rough Bergomi + curve   the same Monte Carlo with the 4-bucket forward-variance curve
  rough Heston            the characteristic-function pricer (El Euch-Rosenbaum, Lewis formula)
Writes live/out/accuracy/latest.json and appends live/out/accuracy/history.csv.
"""
import csv
import datetime as dt
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from roughcv.audit import mc_smile  # noqa: E402
from roughcv.calibrate import black_iv  # noqa: E402
from roughcv.rough_heston_cf import rough_heston_prices  # noqa: E402
from roughcv.surrogate import default  # noqa: E402
from roughcv.surrogate_curve import CurveSurrogate, contrasts  # noqa: E402
from roughcv.surrogate_rheston import RoughHestonSurrogate  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "out", "accuracy")
Z = np.linspace(-2.0, 2.0, 9)
N_SETS = int(os.environ.get("ACC_SETS", "40"))


def summary(err, inside, secs):
    e = np.abs(np.asarray(err)) * 100
    return {"n_points": int(len(e)), "median_err_vol_pts": round(float(np.median(e)), 4),
            "p95_err_vol_pts": round(float(np.percentile(e, 95)), 4), "max_err_vol_pts": round(float(e.max()), 4),
            "coverage95_pct": round(100 * float(np.mean(inside)), 1), "seconds": round(secs, 1)}


def check_rbergomi(rng, curve=False):
    sg = default()
    cs = CurveSurrogate(base=sg) if curve else None
    box = sg.box
    err, ins, t0 = [], [], time.time()
    for _ in range(N_SETS):
        H, eta, rho, xi = [rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo)) for lo, hi in box]
        T = math.exp(rng.uniform(math.log(sg.t_range[0] * 1.2), math.log(sg.t_range[1] * 0.9)))
        K = np.exp(Z * math.sqrt(xi * T))
        if curve:
            u = rng.uniform(-0.6, 0.6, 3)
            e = np.exp(np.r_[u, -u.sum()])
            r = e / e.mean()
            fn = lambda t, r=r, T=T, xi=xi: xi * r[min(int(4 * t / T), 3)]
            X = np.column_stack([np.tile([H, eta, rho, xi, T], (len(Z), 1)), Z])
            m, s = cs.predict_rows(X, np.tile(contrasts(r), (len(Z), 1)))
            from roughcv.surrogate import bins
            half = cs.q[95][bins(X, sg.z_bins)] * (s + cs.eps)
            iv, se = mc_smile(H, eta, rho, fn, T, K, n_paths=20000, seed=int(rng.integers(1 << 30)))
        else:
            p = sg.price(H, eta, rho, xi, T, K)
            m, half = p["iv"], 0.5 * (p["iv_high"] - p["iv_low"])
            iv, se = mc_smile(H, eta, rho, xi, T, K, n_paths=20000, seed=int(rng.integers(1 << 30)))
        ok = np.isfinite(iv)
        tol = np.sqrt(half ** 2 + (1.96 * se) ** 2 + 0.001 ** 2)    # band + MC error + scheme allowance (as /v1/audit)
        err += list((m - iv)[ok])
        ins += list((np.abs(m - iv) <= tol)[ok])
    return summary(err, ins, time.time() - t0)


def check_rheston(rng):
    sg = RoughHestonSurrogate()
    box = sg.box
    err, ins, t0 = [], [], time.time()
    tries = 0
    while len(err) < N_SETS * 6 and tries < 4 * N_SETS:
        tries += 1
        H, lam, theta, nu, rho, V0 = [rng.uniform(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo)) for lo, hi in box]
        T = math.exp(rng.uniform(math.log(sg.t_range[0] * 1.2), math.log(sg.t_range[1] * 0.9)))
        w = math.sqrt(max(V0, theta) * T)
        K = np.exp(np.linspace(-1.5, 1.0, 7) * w)
        try:
            p = sg.price(H, lam, theta, nu, rho, V0, T, K)
            c = rough_heston_prices(K, H, lam, theta, nu, rho, V0, T)
        except (ValueError, FloatingPointError):
            continue
        ref = np.array([black_iv(ci if k >= 1 else ci - 1 + k, 1.0, k, T, 1.0, "call" if k >= 1 else "put")
                        for ci, k in zip(c, K)])
        ok = np.isfinite(ref)
        half = 0.5 * (p["iv_high"] - p["iv_low"])
        err += list((p["iv"] - ref)[ok])
        ins += list((np.abs(p["iv"] - ref) <= half)[ok])
    return summary(err, ins, time.time() - t0)


def main():
    day = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    seed = int(day.replace("-", ""))
    res = {"date_utc": day, "seed": seed, "sets_per_model": N_SETS,
           "models": {"rough_bergomi": check_rbergomi(np.random.default_rng(seed)),
                      "rough_bergomi_curve": check_rbergomi(np.random.default_rng(seed + 1), curve=True),
                      "rough_heston": check_rheston(np.random.default_rng(seed + 2))},
           "note": "Fresh random parameters every day inside each model's trained range; reference = exact pricer. "
                   "Coverage = share of points inside the 95% band (plus Monte Carlo error for the MC references)."}
    os.makedirs(OUT, exist_ok=True)
    json.dump(res, open(os.path.join(OUT, "latest.json"), "w"), indent=1)
    hist = os.path.join(OUT, "history.csv")
    new = not os.path.exists(hist)
    with open(hist, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date_utc", "model", "n_points", "median_err_vol_pts", "p95_err_vol_pts", "max_err_vol_pts", "coverage95_pct"])
        for k, v in res["models"].items():
            w.writerow([day, k, v["n_points"], v["median_err_vol_pts"], v["p95_err_vol_pts"], v["max_err_vol_pts"], v["coverage95_pct"]])
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
