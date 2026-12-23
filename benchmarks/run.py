"""Reproducible roughcv benchmarks.

    python benchmarks/run.py            # all sections (~10-20 min on a laptop)
    python benchmarks/run.py heston     # one section

Writes benchmarks/results.json and benchmarks/cases.csv.  Every case comes from a
pre-registered scrambled Sobol suite with fixed seeds (SUITE_SEED below); nothing is
dropped or re-run.  References are independent of roughcv where one exists:

  * Heston European options: QuantLib AnalyticHestonEngine (semi-closed form).
  * Bermudan puts under Black-Scholes: QuantLib finite differences with the same
    exercise dates (FdBlackScholesVanillaEngine).
  * Rough Bergomi: no closed form, so an independent plain Monte Carlo run with
    10x more paths of the same discretised model.
  * AI model: fresh 200,000-path Monte Carlo smiles (not used in training).

Metrics:
  * variance ratio = plain variance / roughcv variance on the same test paths;
  * work-normalised speed-up = time for plain MC to reach roughcv's standard error,
    divided by roughcv's total time (simulation + features + fitting);
  * z = (roughcv price - reference) / combined standard error, which should look
    standard normal if roughcv is unbiased (|z| > 3 would flag a problem).
"""
from __future__ import annotations

import csv
import datetime as dt
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np
from scipy.stats import qmc

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import roughcv  # noqa: E402
from roughcv import Heston, RoughBergomi, price, price_american, price_heston  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SUITE_SEED = 20261212


def sobol(n, bounds, seed):
    u = qmc.Sobol(len(bounds), scramble=True, seed=seed).random(n)
    return [[lo + x * (hi - lo) for x, (lo, hi) in zip(row, bounds)] for row in u]


def timed(f, *a, **k):
    t = time.perf_counter()
    out = f(*a, **k)
    return out, time.perf_counter() - t


def plain_time_per_path(model, payoff, n=20_000, seed=999):
    rng = np.random.default_rng(seed)
    _, t = timed(lambda: payoff(model.simulate(n, rng)))
    return t / n


# ---------------------------------------------------------------- Heston vs QuantLib
def heston_ql(kappa, theta, sigma, rho, v0, T, K, kind):
    import QuantLib as ql
    today = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    days = int(round(T * 365))
    dc = ql.Actual365Fixed()
    flat = lambda r: ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc))
    proc = ql.HestonProcess(flat(0.0), flat(0.0), ql.QuoteHandle(ql.SimpleQuote(1.0)), v0, kappa, theta, sigma, rho)
    eng = ql.AnalyticHestonEngine(ql.HestonModel(proc), 1e-12, 100_000)
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Call if kind == "call" else ql.Option.Put, K),
                           ql.EuropeanExercise(today + days))
    opt.setPricingEngine(eng)
    return opt.NPV(), days / 365.0


def bench_heston(n=12):
    rows = []
    pts = sobol(n, [(0.5, 3.0), (0.02, 0.09), (0.2, 0.8), (-0.9, -0.2), (0.02, 0.09), (0.25, 2.0)], SUITE_SEED + 1)
    for i, (kappa, theta, sigma, rho, v0, T) in enumerate(pts):
        for j, (kind, mny) in enumerate([("put", -1.5), ("call", 0.0), ("call", 1.5)]):
            K = round(math.exp(mny * math.sqrt(theta * T)), 4)
            ref, T_ql = heston_ql(kappa, theta, sigma, rho, v0, T, K, kind)
            m = Heston(kappa=kappa, theta=theta, sigma=sigma, rho=rho, v0=v0, S0=1.0, T=T_ql, n_steps=200)
            pay = (lambda s, K=K: np.maximum(s["S"][:, -1] - K, 0.0)) if kind == "call" else (lambda s, K=K: np.maximum(K - s["S"][:, -1], 0.0))
            r, t_cv = timed(price_heston, m, pay, n_fit=20_000, n_test=20_000, seed=100 * i + j)
            tau = plain_time_per_path(m, pay)
            rows.append(_row("heston", i, j, dict(kappa=kappa, theta=theta, sigma=sigma, rho=rho, v0=v0, T=T_ql, K=K, kind=kind),
                             r.price, r.stderr, r.plain_stderr, 20_000, t_cv, tau, ref, 0.0, "QuantLib analytic",
                             method=("IS+" if r.tilt else "") + "spectral CV"))
            print("heston", i, j, rows[-1]["variance_ratio"], rows[-1]["z"], flush=True)
    return rows


# ---------------------------------------------------------------- Bermudan put vs QuantLib FD
class _BS:
    def __init__(self, S0, sigma, r, T, n_steps):
        self.S0, self.sigma, self.r, self.T, self.n_steps = S0, sigma, r, T, n_steps

    def simulate(self, n, rng):
        dt_ = self.T / self.n_steps
        t = np.linspace(0.0, self.T, self.n_steps + 1)
        dW = rng.standard_normal((n, self.n_steps)) * np.sqrt(dt_)
        logS = np.concatenate([np.zeros((n, 1)), np.cumsum((self.r - 0.5 * self.sigma ** 2) * dt_ + self.sigma * dW, 1)], 1)
        return {"t": t, "dt": dt_, "S": self.S0 * np.exp(logS), "V": np.full((n, self.n_steps + 1), self.sigma ** 2)}


def bermudan_ql(sigma, r, T, K, n_ex):
    import QuantLib as ql
    today = ql.Date(1, 1, 2025)
    ql.Settings.instance().evaluationDate = today
    dc = ql.Actual365Fixed()
    days = int(round(T * 365))
    T_eff = days / 365.0
    dates = [today + int(round(days * (k + 1) / n_ex)) for k in range(n_ex)]
    proc = ql.BlackScholesProcess(ql.QuoteHandle(ql.SimpleQuote(1.0)),
                                  ql.YieldTermStructureHandle(ql.FlatForward(today, r, dc)),
                                  ql.BlackVolTermStructureHandle(ql.BlackConstantVol(today, ql.NullCalendar(), sigma, dc)))
    opt = ql.VanillaOption(ql.PlainVanillaPayoff(ql.Option.Put, K), ql.BermudanExercise(dates))
    opt.setPricingEngine(ql.FdBlackScholesVanillaEngine(proc, 2000, 2000))
    return opt.NPV(), T_eff


def bench_american(n=8):
    from roughcv.american_dual import dual_upper_bound
    rows = []
    pts = sobol(n, [(0.15, 0.45), (0.0, 0.08), (0.25, 2.0), (0.85, 1.15)], SUITE_SEED + 2)
    n_steps = 50
    for i, (sigma, r, T, K) in enumerate(pts):
        K = round(K, 4)
        ref, T_eff = bermudan_ql(sigma, r, T, K, n_steps)
        m = _BS(1.0, sigma, r, T_eff, n_steps)
        pay = lambda S, K=K: np.maximum(K - S, 0.0)
        res, t_cv = timed(price_american, m, pay, n_fit=20_000, n_test=20_000, r=r, seed=7 + i, cv_width=64)
        d = dual_upper_bound(m, pay, res.policy, n_outer=500, n_inner=100, seed=8 + i, lower=res.price, lower_stderr=res.stderr)
        lo, hi = res.price - 1.96 * res.stderr, d.upper + 1.96 * d.upper_stderr
        tau = plain_time_per_path(m, lambda s: pay(s["S"][:, -1]))
        row = _row("american", i, 0, dict(sigma=sigma, r=r, T=T_eff, K=K, exercise_dates=n_steps), res.price, res.stderr,
                   res.plain_stderr, 20_000, t_cv, tau, ref, 0.0, "QuantLib FD (same exercise dates)", method="LSMC + neural CV")
        row.update(upper_bound=d.upper, range95=[lo, hi], ref_in_range=bool(lo <= ref <= hi),
                   lsmc_gap=ref - res.price)
        rows.append(row)
        print("american", i, row["variance_ratio"], row["ref_in_range"], flush=True)
    return rows


# ---------------------------------------------------------------- rough Bergomi vs big plain MC
def bench_rbergomi(n=8):
    from roughcv.audit import mc_smile
    from roughcv.calibrate import black_iv
    rows = []
    pts = sobol(n, [(0.05, 0.45), (0.8, 2.5), (-0.95, -0.3), (0.02, 0.09), (0.25, 1.5)], SUITE_SEED + 3)
    for i, (H, eta, rho, xi, T) in enumerate(pts):
        for j, mny in enumerate([-1.0, 0.0, 1.0]):
            K = round(math.exp(mny * math.sqrt(xi * T)), 4)
            m = RoughBergomi(H=H, eta=eta, rho=rho, xi=xi, S0=1.0, T=T)
            r, t_cv = timed(price, m, "call", strike=K, features="adapted+hedge", level=3, n_fit=20_000, n_test=20_000, seed=31 * i + j)
            # independent reference: plain MC, 10x the paths, different seed
            rng = np.random.default_rng(10_000 + 31 * i + j)
            ys = np.concatenate([np.maximum(m.simulate(20_000, rng)["S"][:, -1] - K, 0.0) for _ in range(10)])
            ref, ref_se = float(ys.mean()), float(ys.std(ddof=1) / math.sqrt(len(ys)))
            tau = plain_time_per_path(m, lambda s, K=K: np.maximum(s["S"][:, -1] - K, 0.0))
            rows.append(_row("rough_bergomi", i, j, dict(H=H, eta=eta, rho=rho, xi=xi, T=T, K=K, kind="call"), r.price, r.stderr,
                             r.plain_stderr, 20_000, t_cv, tau, ref, ref_se, "plain MC, 200k paths", method="adapted+hedge CV"))
            # discretisation check against a different, finer scheme (hybrid kappa = 1, 2,048 steps)
            fine, fse = mc_smile(H, eta, rho, xi, T, [K], n_paths=100_000, n_steps=2048, seed=7_000 + 31 * i + j)
            rows[-1]["iv_gap_fine_vol_pts"] = 100 * float(black_iv(r.price, 1.0, K, T) - fine[0])
            rows[-1]["iv_fine_stderr_vol_pts"] = 100 * float(fse[0])
            print("rbergomi", i, j, rows[-1]["variance_ratio"], rows[-1]["z"], flush=True)
    return rows


def _row(section, i, j, params, p, se, plain_se, n_test, t_cv, tau, ref, ref_se, ref_name, method=""):
    vr = (plain_se / se) ** 2 if se > 0 else float("inf")
    work = (plain_se ** 2 * n_test * tau) / (t_cv * se ** 2) if se > 0 else float("inf")
    z = (p - ref) / math.sqrt(se ** 2 + ref_se ** 2) if se > 0 else 0.0
    return {"section": section, "case": i, "variant": j, "params": params, "price": p, "stderr": se, "plain_stderr": plain_se,
            "variance_ratio": vr, "work_speedup": work, "time_s": t_cv, "reference": ref, "reference_stderr": ref_se,
            "reference_name": ref_name, "z": z, "method": method}


# ---------------------------------------------------------------- AI model
def bench_surrogate(n=48, n_paths=200_000):
    from multiprocessing import Pool

    from roughcv.calibrate import calibrate
    from roughcv.surrogate import default
    from surrogate.gen_data5 import BOX, label_set
    sg = default()
    b = [BOX["H"], BOX["eta"], BOX["rho"], BOX["xi"], (0.1, 2.0)]
    pts = np.array(sobol(n, b, SUITE_SEED + 4))
    with Pool(max(1, (os.cpu_count() or 2) - 1)) as pool:
        labs = pool.map(label_set, [(k, (th[0], th[1], th[4]), [(th[2], th[3])], n_paths, 50_000) for k, th in enumerate(pts)])
    labs = [tuple(a[0] for a in lab[1:]) for lab in labs]
    err, cov, rec = [], [], []
    for th, (iv, se, Ts, zz) in zip(pts, labs):
        q = []
        for a in range(len(Ts)):
            if not np.isfinite(Ts[a]) or Ts[a] < 0.1:
                continue
            for c in range(zz.shape[1]):
                z = zz[a, c]
                if not (np.isfinite(z) and sg.z_range[0] <= z <= sg.z_range[1]) or not np.isfinite(iv[a, c]):
                    continue
                X = np.array([[*th[:4], Ts[a], z]])
                m, s = sg.predict_rows(X)
                err.append(abs(m[0] - iv[a, c]))
                cov.append(abs(m[0] - iv[a, c]) <= sg.half_width(X, s, 95)[0])
                q.append({"T": float(Ts[a]), "K": float(np.exp(z * np.sqrt(th[3] * Ts[a]))), "iv": float(iv[a, c])})
        if len({x["T"] for x in q}) >= 2:
            r = calibrate(q, xi_mode="flat")
            p = r["params"]
            lo, hi = r["H_interval95"] or (np.nan, np.nan)
            rec.append([p["H"] - th[0], p["eta"] - th[1], p["rho"] - th[2], p["xi"] / th[3] - 1, lo <= th[0] <= hi, r["fit_ms"]])
    err = 100 * np.array(err)
    rec = np.array(rec, dtype=float)
    q = lambda a, p: float(np.percentile(a, p))
    out = {"n_parameter_sets": int(n), "n_points": int(len(err)), "mc_paths": n_paths,
           "iv_error_vol_pts": {"median": q(err, 50), "p95": q(err, 95), "p99": q(err, 99), "max": float(err.max())},
           "band95_coverage": float(np.mean(cov)),
           "calibration_recovery": {"n_fits": int(len(rec)),
                                    "abs_error_median": {k: float(np.median(np.abs(rec[:, i]))) for i, k in enumerate(["H", "eta", "rho", "xi_rel"])},
                                    "abs_error_p90": {k: float(np.percentile(np.abs(rec[:, i]), 90)) for i, k in enumerate(["H", "eta", "rho", "xi_rel"])},
                                    "H_interval95_coverage": float(np.mean(rec[:, 4])),
                                    "fit_ms_median": float(np.median(rec[:, 5]))}}
    t0 = time.perf_counter()
    for _ in range(200):
        sg.price(0.1, 1.9, -0.9, 0.04, 0.5, np.linspace(0.8, 1.2, 20))
    out["smile_20_strikes_ms"] = 1000 * (time.perf_counter() - t0) / 200
    gpath = os.path.join(HERE, "..", "surrogate", "greeks_check.npy")
    if os.path.exists(gpath):
        R = np.load(gpath)
        out["greeks_vs_mc"] = {n_: {"corr": float(np.corrcoef(R[:, c], R[:, c + 1])[0, 1]),
                                    "median_rel_diff": float(np.median(np.abs(R[:, c] - R[:, c + 1])) / np.median(np.abs(R[:, c + 1])))}
                               for n_, c in (("H", 0), ("eta", 2), ("rho", 4))}
    print("surrogate", json.dumps(out)[:300], flush=True)
    return out


def summarise(rows):
    s = {}
    for sec in sorted({r["section"] for r in rows}):
        rs = [r for r in rows if r["section"] == sec]
        vr = np.array([r["variance_ratio"] for r in rs]); wk = np.array([r["work_speedup"] for r in rs])
        z = np.array([r["z"] for r in rs])
        s[sec] = {"cases": len(rs), "variance_ratio": {"min": float(vr.min()), "median": float(np.median(vr)), "max": float(vr.max())},
                  "work_speedup": {"min": float(wk.min()), "median": float(np.median(wk)), "max": float(wk.max())},
                  "abs_z": {"median": float(np.median(np.abs(z))), "max": float(np.abs(z).max()), "share_above_2": float(np.mean(np.abs(z) > 2))},
                  "reference": rs[0]["reference_name"]}
        if sec == "rough_bergomi":
            g = np.abs([r["iv_gap_fine_vol_pts"] for r in rs])
            s[sec]["iv_gap_fine_vol_pts"] = {"median": float(np.median(g)), "max": float(g.max())}
        if sec == "american":
            s[sec]["reference_inside_price_range"] = float(np.mean([r["ref_in_range"] for r in rs]))
    return s


if __name__ == "__main__":
    which = sys.argv[1:] or ["heston", "american", "rbergomi", "surrogate"]
    path = os.path.join(HERE, "results.json")
    res = json.load(open(path)) if os.path.exists(path) else {"cases": []}
    for sec in which:
        if sec == "surrogate":
            res["surrogate"] = bench_surrogate()
            continue
        f = {"heston": bench_heston, "american": bench_american, "rbergomi": bench_rbergomi}[sec]
        name = {"rbergomi": "rough_bergomi"}.get(sec, sec)
        res["cases"] = [c for c in res["cases"] if c["section"] != name] + f()
    res["summary"] = summarise(res["cases"])
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True).strip()
    except Exception:
        commit = None
    res["meta"] = {"roughcv_version": roughcv.__version__, "commit": commit, "suite_seed": SUITE_SEED,
                   "run_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                   "python": platform.python_version(), "numpy": np.__version__, "machine": platform.machine(),
                   "cpu": platform.processor() or platform.machine(), "cpus": os.cpu_count()}
    try:
        import QuantLib as ql
        res["meta"]["quantlib"] = ql.__version__
    except ImportError:
        pass
    json.dump(res, open(path, "w"), indent=1, default=float)
    with open(os.path.join(HERE, "cases.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["section", "case", "variant", "params", "price", "stderr", "reference", "reference_stderr", "z",
                    "variance_ratio", "work_speedup", "time_s", "method"])
        for c in res["cases"]:
            w.writerow([c["section"], c["case"], c["variant"], json.dumps(c["params"]), c["price"], c["stderr"], c["reference"],
                        c["reference_stderr"], c["z"], c["variance_ratio"], c["work_speedup"], c["time_s"], c["method"]])
    # the site serves a copy (the Docker image only contains roughcv/ and server/)
    import shutil
    static = os.path.join(HERE, "..", "server", "static")
    shutil.copy(path, os.path.join(static, "benchmarks.json"))
    shutil.copy(os.path.join(HERE, "cases.csv"), os.path.join(static, "benchmarks.csv"))
    print(json.dumps(res["summary"], indent=1))
