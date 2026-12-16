"""roughcv hosted API.

Every endpoint takes validated parameters only; no user code is ever executed.
Auth: header ``X-API-Key``. Cost is metered in path-steps and checked against the
key's monthly quota before the simulation runs.
"""
from __future__ import annotations

import os
import math
import time
from typing import Literal

import numpy as np
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

import roughcv
from roughcv import Heston, HawkesProcess, RoughBergomi, RoughHeston, estimate_hawkes, price, price_american, price_heston

from . import keys

app = FastAPI(title="roughcv API", version=roughcv.__version__,
              description="Monte Carlo pricing with provable variance reduction (signature, adapted, "
                          "spectral, neural and Hawkes control variates; importance sampling).")

from fastapi.middleware.cors import CORSMiddleware  # noqa: E402
# Browser and Excel clients on other origins. No cookies are used, so no credentials are allowed.
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=False,
                   allow_methods=["GET", "POST"], allow_headers=["X-API-Key", "Content-Type"])


SEEDED_KEYS = keys.seed_from_env()


# ---------------------------------------------------------------- auth & metering
def auth(x_api_key: str | None = Header(None, alias="X-API-Key")) -> dict:
    if not x_api_key:
        raise HTTPException(401, "missing X-API-Key header")
    info = keys.lookup(x_api_key)
    if info is None:
        raise HTTPException(401, "invalid or revoked API key")
    return info


def meter(info: dict, n_paths: int, n_steps: int, factor: int = 1) -> int:
    plan = keys.PLANS[info["plan"]]
    if n_paths > plan["max_paths"]:
        raise HTTPException(413, f"plan '{info['plan']}' allows at most {plan['max_paths']} paths per request")
    cost = factor * int(n_paths) * int(n_steps)
    if keys.usage(info["key_hash"])["path_steps"] + cost > plan["quota"]:
        raise HTTPException(429, "monthly quota exceeded")
    return cost


def result(r, cost: int, t0: float, **extra) -> dict:
    out = {"price": r.price, "stderr": r.stderr, "ci95": [r.price - 1.96 * r.stderr, r.price + 1.96 * r.stderr],
           "path_steps": cost, "runtime_ms": round(1000 * (time.perf_counter() - t0), 1),
           "version": roughcv.__version__}
    if hasattr(r, "variance_fraction"):
        out.update(plain_price=r.plain_price, plain_stderr=r.plain_stderr,
                   variance_fraction=r.variance_fraction, speedup=r.speedup, n_features=r.n_features)
    out.update(extra)
    return out


class Sampling(BaseModel):
    n_fit: int = Field(20_000, ge=1_000, le=1_000_000)
    n_test: int = Field(20_000, ge=1_000, le=1_000_000)
    seed: int = 0


# ---------------------------------------------------------------- endpoints
class RoughBergomiRequest(Sampling):
    H: float = Field(0.1, gt=0.0, lt=0.5)
    eta: float = Field(1.9, gt=0.0, le=5.0)
    rho: float = Field(-0.9, ge=-1.0, le=1.0)
    xi: float = Field(0.04, gt=0.0, le=4.0)
    S0: float = Field(1.0, gt=0.0)
    T: float = Field(1.0, gt=0.0, le=10.0)
    n_steps: int = Field(64, ge=4, le=256)
    payoff: Literal["call", "put", "log"] = "call"
    strike: float = Field(1.0, gt=0.0)
    features: Literal["signature", "hedge", "hybrid", "adapted", "adapted+hedge"] = "hybrid"
    level: int = Field(4, ge=1, le=6)


@app.post("/v1/price/rough-bergomi")
def price_rough_bergomi(req: RoughBergomiRequest, info: dict = Depends(auth)):
    cost = meter(info, req.n_fit + req.n_test, req.n_steps, factor=2)  # feature cost ~ 2x simulation
    t0 = time.perf_counter()
    m = RoughBergomi(H=req.H, eta=req.eta, rho=req.rho, xi=req.xi, S0=req.S0, T=req.T, n_steps=req.n_steps)
    r = price(m, req.payoff, strike=req.strike, features=req.features, level=req.level,
              n_fit=req.n_fit, n_test=req.n_test, seed=req.seed)
    keys.charge(info["key_hash"], cost)
    return result(r, cost, t0)


class HestonRequest(Sampling):
    kappa: float = Field(1.5, gt=0.0); theta: float = Field(0.04, gt=0.0); sigma: float = Field(0.5, gt=0.0)
    rho: float = Field(-0.7, ge=-1.0, le=1.0); v0: float = Field(0.04, gt=0.0)
    S0: float = Field(1.0, gt=0.0); T: float = Field(1.0, gt=0.0, le=10.0)
    n_steps: int = Field(100, ge=4, le=400)
    payoff: Literal["call", "put"] = "call"
    strike: float = Field(1.0, gt=0.0)
    importance_sampling: bool = True
    cv_degree: int | None = Field(None, ge=0, le=6)


@app.post("/v1/price/heston")
def price_heston_endpoint(req: HestonRequest, info: dict = Depends(auth)):
    cost = meter(info, req.n_fit + req.n_test + (17 * 4_000 + 16_000 + min(req.n_test, 20_000) if req.importance_sampling else 0), req.n_steps)
    t0 = time.perf_counter()
    m = Heston(kappa=req.kappa, theta=req.theta, sigma=req.sigma, rho=req.rho, v0=req.v0, S0=req.S0, T=req.T,
               n_steps=req.n_steps)
    K = req.strike
    pay = (lambda s: np.maximum(s["S"][:, -1] - K, 0.0)) if req.payoff == "call" else (lambda s: np.maximum(K - s["S"][:, -1], 0.0))
    try:
        r = price_heston(m, pay, tilt="auto" if req.importance_sampling else 0, degree=req.cv_degree,
                         n_fit=req.n_fit, n_test=req.n_test, seed=req.seed)
    except ValueError as e:
        raise HTTPException(422, str(e))
    keys.charge(info["key_hash"], cost)
    out = result(r, cost, t0, tilt=r.tilt)
    if r.tilt:  # with IS, speedup is against plain untilted MC on the same number of paths
        out.pop("plain_price", None)
    out["method"] = ("importance_sampling" if r.tilt else "") + ("+" if r.tilt and r.n_features else "") + \
                    ("spectral_cv" if r.n_features else "")
    return out


class AmericanRequest(Sampling):
    model: Literal["black_scholes", "heston", "rough_heston"] = "black_scholes"
    sigma: float = Field(0.2, gt=0.0, le=3.0, description="black_scholes volatility")
    r: float = Field(0.0, ge=-0.1, le=0.5, description="rate; heston / rough_heston require r = 0")
    S0: float = Field(1.0, gt=0.0); T: float = Field(1.0, gt=0.0, le=10.0)
    n_steps: int = Field(50, ge=4, le=256)
    payoff: Literal["put", "call"] = "put"
    strike: float = Field(1.0, gt=0.0)
    exercise_every: int = Field(1, ge=1)
    cv_width: int = Field(64, ge=0, le=512)
    H: float = Field(0.1, gt=0.0, lt=0.5, description="rough_heston Hurst parameter")
    upper_bound: bool = Field(False, description="add an Andersen-Broadie dual upper bound (black_scholes, heston)")
    n_outer: int = Field(500, ge=100, le=2_000)
    n_inner: int = Field(100, ge=20, le=500)


class _BS:
    def __init__(self, S0, sigma, r, T, n_steps):
        self.S0, self.sigma, self.r, self.T, self.n_steps = S0, sigma, r, T, n_steps

    def simulate(self, n, rng):
        dt = self.T / self.n_steps
        t = np.linspace(0.0, self.T, self.n_steps + 1)
        dW = rng.standard_normal((n, self.n_steps)) * np.sqrt(dt)
        logS = np.concatenate([np.zeros((n, 1)), np.cumsum((self.r - 0.5 * self.sigma**2) * dt + self.sigma * dW, 1)], 1)
        return {"t": t, "dt": dt, "S": self.S0 * np.exp(logS), "V": np.full((n, self.n_steps + 1), self.sigma**2)}


@app.post("/v1/price/american")
def price_american_endpoint(req: AmericanRequest, info: dict = Depends(auth)):
    if req.model != "black_scholes" and req.r != 0.0:
        raise HTTPException(422, "heston and rough_heston simulate with zero rate: set r = 0")
    if req.upper_bound and req.model == "rough_heston":
        raise HTTPException(422, "upper_bound needs a Markov model: use black_scholes or heston")
    n_samples = req.n_fit * (2 if req.cv_width else 1) + req.n_test
    cost = meter(info, n_samples, req.n_steps)
    if req.upper_bound:  # nested simulation: about n_outer * n_inner * n_steps / 2 path-steps
        nested = req.n_outer * req.n_inner * max(1, req.n_steps // 2)
        if keys.usage(info["key_hash"])["path_steps"] + cost + nested > keys.PLANS[info["plan"]]["quota"]:
            raise HTTPException(429, "monthly quota exceeded")
        cost += nested
    t0 = time.perf_counter()
    if req.model == "black_scholes":
        m = _BS(req.S0, req.sigma, req.r, req.T, req.n_steps)
    elif req.model == "heston":
        m = Heston(S0=req.S0, T=req.T, n_steps=req.n_steps)
    else:
        m = RoughHeston(H=req.H, S0=req.S0, T=req.T, n_steps=req.n_steps)
    K = req.strike
    pay = (lambda S: np.maximum(K - S, 0.0)) if req.payoff == "put" else (lambda S: np.maximum(S - K, 0.0))
    r = price_american(m, pay, n_fit=req.n_fit, n_test=req.n_test, exercise_every=req.exercise_every,
                       r=req.r, seed=req.seed, cv_width=req.cv_width)
    extra = {}
    if req.upper_bound:
        from roughcv.american_dual import dual_upper_bound
        d = dual_upper_bound(m, pay, r.policy, n_outer=req.n_outer, n_inner=req.n_inner, seed=req.seed + 1,
                             lower=r.price, lower_stderr=r.stderr)
        extra = {"upper_bound": d.upper, "upper_stderr": d.upper_stderr,
                 "price_range95": [r.price - 1.96 * r.stderr, d.upper + 1.96 * d.upper_stderr]}
    keys.charge(info["key_hash"], cost)
    return result(r, cost, t0, **extra, plain_price=r.plain_price, plain_stderr=r.plain_stderr,
                  european_price=r.european_price,
                  speedup=(r.plain_stderr / r.stderr) ** 2 if r.stderr > 0 else None,
                  exercise_boundary=[None if np.isnan(b) else b for b in r.exercise_boundary])


class HawkesRequest(BaseModel):
    mu: list[float] = Field(..., min_length=1, max_length=4)
    alpha: list[list[float]]
    beta: list[list[float]]
    T: float = Field(10.0, gt=0.0, le=100.0)
    functional: Literal["imbalance_squared", "imbalance_call", "count"] = "imbalance_squared"
    k: float = 0.0
    poly_degree: int = Field(2, ge=0, le=3)
    n_fit: int = Field(2_000, ge=200, le=50_000)
    n_test: int = Field(2_000, ge=200, le=50_000)
    seed: int = 0


@app.post("/v1/estimate/hawkes")
def estimate_hawkes_endpoint(req: HawkesRequest, info: dict = Depends(auth)):
    try:
        m = HawkesProcess(mu=req.mu, alpha=req.alpha, beta=req.beta, T=req.T)
    except ValueError as e:
        raise HTTPException(422, str(e))
    if m.branching_ratio >= 1.0:
        raise HTTPException(422, "branching ratio >= 1: process is explosive")
    exp_events = float(np.sum(np.linalg.solve(np.eye(m.dim) - m.branching_matrix, m.mu)) * req.T)
    cost = meter(info, req.n_fit + req.n_test, max(1, int(exp_events)))
    D = (lambda p: np.sum(p["marks"] == 0) - np.sum(p["marks"] == 1)) if m.dim >= 2 else (lambda p: len(p["marks"]))
    k = req.k
    f = {"imbalance_squared": lambda p: float(D(p) ** 2), "imbalance_call": lambda p: float(max(D(p) - k, 0.0)),
         "count": lambda p: float(len(p["marks"]))}[req.functional]
    t0 = time.perf_counter()
    r = estimate_hawkes(m, f, n_fit=req.n_fit, n_test=req.n_test, poly_degree=req.poly_degree, seed=req.seed)
    keys.charge(info["key_hash"], cost)
    return result(r, cost, t0, branching_ratio=m.branching_ratio)


class InstantRequest(BaseModel):
    H: float = Field(0.1, description="Hurst parameter, 0.02 to 0.45")
    eta: float = Field(1.9, description="vol of vol, 0.5 to 4")
    rho: float = Field(-0.9, description="spot-vol correlation, -0.95 to 0.5")
    xi: float = Field(0.04, description="flat forward variance, 0.01 to 0.36")
    S0: float = Field(1.0, gt=0.0)
    r: float = Field(0.0, ge=-0.1, le=0.5)
    T: float = Field(0.5, description="maturity in years, 1 week (0.02) to 2")
    strikes: list[float] = Field([0.9, 1.0, 1.1], min_length=1, max_length=50)
    payoff: Literal["call", "put"] = "call"
    level: Literal[68, 95, 99] = 95


from roughcv.surrogate import default as _surrogate  # noqa: E402

_surrogate()  # load the weights at startup so the first request is not slowed down
INSTANT_COST_PER_STRIKE = 1_000  # path-step units; ~1/1000 of a small Monte Carlo run


def _near_edge(sg, req) -> list[str]:
    """Inputs within 3% of an edge of the trained box (or strikes in the outer 10% of the z range)."""
    out = []
    for name, v, (lo, hi) in zip(("H", "eta", "rho", "xi"), (req.H, req.eta, req.rho, req.xi), sg.box):
        if min(v - lo, hi - v) < 0.03 * (hi - lo):
            out.append(name)
    zlo, zhi = sg.z_range
    F = req.S0 * math.exp(req.r * req.T)
    z = np.log(np.asarray(req.strikes) / F) / math.sqrt(req.xi * req.T)
    if np.any(z < zlo + 0.1 * (zhi - zlo)) or np.any(z > zhi - 0.1 * (zhi - zlo)):
        out.append("strike")
    return out


@app.post("/v1/instant/rough-bergomi")
def instant_rough_bergomi(req: InstantRequest, info: dict = Depends(auth)):
    """Neural surrogate of the rough Bergomi Monte Carlo engine: implied vols and prices in
    milliseconds, with split-conformal error bars. Out-of-range inputs get 422."""
    if any(k <= 0 for k in req.strikes):
        raise HTTPException(422, "strikes must be positive")
    cost = meter(info, len(req.strikes), INSTANT_COST_PER_STRIKE)
    t0 = time.perf_counter()
    try:
        out = _surrogate().price(req.H, req.eta, req.rho, req.xi, req.T, req.strikes, S0=req.S0, r=req.r,
                              kind=req.payoff, level=req.level)
    except ValueError as e:
        raise HTTPException(422, str(e) + " (/v1/price/rough-bergomi)")
    keys.charge(info["key_hash"], cost)
    res = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in out.items()}
    edge = _near_edge(_surrogate(), req)
    if edge:
        res["near_edge"] = edge
        res["advice"] = "close to the edge of the trained range: confirm with POST /v1/audit/rough-bergomi"
    return {"model": "rbergomi-surrogate-v4", **res, "latency_ms": round(1000 * (time.perf_counter() - t0), 2),
            "path_steps": cost}


class CurveInstantRequest(BaseModel):
    H: float = Field(0.1, description="Hurst parameter, 0.02 to 0.45")
    eta: float = Field(1.9, description="vol of vol, 0.5 to 4")
    rho: float = Field(-0.9, description="spot-vol correlation, -0.95 to 0.5")
    curve_times: list[float] = Field([0.25, 0.5], min_length=1, max_length=50,
                                     description="end times (years) of the forward-variance pieces, increasing")
    curve_xi: list[float] = Field([0.03, 0.05], min_length=1, max_length=50,
                                  description="forward variance on each piece (flat after the last one)")
    S0: float = Field(1.0, gt=0.0)
    r: float = Field(0.0, ge=-0.1, le=0.5)
    T: float = Field(0.5, description="maturity in years, 1 week (0.02) to 2")
    strikes: list[float] = Field([0.9, 1.0, 1.1], min_length=1, max_length=50)
    level: Literal[68, 95, 99] = 95


@app.post("/v1/instant/rough-bergomi/curve")
def instant_rough_bergomi_curve(req: CurveInstantRequest, info: dict = Depends(auth)):
    """Instant rough Bergomi smile with a forward-variance CURVE xi0(t) (piecewise constant), not a flat level.
    The AI model learns the curve's effect on top of the flat model at the same variance-swap level."""
    from roughcv.fwdvar import xi_on_grid
    from roughcv.surrogate_curve import default_curve
    tt, xx = np.asarray(req.curve_times, float), np.asarray(req.curve_xi, float)
    if len(tt) != len(xx) or np.any(np.diff(tt) <= 0) or tt[0] <= 0 or np.any(xx <= 0):
        raise HTTPException(422, "curve_times must be positive and increasing, curve_xi positive, same length")
    if any(k <= 0 for k in req.strikes):
        raise HTTPException(422, "strikes must be positive")
    cost = meter(info, len(req.strikes), INSTANT_COST_PER_STRIKE)
    t0 = time.perf_counter()
    curve = {"T": tt, "xi": xx}
    try:
        out = default_curve().price(req.H, req.eta, req.rho, lambda t: float(xi_on_grid(curve, t)), req.T,
                                    req.strikes, S0=req.S0, r=req.r, level=req.level)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(422, str(e) + " (/v1/calibrate/rough-bergomi/curve has the exact Monte Carlo version)")
    keys.charge(info["key_hash"], cost)
    F, df = req.S0 * math.exp(req.r * req.T), math.exp(-req.r * req.T)
    K = np.asarray(req.strikes, float)
    v = out["iv"] * math.sqrt(req.T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    from scipy.special import ndtr
    price = df * (F * ndtr(d1) - K * ndtr(d1 - v))
    res = {k: (v_.tolist() if hasattr(v_, "tolist") else v_) for k, v_ in out.items()}
    return {"model": "rbergomi-curve-surrogate-v1", **res, "price": price.tolist(),
            "latency_ms": round(1000 * (time.perf_counter() - t0), 2), "path_steps": cost}


class InstantRoughHestonRequest(BaseModel):
    H: float = Field(0.1, description="Hurst parameter, 0.03 to 0.45")
    lam: float = Field(0.3, description="mean-reversion speed, 0.1 to 4")
    theta: float = Field(0.02, description="long-run variance, 0.005 to 0.36")
    nu: float = Field(0.3, description="vol of vol, 0.05 to 1.5")
    rho: float = Field(-0.7, description="spot-vol correlation, -0.95 to 0.5")
    V0: float = Field(0.02, description="initial variance, 0.005 to 0.36")
    S0: float = Field(1.0, gt=0.0)
    r: float = Field(0.0, ge=-0.1, le=0.5)
    T: float = Field(1.0, description="maturity in years, 1 week to 2")
    strikes: list[float] = Field([0.9, 1.0, 1.1], min_length=1, max_length=50)
    payoff: Literal["call", "put"] = "call"


@app.post("/v1/instant/rough-heston")
def instant_rough_heston(req: InstantRoughHestonRequest, info: dict = Depends(auth)):
    """Neural surrogate of the rough Heston semi-closed-form pricer: implied vols and prices in
    milliseconds, with 95% conformal error bars. Out-of-range inputs get 422."""
    from roughcv.surrogate_rheston import default as _rh
    if any(k <= 0 for k in req.strikes):
        raise HTTPException(422, "strikes must be positive")
    cost = meter(info, len(req.strikes), INSTANT_COST_PER_STRIKE)
    t0 = time.perf_counter()
    try:
        out = _rh().price(req.H, req.lam, req.theta, req.nu, req.rho, req.V0, req.T, req.strikes,
                          S0=req.S0, r=req.r, kind=req.payoff)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(422, str(e))
    keys.charge(info["key_hash"], cost)
    res = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in out.items()}
    return {"model": "rheston-surrogate-v2", **res, "latency_ms": round(1000 * (time.perf_counter() - t0), 2),
            "path_steps": cost}


class InstantAmericanRequest(BaseModel):
    H: float = Field(0.1, description="Hurst parameter, 0.02 to 0.45")
    eta: float = Field(1.9, description="vol of vol, 0.5 to 4")
    rho: float = Field(-0.9, description="spot-vol correlation, -0.95 to 0.5")
    xi: float = Field(0.04, description="flat forward variance, 0.01 to 0.36")
    S0: float = Field(1.0, gt=0.0)
    r: float = Field(0.05, description="interest rate, 0.005 to 0.10 (no dividends)")
    T: float = Field(0.5, description="maturity in years, 1 week (0.02) to 2")
    strikes: list[float] = Field([0.9, 1.0, 1.1], min_length=1, max_length=50)


@app.post("/v1/instant/american")
def instant_american(req: InstantAmericanRequest, info: dict = Depends(auth)):
    """American puts under rough Bergomi in milliseconds: the European put from the instant model plus
    an AI early-exercise premium trained on Longstaff-Schwartz labels (50 exercise dates). Returns the
    American price with a 95% band, the European price and the premium. Out-of-range inputs get 422."""
    from roughcv.surrogate_american import default as _am
    if any(k <= 0 for k in req.strikes):
        raise HTTPException(422, "strikes must be positive")
    cost = meter(info, len(req.strikes), 2 * INSTANT_COST_PER_STRIKE)
    t0 = time.perf_counter()
    try:
        out = _am().price(req.H, req.eta, req.rho, req.xi, req.T, req.strikes, S0=req.S0, r=req.r)
    except (ValueError, FileNotFoundError) as e:
        raise HTTPException(422, str(e))
    keys.charge(info["key_hash"], cost)
    res = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in out.items()}
    return {"model": "american-rbergomi-surrogate-v2", **res,
            "latency_ms": round(1000 * (time.perf_counter() - t0), 2), "path_steps": cost}


@app.post("/v1/instant/rough-bergomi/greeks")
def instant_rough_bergomi_greeks(req: InstantRequest, info: dict = Depends(auth)):
    """Greeks of the instant model: delta, gamma (smile-consistent, sticky moneyness), dP/dxi,
    dP/dH, dP/deta, dP/drho, theta (-dP/dT per year) and smile slope d iv / d log K.
    Exact gradients through the networks, checked against Monte Carlo bump-and-reprice."""
    if any(k <= 0 for k in req.strikes):
        raise HTTPException(422, "strikes must be positive")
    cost = meter(info, len(req.strikes), 2 * INSTANT_COST_PER_STRIKE)
    t0 = time.perf_counter()
    try:
        out = _surrogate().greeks(req.H, req.eta, req.rho, req.xi, req.T, req.strikes, S0=req.S0, r=req.r,
                                  kind=req.payoff)
    except ValueError as e:
        raise HTTPException(422, str(e) + " (/v1/price/rough-bergomi)")
    keys.charge(info["key_hash"], cost)
    res = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in out.items()}
    return {"model": "rbergomi-surrogate-v4", "payoff": req.payoff, **res,
            "latency_ms": round(1000 * (time.perf_counter() - t0), 2), "path_steps": cost}


class Quote(BaseModel):
    T: float = Field(..., gt=0, description="maturity in years")
    K: float = Field(..., gt=0, description="strike")
    iv: float | None = Field(None, gt=0, lt=5, description="market implied vol (give iv or price)")
    price: float | None = Field(None, gt=0, description="market option price (discounted)")
    kind: Literal["call", "put"] = "call"
    spread: float | None = Field(None, gt=0, lt=1, description="bid-ask half-width in vol units (0.005 = 0.5 vol pt)")


class CalibrateRequest(BaseModel):
    quotes: list[Quote] = Field(..., min_length=4, max_length=400)
    S0: float = Field(1.0, gt=0)
    r: float = Field(0.0, ge=-0.1, le=0.5)
    q: float = Field(0.0, ge=-0.1, le=0.5, description="dividend yield, used when forwards are not given")
    forwards: dict[str, float] | None = Field(None, description='optional forward per maturity, e.g. {"0.25": 5012.3}')
    xi_mode: Literal["flat", "per_maturity"] = "flat"
    profile: bool = Field(True, description="profile likelihood 95% interval for H")


CALIBRATE_COST = 50_000


def _calibrate(req: CalibrateRequest) -> dict:
    from roughcv.calibrate import calibrate
    if len({qq.T for qq in req.quotes}) > 12:
        raise HTTPException(422, "at most 12 maturities")
    if any(qq.iv is None and qq.price is None for qq in req.quotes):
        raise HTTPException(422, "each quote needs iv or price")
    try:
        return calibrate([qq.model_dump() for qq in req.quotes], S0=req.S0, r=req.r, q=req.q,
                         forwards={float(k): v for k, v in (req.forwards or {}).items()} or None,
                         xi_mode=req.xi_mode, profile=req.profile)
    except ValueError as e:
        raise HTTPException(422, str(e))


@app.post("/v1/calibrate/rough-bergomi")
def calibrate_rough_bergomi(req: CalibrateRequest, info: dict = Depends(auth)):
    """Fit rough Bergomi (H, eta, rho, xi) to your option quotes in well under a second, using the
    instant model. Returns parameters with error bars (profile-likelihood interval for H),
    residuals per quote, excluded quotes with reasons, and butterfly-arbitrage flags."""
    cost = meter(info, 1, CALIBRATE_COST)
    out = _calibrate(req)
    keys.charge(info["key_hash"], cost)
    return {**out, "path_steps": cost}


class BayesRequest(BaseModel):
    quotes: list[Quote] = Field(..., min_length=6, max_length=200)
    S0: float = Field(1.0, gt=0)
    r: float = Field(0.0, ge=-0.1, le=0.5)
    q: float = Field(0.0, ge=-0.1, le=0.5)
    forwards: dict[str, float] | None = None
    n_steps: int = Field(4000, ge=1000, le=8000, description="Metropolis steps (more = smoother posterior, slower)")


@app.post("/v1/calibrate/rough-bergomi/bayes")
def calibrate_rough_bergomi_bayes(req: BayesRequest, info: dict = Depends(auth)):
    """Bayesian calibration: posterior over (H, eta, rho, xi) with 90% intervals, correlations, 200 posterior draws
    and posterior-predictive 90% implied-vol bands on your strikes. Intervals were checked on synthetic smiles:
    the true parameters fell inside the 90% intervals 90-100% of the time."""
    from roughcv.bayes import posterior
    if len({qq.T for qq in req.quotes}) > 12:
        raise HTTPException(422, "at most 12 maturities")
    cost = meter(info, 1, 4 * CALIBRATE_COST)
    try:
        out = posterior([qq.model_dump() for qq in req.quotes], S0=req.S0, r=req.r, q=req.q, forwards=req.forwards,
                        n_steps=req.n_steps, burn=req.n_steps // 4)
    except ValueError as e:
        raise HTTPException(422, str(e))
    keys.charge(info["key_hash"], cost)
    return {**out, "path_steps": cost}


class CurveRequest(BaseModel):
    quotes: list[Quote] = Field(..., min_length=6, max_length=200)
    S0: float = Field(1.0, gt=0)
    r: float = Field(0.0, ge=-0.1, le=0.5)
    q: float = Field(0.0, ge=-0.1, le=0.5)
    forwards: dict[str, float] | None = None
    exact: bool = Field(True, description="Monte Carlo pass that makes the forward-variance curve exact")
    passes: int = Field(1, ge=1, le=2, description="exact passes (2 = tighter, twice the time)")


@app.post("/v1/calibrate/rough-bergomi/curve")
def calibrate_rough_bergomi_curve(req: CurveRequest, info: dict = Depends(auth)):
    """Calibrate H, eta, rho plus a full forward-variance curve xi0(t) (one piece per maturity), made exact by a
    Monte Carlo correction on common random numbers. Also returns the model-free curve read off variance swaps.
    On synthetic multi-maturity smiles this removed a +0.02 bias in H that flat-per-maturity fitting leaves."""
    from roughcv.calibrate_curve import calibrate_curve
    n_mat = len({qq.T for qq in req.quotes})
    if n_mat > 6:
        raise HTTPException(422, "at most 6 maturities")
    n_paths = 8000
    cost = meter(info, 1, CALIBRATE_COST + (2 * req.passes * n_mat * n_paths * 256 if req.exact else 0))
    try:
        out = calibrate_curve([qq.model_dump() for qq in req.quotes], S0=req.S0, r=req.r, q=req.q,
                              forwards=req.forwards, exact=req.exact, n_paths=n_paths, passes=req.passes)
    except ValueError as e:
        raise HTTPException(422, str(e))
    keys.charge(info["key_hash"], cost)
    return {**out, "path_steps": cost}


@app.post("/v1/audit/rough-bergomi")
def audit_rough_bergomi(req: InstantRequest, info: dict = Depends(auth)):
    """Check the instant model against exact Monte Carlo (the scheme it was trained on, 20,000 paths) at your
    parameters and strikes. Returns both implied vols, the difference, and a pass/fail verdict per strike."""
    from roughcv.audit import audit
    if len(req.strikes) > 20:
        raise HTTPException(422, "at most 20 strikes per audit")
    cost = meter(info, 20_000, 256)
    try:
        out = audit(_surrogate(), req.H, req.eta, req.rho, req.xi, req.T, req.strikes, S0=req.S0, r=req.r)
    except ValueError as e:
        raise HTTPException(422, str(e))
    keys.charge(info["key_hash"], cost)
    return {**out, "path_steps": cost}


# ---------------------------------------------------------------- Heston and SABR (exact, no AI model needed)
class HestonRequest(BaseModel):
    kappa: float = Field(1.5, gt=0, le=20, description="mean-reversion speed")
    theta: float = Field(0.04, gt=0, le=2, description="long-run variance")
    sigma: float = Field(0.6, gt=0, le=5, description="vol of variance")
    rho: float = Field(-0.7, gt=-1, lt=1)
    v0: float = Field(0.03, gt=0, le=2, description="initial variance")
    S0: float = Field(1.0, gt=0)
    r: float = Field(0.0, ge=-0.1, le=0.5)
    q: float = Field(0.0, ge=-0.1, le=0.5)
    T: float = Field(0.5, gt=0, le=30)
    strikes: list[float] = Field([0.9, 1.0, 1.1], min_length=1, max_length=200)
    payoff: Literal["call", "put"] = "call"


class SabrRequest(BaseModel):
    alpha: float = Field(0.25, gt=0, le=5)
    beta: float = Field(1.0, ge=0, le=1)
    rho: float = Field(-0.4, gt=-1, lt=1)
    nu: float = Field(0.8, gt=0, le=10)
    S0: float = Field(1.0, gt=0)
    r: float = Field(0.0, ge=-0.1, le=0.5)
    q: float = Field(0.0, ge=-0.1, le=0.5)
    T: float = Field(1.0, gt=0, le=30)
    strikes: list[float] = Field([0.9, 1.0, 1.1], min_length=1, max_length=200)
    payoff: Literal["call", "put"] = "call"


class ClassicCalibrateRequest(BaseModel):
    quotes: list[Quote] = Field(..., min_length=4, max_length=400)
    S0: float = Field(1.0, gt=0)
    r: float = Field(0.0, ge=-0.1, le=0.5)
    q: float = Field(0.0, ge=-0.1, le=0.5)
    forwards: dict[str, float] | None = None
    beta: float = Field(1.0, ge=0, le=1, description="SABR only: fixed beta")


CLASSIC_COST_PER_STRIKE = 500


def _classic_out(K, iv, F, T, r, kind, t0, model, cost):
    from roughcv.classic import black_price
    df = math.exp(-r * T)
    pr = black_price(F, K, T, iv, df, kind).tolist()
    # exact formulas: no model error band, so low = high = value (keeps the response shape of /v1/instant/*)
    return {"model": model, "strikes": K.tolist(), "iv": iv.tolist(), "iv_low": iv.tolist(), "iv_high": iv.tolist(),
            "price": pr, "price_low": pr, "price_high": pr,
            "latency_ms": round(1000 * (time.perf_counter() - t0), 2), "path_steps": cost}


@app.post("/v1/instant/heston")
def instant_heston(req: HestonRequest, info: dict = Depends(auth)):
    """Exact Heston prices and implied vols (semi-closed form, Lewis formula; matches QuantLib's
    AnalyticHestonEngine to 1e-10). Milliseconds for up to 200 strikes."""
    from roughcv.classic import heston_iv
    K = np.asarray(req.strikes, dtype=float)
    if np.any(K <= 0):
        raise HTTPException(422, "strikes must be positive")
    cost = meter(info, len(K), CLASSIC_COST_PER_STRIKE)
    t0 = time.perf_counter()
    F = req.S0 * math.exp((req.r - req.q) * req.T)
    iv = heston_iv(F, K, req.T, req.kappa, req.theta, req.sigma, req.rho, req.v0)
    keys.charge(info["key_hash"], cost)
    return _classic_out(K, iv, F, req.T, req.r, req.payoff, t0, "heston-exact", cost)


@app.post("/v1/instant/sabr")
def instant_sabr(req: SabrRequest, info: dict = Depends(auth)):
    """SABR implied vols and prices by the Hagan et al. (2002) formula."""
    from roughcv.classic import sabr_iv
    K = np.asarray(req.strikes, dtype=float)
    if np.any(K <= 0):
        raise HTTPException(422, "strikes must be positive")
    cost = meter(info, len(K), CLASSIC_COST_PER_STRIKE)
    t0 = time.perf_counter()
    F = req.S0 * math.exp((req.r - req.q) * req.T)
    iv = sabr_iv(F, K, req.T, req.alpha, req.beta, req.rho, req.nu)
    keys.charge(info["key_hash"], cost)
    return _classic_out(K, iv, F, req.T, req.r, req.payoff, t0, "sabr-hagan2002", cost)


@app.post("/v1/calibrate/heston")
def calibrate_heston_ep(req: ClassicCalibrateRequest, info: dict = Depends(auth)):
    """Fit Heston (kappa, theta, sigma, rho, v0) to your quotes across maturities, with standard errors."""
    from roughcv.classic import calibrate_heston
    if len({qq.T for qq in req.quotes}) > 12:
        raise HTTPException(422, "at most 12 maturities")
    cost = meter(info, 1, CALIBRATE_COST)
    try:
        out = calibrate_heston([qq.model_dump() for qq in req.quotes], S0=req.S0, r=req.r, q=req.q, forwards=req.forwards)
    except ValueError as e:
        raise HTTPException(422, str(e))
    keys.charge(info["key_hash"], cost)
    return {**out, "path_steps": cost}


@app.post("/v1/calibrate/sabr")
def calibrate_sabr_ep(req: ClassicCalibrateRequest, info: dict = Depends(auth)):
    """Fit SABR (alpha, rho, nu) per maturity with fixed beta."""
    from roughcv.classic import calibrate_sabr
    cost = meter(info, 1, CALIBRATE_COST // 5)
    try:
        out = calibrate_sabr([qq.model_dump() for qq in req.quotes], S0=req.S0, r=req.r, q=req.q,
                             forwards=req.forwards, beta=req.beta)
    except ValueError as e:
        raise HTTPException(422, str(e))
    keys.charge(info["key_hash"], cost)
    return {**out, "path_steps": cost}


@app.post("/v1/calibrate/rough-heston")
def calibrate_rough_heston_ep(req: ClassicCalibrateRequest, info: dict = Depends(auth)):
    """Fit rough Heston (H, lam, theta, nu, rho, V0) to your quotes with the instant rough Heston model."""
    from roughcv.calibrate_rheston import calibrate_rough_heston
    if len({qq.T for qq in req.quotes}) > 12:
        raise HTTPException(422, "at most 12 maturities")
    cost = meter(info, 1, CALIBRATE_COST)
    try:
        out = calibrate_rough_heston([qq.model_dump() for qq in req.quotes], S0=req.S0, r=req.r, q=req.q,
                                     forwards=req.forwards)
    except ValueError as e:
        raise HTTPException(422, str(e))
    keys.charge(info["key_hash"], cost)
    return {**out, "path_steps": cost}


# ---------------------------------------------------------------- keyless demo
# The instant model costs microseconds, so the landing page can call it without a key.
# Per-IP sliding-window limit keeps the free host safe; Monte Carlo endpoints still need a key.
_DEMO_HITS: dict[str, list[float]] = {}
DEMO_LIMIT, DEMO_WINDOW = 120, 60.0  # requests per IP per minute


class DemoRequest(InstantRequest):
    strikes: list[float] = Field([0.8, 0.9, 1.0, 1.1, 1.2], min_length=1, max_length=81)


@app.post("/v1/demo/instant-smile", include_in_schema=False)
def demo_instant_smile(req: DemoRequest, request: Request):
    ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0].strip()
    now = time.monotonic()
    hits = [t for t in _DEMO_HITS.get(ip, []) if now - t < DEMO_WINDOW]
    if len(hits) >= DEMO_LIMIT:
        raise HTTPException(429, "demo rate limit: get a free API key for more")
    hits.append(now)
    _DEMO_HITS[ip] = hits
    if len(_DEMO_HITS) > 10_000:  # bound memory
        _DEMO_HITS.clear()
    if any(k <= 0 for k in req.strikes):
        raise HTTPException(422, "strikes must be positive")
    t0 = time.perf_counter()
    try:
        out = _surrogate().price(req.H, req.eta, req.rho, req.xi, req.T, req.strikes, S0=req.S0, r=req.r,
                                 kind=req.payoff, level=req.level)
    except ValueError as e:
        raise HTTPException(422, str(e))
    res = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in out.items()}
    return {"model": "rbergomi-surrogate-v4", **res, "latency_ms": round(1000 * (time.perf_counter() - t0), 2)}


@app.get("/v1/usage")
def get_usage(info: dict = Depends(auth)):
    u = keys.usage(info["key_hash"])
    plan = keys.PLANS[info["plan"]]
    return {**u, "plan": info["plan"], "quota_path_steps": plan["quota"], "max_paths_per_request": plan["max_paths"]}


_PLAYGROUND = __import__("pathlib").Path(__file__).with_name("static") / "playground.html"


@app.get("/playground", include_in_schema=False)
def playground():
    from fastapi.responses import HTMLResponse
    return HTMLResponse(_PLAYGROUND.read_text(encoding="utf-8"))


_STATIC = _PLAYGROUND.parent


@app.get("/roughcv.js", include_in_schema=False)
def js_client():
    """The JavaScript client (ES module)."""
    from fastapi.responses import FileResponse
    return FileResponse(_STATIC / "roughcv.js", media_type="text/javascript")


@app.get("/terminal", include_in_schema=False)
@app.get("/monitor", include_in_schema=False)
def monitor_page():
    from fastapi.responses import HTMLResponse
    return HTMLResponse((_STATIC / "monitor.html").read_text(encoding="utf-8"))


@app.get("/accuracy", include_in_schema=False)
def accuracy_page():
    from fastapi.responses import HTMLResponse
    return HTMLResponse((_STATIC / "accuracy.html").read_text(encoding="utf-8"))


@app.get("/benchmarks", include_in_schema=False)
def benchmarks_page():
    from fastapi.responses import HTMLResponse
    return HTMLResponse((_STATIC / "benchmarks.html").read_text(encoding="utf-8"))


@app.get("/live_fx.js", include_in_schema=False)
def live_fx_js():
    from fastapi.responses import FileResponse
    return FileResponse(_STATIC / "live_fx.js", media_type="application/javascript")


@app.get("/result_fx.js", include_in_schema=False)
def result_fx_js():
    from fastapi.responses import FileResponse
    return FileResponse(_STATIC / "result_fx.js", media_type="application/javascript")


@app.get("/result_fx2.js", include_in_schema=False)
def result_fx2_js():
    from fastapi.responses import FileResponse
    return FileResponse(_STATIC / "result_fx2.js", media_type="application/javascript")


@app.get("/benchmarks.json", include_in_schema=False)
def benchmarks_json():
    from fastapi.responses import FileResponse
    return FileResponse(_STATIC / "benchmarks.json", media_type="application/json")


@app.get("/benchmarks.csv", include_in_schema=False)
def benchmarks_csv():
    from fastapi.responses import FileResponse
    return FileResponse(_STATIC / "benchmarks.csv", media_type="text/csv", filename="roughcv_benchmarks.csv")


_HOME = _PLAYGROUND.with_name("index.html")
SITE_URL = os.environ.get("ROUGHCV_SITE_URL", "https://roughcv.onrender.com").rstrip("/")


@app.get("/", include_in_schema=False)
def root():
    from fastapi.responses import HTMLResponse
    html = _HOME.read_text(encoding="utf-8")
    token = os.environ.get("GOOGLE_SITE_VERIFICATION", "").strip()
    if token and all(c.isalnum() or c in "-_" for c in token):
        html = html.replace("<!--GSC_VERIFICATION-->", f'<meta name="google-site-verification" content="{token}">')
    return HTMLResponse(html)


@app.get("/robots.txt", include_in_schema=False)
def robots():
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(f"User-agent: *\nAllow: /\nDisallow: /v1/\nSitemap: {SITE_URL}/sitemap.xml\n")


@app.get("/sitemap.xml", include_in_schema=False)
def sitemap():
    from fastapi.responses import Response
    urls = "".join(f"<url><loc>{SITE_URL}{p}</loc></url>" for p in ("/", "/playground", "/terminal", "/monitor", "/benchmarks", "/accuracy", "/docs"))
    return Response(f'<?xml version="1.0" encoding="UTF-8"?><urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">{urls}</urlset>',
                    media_type="application/xml")


@app.get("/health")
def health():
    return {"status": "ok", "version": roughcv.__version__, "seeded_keys": SEEDED_KEYS}
