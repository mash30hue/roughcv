"""Longstaff-Schwartz (LSMC) pricing for Bermudan and American options.

Works with any model whose ``simulate(n_paths, rng)`` returns a dict with
``S`` (shape ``(n_paths, n_steps + 1)``) and ``t`` (shape ``(n_steps + 1,)``).
Continuation regressions are fitted on an independent pilot sample and frozen
before evaluating on fresh paths, yielding a low-biased price with an honest
standard error. (Drafted with Gemini, reviewed.)

``cv_width > 0`` adds stopped neural-integrand control variates
(``roughcv.neural.neural_hedge_features`` stopped at the exercise time): mean zero by
optional stopping, so the price stays unbiased for the frozen policy.

The model's simulated S must be risk-neutral with the same rate ``r`` used for
discounting; Heston and RoughHeston in roughcv simulate with zero rate, so use r=0 with them.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


@dataclass
class AmericanResult:
    price: float
    stderr: float
    exercise_boundary: np.ndarray   # median S at exercise per exercise date (nan if none)
    exercise_times: np.ndarray      # exercise dates matching exercise_boundary
    european_price: float           # European price on the same test paths
    european_stderr: float
    plain_price: float | None = None   # LSMC price without control variates (same paths)
    plain_stderr: float | None = None
    policy: dict | None = None         # frozen exercise policy, for roughcv.american_dual

    @property
    def ci95(self) -> tuple[float, float]:
        return self.price - 1.96 * self.stderr, self.price + 1.96 * self.stderr


def _basis_matrix(x: np.ndarray, basis: str, degree: int) -> np.ndarray:
    """Evaluate basis functions of degree 0..``degree`` at scaled spot ``x``."""
    n = len(x)
    Phi = np.empty((n, degree + 1), dtype=float)
    if basis == "laguerre":
        w = np.exp(-0.5 * np.clip(x, 0.0, 100.0))
        L_prev = np.ones(n, dtype=float)
        Phi[:, 0] = w * L_prev
        if degree >= 1:
            L_curr = 1.0 - x
            Phi[:, 1] = w * L_curr
            for k in range(2, degree + 1):
                L_next = ((2.0 * k - 1.0 - x) * L_curr - (k - 1.0) * L_prev) / k
                Phi[:, k] = w * L_next
                L_prev, L_curr = L_curr, L_next
    elif basis in ("power", "monomial"):
        Phi[:, 0] = 1.0
        for k in range(1, degree + 1):
            Phi[:, k] = Phi[:, k - 1] * x
    elif basis == "hermite":
        z = x - 1.0
        H_prev = np.ones(n, dtype=float)
        Phi[:, 0] = H_prev
        if degree >= 1:
            H_curr = z
            Phi[:, 1] = H_curr
            for k in range(2, degree + 1):
                H_next = z * H_curr - (k - 1.0) * H_prev
                Phi[:, k] = H_next
                H_prev, H_curr = H_curr, H_next
    else:
        raise ValueError(f"Unknown basis {basis!r}; expected 'laguerre', 'power', or 'hermite'")
    return Phi


def _fit_policy(S, t, ex_idx, payoff_fn, r, basis, degree, scale):
    """Backward induction on the fitting sample; returns regression coefficients per exercise date."""
    n_ex = len(ex_idx)
    coeffs: list[np.ndarray | None] = [None] * n_ex
    cf = np.asarray(payoff_fn(S[:, ex_idx[-1]]), dtype=float).copy()
    for m in range(n_ex - 2, -1, -1):
        dt = float(t[ex_idx[m + 1]] - t[ex_idx[m]])
        cf *= np.exp(-r * dt)
        S_m = S[:, ex_idx[m]]
        imm = np.asarray(payoff_fn(S_m), dtype=float)
        itm = imm > 0.0
        if np.sum(itm) > degree + 1:
            Phi = _basis_matrix(S_m[itm] / scale, basis, degree)
            beta, *_ = np.linalg.lstsq(Phi, cf[itm], rcond=None)
            cont = Phi @ beta
            coeffs[m] = beta
            ex_mask = imm[itm] >= cont
            itm_idx = np.flatnonzero(itm)
            cf[itm_idx[ex_mask]] = imm[itm_idx[ex_mask]]
    return coeffs


def _evaluate_policy(S, t, ex_idx, payoff_fn, coeffs, r, basis, degree, scale):
    """Apply the frozen policy on an independent sample. Returns (pv, boundary, stop_idx)."""
    n_paths = S.shape[0]
    n_ex = len(ex_idx)
    alive = np.ones(n_paths, dtype=bool)
    pv = np.zeros(n_paths, dtype=float)
    stop = np.full(n_paths, ex_idx[-1], dtype=int)
    boundary = np.full(n_ex, np.nan, dtype=float)
    for m in range(n_ex - 1):
        if not np.any(alive):
            break
        beta = coeffs[m]
        if beta is None:
            continue
        S_m = S[:, ex_idx[m]]
        imm = np.asarray(payoff_fn(S_m), dtype=float)
        cand = alive & (imm > 0.0)
        if not np.any(cand):
            continue
        cont = _basis_matrix(S_m[cand] / scale, basis, degree) @ beta
        ex_local = imm[cand] >= cont
        if np.any(ex_local):
            ex_paths = np.flatnonzero(cand)[ex_local]
            pv[ex_paths] = np.exp(-r * float(t[ex_idx[m]])) * imm[ex_paths]
            alive[ex_paths] = False
            stop[ex_paths] = ex_idx[m]
            boundary[m] = float(np.median(S_m[ex_paths]))
    if np.any(alive):
        S_T = S[alive, ex_idx[-1]]
        imm_T = np.asarray(payoff_fn(S_T), dtype=float)
        pv[alive] = np.exp(-r * float(t[ex_idx[-1]])) * imm_T
        itm_T = imm_T > 0.0
        if np.any(itm_T):
            boundary[-1] = float(np.median(S_T[itm_T]))
    return pv, boundary, stop


def price_american(model, payoff_fn: Callable[[np.ndarray], np.ndarray], n_fit: int = 20_000,
                   n_test: int = 20_000, exercise_every: int = 1, basis: str = "laguerre", degree: int = 3,
                   r: float = 0.0, seed: int = 0, cv_width: int = 0) -> AmericanResult:
    """Price a Bermudan/American option via Longstaff-Schwartz Monte Carlo.

    With ``cv_width > 0``, a third independent sample fits the control-variate coefficients
    for the stopped neural features, which are then applied on the test sample."""
    if exercise_every < 1:
        raise ValueError("exercise_every must be >= 1")
    rng = np.random.default_rng(seed)
    sim_fit = model.simulate(n_fit, rng)
    S_fit, t = sim_fit["S"], np.asarray(sim_fit["t"], dtype=float)
    n_steps = S_fit.shape[1] - 1
    ex_idx = np.arange(exercise_every, n_steps + 1, exercise_every, dtype=int)
    if len(ex_idx) == 0 or ex_idx[-1] != n_steps:
        ex_idx = np.append(ex_idx, n_steps)
    scale = float(np.mean(S_fit[:, 0])) or 1.0
    coeffs = _fit_policy(S_fit, t, ex_idx, payoff_fn, r=r, basis=basis, degree=degree, scale=scale)

    def run(sim):
        return _evaluate_policy(sim["S"], t, ex_idx, payoff_fn, coeffs, r=r, basis=basis, degree=degree, scale=scale)

    beta_cv = None
    if cv_width > 0:
        from .estimator import fit_coefficients
        from .neural import neural_hedge_features
        sim_cv = model.simulate(n_fit, rng)
        pv_cv, _, stop_cv = run(sim_cv)
        X_cv, mu = neural_hedge_features(sim_cv, cv_width, r=r, stop_idx=stop_cv)
        beta_cv = fit_coefficients(pv_cv, X_cv, mu)

    sim_test = model.simulate(n_test, rng)
    S_test = sim_test["S"]
    pv, boundary, stop = run(sim_test)
    plain_price, plain_se = float(pv.mean()), float(pv.std(ddof=1) / np.sqrt(n_test))
    if beta_cv is not None:
        from .neural import neural_hedge_features
        X, _ = neural_hedge_features(sim_test, cv_width, r=r, stop_idx=stop)
        pv = pv - X @ beta_cv
    euro_pv = np.exp(-r * float(t[n_steps])) * np.asarray(payoff_fn(S_test[:, n_steps]), dtype=float)
    return AmericanResult(
        price=float(pv.mean()), stderr=float(pv.std(ddof=1) / np.sqrt(n_test)),
        exercise_boundary=boundary, exercise_times=t[ex_idx],
        european_price=float(euro_pv.mean()), european_stderr=float(euro_pv.std(ddof=1) / np.sqrt(n_test)),
        plain_price=plain_price, plain_stderr=plain_se,
        policy={"r": r, "ex_idx": ex_idx, "coeffs": coeffs, "basis": basis, "degree": degree, "scale": scale},
    )
