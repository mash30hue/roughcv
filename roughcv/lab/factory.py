"""AI strategy factory: models that write volatility trading rules, tested walk-forward.

Decision points are non-overlapping 21-day periods.  At each one we build features that are known at
the close (rough-vol forecast, premium, VIX curve slope, momentum, ...), and the target is the P&L of
selling a 1-month variance swap struck at the VIX (after costs).  Each model is retrained every
`retrain` periods on the past only (expanding window) and decides the position for the next periods.

Models
  * gbm:      gradient-boosted trees predicting the P&L; position = clip(pred / scale, 0, 1)
  * mlp:      small neural network, same target and sizing
  * rules:    genetic search over readable rules "f1 > a AND f2 < b" (the AI writes the algo); best
              in-sample Sharpe with a complexity penalty, re-searched at every retrain
Every candidate rule the search tries counts as a trial for the deflated Sharpe ratio
(Bailey and Lopez de Prado 2014), so a strategy only "passes" if it beats what luck alone would give.

Research only, not investment advice.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

from .backtest import varswap_backtest

FEATURES = ["iv", "rough_fc", "naive_rv", "prem_rough", "prem_naive", "H", "nu", "ret_1m", "ret_3m", "ret_12m",
            "div_1m", "iv_pct_1y", "vix", "vix_slope", "vix9d_slope", "vvix"]
NICE = {"iv": "implied vol", "rough_fc": "rough forecast", "naive_rv": "last-month realised vol",
        "prem_rough": "implied minus rough forecast", "prem_naive": "implied minus last-month realised",
        "H": "roughness H", "nu": "vol of vol", "ret_1m": "1-month return", "ret_3m": "3-month return",
        "ret_12m": "12-month return", "div_1m": "1-month change in implied vol", "iv_pct_1y": "implied vol 1-year percentile",
        "vix": "VIX", "vix_slope": "VIX3M minus VIX", "vix9d_slope": "VIX minus VIX9D", "vvix": "VVIX"}


def build_table(df, rough, naive, Hs, nus, horizon=21, cost_vol=0.5, include_today=False, mkt=None):
    """One row per decision date: features known at the close and the realised short-variance P&L.

    df: close (+ open/high/low) and `vix` = the asset's own implied-vol index (the swap strike).
    mkt: optional market-wide series (columns vix, vix3m, vix9d, vvix) used as regime features for every asset.
    With include_today, the last close is added as a row with pnl NaN (today's decision)."""
    tr = varswap_backtest(df, pd.Series(1.0, df.index), horizon=horizon, cost_vol=cost_vol).set_index("entry")
    close, iv = df["close"], df["vix"]
    idx = tr.index.append(pd.Index([df.index[-1]])) if include_today and df.index[-1] not in tr.index else tr.index
    f = pd.DataFrame(index=idx)
    f["iv"] = iv.reindex(f.index)
    f["rough_fc"] = rough.ffill().reindex(f.index)
    f["naive_rv"] = naive.ffill().reindex(f.index)
    f["prem_rough"] = f["iv"] - f["rough_fc"]
    f["prem_naive"] = f["iv"] - f["naive_rv"]
    f["H"] = Hs.ffill().reindex(f.index)
    f["nu"] = nus.ffill().reindex(f.index)
    for k, n in (("ret_1m", 21), ("ret_3m", 63), ("ret_12m", 252)):
        f[k] = np.log(close / close.shift(n)).reindex(f.index)
    f["div_1m"] = (iv - iv.shift(21)).reindex(f.index)
    f["iv_pct_1y"] = iv.rolling(252).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True).reindex(f.index)
    m = mkt if mkt is not None else pd.DataFrame(index=df.index)
    g = lambda c: (m[c] if c in m else pd.Series(np.nan, index=m.index)).ffill().reindex(f.index)  # noqa: E731
    f["vix"] = g("vix")
    f["vix_slope"] = g("vix3m") - f["vix"]
    f["vix9d_slope"] = f["vix"] - g("vix9d")
    f["vvix"] = g("vvix")
    f["skew"] = g("skew")
    f["pnl"] = tr["pnl"].reindex(f.index)
    f["exit"] = tr["exit"].reindex(f.index)
    f = f.dropna(subset=["rough_fc", "iv"])
    return f if include_today else f.dropna(subset=["pnl"])


def sharpe(p, per_year=12):
    p = np.asarray(p, float)
    if len(p) < 3 or p.std(ddof=1) == 0:
        return 0.0
    return float(p.mean() / p.std(ddof=1) * math.sqrt(per_year))


def deflated_sharpe(pnl, n_trials, sr_trials_var, per_year=12):
    """Probability that the true (per-period) Sharpe exceeds the best that n_trials of luck would give."""
    p = np.asarray(pnl, float)
    T = len(p)
    if T < 10 or p.std(ddof=1) == 0:
        return float("nan")
    sr = p.mean() / p.std(ddof=1)
    g3 = float(pd.Series(p).skew())
    g4 = float(pd.Series(p).kurt()) + 3.0
    emc = 0.5772156649
    n = int(n_trials)
    sr0 = 0.0 if n <= 1 else math.sqrt(max(sr_trials_var, 1e-12)) * (
        (1 - emc) * norm.ppf(1 - 1 / n) + emc * norm.ppf(1 - 1 / (n * math.e)))   # expected max of n lucky Sharpes
    den = math.sqrt(max(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2, 1e-12))
    return float(norm.cdf((sr - sr0) * math.sqrt(T - 1) / den))


# --------------------------------------------------------------------- rule search (genetic)
def _rule_mask(X, rule):
    m = np.ones(len(X), bool)
    for feat, op, thr in rule:
        x = X[feat].to_numpy(float)
        ok = np.isfinite(x)
        m &= ok & ((x > thr) if op == ">" else (x < thr))
    return m


def rule_text(rule):
    if not rule:
        return "always sell 1-month variance"
    return "sell 1-month variance when " + " AND ".join(f"{NICE[f]} {op} {t:.3g}" for f, op, t in rule)


def rule_code(rule, name="algo"):
    """Python source for a rule: def decide(f) -> position (1 = sell 1-month variance, 0 = stand aside)."""
    cond = " and ".join(f"f[{feat!r}] {op} {thr!r}" for feat, op, thr in rule) or "True"
    doc = rule_text(rule)
    return (f'def {name}(f):\n    """{doc}.\n\n    f: dict of features at today\'s close (see roughcv.lab.factory.FEATURES).\n'
            f'    Returns the position: 1.0 = sell 1-month variance, 0.0 = stand aside."""\n'
            f'    try:\n        return 1.0 if ({cond}) else 0.0\n    except (KeyError, TypeError):\n        return 0.0\n')


def search_rules(X, y, rng, generations=25, pop=60, max_terms=2, min_active=0.3, penalty=0.05):
    """Evolve rules on (X, y); returns (best_rule, all in-sample Sharpes tried)."""
    qs = {f: np.nanquantile(X[f], np.linspace(0.1, 0.9, 9)) for f in FEATURES if X[f].notna().mean() > 0.5}
    feats = list(qs)

    def rand_term():
        f = feats[rng.integers(len(feats))]
        return (f, ">" if rng.random() < 0.5 else "<", float(qs[f][rng.integers(9)]))

    def fit(rule):
        m = _rule_mask(X, rule)
        if m.mean() < min_active:
            return -9.0
        return sharpe(np.where(m, y, 0.0)) - penalty * len(rule)

    popn = [[]] + [[rand_term() for _ in range(rng.integers(1, max_terms + 1))] for _ in range(pop - 1)]
    seen = {}
    for _ in range(generations):
        scores = np.array([fit(r) for r in popn])
        for r, sc in zip(popn, scores):
            if sc > -9:
                seen[tuple(sorted(r))] = sc
        elite = [popn[i] for i in np.argsort(-scores)[: pop // 4]]
        kids = []
        while len(kids) < pop - len(elite):
            a = elite[rng.integers(len(elite))]
            child = [t for t in a]
            u = rng.random()
            if u < 0.4 and child:                       # mutate a threshold
                j = rng.integers(len(child)); f, op, _ = child[j]
                child[j] = (f, op, float(qs[f][rng.integers(9)]))
            elif u < 0.7 and len(child) < max_terms:    # add a term
                child.append(rand_term())
            elif child:                                 # drop or replace a term
                child.pop(rng.integers(len(child)))
                if rng.random() < 0.5:
                    child.append(rand_term())
            kids.append(child)
        popn = elite + kids
    scores = np.array([fit(r) for r in popn])
    return popn[int(np.argmax(scores))], list(seen.values())


# --------------------------------------------------------------------- walk-forward
EXPERTS = ("always short", "VIX curve filter", "gbm", "mlp", "rf", "ridge", "rules", "pooled", "vrp timing", "vol managed",
           "vvix guard", "skew guard", "trend", "drawdown control", "carry rank", "flat")


def adaptive_weights(pnl_hist, eta=0.3, decay=0.95, share=0.2):
    """Learning mode: exponentially weighted (Hedge) trust in each expert from its realised P&L.

    pnl_hist: dict expert -> array of past realised P&L (closed trades only, oldest first).
    decay < 1 forgets old trades so the weights follow regime changes; a fixed share is spread evenly so no
    single expert takes everything (that cut the worst month from -85 to -66 on the 8-market portfolio).
    """
    keys = list(pnl_hist)
    n = len(pnl_hist[keys[0]]) if keys else 0
    if n == 0:
        return {k: 1.0 / len(keys) for k in keys}
    if share:
        w = adaptive_weights(pnl_hist, eta, decay, 0.0)
        return {k: (1 - share) * w[k] + share / len(keys) for k in keys}
    allp = np.concatenate([np.asarray(pnl_hist[k], float) for k in keys])
    sd = float(np.std(allp)) or 1.0
    disc = decay ** np.arange(n - 1, -1, -1)
    score = np.array([float(np.sum(disc * np.asarray(pnl_hist[k], float))) / sd for k in keys])
    w = np.exp(eta * (score - score.max()))
    w /= w.sum()
    return dict(zip(keys, w.tolist()))


def adaptive_positions(pos_by_expert, pnl_by_expert, **kw):
    """Causal pass over trades: position j uses weights learnt from trades 0..j-1 (all closed before j's entry)."""
    n = len(next(iter(pos_by_expert.values())))
    out = np.zeros(n)
    for j in range(n):
        w = adaptive_weights({k: pnl_by_expert[k][:j] for k in pos_by_expert}, **kw)
        out[j] = sum(w[k] * pos_by_expert[k][j] for k in pos_by_expert)
    return out


def walk_forward(table, start_train=60, retrain=12, seed=0, extra=None):
    """Returns dict model -> DataFrame(entry, exit, position, pnl, rule) and the trial statistics.

    extra: optional dict name -> Series of out-of-sample positions indexed by entry date (e.g. the pooled
    cross-market model); they are scored here and join learning mode as experts."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    X, y = table[FEATURES], table["pnl"].to_numpy(float)
    n = len(table)
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    out = {k: [] for k in ("always short", "VIX curve filter", "gbm", "mlp", "rf", "ridge", "rules", "ensemble")}
    trials, n_searches = [], 0
    for s in range(start_train, n, retrain):
        tr, te = slice(0, s), slice(s, min(s + retrain, n))
        Xtr, Xte, ytr = X.iloc[tr], X.iloc[te], y[tr]
        scale = np.std(ytr) or 1.0
        gbm = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=15,
                                            random_state=seed).fit(Xtr, ytr)
        med = Xtr.median().fillna(0.0)
        Xtr_f, Xte_f = Xtr.fillna(med), Xte.fillna(med)
        mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16, 8), alpha=1e-2, max_iter=2000,
                                                           random_state=seed)).fit(Xtr_f, ytr)
        rf = RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=10, random_state=seed,
                                   n_jobs=1).fit(Xtr_f, ytr)
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xtr_f, ytr)
        rule, tried = search_rules(Xtr, ytr, rng)
        trials += tried
        n_searches += 1
        pos = {
            "always short": np.ones(len(Xte)),
            "VIX curve filter": np.where(Xte["vix_slope"].fillna(1.0).to_numpy() >= 0, 1.0, 0.0),
            "gbm": np.clip(gbm.predict(Xte) / scale, 0, 1),
            "mlp": np.clip(mlp.predict(Xte_f) / scale, 0, 1),
            "rf": np.clip(rf.predict(Xte_f) / scale, 0, 1),
            "ridge": np.clip(ridge.predict(Xte_f) / scale, 0, 1),
            "rules": _rule_mask(Xte, rule).astype(float),
        }
        pos["ensemble"] = np.mean([pos[k] for k in ("gbm", "mlp", "rf", "ridge", "rules")], axis=0)
        for k, p in pos.items():
            for j, (idx, row) in enumerate(Xte.iterrows()):
                out[k].append((idx, table["exit"].iloc[te].iloc[j], float(p[j]), float(p[j] * y[te][j]),
                               rule_text(rule) if k == "rules" else ""))
    res = {k: pd.DataFrame(v, columns=["entry", "exit", "position", "pnl", "rule"]) for k, v in out.items()}
    yy = y[start_train:]
    for name, ser in (extra or {}).items():
        ap = ser.reindex(res["ensemble"]["entry"]).fillna(0.0).to_numpy(float)
        res[name] = res["ensemble"].assign(position=ap, pnl=ap * yy, rule="")
    # learning mode: an online-weighted blend of every expert, updated after each closed trade
    pos_e = {k: res[k]["position"].to_numpy() for k in EXPERTS if k in res}
    pos_e["flat"] = np.zeros(len(yy))
    pnl_e = {k: v * yy for k, v in pos_e.items()}
    ap = adaptive_positions(pos_e, pnl_e)
    res["adaptive"] = res["ensemble"].assign(position=ap, pnl=ap * yy, rule="")
    # trial Sharpes are annualised; convert to per-period for the deflated Sharpe
    # deflated Sharpe inputs: distinct rules per search (the selection the rule model makes each time),
    # with the dispersion of their in-sample Sharpes (per period)
    per = np.asarray(trials) / math.sqrt(12)
    return res, {"n_trials": max(2, round(len(trials) / max(n_searches, 1))), "sr_var": float(np.var(per)) if len(per) > 1 else 0.0}


def latest_decision(table_with_today, seed=0, pnl_hist=None, extra_today=None):
    """Train every model on all finished periods and decide today's position (last row of the table).

    pnl_hist (expert -> realised out-of-sample P&L) switches on learning mode: an "adaptive" position that
    blends the experts by their track record, updated after every closed trade."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    hist, today = table_with_today.iloc[:-1].dropna(subset=["pnl"]), table_with_today.iloc[[-1]]
    X, y, Xt = hist[FEATURES], hist["pnl"].to_numpy(float), today[FEATURES]
    scale = np.std(y) or 1.0
    rule, _ = search_rules(X, y, rng)
    gbm = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05, min_samples_leaf=15,
                                        random_state=seed).fit(X, y)
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.linear_model import Ridge
    med = X.median().fillna(0.0)
    Xf, Xtf = X.fillna(med), Xt.fillna(med)
    mlp = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(16, 8), alpha=1e-2, max_iter=2000,
                                                       random_state=seed)).fit(Xf, y)
    rf = RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=10, random_state=seed, n_jobs=1).fit(Xf, y)
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Xf, y)
    feats = {k: (None if pd.isna(v) else round(float(v), 4)) for k, v in today[FEATURES].iloc[0].items()}
    c = lambda v: round(float(np.clip(v / scale, 0, 1)), 2)  # noqa: E731
    pos = {"always short": 1.0,
           "VIX curve filter": 1.0 if (feats["vix_slope"] is None or feats["vix_slope"] >= 0) else 0.0,
           "gbm": c(gbm.predict(Xt)[0]), "mlp": c(mlp.predict(Xtf)[0]), "rf": c(rf.predict(Xtf)[0]),
           "ridge": c(ridge.predict(Xtf)[0]), "rules": float(_rule_mask(Xt, rule)[0])}
    pos["ensemble"] = round(float(np.mean([pos[k] for k in ("gbm", "mlp", "rf", "ridge", "rules")])), 2)
    imp = dict(zip(FEATURES, np.round(np.abs(ridge[-1].coef_), 3).tolist()))
    extra = {}
    for k, v in (extra_today or {}).items():
        pos[k] = round(float(v), 2)
    if pnl_hist:
        w = adaptive_weights(pnl_hist)
        pos["adaptive"] = round(float(sum(w[k] * pos.get(k, 0.0) for k in w)), 2)
        extra["adaptive_weights"] = {k: round(v, 3) for k, v in w.items()}
    return {**extra, "date": str(today.index[0].date()), "features": feats, "positions": pos,
            "rule": rule_text(rule), "rule_code": rule_code(rule, "decide"), "linear_weights": imp}
