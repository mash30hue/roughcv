# Greeks and calibration (AI model)

Both features run on the instant rough Bergomi model, so they take milliseconds rather than
minutes. They inherit its range (H 0.02 to 0.45, rho -0.95 to 0.5, maturities 1 week to 2 years);
anything outside is refused or excluded, never extrapolated.

## Greeks

`POST /v1/instant/rough-bergomi/greeks` (same body as `/v1/instant/rough-bergomi`) returns, per strike:

| Field | Meaning |
|---|---|
| `delta`, `gamma` | spot sensitivities; the smile moves with the forward (sticky moneyness), so delta includes the skew term |
| `vega_xi` | dP/dxi (forward variance level) |
| `dP_dH`, `dP_deta`, `dP_drho` | sensitivities to the rough-volatility parameters |
| `theta` | -dP/dT per year, at fixed strike |
| `skew` | d(implied vol)/d(log strike) |
| `vega_iv` | Black vega dP/d(implied vol) |

Gradients are exact: they are backpropagated through the networks in float64 (not finite
differences). Because a network trained on price levels need not have accurate derivatives, we
checked the model's dσ/dH, dσ/deta and dσ/drho against Monte Carlo bump-and-reprice with common
random numbers (48 parameter sets, 100,000 paths, 2,048 steps, 4,890 strike-maturity points): correlations
0.9988, 0.9998 and 0.9999, median relative differences 3.3%, 0.9% and 0.7%
(`surrogate/check_greeks.py`).

```python
from roughcv.surrogate import default
g = default().greeks(H=0.1, eta=1.9, rho=-0.9, xi=0.04, T=0.5, strikes=[90, 100, 110], S0=100, r=0.03, kind="put")
print(g["delta"], g["gamma"], g["dP_dH"])
```

## Calibration to market quotes

`POST /v1/calibrate/rough-bergomi` fits (H, eta, rho, xi) to your quotes:

```python
import httpx
quotes = [{"T": 0.25, "K": 95.0, "iv": 0.231}, {"T": 0.25, "K": 100.0, "iv": 0.205},
          {"T": 1.0, "K": 90.0, "price": 4.12, "kind": "put"}, {"T": 1.0, "K": 110.0, "iv": 0.181, "spread": 0.004}]
r = httpx.post("https://roughcv.onrender.com/v1/calibrate/rough-bergomi", headers={"X-API-Key": KEY},
               json={"quotes": quotes, "S0": 100.0, "r": 0.04, "q": 0.01})
fit = r.json()
```

Each quote needs `T`, `K` and either `iv` or a discounted `price` (with `kind`). Optional `spread` is
the bid-ask half-width in vol units (default 0.005). Give `forwards` per maturity if you have them,
otherwise F = S0 exp((r - q) T). `xi_mode="per_maturity"` fits one forward-variance level per
maturity (a first-order approximation to a forward-variance curve: fine when the term structure is
mild, biased under steep backwardation).

**Method.** Weighted least squares in implied vol, weights 1/sqrt(spread² + model error²) where the
model error is the AI model's own 68% conformal half-width. The optimiser works in
(H, log(eta T̄^H), atanh rho, log xi) with T̄ the geometric-mean maturity: at a single maturity only
eta T^H is identified, so this decouples H from eta. Four Sobol starts, analytic Jacobian.
High-vol markets (crypto) are fitted on a slower clock and mapped back exactly, using the model's
invariance T → cT, xi → xi/c, eta → eta c^-H (`time_scale` in the output).

**Error bars.** H gets a profile-likelihood 95% interval (`H_interval95`: refit the other parameters
at each H and find where the fit becomes significantly worse); the others get Jacobian standard errors scaled by max(1, reduced chi-square).
`corr_H_eta` shows how entangled H and eta are.

**Diagnostics.** `quotes[]` has model vol, residual and the model's 95% band per quote; quotes the
model cannot price are listed with `excluded` and a reason. `warnings` flags one-maturity fits,
maturities spanning less than a factor of 2, parameters on the edge of the range, and butterfly
arbitrage in the fitted smile.

**Accuracy.** On 45 noise-free surfaces priced independently of the training runs (200,000 paths), median
absolute errors were H 0.002, eta 0.005, rho 0.001 and xi 0.1% (`python benchmarks/run.py surrogate`). A fit takes about
a second on one core.

**How far to trust the H interval.** With random quote noise added to independent prices, the 95% interval contained
the true H in 92.5% of 147 fits, slightly less than it should. Most misses were narrow, and they were more common for H below 0.05
(8 of 10 covered). Treat the interval as a little too short, and an H below 0.05 with extra care.

!!! note "Fixed in 1.9"
    Earlier versions could return exactly H = 0.12 when the data pointed slightly elsewhere, because the quote weights
    changed during the fit. They also often gave no interval when H was sharply determined. Both are fixed.

## Live market smiles

The home page shows rough Bergomi fitted every hour to world index options (S&P 500,
Nasdaq-100, developed ex-US and emerging-markets ETFs), commodity ETF options (gold, silver, crude
oil) and bitcoin and ether options. A scheduled GitHub Actions job (`live/fetch_calibrate.py`)
fetches free, unofficial data (Yahoo Finance, delayed; Deribit's public API for crypto), calibrates,
and publishes only the fitted parameters, the fitted smiles and market implied vols to the
`live-data` branch. It is a demonstration, not a trading signal.

## Which quotes drive the fit (calibration Jacobians)

Every used quote in the response carries `sensitivity_per_vol_pt`: how much each fitted parameter moves if that
quote's implied vol moves by 1 vol point, with all other quotes fixed. It comes from the implicit function
theorem at the optimum (Gauss-Newton form, d params / d iv = (J'J)^-1 J' W), so it costs nothing extra.
`H_driven_by` lists the five quotes with the largest effect on H. Checked against bump-and-recalibrate
finite differences: agreement within 1 to 4% (the small gap is the neglected residual-curvature term).
Use it to see which strikes actually identify roughness, to size hedges of the fit itself, and to spot a
single stale quote that is moving H.

## Bayesian calibration (posterior over the parameters)

`POST /v1/calibrate/rough-bergomi/bayes` returns the full posterior over (H, eta, rho, xi) instead of one best fit:
medians, 90% intervals, correlations, 200 posterior draws, and 90% posterior-predictive implied-vol bands on your
strikes. Likelihood: residuals scaled by quote spread and the surrogate's own error band, tempered by the reduced
chi-square when the model misfits. Sampler: Metropolis with the Laplace covariance as proposal, started at the best fit.

Validation (`surrogate/check_bayes.py`, 40 synthetic smiles, 3 maturities x 9 strikes, 0.3 vol pt quote noise):
the true parameters fell inside the 90% intervals for H 95%, eta 88%, rho 90%, xi 85% of fits, close to the target
given only 40 fits. These smiles come from the instant model itself, so model error is not tested here. Use the draws to price exotics under parameter uncertainty: run the Monte Carlo
endpoint on a few dozen draws and take quantiles, which gives a model-uncertainty reserve rather than a single price.

## Exact forward-variance curve (`/v1/calibrate/rough-bergomi/curve`)

Real surfaces have a term structure, so a single flat forward variance is a toy assumption.
In rough Bergomi \(E[V_t]=\xi_0(t)\), hence the variance-swap level of each maturity,
\(w(T)=\int_0^T\xi_0=2\int \mathrm{OTM}(k)e^{-k}\,dk\), is fixed by the smile with no model at all.

The endpoint fits \(H,\eta,\rho\) together with one piece of \(\xi_0(t)\) per maturity, then makes the curve
**exact**: at the optimum, Monte Carlo prices every maturity twice on the same random numbers (once with the
fitted curve, once with its flat equivalent \(w(T)/T\)), adds the difference to the AI model and refits.
It also returns the model-free curve read off variance swaps as an independent check (its accuracy depends on
how wide your strikes are; wings are extrapolated linearly in total variance within Lee's bound).

Check on a synthetic surface (4 maturities, true \(H=0.12,\eta=1.8,\rho=-0.75\), curve 0.02/0.035/0.05/0.06):

| method | H | eta | rho | rmse (vol pts) |
|---|---|---|---|---|
| flat level per maturity | 0.140 | 1.89 | -0.729 | 0.038 |
| exact curve (2 passes) | 0.120 | 1.80 | -0.749 | 0.006 |

Medians over 5 simulations (`surrogate/check_curve_calibration.py`). The flat approximation biases H upward; the exact pass removes it. Takes a few seconds locally.
