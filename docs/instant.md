# Instant pricing (neural surrogate)

`POST /v1/instant/rough-bergomi` returns rough Bergomi implied vols and European option prices in well under a millisecond of model time (0.2 ms for a 20-strike smile on one CPU core; network latency dominates), with calibrated error bars. It evaluates a small neural-network ensemble with numpy only; no paths are simulated at request time.

Use it for calibration loops, smile and surface plots, sensitivity sweeps and screening. Use the Monte Carlo endpoint [`/v1/price/rough-bergomi`](api.md) for exotic payoffs, parameters outside the range below, or final numbers.

## Request

Header `X-API-Key`. Body:

| Field | Type | Default | Description |
|---|---|---|---|
| `H` | float | 0.1 | Hurst exponent, 0.02 to 0.45 |
| `eta` | float | 1.9 | Vol of vol, 0.5 to 4.0 |
| `rho` | float | -0.9 | Spot-vol correlation, -0.95 to 0.5 (positive values: see Limitations) |
| `xi` | float | 0.04 | Flat forward variance, 0.01 to 0.36 |
| `S0` | float | 1.0 | Spot |
| `r` | float | 0.0 | Continuously compounded rate |
| `T` | float | 0.5 | Maturity in years, 1 week (0.0192) to 2.0 |
| `strikes` | list[float] | [0.9, 1.0, 1.1] | Up to 50 strikes |
| `payoff` | "call" or "put" | "call" | Option type |
| `level` | 68, 95 or 99 | 95 | Confidence level of the bands |

Strikes must also satisfy $\log(K/F)/\sqrt{\xi T} \in [-2.5, 2.0]$ with $F = S_0 e^{rT}$. Anything outside the range returns HTTP 422 with a message pointing to the Monte Carlo endpoint: the surrogate never extrapolates.

## Response

| Field | Description |
|---|---|
| `model` | Surrogate identifier, e.g. `rbergomi-surrogate-v1` |
| `strikes` | Echo of the request |
| `iv`, `iv_low`, `iv_high` | Implied vol (ensemble mean) and its band |
| `price`, `price_low`, `price_high` | Discounted price and its band |
| `level` | Confidence level used |
| `latency_ms` | Server-side model time |
| `path_steps` | Metering cost (1,000 per strike) |

## Examples

```bash
curl -X POST https://roughcv.onrender.com/v1/instant/rough-bergomi \
  -H "Content-Type: application/json" -H "X-API-Key: YOUR_KEY" \
  -d '{"H": 0.1, "eta": 1.9, "rho": -0.9, "xi": 0.04, "T": 0.5, "strikes": [0.9, 1.0, 1.1]}'
```

```python
import httpx

r = httpx.post("https://roughcv.onrender.com/v1/instant/rough-bergomi",
               headers={"X-API-Key": "YOUR_KEY"},
               json={"H": 0.1, "eta": 1.9, "rho": -0.9, "xi": 0.04, "T": 0.5, "strikes": [0.9, 1.0, 1.1]})
r.raise_for_status()
smile = r.json()
```

## Error bars

The bands are Mondrian split-conformal prediction intervals, calibrated on 768 parameter sets the networks never saw, each priced with 200,000 paths:

$$\hat\sigma \pm q_{\text{level}}(\text{bin}) \,\big(s_{\text{ens}} + 0.0005\big),$$

where $\hat\sigma$ and $s_{\text{ens}}$ are the ensemble mean and standard deviation, and the quantile $q$ is set separately in 6 bins (deep out-of-the-money puts, middle, out-of-the-money calls, each for $H < 0.12$ and $H \ge 0.12$), so coverage holds region by region, not only on average. Calibration counts parameter sets, not rows, because the rows of one Monte Carlo run are dependent. Prices are increasing in vol, so the vol band maps to the price band through the Black formula.

On an independent test set of 256 parameter sets priced with 200,000 paths and 2,048 time steps each (model v5: H 0.02 to 0.45, eta 0.5 to 4, rho -0.95 to 0.5, xi 0.01 to 0.36, T 1 week to 2 years):

| | All | Deep OTM puts ($z<-1.5$) | OTM calls ($z>1.2$) | $T<0.1$ | $T \in [0.1, 0.3]$ | $H < 0.1$ | $\rho>0$ |
|---|---|---|---|---|---|---|---|
| Median abs. error (vol pts) | 0.015 | 0.026 | 0.016 | 0.012 | 0.016 | 0.032 | 0.012 |
| 95th percentile (vol pts) | 0.147 | 0.184 | 0.190 | 0.134 | 0.120 | 0.329 | 0.107 |
| 95% band coverage | 96.6% | 97.0% | 96.2% | 97.2% | 97.1% | 94.5% | 97.4% |

The 68% and 99% bands covered 74.6% and 99.7%. Median half-width of the 95% band: 0.121 vol points. The test labels' own Monte Carlo noise is about 0.019 vol points. The bands were calibrated on a separate set of 512 parameter sets priced with 100,000 paths.

The bands describe the surrogate's error relative to that fine simulation, not model risk. The simulation's own remaining time-step error is about 0.1 vol points or less in most of the range, and a little more in the wings for $H$ near 0.05 and below.

!!! note "Correction: models up to v4 (roughcv 1.8 and earlier)"
    Earlier models learnt from a simulation that lost part of the volatility driver's variance in the first kernel cell. On the test set above, v4 has a median error of 0.035 and a 95th percentile of 1.10 vol points, and its 95% band covers 80.8% (37.9% for $H<0.1$). Out-of-the-money calls were too cheap for small $H$. The accuracy figures published for v4 compared it with the same simulation, so they did not show this. Please upgrade to 1.9.

## How it was trained

- **Inputs.** For rough Bergomi with flat $\xi$, rescaling time $t = uT$ shows that $\sigma_{BS}/\sqrt{\xi}$ depends only on $(H,\ \eta T^H,\ \rho,\ \xi T,\ z)$ with $z = \log(K/F)/\sqrt{\xi T}$. The networks learn $\log(\sigma_{BS}/\sqrt{\xi})$ on these 5 inputs.
- **Labels.** 12,288 parameter sets (scrambled Sobol): 4,096 volatility simulations with 20,000 antithetic paths, each priced for three pairs of $(\rho, \xi)$. The simulation is the hybrid scheme with $\kappa=1$ (first kernel cell exact) on 2,048 steps over its own horizon, so every label has at least 512 steps. Conditional Monte Carlo given the volatility driver turns each payoff into a Black price, and the exact martingale $E[S_1] = 1$ is used as a control variate. Each run gives up to 7 maturities and 15 random strikes per maturity.
- **Model.** 5 independently initialised MLPs with SiLU activations, trained with Adam and cosine decay on squared error in log vol. The weights ship inside the Python package (`roughcv/data/rbergomi_surrogate.npz`, 371 kB) and are evaluated with numpy.
- **Design review.** The design was cross-checked against an independent review by Gemini; the 5-input scaling, Mondrian bins, group-level calibration and the minimum step count came from that review.

## Limitations

- Rough Bergomi only, with flat forward variance.
- European calls and puts only.
- Accuracy is relative to the fine simulation used for the labels, including its small time-step error, which is largest for small $H$.

## In Python

```python
from roughcv.surrogate import default

smile = default().price(H=0.1, eta=1.9, rho=-0.9, xi=0.04, T=0.5, strikes=[0.9, 1.0, 1.1])
print(smile["iv"], smile["iv_low"], smile["iv_high"])
```

### Positive correlation
For rho > 0 the continuous-time rough Bergomi price process is a strict local martingale (Gassiat 2019), so
"the" model price is ambiguous. The surrogate is trained on a discretised scheme in which each step is an exact exponential martingale increment, and it prices that scheme.
Treat fits with rho > 0 (typical for crypto and some commodities) as a smile parametrisation.

## Instant rough Heston

`POST /v1/instant/rough-heston` returns implied vols, prices and 95% error bars for rough Heston
(H 0.03 to 0.45, lam 0.1 to 4, theta and V0 0.005 to 0.36, nu 0.05 to 1.5, rho -0.95 to 0.5, T 1 week to 2 years).
Model v2 was trained on 16,384 parameter sets priced by the semi-closed-form characteristic function
(El Euch and Rosenbaum; fractional Adams with a semi-implicit corrector, Lewis formula), using the exact
time scaling lam, nu -> x T^(H+1/2), theta, V0 -> x T. On 512 fresh parameter sets the median error was 0.019 vol points
(p95 0.092) and 95.1% of true implied vols fell inside the 95% band. On the previous model's narrower range it scores
0.012 vol points against the old model's 0.017, so the wider range came with better accuracy (a larger network).

## Instant rough Bergomi with a forward-variance curve

`POST /v1/instant/rough-bergomi/curve` takes a piecewise-constant forward-variance curve (`curve_times`, `curve_xi`)
instead of one flat level. The curve is averaged onto 4 equal buckets of [0, T]; the model is the flat model at the
same variance-swap level times a learnt correction exp(delta), where delta depends on the curve's shape through three
orthonormal contrasts (slope, curvature, cubic) of log(xi_j / xi_bar). A flat curve gives the flat model exactly.
The correction ensemble was trained on 8,192 Monte Carlo smiles with random curve shapes (bucket ratios up to about
e^1.6 apart) and calibrated on 384 independent sets priced with 60,000 paths.

On an independent test set of 192 curve shapes priced with 60,000 paths each:

| | curve model | flat model at the same variance-swap level |
|---|---|---|
| Median abs. error (vol pts) | 0.052 | 0.197 |
| 95th percentile (vol pts) | 0.353 | 1.733 |

The 68%, 95% and 99% bands covered 71.0%, 96.7% and 99.7% (median 95% half-width 0.28 vol points). The labels' own
Monte Carlo noise is about 0.04 vol points. Curves steeper than the training range get a 422 with a pointer to the
exact Monte Carlo route, `POST /v1/calibrate/rough-bergomi/curve`.

## Trust: edge flags and the Monte Carlo audit

Every instant response near the edge of the trained range (any parameter within 3% of its bound, or a strike in the
outer 10% of the trained moneyness range) carries `near_edge` and an `advice` field. `POST /v1/audit/rough-bergomi`
takes the same request and re-prices it with a fresh simulation (hybrid scheme, 1,024 steps, 20,000 paths,
conditional Monte Carlo with a control variate) in about a second, returning both implied vols, the difference and a
per-strike verdict. The tolerance is the model's 95% band, the Monte Carlo error and a 0.1 vol pt allowance for the
audit's own time step.

## American puts (AI early-exercise premium)

`POST /v1/instant/american` prices American puts under rough Bergomi in milliseconds
(`roughcv.surrogate_american` in Python). The price is the European put from the instant model plus an
AI early-exercise premium:

* labels: Longstaff-Schwartz with 50 exercise dates, 8000 parameter sets, 40k + 40k paths, common random numbers for the
  American and European legs (a lower bound, as LSMC always is);
* target: premium / (K (1 - e^{-rT})), which lies in [0, 1] for any model, so the network cannot
  return an impossible premium; noisy labels (very short T, low r) are down-weighted;
* range: H 0.02-0.45, eta 0.5-4, rho -0.95-0.5, xi 0.01-0.36, T 1 week-2 years, r 0.5%-10%, |z| <= 3.

Held-out test (300 parameter sets x 9 strikes, 200k-path labels, spot 1): median premium error
9.1e-5 (label noise 7e-5), p95 1.5e-3; 95% band coverage 95.8% on rows with precise labels.
Re-checked for version 1.9 on 128 new parameter sets with the corrected engine: median 8.7e-5, p95 1.7e-3, coverage 95.4%.
A retrained premium network was no better, so the premium model is unchanged; its European leg is the new instant model.
The returned 95% band adds the European band and the premium band.
