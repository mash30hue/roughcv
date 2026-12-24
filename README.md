# roughcv

```
pip install roughcv
```

[![PyPI](https://img.shields.io/pypi/v/roughcv)](https://pypi.org/project/roughcv/)

**Live playground and API: https://roughcv.onrender.com** (free instance, first request after idle takes up to a minute to wake).

Monte Carlo pricing and stochastic simulation with **provable variance reduction**, as a Python
library, a hosted API with keys and metering, a Python client, and a browser playground.

One idea runs through it: *variance reduction is projection*. Each of Maheep Sharma's papers adds
a basis, a sampler or a model, and every estimate fits its weights on an independent pilot sample
and freezes them, so prices are unbiased for the chosen time grid and confidence intervals are honest.

| Paper | What it adds | Typical gain |
|---|---|---|
| 05 Signature control variates under rough volatility | signature, hedge and adapted Volterra features for rough Bergomi | median 9x less work on calls (0.2x to 140x), 700x on log payoffs by default, thousands at degree 5 |
| Spectral variance reduction under Heston | exact-moment spectral control variates, Esscher importance sampling | 28x at the money, 60x to 1000x out of the money |
| Neural spectral control variates, American options | Longstaff-Schwartz with stopped neural control variates, Andersen-Broadie upper bound | 20x to 55x, plus a guaranteed price range |
| 03 Neural spectral dimension | width rule NSD = d / (2(1 - H)) for the neural features | |
| Hawkes order-book dynamics | Hawkes simulation, MLE, exact martingale features | 20x to 2000x |
| Physics | any SDE or fractional Brownian motion via `estimate()` | |

**Guides:** [Rough Bergomi in Python](https://mash30hue.github.io/roughcv/rough-bergomi-python/) · [Rough Heston in Python](https://mash30hue.github.io/roughcv/rough-heston-python/) · [Heston variance reduction](https://mash30hue.github.io/roughcv/heston-variance-reduction/)

## New in 1.9: more accurate rough Bergomi

* **Pricing fix.** The rough Bergomi engine used kernel weights that lost part of the volatility driver's variance, so out-of-the-money calls were too cheap for small H (by up to about 2 vol points at H = 0.05). It now uses variance-matched weights and 256 steps by default. `RoughBergomi(scheme="riemann", n_steps=64)` reproduces earlier results.
* **Retrained AI models.** The instant and forward-curve models are trained on a much finer simulation. (The American premium model was re-checked and kept: retraining did not improve it.) Against accurate test prices, the 95th-percentile error of the instant model fell from 1.10 to 0.15 vol points, and its 95% band now covers 96.6% (before: 80.8%).
* **Better calibration.** Fits no longer stick at H = 0.12, and the 95% interval for H is always resolved. It covers the truth about 92% of the time on independent noisy prices: [details](docs/calibration.md).
* **Independent audit.** The audit and the daily accuracy check now use a different, finer scheme from the engine.

## New in 1.8

* **[Rough Vol Monitor](https://roughcv.onrender.com/monitor)**: live fitted H, eta and rho for world indices, commodities and crypto, with smiles, a roughness gauge and the AI surface.
* **American puts in the AI**: `POST /v1/instant/american`, European put from the instant model plus an AI early-exercise premium (median error 9e-5 per unit spot on held-out 200k-path labels).
* **[Daily AI accuracy](https://roughcv.onrender.com/accuracy)** against exact pricers, and a free **[daily dataset](https://raw.githubusercontent.com/mash30hue/roughcv/live-data/live/out/dataset/rough_vol_params.csv)** of fitted rough-vol parameters.
* **JavaScript client** (`import { RoughCV } from "https://roughcv.onrender.com/roughcv.js"`) and an **Excel** Power Query recipe: [docs/clients.md](docs/clients.md).
* **[Awesome rough volatility](AWESOME-ROUGH-VOL.md)**: a curated list of papers, code and data.

## Start the whole thing (one command)

```bash
./run.sh            # creates .venv, installs, makes an API key (saved to API_KEY.txt), starts the server
```

Then open http://127.0.0.1:8000 for the playground, or http://127.0.0.1:8000/docs for the API reference.
Docker: `docker build -t roughcv . && docker run -p 8000:8000 -v roughcv-data:/data roughcv`.

## Instant pricing (AI model)

`POST /v1/instant/rough-bergomi` (and `roughcv.surrogate.default().price(...)`) returns rough Bergomi
implied vols and prices from a neural surrogate trained on roughcv's own Monte Carlo, in well under a
millisecond, with calibrated error bars: median error 0.015 vol points and 96.6% coverage of the 95% band
on 256 unseen parameter sets priced with 200,000 paths and 2,048 time steps. Out-of-range inputs are refused, never
extrapolated. Details: [docs/instant.md](docs/instant.md); training code in `surrogate/`.

The same model gives exact **Greeks** (`/v1/instant/rough-bergomi/greeks`; checked against Monte
Carlo bump-and-reprice) and **calibration to your own option quotes** in a second or two
(`/v1/calibrate/rough-bergomi`, or `roughcv.calibrate.calibrate(quotes)`), with a profile-likelihood
interval for H and per-quote diagnostics: [docs/calibration.md](docs/calibration.md). The home page
fits it every hour to world index, commodity and crypto option smiles (`live/`).

## Calibration you can trust

- Bayesian calibration (`/v1/calibrate/rough-bergomi/bayes`): full posterior over H, eta, rho, xi in seconds, with posterior-predictive smile bands; 90% intervals covered the truth 85-95% of the time on synthetic tests.
- Calibration Jacobians: every fit reports how much each quote moves each parameter, and which quotes set H.
- Rough Heston calibration (`/v1/calibrate/rough-heston`) with the instant rough Heston model.

## Exact forward-variance curves

`POST /v1/instant/rough-bergomi/curve` prices a rough Bergomi smile under a whole forward-variance curve in milliseconds (median error 0.052 vol points, 4x better than a flat level with the same variance-swap value).
`POST /v1/calibrate/rough-bergomi/curve` fits rough Bergomi with a full term structure xi0(t), made exact by a Monte Carlo correction, and returns the model-free curve from variance swaps. On a synthetic surface it removed a +0.02 bias in H. See docs/calibration.md.

## Heston and SABR

Exact Heston pricing (matches QuantLib to 1e-10) and SABR (Hagan 2002), with calibration endpoints for both:
`/v1/instant/heston`, `/v1/instant/sabr`, `/v1/calibrate/heston`, `/v1/calibrate/sabr`. See docs/classic.md.

## Benchmarks

`python benchmarks/run.py` reruns every published number on a pre-registered parameter suite against
QuantLib and independent Monte Carlo; results at [roughcv.onrender.com/benchmarks](https://roughcv.onrender.com/benchmarks).
API keys: email maheep@makviacapital.com (see [docs/pricing.md](docs/pricing.md)).

## Library

```python
from roughcv import RoughBergomi, price, Heston, price_heston, price_american, dual_upper_bound

r = price(RoughBergomi(H=0.1), payoff="call", features="adapted+hedge", level=3)
print(r.price, r.ci95, f"{r.speedup:.0f}x fewer paths")
```

## Client

```python
from roughcv_client import Client
c = Client(api_key=open("API_KEY.txt").read().strip(), base_url="http://127.0.0.1:8000")
print(c.price_american(model="black_scholes", r=0.05, upper_bound=True))
```

## Layout

- `roughcv/`: library (models, features, estimators, American lower and upper bounds, exact reference prices)
- `server/`: FastAPI app, API keys (SHA-256 hashed, SQLite), plans and metering, playground page
- `roughcv_client/`: Python client
- `docs/`: MkDocs site (`mkdocs serve`)
- `tests/`, `server/tests/`, `roughcv_client/tests/`: 54 tests (`python -m pytest`)

The API never runs user code: payoffs and functionals are chosen from fixed lists.
