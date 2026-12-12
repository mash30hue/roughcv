# roughcv 1.0

```
pip install roughcv
```

[![PyPI](https://img.shields.io/pypi/v/roughcv)](https://pypi.org/project/roughcv/)

**Live playground and API: https://roughcv.onrender.com** (free instance, first request after idle takes up to a minute to wake).

Monte Carlo pricing and stochastic simulation with **provable variance reduction**, as a Python
library, a hosted API with keys and metering, a Python client, and a browser playground.

One idea runs through it: *variance reduction is projection*. Each of Maheep Sharma's papers adds
a basis, a sampler or a model, and every estimate fits its weights on an independent pilot sample
and freezes them, so prices are unbiased and confidence intervals are honest.

| Paper | What it adds | Typical gain |
|---|---|---|
| 05 Signature control variates under rough volatility | signature, hedge and adapted Volterra features for rough Bergomi | 3x to 15x on calls, 5000x on log payoffs |
| Spectral variance reduction under Heston | exact-moment spectral control variates, Esscher importance sampling | 28x at the money, 60x to 1000x out of the money |
| Neural spectral control variates, American options | Longstaff-Schwartz with stopped neural control variates, Andersen-Broadie upper bound | 20x to 55x, plus a guaranteed price range |
| 03 Neural spectral dimension | width rule NSD = d / (2(1 - H)) for the neural features | |
| Hawkes order-book dynamics | Hawkes simulation, MLE, exact martingale features | 20x to 2000x |
| Physics | any SDE or fractional Brownian motion via `estimate()` | |

## Start the whole thing (one command)

```bash
./run.sh            # creates .venv, installs, makes an API key (saved to API_KEY.txt), starts the server
```

Then open http://127.0.0.1:8000 for the playground, or http://127.0.0.1:8000/docs for the API reference.
Docker: `docker build -t roughcv . && docker run -p 8000:8000 -v roughcv-data:/data roughcv`.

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
