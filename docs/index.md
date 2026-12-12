# Quickstart

`roughcv` is a Python library and hosted API for Monte Carlo simulation with provable variance
reduction: rough volatility, Heston, American options, Hawkes order flow and physics SDEs.
Control-variate weights are fitted on an independent pilot sample and frozen, so every price is
unbiased and every confidence interval is honest.

## Python library

```bash
pip install -e .
```

```python
from roughcv import RoughBergomi, price

r = price(RoughBergomi(H=0.1), payoff="call", features="hybrid", level=5)
print(r.price, r.ci95, f"{r.speedup:.0f}x fewer paths")
```

## Hosted API and client

```bash
pip install -r server/requirements.txt httpx
export ROUGHCV_API_KEY=$(python -m server.keys create alice pro)
uvicorn server.app:app --port 8000
```

```python
import os
from roughcv_client import Client

with Client(os.environ["ROUGHCV_API_KEY"]) as c:
    r = c.price_rough_bergomi(H=0.1, payoff="log", features="adapted", level=5)
    print(r["price"], r["ci95"], r["speedup"])
    print(c.usage())
```

Docker: `docker build -t roughcv-api . && docker run -p 8000:8000 -v roughcv-data:/data roughcv-api`.
