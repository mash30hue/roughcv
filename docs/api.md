# API reference

All `/v1/` endpoints need the header `X-API-Key`. Examples below are real responses from
roughcv 1.0.0 (exercise boundary shortened).

## Common response fields

| Field | Meaning |
|---|---|
| `price`, `stderr`, `ci95` | estimate, out-of-sample standard error, 95% interval |
| `path_steps` | compute units charged to the monthly quota |
| `runtime_ms`, `version` | server time and library version |
| `plain_price`, `plain_stderr`, `variance_fraction`, `speedup`, `n_features` | control-variate statistics, when control variates are used |

## Errors

| Status | Meaning |
|---|---|
| 401 | missing, invalid or revoked key |
| 413 | more paths than the plan allows per request |
| 422 | invalid parameters (out of range, explosive Hawkes, r != 0 for Heston models) |
| 429 | monthly quota exceeded |

## POST /v1/price/rough-bergomi

European `call`, `put` or `log` under rough Bergomi. `features`: `signature`, `hedge`, `hybrid`,
`adapted`, `adapted+hedge` (`level` is the signature level or the adapted degree).

```json
{
  "H": 0.1,
  "payoff": "call",
  "strike": 1.0,
  "features": "hybrid",
  "level": 4,
  "n_fit": 20000,
  "n_test": 20000
}
```
```json
{
  "price": 0.064418,
  "stderr": 0.000142,
  "ci95": [
    0.064141,
    0.064696
  ],
  "path_steps": 5120000,
  "runtime_ms": 5870.6,
  "version": "1.0.0",
  "plain_price": 0.064855,
  "plain_stderr": 0.000516,
  "variance_fraction": 0.075321,
  "speedup": 13.276538,
  "n_features": 123
}
```

## POST /v1/price/heston

Heston call or put with Esscher importance sampling (`importance_sampling`) and spectral control
variates. With `importance_sampling: true` the server tries both on small pilots and keeps the better one
(at the money that is usually control variates alone, far out of the money the tilt). Under strong tilts
control variates are switched off; `method` says what ran, and `speedup` is always against plain Monte Carlo.

```json
{
  "payoff": "call",
  "strike": 1.3,
  "importance_sampling": true,
  "n_fit": 20000,
  "n_test": 20000
}
```
```json
{
  "price": 0.001678,
  "stderr": 1.6e-05,
  "ci95": [
    0.001647,
    0.00171
  ],
  "path_steps": 14400000,
  "runtime_ms": 1433.2,
  "version": "1.0.0",
  "plain_stderr": 0.000124,
  "variance_fraction": 0.017206,
  "speedup": 58.120264,
  "n_features": 0,
  "tilt": 16.0,
  "method": "importance_sampling"
}
```

## POST /v1/price/american

American / Bermudan put or call under `black_scholes`, `heston` or `rough_heston`: Longstaff-Schwartz
plus stopped neural control variates (`cv_width`). Heston models need `r = 0`.

With `upper_bound: true` (Black-Scholes and Heston) the server also runs an Andersen-Broadie dual
upper bound by nested simulation (`n_outer` x `n_inner` paths), so you get a guaranteed
`price_range95`. For this example the exact Bermudan price (50 dates, from `roughcv.reference`) is
0.060786, inside the range. Rough Heston is not Markov in (S, V), so it has no upper bound yet.

```json
{
  "model": "black_scholes",
  "sigma": 0.2,
  "r": 0.05,
  "payoff": "put",
  "strike": 1.0,
  "n_steps": 50,
  "n_fit": 20000,
  "n_test": 20000,
  "cv_width": 64,
  "upper_bound": true,
  "n_outer": 500,
  "n_inner": 100
}
```
```json
{
  "price": 0.060626,
  "stderr": 6.9e-05,
  "ci95": [
    0.060491,
    0.06076
  ],
  "path_steps": 4250000,
  "runtime_ms": 5208.9,
  "version": "1.0.0",
  "upper_bound": 0.061366,
  "upper_stderr": 9.4e-05,
  "price_range95": [
    0.060491,
    0.06155
  ],
  "plain_price": 0.06113,
  "plain_stderr": 0.000512,
  "european_price": 0.056325,
  "speedup": 55.406707,
  "exercise_boundary": [
    null,
    null,
    null,
    0.820331,
    null,
    "..."
  ]
}
```

## POST /v1/estimate/hawkes

Order-flow functionals (`imbalance_squared`, `imbalance_call` with `k`, `count`) for a stationary
exponential Hawkes process with martingale control variates.

```json
{
  "mu": [
    0.8,
    0.8
  ],
  "alpha": [
    [
      0.9,
      0.3
    ],
    [
      0.3,
      0.9
    ]
  ],
  "beta": [
    [
      2.5,
      2.5
    ],
    [
      2.5,
      2.5
    ]
  ],
  "T": 10.0,
  "functional": "imbalance_squared",
  "poly_degree": 2
}
```
```json
{
  "price": 50.081011,
  "stderr": 0.117033,
  "ci95": [
    49.851626,
    50.310396
  ],
  "path_steps": 120000,
  "runtime_ms": 599.2,
  "version": "1.0.0",
  "plain_price": 50.864,
  "plain_stderr": 1.956985,
  "variance_fraction": 0.003576,
  "speedup": 279.612631,
  "n_features": 14,
  "branching_ratio": 0.48
}
```

## GET /v1/usage

```json
{
  "month": "2026-12",
  "requests": 4,
  "path_steps": 19040000,
  "plan": "pro",
  "quota_path_steps": 2000000000,
  "max_paths_per_request": 400000
}
```

## GET /health

```json
{"status": "ok", "version": "1.0.0"}
```
