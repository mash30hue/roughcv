# roughcv API

## Run locally
```bash
pip install -r server/requirements.txt
python -m server.keys create alice pro        # prints the API key once
uvicorn server.app:app --port 8000
```
Interactive docs: http://localhost:8000/docs

## Run with Docker
```bash
docker build -t roughcv-api .
docker run -p 8000:8000 -v roughcv-data:/data roughcv-api
docker exec <container> python -m server.keys create alice pro
```

## Endpoints (header `X-API-Key`)
| Method | Path | What |
|---|---|---|
| POST | /v1/price/rough-bergomi | European call/put/log under rough Bergomi; features signature, hedge, hybrid, adapted, adapted+hedge |
| POST | /v1/price/heston | Heston call/put with importance sampling and spectral control variates |
| POST | /v1/price/american | American/Bermudan put/call (Black-Scholes, Heston, rough Heston), LSMC + neural CVs |
| POST | /v1/estimate/hawkes | Hawkes order-flow functionals with martingale CVs |
| GET | /v1/usage | this month's requests and path-steps, plan limits |
| GET | /health | status and version |

Every response has `price`, `stderr`, `ci95`, `path_steps`, `runtime_ms`, `version`, and where
relevant `plain_stderr`, `variance_fraction`, `speedup`.

## Plans (path-steps = paths x time steps)
| Plan | Monthly quota | Max paths per request |
|---|---|---|
| free | 50 million | 50,000 |
| pro | 2 billion | 400,000 |
| team | 20 billion | 1,000,000 |

## Security
- Keys stored only as SHA-256 hashes; revoke with `python -m server.keys revoke <key>`.
- No user code is executed: payoffs and functionals are chosen from fixed lists.
- Parameter bounds are enforced by validation; quota is checked before simulating.
- Before going public: put it behind HTTPS (a reverse proxy or the host's TLS), add a request
  timeout and a per-key concurrency limit, and back up the SQLite file.

## Example
```bash
curl -s -X POST localhost:8000/v1/price/rough-bergomi -H "X-API-Key: $KEY" \
  -H "Content-Type: application/json" \
  -d '{"H": 0.1, "payoff": "log", "features": "adapted", "level": 5}'
```
