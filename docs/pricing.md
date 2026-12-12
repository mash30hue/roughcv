# Pricing plans

Usage is metered in path-steps (simulated paths x time steps) and checked before each run.

| Plan | Monthly quota | Max paths per request |
|---|---:|---:|
| free | 50 million | 50,000 |
| pro | 2 billion | 400,000 |
| team | 20 billion | 1,000,000 |

| Endpoint | Path-steps charged |
|---|---|
| rough-bergomi | 2 x (n_fit + n_test) x n_steps |
| heston | (n_fit + n_test + 68,000 if importance sampling) x n_steps |
| american | (n_fit x (2 if cv_width else 1) + n_test) x n_steps |
| hawkes | (n_fit + n_test) x expected number of events |
| instant (AI model) | 1,000 per strike |
| instant Greeks | 2,000 per strike |
| calibrate | 50,000 per fit |

**Getting a key.** Keys are issued by the author. Email maheep@makviacapital.com with your name,
affiliation, intended use and plan (Free, Pro at 49 USD/month, Team at 299 USD/month).
Academic researchers can ask for a free Pro key from their institutional address.

Keys: `python -m server.keys create <owner> <plan>`, `python -m server.keys revoke <key>`.
Check usage with `GET /v1/usage` or `client.usage()`.

Preview the docs: `pip install mkdocs-material && mkdocs serve`.
