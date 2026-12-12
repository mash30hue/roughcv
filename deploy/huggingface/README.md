---
title: roughcv
emoji: 📈
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
license: other
short_description: Monte Carlo pricing with provable variance reduction
---

# roughcv on Hugging Face Spaces

This file becomes the Space's README (the block above tells Hugging Face to build the Dockerfile
and route traffic to port 8000).

## Deploy (free, no card, no domain needed)

The Space holds only two files: this README.md and `Dockerfile` from this folder (with
`GITHUB_USER` replaced by the GitHub account). The Dockerfile clones the public GitHub repository
at build time, so the Space always runs the code on GitHub; "Factory rebuild" picks up new commits.

1. Create a new Space: SDK **Docker**, template **Blank**, visibility Public.
2. Add the two files.
3. Settings → Variables and secrets → new **secret** `ROUGHCV_SEED_KEYS` =
   `rcv_<random>:owner:team` (and `,rcv_<random>:demo:free` for a public demo key).
   Make the random part with `python -c "import secrets; print('rcv_' + secrets.token_urlsafe(32))"`.
4. The site runs at `https://<user>-<space>.hf.space`; the playground is the home page.

## Limits of the free Space

- The disk is not persistent: usage counters reset when the Space restarts. Keys from
  `ROUGHCV_SEED_KEYS` come back automatically. For paid customers, move keys and usage to a hosted
  database (Supabase or Firestore) before taking payments.
- 2 vCPU and 16 GB RAM; the Space sleeps after 48 hours without traffic and wakes on the next visit.
