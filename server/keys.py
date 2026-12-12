"""API keys and usage metering in SQLite.

Keys are stored only as SHA-256 hashes. Usage is metered in "path-steps"
(simulated paths x time steps), the quantity that drives compute cost.
"""
from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
import time
from contextlib import contextmanager

DB_PATH = os.environ.get("ROUGHCV_DB", "roughcv_api.sqlite3")

PLANS = {  # monthly quota in path-steps, and per-request path cap
    "free": {"quota": 50_000_000, "max_paths": 50_000},
    "pro": {"quota": 2_000_000_000, "max_paths": 400_000},
    "team": {"quota": 20_000_000_000, "max_paths": 1_000_000},
}


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


@contextmanager
def db():
    con = sqlite3.connect(DB_PATH)
    try:
        con.execute("""CREATE TABLE IF NOT EXISTS keys (
            key_hash TEXT PRIMARY KEY, owner TEXT NOT NULL, plan TEXT NOT NULL,
            created REAL NOT NULL, revoked INTEGER NOT NULL DEFAULT 0)""")
        con.execute("""CREATE TABLE IF NOT EXISTS usage (
            key_hash TEXT NOT NULL, month TEXT NOT NULL, requests INTEGER NOT NULL,
            path_steps INTEGER NOT NULL, PRIMARY KEY (key_hash, month))""")
        yield con
        con.commit()
    finally:
        con.close()


def month() -> str:
    return time.strftime("%Y-%m", time.gmtime())


def create_key(owner: str, plan: str = "free") -> str:
    """Create a key and return it. The plain key is shown once and never stored."""
    if plan not in PLANS:
        raise ValueError(f"unknown plan {plan!r}")
    key = "rcv_" + secrets.token_urlsafe(32)
    with db() as con:
        con.execute("INSERT INTO keys VALUES (?, ?, ?, ?, 0)", (_hash(key), owner, plan, time.time()))
    return key


def ensure_key(key: str, owner: str, plan: str) -> None:
    """Register a key chosen elsewhere (e.g. a host secret) if it is not stored yet."""
    if plan not in PLANS:
        raise ValueError(f"unknown plan {plan!r}")
    with db() as con:
        con.execute("INSERT OR IGNORE INTO keys VALUES (?, ?, ?, ?, 0)", (_hash(key), owner, plan, time.time()))


def ensure_hash(key_hash: str, owner: str, plan: str) -> None:
    """Register a key by its SHA-256 hex digest (the stored form), without knowing the key."""
    if plan not in PLANS or len(key_hash) != 64 or any(c not in "0123456789abcdef" for c in key_hash):
        raise ValueError("need a 64-character hex SHA-256 and a known plan")
    with db() as con:
        con.execute("INSERT OR IGNORE INTO keys VALUES (?, ?, ?, ?, 0)", (key_hash, owner, plan, time.time()))


def seed_from_env(var: str = "ROUGHCV_SEED_KEYS") -> int:
    """ROUGHCV_SEED_KEYS = "key:owner:plan,key:owner:plan" (a bare "key" means owner "owner", plan
    "team"). In place of a key, "sha256=<hex digest of the key>" registers it by its hash. Used on hosts without a shell or a persistent disk (keys come back after every
    restart). Tolerates spaces, newlines and quotes pasted around the value. Returns the count."""
    raw = os.environ.get(var, "").replace("\n", ",").replace(";", ",")
    n = 0
    for item in raw.split(","):
        item = item.strip().strip("'\"").strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(":")]
        key = parts[0]
        owner = parts[1] if len(parts) > 1 and parts[1] else "owner"
        plan = parts[2] if len(parts) > 2 and parts[2] in PLANS else "team"
        if key.startswith("sha256=") and len(key) == 71:  # a key's SHA-256, so the secret itself never
            ensure_hash(key[7:].lower(), owner, plan)    # has to be typed into the host's dashboard
        elif key.startswith("rcv_"):
            ensure_key(key, owner, plan)
        else:
            continue
        n += 1
    return n


def revoke_key(key: str) -> None:
    with db() as con:
        con.execute("UPDATE keys SET revoked = 1 WHERE key_hash = ?", (_hash(key),))


def lookup(key: str) -> dict | None:
    with db() as con:
        row = con.execute("SELECT key_hash, owner, plan, revoked FROM keys WHERE key_hash = ?",
                          (_hash(key),)).fetchone()
    if row is None or row[3]:
        return None
    return {"key_hash": row[0], "owner": row[1], "plan": row[2]}


def usage(key_hash: str) -> dict:
    with db() as con:
        row = con.execute("SELECT requests, path_steps FROM usage WHERE key_hash = ? AND month = ?",
                          (key_hash, month())).fetchone()
    return {"month": month(), "requests": row[0] if row else 0, "path_steps": row[1] if row else 0}


def charge(key_hash: str, path_steps: int) -> None:
    with db() as con:
        con.execute("""INSERT INTO usage VALUES (?, ?, 1, ?)
            ON CONFLICT(key_hash, month) DO UPDATE SET requests = requests + 1,
            path_steps = path_steps + excluded.path_steps""", (key_hash, month(), int(path_steps)))


if __name__ == "__main__":  # python -m server.keys create <owner> [plan]
    import sys
    if len(sys.argv) >= 3 and sys.argv[1] == "create":
        print(create_key(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "free"))
    elif len(sys.argv) == 3 and sys.argv[1] == "revoke":
        revoke_key(sys.argv[2]); print("revoked")
    else:
        print("usage: python -m server.keys create <owner> [free|pro|team] | revoke <key>")
