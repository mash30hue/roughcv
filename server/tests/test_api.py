import os
import tempfile

import pytest

os.environ["ROUGHCV_DB"] = os.path.join(tempfile.mkdtemp(), "test.sqlite3")
from fastapi.testclient import TestClient  # noqa: E402

from server import keys  # noqa: E402
from server.app import app  # noqa: E402

client = TestClient(app)


@pytest.fixture(scope="module")
def key():
    return keys.create_key("tester", "pro")


def H(k):
    return {"X-API-Key": k}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_auth_required_and_rejects_bad_key():
    assert client.post("/v1/price/rough-bergomi", json={}).status_code == 401  # missing header
    assert client.post("/v1/price/rough-bergomi", json={}, headers=H("rcv_nope")).status_code == 401


def test_rough_bergomi_adapted_log(key):
    r = client.post("/v1/price/rough-bergomi", headers=H(key), json={
        "payoff": "log", "features": "adapted", "level": 3, "n_steps": 32, "n_fit": 5000, "n_test": 5000})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["variance_fraction"] < 0.01 and abs(body["price"] + 0.02) < 5 * body["stderr"] + 1e-4


def test_heston_is_and_american(key):
    r = client.post("/v1/price/heston", headers=H(key), json={"strike": 1.3, "n_fit": 5000, "n_test": 5000, "n_steps": 50})
    assert r.status_code == 200, r.text and r.json()["tilt"] > 0
    a = client.post("/v1/price/american", headers=H(key), json={"r": 0.06, "n_fit": 5000, "n_test": 5000, "cv_width": 32})
    assert a.status_code == 200, a.text
    assert abs(a.json()["price"] - 0.058) < 0.004
    bad = client.post("/v1/price/american", headers=H(key), json={"model": "heston", "r": 0.05})
    assert bad.status_code == 422


def test_hawkes_and_validation(key):
    ok = client.post("/v1/estimate/hawkes", headers=H(key), json={
        "mu": [0.8, 0.8], "alpha": [[0.9, 0.3], [0.3, 0.9]], "beta": [[2.5, 2.5], [2.5, 2.5]], "n_fit": 500, "n_test": 500})
    assert ok.status_code == 200, ok.text
    explosive = client.post("/v1/estimate/hawkes", headers=H(key), json={
        "mu": [1.0], "alpha": [[3.0]], "beta": [[1.0]]})
    assert explosive.status_code == 422
    assert client.post("/v1/price/rough-bergomi", headers=H(key), json={"H": 0.7}).status_code == 422


def test_usage_metering_quota_and_revoke():
    k = keys.create_key("small", "free")
    client.post("/v1/price/rough-bergomi", headers=H(k), json={"n_steps": 16, "level": 2, "n_fit": 2000, "n_test": 2000})
    u = client.get("/v1/usage", headers=H(k)).json()
    assert u["requests"] == 1 and u["path_steps"] == 2 * 4000 * 16
    big = client.post("/v1/price/rough-bergomi", headers=H(k), json={"n_fit": 60_000, "n_test": 1000})
    assert big.status_code == 413
    keys.charge(keys.lookup(k)["key_hash"], keys.PLANS["free"]["quota"])
    assert client.post("/v1/price/rough-bergomi", headers=H(k), json={"n_steps": 16}).status_code == 429
    keys.revoke_key(k)
    assert client.get("/v1/usage", headers=H(k)).status_code == 401


def test_home_page_and_seo():
    r = client.get("/")
    assert r.status_code == 200 and "Maheep Sharma" in r.text and "application/ld+json" in r.text
    assert "Sitemap:" in client.get("/robots.txt").text and "<urlset" in client.get("/sitemap.xml").text
    assert "Option pricing playground" in client.get("/playground").text


def test_heston_auto_skips_tilt_at_the_money(key):
    r = client.post("/v1/price/heston", headers=H(key), json={"strike": 1.0, "n_steps": 50, "n_fit": 5000, "n_test": 5000})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["tilt"] == 0 and d["method"] == "spectral_cv" and d["speedup"] > 5


def test_american_upper_bound(key):
    r = client.post("/v1/price/american", headers=H(key), json={
        "model": "black_scholes", "r": 0.05, "n_steps": 20, "n_fit": 5000, "n_test": 5000, "cv_width": 16,
        "upper_bound": True, "n_outer": 200, "n_inner": 40})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["upper_bound"] >= d["price"] - 4 * d["stderr"]
    lo, hi = d["price_range95"]
    assert lo < 0.0609 < hi + 0.002
    bad = client.post("/v1/price/american", headers=H(key), json={"model": "rough_heston", "upper_bound": True})
    assert bad.status_code == 422


def test_seed_keys_from_env(monkeypatch):
    monkeypatch.setenv("ROUGHCV_SEED_KEYS", "rcv_seedtest123:demo:free")
    assert keys.seed_from_env() == 1 and keys.seed_from_env() == 1
    assert keys.lookup("rcv_seedtest123")["plan"] == "free"
    monkeypatch.setenv("ROUGHCV_SEED_KEYS", ' "rcv_bare456" \n')
    assert keys.seed_from_env() == 1 and keys.lookup("rcv_bare456")["plan"] == "team"
    monkeypatch.setenv("ROUGHCV_SEED_KEYS", "rcv_x:me:gold")  # unknown plan -> team
    assert keys.seed_from_env() == 1 and keys.lookup("rcv_x")["plan"] == "team"


def test_seed_key_by_hash(monkeypatch):
    import hashlib
    h = hashlib.sha256(b"rcv_hashedkey789").hexdigest()
    monkeypatch.setenv("ROUGHCV_SEED_KEYS", f"sha256={h}:maheep:team")
    assert keys.seed_from_env() == 1
    assert keys.lookup("rcv_hashedkey789")["plan"] == "team"


def test_instant_rough_bergomi(key):
    r = client.post("/v1/instant/rough-bergomi", headers=H(key), json={
        "H": 0.1, "eta": 1.9, "rho": -0.9, "xi": 0.04, "T": 0.5, "strikes": [0.8, 0.9, 1.0, 1.1, 1.2]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["model"].startswith("rbergomi-surrogate") and len(d["iv"]) == 5
    assert d["strikes"] == [0.8, 0.9, 1.0, 1.1, 1.2]  # the playground renderer reads d.strikes
    for lo, m, hi, plo, p, phi in zip(d["iv_low"], d["iv"], d["iv_high"], d["price_low"], d["price"], d["price_high"]):
        assert 0 < lo <= m <= hi < 1 and plo <= p <= phi
    assert d["iv"][0] > d["iv"][2] > d["iv"][4] * 0.9      # negative skew
    assert d["latency_ms"] < 100 and d["path_steps"] == 5_000


def test_instant_put_call_parity_and_refusal(key):
    body = {"H": 0.2, "eta": 1.5, "rho": -0.7, "xi": 0.05, "T": 1.0, "S0": 100.0, "r": 0.03, "strikes": [90.0, 110.0]}
    c = client.post("/v1/instant/rough-bergomi", headers=H(key), json=body).json()
    p = client.post("/v1/instant/rough-bergomi", headers=H(key), json={**body, "payoff": "put"}).json()
    import math
    for K, cv, pv in zip(body["strikes"], c["price"], p["price"]):
        assert abs(cv - pv - (100.0 - K * math.exp(-0.03))) < 1e-8
    bad = client.post("/v1/instant/rough-bergomi", headers=H(key), json={**body, "H": 0.49})
    assert bad.status_code == 422 and "/v1/price/rough-bergomi" in bad.json()["detail"]
    far = client.post("/v1/instant/rough-bergomi", headers=H(key), json={**body, "strikes": [400.0]})
    assert far.status_code == 422


def test_demo_smile_is_keyless_and_rate_limited():
    from server import app as appmod
    appmod._DEMO_HITS.clear()
    body = {"H": 0.1, "eta": 1.9, "rho": -0.9, "xi": 0.04, "T": 0.5, "strikes": [0.9, 1.0, 1.1]}
    r = client.post("/v1/demo/instant-smile", json=body)
    assert r.status_code == 200 and len(r.json()["iv"]) == 3 and "path_steps" not in r.json()
    assert client.post("/v1/demo/instant-smile", json={**body, "H": 0.6}).status_code == 422
    for _ in range(appmod.DEMO_LIMIT):
        last = client.post("/v1/demo/instant-smile", json=body)
    assert last.status_code == 429
    appmod._DEMO_HITS.clear()


def test_instant_greeks_and_calibrate(key):
    h = {"X-API-Key": key}
    r = client.post("/v1/instant/rough-bergomi/greeks", headers=h,
                    json={"H": 0.1, "eta": 1.9, "rho": -0.9, "xi": 0.04, "T": 0.5, "strikes": [0.9, 1.0, 1.1]})
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["delta"]) == 3 and all(0 < x < 1 for x in d["delta"]) and all(x > 0 for x in d["gamma"])
    sm = client.post("/v1/instant/rough-bergomi", headers=h, json={"H": 0.12, "eta": 1.6, "rho": -0.75, "xi": 0.05,
                     "T": 0.5, "strikes": [0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1]}).json()
    sm2 = client.post("/v1/instant/rough-bergomi", headers=h, json={"H": 0.12, "eta": 1.6, "rho": -0.75, "xi": 0.05,
                      "T": 1.0, "strikes": [0.8, 0.9, 1.0, 1.1, 1.2]}).json()
    quotes = [{"T": 0.5, "K": k, "iv": v} for k, v in zip(sm["strikes"], sm["iv"])]
    quotes += [{"T": 1.0, "K": k, "iv": v} for k, v in zip(sm2["strikes"], sm2["iv"])]
    c = client.post("/v1/calibrate/rough-bergomi", headers=h, json={"quotes": quotes})
    assert c.status_code == 200, c.text
    p = c.json()["params"]
    assert abs(p["rho"] + 0.75) < 0.02 and abs(p["xi"] / 0.05 - 1) < 0.02
    bad = client.post("/v1/calibrate/rough-bergomi", headers=h, json={"quotes": [{"T": 0.5, "K": 1.0}] * 4})
    assert bad.status_code == 422


def test_instant_rough_heston(key):
    r = client.post("/v1/instant/rough-heston", json={"strikes": [0.9, 1.0, 1.1]}, headers=H(key))
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["iv"]) == 3 and all(lo <= v <= hi for lo, v, hi in zip(d["iv_low"], d["iv"], d["iv_high"]))
    assert abs(d["iv"][1] - 0.1138) < 0.003   # semi-closed form ATM iv for the defaults is 0.1138
    r = client.post("/v1/instant/rough-heston", json={"H": 0.01}, headers=H(key))
    assert r.status_code == 422


def test_heston_and_sabr(key):
    r = client.post("/v1/instant/heston", json={"S0": 100, "T": 0.5, "strikes": [80, 100, 120]}, headers=H(key))
    assert r.status_code == 200, r.text
    assert all(0.05 < v < 0.5 for v in r.json()["iv"])
    r = client.post("/v1/instant/sabr", json={"T": 1.0, "strikes": [1.0]}, headers=H(key))
    assert abs(r.json()["iv"][0] - 0.255133) < 1e-5
    from roughcv.classic import sabr_iv
    import numpy as np
    K = np.linspace(0.8, 1.2, 7)
    q = [{"T": 1.0, "K": float(k), "iv": float(v)} for k, v in zip(K, sabr_iv(1.0, K, 1.0, 0.2, 1.0, -0.3, 0.6))]
    r = client.post("/v1/calibrate/sabr", json={"quotes": q}, headers=H(key))
    p = r.json()["maturities"]["1"]["params"]
    assert abs(p["alpha"] - 0.2) < 1e-4 and abs(p["rho"] + 0.3) < 1e-3 and abs(p["nu"] - 0.6) < 1e-3


def test_audit_and_edge_flag(key):
    r = client.post("/v1/audit/rough-bergomi", json={"T": 0.5, "strikes": [0.9, 1.0, 1.1]}, headers=H(key))
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["iv_mc"]) == 3 and max(abs(x) for x in d["diff_vol_pts"]) < 0.5
    r = client.post("/v1/instant/rough-bergomi", json={"rho": -0.94, "strikes": [1.0]}, headers=H(key))
    assert "rho" in r.json().get("near_edge", [])


def test_curve_calibration(key):
    from roughcv.surrogate import default
    sg = default()
    quotes = []
    for T, xi in [(0.25, 0.03), (0.5, 0.04), (1.0, 0.05)]:
        K = [0.85, 0.9, 0.95, 1.0, 1.05, 1.1]
        iv = sg.price(0.1, 1.5, -0.7, xi, T, K)["iv"]
        quotes += [{"T": T, "K": k, "iv": float(v)} for k, v in zip(K, iv)]
    r = client.post("/v1/calibrate/rough-bergomi/curve", json={"quotes": quotes}, headers=H(key))
    assert r.status_code == 200, r.text
    d = r.json()
    assert len(d["forward_variance_curve"]["xi"]) == 3 and "model_free_curve" in d
    assert abs(d["params"]["H"] - 0.1) < 0.05


def test_instant_curve(key):
    flat = client.post("/v1/instant/rough-bergomi", json={"T": 0.5, "xi": 0.04, "strikes": [0.9, 1.0, 1.1]}, headers=H(key)).json()
    r = client.post("/v1/instant/rough-bergomi/curve", json={"T": 0.5, "curve_times": [0.5], "curve_xi": [0.04],
                                                            "strikes": [0.9, 1.0, 1.1]}, headers=H(key))
    assert r.status_code == 200, r.text
    assert max(abs(a - b) for a, b in zip(r.json()["iv"], flat["iv"])) < 2e-4      # flat curve = flat model
    r = client.post("/v1/instant/rough-bergomi/curve", json={"T": 0.5, "curve_times": [0.125, 0.25], "curve_xi": [0.02, 0.06],
                                                            "strikes": [0.9, 1.0, 1.1]}, headers=H(key))
    assert r.status_code == 200 and len(r.json()["price"]) == 3


def test_js_client_and_cors():
    r = client.get("/roughcv.js")
    assert r.status_code == 200 and "export class RoughCV" in r.text
    r = client.options("/v1/instant/sabr", headers={
        "Origin": "https://example.com", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "x-api-key,content-type"})
    assert r.status_code == 200 and r.headers["access-control-allow-origin"] == "*"
    assert client.get("/accuracy").status_code == 200
    assert client.get("/monitor").status_code == 200


def test_instant_american(key):
    import math
    r = client.post("/v1/instant/american", headers=H(key), json={"H": 0.1, "eta": 1.9, "rho": -0.9, "xi": 0.04,
                                                                 "T": 1.0, "r": 0.05, "strikes": [0.9, 1.0, 1.1]})
    assert r.status_code == 200, r.text
    d = r.json()
    for a, e, lo, hi, k in zip(d["american_put"], d["european_put"], d["american_low"], d["american_high"], d["strikes"]):
        assert a >= e - 1e-12 and a >= max(k - 1.0, 0) - 1e-12 and lo <= a <= hi
        assert a - e <= k * (1 - math.exp(-0.05)) + 1e-9   # premium below its model-free bound
    bad = client.post("/v1/instant/american", headers=H(key), json={"r": 0.5})
    assert bad.status_code == 422
