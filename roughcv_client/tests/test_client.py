import os
import tempfile

import httpx
import pytest

os.environ["ROUGHCV_DB"] = os.path.join(tempfile.mkdtemp(), "test_client.sqlite3")
from fastapi.testclient import TestClient  # noqa: E402

from roughcv_client import Client, RoughCVError  # noqa: E402
from server import keys  # noqa: E402
from server.app import app  # noqa: E402


@pytest.fixture(scope="module")
def client() -> Client:
    return Client(api_key=keys.create_key("client-tester", "pro"), http_client=TestClient(app))


def test_price_rough_bergomi(client):
    res = client.price_rough_bergomi(payoff="log", features="adapted", level=3, n_steps=32, n_fit=5_000, n_test=5_000)
    assert res["variance_fraction"] < 0.01
    assert abs(res["price"] + 0.02) < 5 * res["stderr"] + 1e-4


def test_price_heston(client):
    res = client.price_heston(strike=1.3, n_fit=5_000, n_test=5_000, n_steps=50)
    assert res["tilt"] > 0 and res["price"] > 0


def test_price_american(client):
    res = client.price_american(r=0.06, n_fit=5_000, n_test=5_000, cv_width=32)
    assert abs(res["price"] - 0.058) < 0.004
    assert "exercise_boundary" in res
    assert res["price"] >= res["european_price"] - 3 * res["stderr"]


def test_estimate_hawkes(client):
    res = client.estimate_hawkes(mu=[0.8, 0.8], alpha=[[0.9, 0.3], [0.3, 0.9]], beta=[[2.5, 2.5], [2.5, 2.5]],
                                 n_fit=500, n_test=500)
    assert res["price"] > 0 and 0.0 < res["branching_ratio"] < 1.0


def test_usage_and_errors():
    c = Client(api_key=keys.create_key("free-tester", "free"), http_client=TestClient(app))
    c.price_rough_bergomi(n_steps=16, level=2, n_fit=2_000, n_test=2_000)
    u = c.usage()
    assert u["requests"] == 1 and u["path_steps"] == 2 * 4_000 * 16 and u["plan"] == "free"
    with pytest.raises(RoughCVError) as e401:
        Client(api_key="rcv_invalid", http_client=TestClient(app)).usage()
    assert e401.value.status_code == 401 and "invalid or revoked API key" in str(e401.value)
    with pytest.raises(RoughCVError) as e422:
        c.price_american(model="heston", r=0.05)
    assert e422.value.status_code == 422 and "zero rate" in str(e422.value)
    with pytest.raises(RoughCVError) as e413:
        c.price_rough_bergomi(n_fit=60_000, n_test=1_000)
    assert e413.value.status_code == 413 and "allows at most" in str(e413.value)


def test_retry_once_on_connection_error():
    attempts = {"count": 0}

    def handler(request):
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise httpx.ConnectError("transient connection failure", request=request)
        return httpx.Response(200, json={"month": "2026-12", "requests": 0, "path_steps": 0})

    with Client(api_key="rcv_test", http_client=httpx.Client(transport=httpx.MockTransport(handler), base_url="http://test")) as c:
        assert c.usage()["requests"] == 0
    assert attempts["count"] == 2

    def always_fail(request):
        raise httpx.ConnectError("server unreachable", request=request)

    with Client(api_key="rcv_test", http_client=httpx.Client(transport=httpx.MockTransport(always_fail), base_url="http://test")) as c:
        with pytest.raises(httpx.ConnectError):
            c.usage()
