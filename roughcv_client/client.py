"""HTTP client for the roughcv hosted API."""
from __future__ import annotations

from typing import Any

import httpx


class RoughCVError(Exception):
    """Raised when the roughcv API returns a 4xx or 5xx response."""

    def __init__(self, status_code: int, message: str, detail: Any = None) -> None:
        self.status_code = status_code
        self.detail = detail
        super().__init__(f"HTTP {status_code}: {message}")


def _extract_error(response: httpx.Response) -> tuple[str, Any]:
    try:
        payload = response.json()
    except ValueError:
        text = response.text.strip()
        return text or response.reason_phrase or "request failed", None
    if isinstance(payload, dict) and "detail" in payload:
        detail = payload["detail"]
        if isinstance(detail, str):
            return detail, detail
        if isinstance(detail, list):
            parts = []
            for item in detail:
                if isinstance(item, dict):
                    loc = ".".join(str(x) for x in item.get("loc", []))
                    msg = item.get("msg", str(item))
                    parts.append(f"{loc}: {msg}" if loc else msg)
                else:
                    parts.append(str(item))
            return "; ".join(parts), detail
        return str(detail), detail
    return str(payload), payload


class Client:
    """Synchronous client for the roughcv FastAPI service.

    api_key: sent in the ``X-API-Key`` header. base_url: server address.
    http_client: optional pre-configured ``httpx.Client`` (e.g. ``fastapi.testclient.TestClient(app)``).
    Connection errors are retried once; 4xx/5xx raise ``RoughCVError`` with the server's message.
    """

    def __init__(self, api_key: str, base_url: str = "http://localhost:8000", *, timeout: float = 120.0,
                 http_client: httpx.Client | None = None) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self._owns_client = http_client is None
        self._client = http_client if http_client is not None else httpx.Client(base_url=self.base_url, timeout=timeout)

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "Client":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def _request(self, method: str, path: str, json: dict[str, Any] | None = None) -> dict[str, Any]:
        headers = {"X-API-Key": self.api_key}
        for attempt in range(2):
            try:
                response = self._client.request(method, path, json=json, headers=headers)
                break
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError, httpx.NetworkError):
                if attempt == 1:
                    raise
        if response.status_code >= 400:
            message, detail = _extract_error(response)
            raise RoughCVError(response.status_code, message, detail=detail)
        return response.json()

    def price_rough_bergomi(self, **params: Any) -> dict[str, Any]:
        """POST /v1/price/rough-bergomi."""
        return self._request("POST", "/v1/price/rough-bergomi", json=params)

    def price_heston(self, **params: Any) -> dict[str, Any]:
        """POST /v1/price/heston."""
        return self._request("POST", "/v1/price/heston", json=params)

    def price_american(self, **params: Any) -> dict[str, Any]:
        """POST /v1/price/american."""
        return self._request("POST", "/v1/price/american", json=params)

    def estimate_hawkes(self, **params: Any) -> dict[str, Any]:
        """POST /v1/estimate/hawkes."""
        return self._request("POST", "/v1/estimate/hawkes", json=params)

    def usage(self) -> dict[str, Any]:
        """GET /v1/usage."""
        return self._request("GET", "/v1/usage")

    def health(self) -> dict[str, Any]:
        """GET /health."""
        return self._request("GET", "/health")
