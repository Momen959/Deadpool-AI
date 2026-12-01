"""HTTP client helpers connecting the Streamlit UI to the Deadpool AI FastAPI service."""

from __future__ import annotations

from typing import Any

import httpx


class ApiClientError(RuntimeError):
    """Raised when the FastAPI backend is unreachable or returns an error status."""


def _handle_response(response: httpx.Response) -> dict[str, Any]:
    if response.is_success:
        return response.json()
    try:
        payload = response.json()
        detail = payload.get("detail", response.text)
    except Exception:
        detail = response.text
    raise ApiClientError(f"API error ({response.status_code}): {detail}")


class DeadpoolApiClient:
    """Thin synchronous client for Deadpool AI REST endpoints."""

    def __init__(self, base_url: str, timeout: float = 20.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def metadata(self) -> dict[str, Any]:
        return self._get("/metadata")

    def benchmarks(self) -> dict[str, Any]:
        return self._get("/benchmarks")

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._post("/predict", json=payload)

    def predict_batch(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        return self._post("/predict/batch", json={"items": items})

    def predict_csv(self, filename: str, file_bytes: bytes) -> dict[str, Any]:
        try:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
                resp = client.post(
                    "/predict/csv",
                    files={"file": (filename, file_bytes, "text/csv")},
                )
        except httpx.RequestError as exc:
            raise ApiClientError(f"Could not reach API at {self.base_url}: {exc}") from exc
        return _handle_response(resp)

    def _get(self, path: str) -> dict[str, Any]:
        try:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
                resp = client.get(path)
        except httpx.RequestError as exc:
            raise ApiClientError(f"Could not reach API at {self.base_url}: {exc}") from exc
        return _handle_response(resp)

    def _post(self, path: str, json: dict[str, Any]) -> dict[str, Any]:
        try:
            with httpx.Client(base_url=self.base_url, timeout=self.timeout) as client:
                resp = client.post(path, json=json)
        except httpx.RequestError as exc:
            raise ApiClientError(f"Could not reach API at {self.base_url}: {exc}") from exc
        return _handle_response(resp)
