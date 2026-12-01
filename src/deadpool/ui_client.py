"""Client adapters connecting Streamlit to either FastAPI or the embedded model service."""

from __future__ import annotations

from typing import Any

import httpx
import pandas as pd


def format_driver_value(val: Any) -> str:
    """Format heterogeneous input/baseline values cleanly for Arrow-safe display."""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:,.2f}"
    return str(val)


def build_driver_chart_df(drivers: list[dict[str, Any]], limit: int = 8) -> pd.DataFrame:
    """Build a strictly typed DataFrame for Altair & PyArrow driver charts."""
    rows = []
    for d in drivers[:limit]:
        delta = float(d["probability_delta"])
        rows.append(
            {
                "label": str(d["label"]),
                "pct_pts": delta * 100.0,
                "input_display": format_driver_value(d["input_value"]),
                "baseline_display": format_driver_value(d["baseline_value"]),
                "effect": "Increases risk" if delta > 1e-4 else ("Reduces risk" if delta < -1e-4 else "At baseline"),
            }
        )
    return pd.DataFrame(rows)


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
    """Synchronous HTTP client for Deadpool AI REST endpoints."""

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


class LocalModelClient:
    """In-process adapter matching DeadpoolApiClient for standalone Streamlit Cloud deploys."""

    def __init__(self, service: Any | None = None) -> None:
        from deadpool.model_service import DeadpoolModelService

        self.service = service or DeadpoolModelService()

    def health(self) -> dict[str, Any]:
        svc = self.service
        return {
            "status": "ok",
            "champion_model": svc.champion_name,
            "calibration_method": svc.calibration_method,
            "threshold": svc.threshold,
            "precision_floor": svc.precision_floor,
            "base_closure_rate": svc.settings.dataset_base_closure_rate,
            "sklearn_version": svc.sklearn_version(),
        }

    def metadata(self) -> dict[str, Any]:
        return self.service.get_metadata().model_dump()

    def benchmarks(self) -> dict[str, Any]:
        return self.service.benchmarks.model_dump()

    def predict(self, payload: dict[str, Any]) -> dict[str, Any]:
        from deadpool.schemas import StartupInput

        return self.service.predict_one(StartupInput.model_validate(payload)).model_dump()

    def predict_batch(self, items: list[dict[str, Any]]) -> dict[str, Any]:
        from deadpool.schemas import StartupInput

        parsed = [StartupInput.model_validate(item) for item in items]
        return self.service.predict_batch(parsed, include_drivers=False).model_dump()

    def predict_csv(self, filename: str, file_bytes: bytes) -> dict[str, Any]:
        from deadpool.model_service import CsvInputError, parse_csv_upload

        try:
            items = parse_csv_upload(file_bytes, filename)
        except CsvInputError as exc:
            raise ApiClientError(f"CSV error ({exc.status_code}): {exc.detail}") from exc
        return self.service.predict_batch(items, include_drivers=False).model_dump()
