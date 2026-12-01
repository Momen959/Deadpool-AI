"""FastAPI application exposing Deadpool AI early-warning closure predictions."""

from __future__ import annotations

import io
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from deadpool.model_service import SAFE_INPUT_COLUMNS, DeadpoolModelService
from deadpool.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    BenchmarksResponse,
    HealthResponse,
    MetadataResponse,
    PredictionResponse,
    StartupInput,
)


def create_app(service: DeadpoolModelService | None = None) -> FastAPI:
    """Create and configure the Deadpool AI FastAPI application."""

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if service is not None:
            app_instance.state.service = service
        elif not hasattr(app_instance.state, "service"):
            app_instance.state.service = DeadpoolModelService()
        yield

    app = FastAPI(
        title="Deadpool AI — Startup Closure Early-Warning API",
        version="0.2.0",
        description=(
            "Serves timing-safe, isotonically calibrated Random Forest closure probabilities "
            "and Stage A model benchmarks."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    def _get_service(request: Request) -> DeadpoolModelService:
        svc: DeadpoolModelService | None = getattr(request.app.state, "service", None)
        if svc is None:
            raise HTTPException(status_code=503, detail="Model service is not initialized.")
        return svc

    @app.get("/health", response_model=HealthResponse, tags=["system"])
    def health(request: Request) -> HealthResponse:
        svc = _get_service(request)
        return HealthResponse(
            status="ok",
            champion_model=svc.champion_name,
            calibration_method=svc.calibration_method,
            threshold=svc.threshold,
            precision_floor=svc.precision_floor,
            base_closure_rate=svc.settings.dataset_base_closure_rate,
            sklearn_version=svc.sklearn_version(),
        )

    @app.get("/metadata", response_model=MetadataResponse, tags=["system"])
    def metadata(request: Request) -> MetadataResponse:
        return _get_service(request).get_metadata()

    @app.get("/benchmarks", response_model=BenchmarksResponse, tags=["benchmarks"])
    def benchmarks(request: Request) -> BenchmarksResponse:
        return _get_service(request).benchmarks

    @app.post("/predict", response_model=PredictionResponse, tags=["inference"])
    def predict(payload: StartupInput, request: Request) -> PredictionResponse:
        return _get_service(request).predict_one(payload)

    @app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
    def predict_batch(payload: BatchPredictionRequest, request: Request) -> BatchPredictionResponse:
        return _get_service(request).predict_batch(payload.items, include_drivers=False)

    @app.post("/predict/csv", response_model=BatchPredictionResponse, tags=["inference"])
    async def predict_csv(request: Request, file: UploadFile = File(...)) -> BatchPredictionResponse:
        svc = _get_service(request)
        if not file.filename or not file.filename.lower().endswith(".csv"):
            raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

        raw_bytes = await file.read()
        if not raw_bytes.strip():
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not parse CSV: {exc}") from exc

        if df.empty:
            raise HTTPException(status_code=400, detail="Uploaded CSV has no rows.")

        missing_cols = [col for col in SAFE_INPUT_COLUMNS if col != "AI_Adoption_Level" and col not in df.columns]
        if missing_cols:
            raise HTTPException(
                status_code=422,
                detail=f"CSV is missing required columns: {', '.join(missing_cols)}",
            )

        if "AI_Adoption_Level" in df.columns:
            df["AI_Adoption_Level"] = df["AI_Adoption_Level"].fillna("Unknown")

        items: list[StartupInput] = []
        row_errors: list[str] = []
        records: list[dict[str, Any]] = df.where(pd.notnull(df), None).to_dict(orient="records")
        if len(records) > 2000:
            raise HTTPException(
                status_code=422,
                detail=f"CSV contains {len(records)} rows; maximum supported per request is 2000.",
            )

        for idx, rec in enumerate(records, start=1):
            if rec.get("AI_Adoption_Level") is None:
                rec["AI_Adoption_Level"] = "Unknown"
            if rec.get("company_name") is None and rec.get("Company_ID") is not None:
                rec["company_name"] = str(rec["Company_ID"])
            try:
                items.append(StartupInput.model_validate(rec))
            except ValidationError as exc:
                first_err = exc.errors()[0]
                loc = ".".join(str(x) for x in first_err.get("loc", []))
                row_errors.append(f"Row {idx} ({loc}): {first_err.get('msg')}")
                if len(row_errors) >= 5:
                    break

        if row_errors:
            raise HTTPException(status_code=422, detail={"validation_errors": row_errors})

        return svc.predict_batch(items, include_drivers=False)

    return app


app = create_app()
