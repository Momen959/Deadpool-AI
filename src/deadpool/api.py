"""FastAPI application exposing Deadpool AI early-warning closure predictions."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from deadpool.model_service import CsvInputError, DeadpoolModelService, parse_csv_upload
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
        raw_bytes = await file.read()
        try:
            items = parse_csv_upload(raw_bytes, file.filename)
        except CsvInputError as exc:
            raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
        return svc.predict_batch(items, include_drivers=False)

    return app


app = create_app()
