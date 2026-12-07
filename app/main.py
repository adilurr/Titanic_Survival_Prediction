"""FastAPI web service for Titanic survival prediction."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.model import TitanicModelService
from app.schemas import HealthResponse, PassengerInput, PredictionResponse

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"


def get_allowed_origins() -> list[str]:
    """Return allowed CORS origins from ALLOWED_ORIGINS plus local dev origins."""
    origins = ["http://localhost:8000", "http://127.0.0.1:8000"]
    raw = os.getenv("ALLOWED_ORIGINS", "")
    for item in raw.split(","):
        cleaned = item.strip().rstrip("/")
        if cleaned and cleaned != "*" and cleaned not in origins:
            origins.append(cleaned)
    return origins


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Load the trained model artifact once at startup."""
    application.state.model_service = TitanicModelService()
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="Titanic Survival Prediction API",
        description="Deployable scikit-learn LogisticRegression service with interactive UI.",
        version="1.0.0",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=get_allowed_origins(),
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "Accept"],
    )

    @application.get("/", include_in_schema=False)
    def serve_ui() -> FileResponse:
        return FileResponse(INDEX_HTML)

    @application.get("/health", response_model=HealthResponse)
    def health_check(request: Request) -> HealthResponse:
        service = getattr(request.app.state, "model_service", None)
        return HealthResponse(status="ok", model_loaded=service is not None)

    @application.get("/model-info")
    def model_info(request: Request) -> dict[str, Any]:
        service: TitanicModelService = request.app.state.model_service
        return {
            "service": "titanic-survival-prediction",
            "version": "1.0.0",
            "metrics": service.metrics,
        }

    @application.post("/predict", response_model=PredictionResponse)
    def predict_survival(
        request: Request, passenger: PassengerInput
    ) -> PredictionResponse:
        service: TitanicModelService = request.app.state.model_service
        return service.predict(passenger)

    return application


app = create_app()
