from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.api.v1.router import api_v1_router
from backend.core.logging import configure_logging
from backend.schemas.case import HealthResponse

configure_logging()

app = FastAPI(
    title="GemmaLung Backend",
    description="Case-only backend for GemmaLung V1",
    version="0.1.0",
)
cors_allow_origin_regex = os.environ.get(
    "GEMMALUNG_CORS_ALLOW_ORIGIN_REGEX",
    r"https?://.*",
)
app.add_middleware(
    CORSMiddleware,
    allow_origin_regex=cors_allow_origin_regex,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)
app.include_router(api_v1_router, prefix="/api/v1")


@app.get("/healthz", response_model=HealthResponse, tags=["health"])
def healthz() -> HealthResponse:
    return HealthResponse()
