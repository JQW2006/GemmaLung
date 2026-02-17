from __future__ import annotations

from fastapi import APIRouter

from backend.schemas.case import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/healthz", response_model=HealthResponse)
def healthz() -> HealthResponse:
    return HealthResponse()

