from __future__ import annotations

from fastapi import APIRouter

from backend.api.v1.routes.artifacts import router as artifacts_router
from backend.api.v1.routes.chat import router as chat_router
from backend.api.v1.routes.cases import router as cases_router
from backend.api.v1.routes.health import router as health_router
from backend.api.v1.routes.tools import router as tools_router
from backend.api.v1.routes.webgl import router as webgl_router

api_v1_router = APIRouter()
api_v1_router.include_router(health_router)
api_v1_router.include_router(cases_router)
api_v1_router.include_router(tools_router)
api_v1_router.include_router(chat_router)
api_v1_router.include_router(artifacts_router)
api_v1_router.include_router(webgl_router)
