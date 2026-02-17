from __future__ import annotations

from functools import lru_cache
from typing import List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query

from backend.core.config import get_config
from backend.repositories.case_repository import CaseRepository
from backend.schemas.webgl import WebGLMeshResponse, WebGLPickSlicesResponse
from backend.services.case_state_service import CaseNotFoundError, CaseStateService
from backend.services.webgl_mesh_service import WebGLMeshService

router = APIRouter(prefix="/cases", tags=["webgl"])


@lru_cache(maxsize=1)
def get_case_service() -> CaseStateService:
    config = get_config()
    repo = CaseRepository(config.cases_root)
    return CaseStateService(
        repo=repo,
        required_chat_artifacts=list(config.required_chat_artifacts),
    )


@lru_cache(maxsize=1)
def get_webgl_service() -> WebGLMeshService:
    config = get_config()
    repo = CaseRepository(config.cases_root)
    return WebGLMeshService(repo=repo, config=config)


@router.get("/{case_id}/webgl/mesh", response_model=WebGLMeshResponse)
def case_webgl_mesh(
    case_id: str,
    targets: Optional[List[str]] = Query(default=None, description="Repeated query key, e.g. ?targets=lung&targets=cyst"),
    max_faces: int = Query(default=120000, ge=20000, le=500000),
    smooth_iters: int = Query(default=12, ge=0, le=80),
    force_rebuild: bool = Query(default=False),
    state_service: CaseStateService = Depends(get_case_service),
    webgl_service: WebGLMeshService = Depends(get_webgl_service),
) -> WebGLMeshResponse:
    try:
        state_service.get_case_state(case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        data = webgl_service.get_mesh_bundle(
            case_id=case_id,
            targets=targets,
            max_faces=max_faces,
            smooth_iters=smooth_iters,
            force_rebuild=force_rebuild,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"webgl mesh build failed: {exc}") from exc

    return WebGLMeshResponse(**data)


@router.get("/{case_id}/webgl/pick_slices", response_model=WebGLPickSlicesResponse)
def case_webgl_pick_slices(
    case_id: str,
    i: int = Query(..., ge=0, description="Voxel i index"),
    j: int = Query(..., ge=0, description="Voxel j index"),
    k: int = Query(..., ge=0, description="Voxel k index"),
    window_center: float = Query(default=-600.0),
    window_width: float = Query(default=1500.0, gt=0.0),
    state_service: CaseStateService = Depends(get_case_service),
    webgl_service: WebGLMeshService = Depends(get_webgl_service),
) -> WebGLPickSlicesResponse:
    try:
        state_service.get_case_state(case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    try:
        data = webgl_service.get_linked_pick_slices(
            case_id=case_id,
            i=i,
            j=j,
            k=k,
            window_center=window_center,
            window_width=window_width,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"pick slices build failed: {exc}") from exc

    return WebGLPickSlicesResponse(**data)
