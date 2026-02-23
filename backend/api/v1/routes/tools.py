from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, Depends

from backend.core.config import get_config
from backend.repositories.case_repository import CaseRepository
from backend.schemas.tools import (
    GetLateralityRequest,
    GetLesionIndexRequest,
    GetLesionInstancesRequest,
    GetQuantMetricsRequest,
    GetSliceRequest,
    ToolResult,
)
from backend.services.evidence_tool_service import EvidenceToolService

router = APIRouter(prefix="/cases/{case_id}/tools", tags=["tools"])


@lru_cache(maxsize=1)
def get_tool_service() -> EvidenceToolService:
    config = get_config()
    repo = CaseRepository(config.cases_root)
    return EvidenceToolService(repo=repo, config=config)


@router.post("/get_case_profile", response_model=ToolResult)
def get_case_profile(
    case_id: str,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_case_profile(case_id=case_id)


@router.post("/get_quant_metrics", response_model=ToolResult)
def get_quant_metrics(
    case_id: str,
    request: GetQuantMetricsRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_quant_metrics(
        case_id=case_id,
        targets=request.targets,
        use_cached=request.use_cached,
    )


@router.post("/get_lesion_index", response_model=ToolResult)
def get_lesion_index(
    case_id: str,
    request: GetLesionIndexRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_lesion_index(
        case_id=case_id,
        target=request.target,
        mode=request.mode,
        plane=request.plane,
        top_k=request.top_k,
    )


@router.post("/get_slice", response_model=ToolResult)
def get_slice(
    case_id: str,
    request: GetSliceRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_slice(
        case_id=case_id,
        plane=request.plane,
        index=request.index,
        view_mode=request.view_mode,
        overlay_targets=request.overlay_targets,
        alpha=request.alpha,
        window_center=request.window_center,
        window_width=request.window_width,
    )


@router.post("/get_laterality", response_model=ToolResult)
def get_laterality(
    case_id: str,
    request: GetLateralityRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_laterality(
        case_id=case_id,
        target=request.target,
        metric=request.metric,
    )


@router.post("/get_lesion_instances", response_model=ToolResult)
def get_lesion_instances(
    case_id: str,
    request: GetLesionInstancesRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_lesion_instances(
        case_id=case_id,
        target=request.target,
        sort_by=request.sort_by,
        top_k=request.top_k,
    )


@router.post("/get_case_overview", response_model=ToolResult)
def get_case_overview(
    case_id: str,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_case_overview(case_id=case_id)


@router.post("/get_max_burden_slices", response_model=ToolResult)
def get_max_burden_slices(
    case_id: str,
    request: GetLesionIndexRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_max_burden_slices(
        case_id=case_id,
        target=request.target,
        plane=request.plane,
    )


@router.post("/load_case_context", response_model=ToolResult)
def load_case_context_legacy(
    case_id: str,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_case_profile(case_id=case_id)


@router.post("/extract_slice", response_model=ToolResult)
def extract_slice_legacy(
    case_id: str,
    request: GetSliceRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_slice(
        case_id=case_id,
        plane=request.plane,
        index=request.index,
        view_mode="raw",
        overlay_targets=[],
        alpha=request.alpha,
        window_center=request.window_center,
        window_width=request.window_width,
    )


@router.post("/extract_slice_overlay", response_model=ToolResult)
def extract_slice_overlay_legacy(
    case_id: str,
    request: GetSliceRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_slice(
        case_id=case_id,
        plane=request.plane,
        index=request.index,
        view_mode="overlay",
        overlay_targets=request.overlay_targets,
        alpha=request.alpha,
        window_center=request.window_center,
        window_width=request.window_width,
    )


@router.post("/get_max_burden_slice_bundle", response_model=ToolResult)
def get_max_burden_slice_bundle_legacy(
    case_id: str,
    request: GetLesionIndexRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_lesion_index(
        case_id=case_id,
        target=request.target,
        mode="max_burden",
        plane=request.plane,
        top_k=1,
    )
