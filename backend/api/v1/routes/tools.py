from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, Depends

from backend.core.config import get_config
from backend.repositories.case_repository import CaseRepository
from backend.schemas.tools import (
    BuildStructuredReportRequest,
    CompareLeftRightRequest,
    ExtractSliceOverlayRequest,
    ExtractSliceRequest,
    FindMaxBurdenSliceRequest,
    GetTargetBurdenTripletRequest,
    GetQuantTableRequest,
    MeasureLesionRequest,
    Render3DComboRequest,
    ToolResult,
)
from backend.services.evidence_tool_service import EvidenceToolService

router = APIRouter(prefix="/cases/{case_id}/tools", tags=["tools"])


@lru_cache(maxsize=1)
def get_tool_service() -> EvidenceToolService:
    config = get_config()
    repo = CaseRepository(config.cases_root)
    return EvidenceToolService(repo=repo, config=config)


@router.post("/get_quant_table", response_model=ToolResult)
def get_quant_table(
    case_id: str,
    request: GetQuantTableRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_quant_table(
        case_id=case_id,
        targets=request.targets,
        use_cached=request.use_cached,
        force_recompute=request.force_recompute,
    )


@router.post("/load_case_context", response_model=ToolResult)
def load_case_context(
    case_id: str,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.load_case_context(case_id=case_id, session_id=None)


@router.post("/list_available_masks", response_model=ToolResult)
def list_available_masks(
    case_id: str,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.list_available_masks(case_id=case_id)


@router.post("/render_3d_combo", response_model=ToolResult)
def render_3d_combo(
    case_id: str,
    request: Render3DComboRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.render_3d_combo(
        case_id=case_id,
        combo_id=request.combo_id,
        views=request.views,
        need_rotation_series=request.need_rotation_series,
        force_rerender=request.force_rerender,
    )


@router.post("/extract_slice", response_model=ToolResult)
def extract_slice(
    case_id: str,
    request: ExtractSliceRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.extract_slice(
        case_id=case_id,
        plane=request.plane,
        index=request.index,
        window_center=request.window_center,
        window_width=request.window_width,
    )


@router.post("/extract_slice_overlay", response_model=ToolResult)
def extract_slice_overlay(
    case_id: str,
    request: ExtractSliceOverlayRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.extract_slice_overlay(
        case_id=case_id,
        plane=request.plane,
        index=request.index,
        overlay_targets=request.overlay_targets,
        alpha=request.alpha,
        window_center=request.window_center,
        window_width=request.window_width,
    )


@router.post("/find_max_burden_slice", response_model=ToolResult)
def find_max_burden_slice(
    case_id: str,
    request: FindMaxBurdenSliceRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.find_max_burden_slice(case_id=case_id, target=request.target, plane=request.plane)


@router.post("/measure_lesion", response_model=ToolResult)
def measure_lesion(
    case_id: str,
    request: MeasureLesionRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.measure_lesion(
        case_id=case_id,
        target=request.target,
        top_k=request.top_k,
        sort_by=request.sort_by,
    )


@router.post("/compare_left_right", response_model=ToolResult)
def compare_left_right(
    case_id: str,
    request: CompareLeftRightRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.compare_left_right(case_id=case_id, target=request.target, metric=request.metric)


@router.post("/get_target_burden_triplet", response_model=ToolResult)
def get_target_burden_triplet(
    case_id: str,
    request: GetTargetBurdenTripletRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.get_target_burden_triplet(
        case_id=case_id,
        target=request.target,
        include_raw=request.include_raw,
        include_overlay=request.include_overlay,
        alpha=request.alpha,
        window_center=request.window_center,
        window_width=request.window_width,
    )


@router.post("/build_structured_report", response_model=ToolResult)
def build_structured_report(
    case_id: str,
    request: BuildStructuredReportRequest,
    service: EvidenceToolService = Depends(get_tool_service),
) -> ToolResult:
    return service.build_structured_report(
        case_id=case_id,
        question_context=request.question_context,
        include_sections=request.include_sections,
    )
