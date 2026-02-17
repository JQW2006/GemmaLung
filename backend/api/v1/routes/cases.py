from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException

from backend.core.config import get_config
from backend.repositories.case_repository import CaseRepository
from backend.schemas.case import (
    CaseListResponse,
    CaseMetricsResponse,
    CasePrepareResponse,
    CaseRenderRequest,
    CaseRenderResponse,
    CaseSelectRequest,
    CaseStateResponse,
    TaskStatus,
)
from backend.services.case_state_service import CaseNotFoundError, CaseStateService
from backend.services.evidence_tool_service import EvidenceToolService

router = APIRouter(prefix="/cases", tags=["cases"])


@lru_cache(maxsize=1)
def get_case_service() -> CaseStateService:
    config = get_config()
    repo = CaseRepository(config.cases_root)
    return CaseStateService(
        repo=repo,
        required_chat_artifacts=list(config.required_chat_artifacts),
    )


@router.get("", response_model=CaseListResponse)
def list_cases(service: CaseStateService = Depends(get_case_service)) -> CaseListResponse:
    case_ids = service.list_cases()
    return CaseListResponse(total=len(case_ids), cases=case_ids)


@router.post("/select", response_model=CaseStateResponse)
def select_case(
    request: CaseSelectRequest,
    service: CaseStateService = Depends(get_case_service),
) -> CaseStateResponse:
    try:
        return service.select_case(request.case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{case_id}/status", response_model=CaseStateResponse)
def case_status(
    case_id: str,
    service: CaseStateService = Depends(get_case_service),
) -> CaseStateResponse:
    try:
        return service.get_case_state(case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@lru_cache(maxsize=1)
def get_evidence_service() -> EvidenceToolService:
    config = get_config()
    repo = CaseRepository(config.cases_root)
    return EvidenceToolService(repo=repo, config=config)


ALL_TASKS = [
    "ct_linked",
    "cyst_preloaded",
    "segmentation_reused",
    "mask_fixed_and_merged",
    "metrics",
    "renders",
    "key_slices",
    "qc",
]


@router.post("/{case_id}/prepare", response_model=CasePrepareResponse)
def prepare_case(
    case_id: str,
    service: CaseStateService = Depends(get_case_service),
) -> CasePrepareResponse:
    try:
        state = service.get_case_state(case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    manifest = service.repo.load_manifest(case_id)
    completed = set(manifest.get("tasks_completed", []))
    failed = set(manifest.get("tasks_failed", []))
    tasks = []
    for task in ALL_TASKS:
        if task in completed:
            tasks.append(TaskStatus(task=task, status="completed"))
        elif task in failed:
            tasks.append(TaskStatus(task=task, status="failed", detail="task previously failed"))
        else:
            tasks.append(TaskStatus(task=task, status="missing", detail="not yet run"))

    return CasePrepareResponse(
        case_id=case_id,
        status=state.status,
        can_enter_chat=state.can_enter_chat,
        tasks=tasks,
        missing_artifacts=state.missing_artifacts,
        message=state.message,
    )


@router.get("/{case_id}/metrics", response_model=CaseMetricsResponse)
def case_metrics(
    case_id: str,
    service: CaseStateService = Depends(get_case_service),
) -> CaseMetricsResponse:
    try:
        service.get_case_state(case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    metrics_path = service.repo.case_dir(case_id) / "metrics" / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="metrics not found for this case")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return CaseMetricsResponse(
        case_id=case_id,
        shape=metrics.get("shape"),
        spacing=metrics.get("spacing"),
        targets=metrics.get("targets", {}),
        from_cache=True,
    )


@router.post("/{case_id}/render", response_model=CaseRenderResponse)
def case_render(
    case_id: str,
    request: CaseRenderRequest,
    service: CaseStateService = Depends(get_case_service),
    evidence: EvidenceToolService = Depends(get_evidence_service),
) -> CaseRenderResponse:
    try:
        service.get_case_state(case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    config = get_config()
    if request.combo_id not in config.render_combos:
        raise HTTPException(
            status_code=400,
            detail={
                "code": "invalid_combo",
                "message": f"unsupported combo: {request.combo_id}",
                "allowed": sorted(config.render_combos.keys()),
            },
        )

    case_dir = service.repo.case_dir(case_id)
    combo_dir = case_dir / "renders" / request.combo_id

    image_urls = {}
    for view in request.views:
        img_path = combo_dir / f"{view}.png"
        if img_path.exists():
            image_urls[view] = f"/api/v1/artifacts/{case_id}/renders/{request.combo_id}/{view}.png"

    slider_url = None
    slider_html = combo_dir / "rotate_z_slider.html"
    if slider_html.exists():
        slider_url = f"/api/v1/artifacts/{case_id}/renders/{request.combo_id}/rotate_z_slider.html"

    render_meta = {}
    meta_path = combo_dir / "render_meta.json"
    if meta_path.exists():
        render_meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return CaseRenderResponse(
        case_id=case_id,
        combo_id=request.combo_id,
        image_urls=image_urls,
        rotation_slider_url=slider_url,
        render_meta=render_meta,
    )

