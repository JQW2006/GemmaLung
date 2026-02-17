from __future__ import annotations

from functools import lru_cache

from fastapi import APIRouter, Depends, HTTPException

from backend.agent.controller import AgentController
from backend.agent.llm_client import LLMClient
from backend.agent.tool_registry import ToolRegistry
from backend.core.config import get_config
from backend.repositories.case_repository import CaseRepository
from backend.schemas.agent import ChatTurnRequest, ChatTurnResponse
from backend.services.case_state_service import CaseNotFoundError, CaseStateService
from backend.services.evidence_tool_service import EvidenceToolService

router = APIRouter(prefix="/cases/{case_id}/chat", tags=["chat"])


@lru_cache(maxsize=1)
def get_case_state_service() -> CaseStateService:
    config = get_config()
    repo = CaseRepository(config.cases_root)
    return CaseStateService(repo=repo, required_chat_artifacts=list(config.required_chat_artifacts))


@lru_cache(maxsize=1)
def get_evidence_service() -> EvidenceToolService:
    config = get_config()
    repo = CaseRepository(config.cases_root)
    return EvidenceToolService(repo=repo, config=config)


@lru_cache(maxsize=1)
def get_agent_controller() -> AgentController:
    config = get_config()
    evidence_service = get_evidence_service()
    registry = ToolRegistry(evidence_service=evidence_service)
    client = LLMClient(
        base_url=config.llm_base_url,
        model=config.llm_model,
        timeout_sec=config.llm_timeout_sec,
    )
    return AgentController(
        llm_client=client,
        tool_registry=registry,
        evidence_service=evidence_service,
        default_max_steps=config.agent_max_steps,
    )


@router.post("/turn", response_model=ChatTurnResponse)
def chat_turn(
    case_id: str,
    request: ChatTurnRequest,
    state_service: CaseStateService = Depends(get_case_state_service),
    controller: AgentController = Depends(get_agent_controller),
) -> ChatTurnResponse:
    try:
        state = state_service.get_case_state(case_id)
    except CaseNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    if not state.can_enter_chat:
        raise HTTPException(
            status_code=409,
            detail={
                "code": "case_not_ready",
                "message": "case is not ready for chat",
                "status": state.status,
                "missing_artifacts": state.missing_artifacts,
            },
        )

    try:
        return controller.run_turn(
            case_id=case_id,
            question=request.question,
            history=request.history,
            max_steps=request.max_steps,
            debug=request.debug,
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(
            status_code=500,
            detail={"code": "chat_turn_failed", "message": str(exc)},
        ) from exc
