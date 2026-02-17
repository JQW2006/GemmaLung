from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

CaseStatus = Literal["PENDING", "RUNNING", "READY", "FAILED", "UNKNOWN"]


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    timestamp: datetime = Field(default_factory=datetime.utcnow)


class CaseSelectRequest(BaseModel):
    case_id: str = Field(min_length=1, description="Case id, e.g. case0001")


class CaseStateResponse(BaseModel):
    case_id: str
    status: CaseStatus
    can_enter_chat: bool
    missing_artifacts: List[str] = Field(default_factory=list)
    tasks_completed: List[str] = Field(default_factory=list)
    tasks_failed: List[str] = Field(default_factory=list)
    message: str


class CaseListResponse(BaseModel):
    total: int
    cases: List[str]


# --- Prepare ---

class CasePrepareRequest(BaseModel):
    case_id: str = Field(min_length=1, description="Case id, e.g. case0001")


class TaskStatus(BaseModel):
    task: str
    status: Literal["completed", "failed", "missing"]
    detail: str = ""


class CasePrepareResponse(BaseModel):
    case_id: str
    status: CaseStatus
    can_enter_chat: bool
    tasks: List[TaskStatus] = Field(default_factory=list)
    missing_artifacts: List[str] = Field(default_factory=list)
    message: str


# --- Metrics ---

class CaseMetricsResponse(BaseModel):
    case_id: str
    shape: Optional[List[int]] = None
    spacing: Optional[List[float]] = None
    targets: Dict[str, Any] = Field(default_factory=dict)
    from_cache: bool = True


# --- Render ---

class CaseRenderRequest(BaseModel):
    combo_id: str = Field(description="Render combo id, e.g. combo_lung_cyst")
    views: List[Literal["axial", "coronal", "sagittal"]] = Field(
        default_factory=lambda: ["axial", "coronal", "sagittal"]
    )


class CaseRenderResponse(BaseModel):
    case_id: str
    combo_id: str
    image_urls: Dict[str, str] = Field(default_factory=dict)
    rotation_slider_url: Optional[str] = None
    render_meta: Dict[str, Any] = Field(default_factory=dict)


# --- Artifact ---

class ArtifactResponse(BaseModel):
    artifact_path: str
    content_type: str
    size_bytes: int

