from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


Plane = Literal["axial", "coronal", "sagittal"]


class ToolError(BaseModel):
    code: str
    message: str
    details: Dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    tool: str
    success: bool
    text: str
    data: Dict[str, Any] = Field(default_factory=dict)
    artifacts: List[str] = Field(default_factory=list)
    error: Optional[ToolError] = None


class GetQuantTableRequest(BaseModel):
    targets: Optional[List[str]] = None
    use_cached: bool = True
    force_recompute: bool = False


class Render3DComboRequest(BaseModel):
    combo_id: str
    views: List[Plane] = Field(default_factory=lambda: ["axial", "coronal", "sagittal"])
    need_rotation_series: bool = True
    force_rerender: bool = False


class ExtractSliceRequest(BaseModel):
    plane: Plane
    index: int
    window_center: float = -600.0
    window_width: float = 1500.0


class ExtractSliceOverlayRequest(BaseModel):
    plane: Plane
    index: int
    overlay_targets: List[str]
    alpha: float = 0.4
    window_center: float = -600.0
    window_width: float = 1500.0


class FindMaxBurdenSliceRequest(BaseModel):
    target: str
    plane: Optional[Plane] = None


class MeasureLesionRequest(BaseModel):
    target: str
    top_k: int = Field(default=5, ge=1, le=100)
    sort_by: str = "volume_mm3"


class CompareLeftRightRequest(BaseModel):
    target: str
    metric: Literal["volume", "count", "burden"] = "volume"


class GetTargetBurdenTripletRequest(BaseModel):
    target: str
    include_raw: bool = False
    include_overlay: bool = True
    alpha: float = 0.4
    window_center: float = -600.0
    window_width: float = 1500.0


class BuildStructuredReportRequest(BaseModel):
    question_context: Optional[str] = None
    include_sections: Optional[List[str]] = None
