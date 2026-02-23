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


class GetQuantMetricsRequest(BaseModel):
    targets: Optional[List[str]] = None
    use_cached: bool = True


class GetLesionIndexRequest(BaseModel):
    target: str
    mode: Literal["max_burden", "topk_lesions", "centroid"]
    plane: Literal["axial", "coronal", "sagittal", "auto"] = "auto"
    top_k: int = 3


class GetSliceRequest(BaseModel):
    plane: Plane
    index: int
    view_mode: Literal["raw", "overlay"] = "raw"
    overlay_targets: List[str] = Field(default_factory=list)
    alpha: float = 0.4
    window_center: float = -600.0
    window_width: float = 1500.0


class GetLateralityRequest(BaseModel):
    target: str
    metric: Literal["burden", "volume", "count"] = "burden"


class GetLesionInstancesRequest(BaseModel):
    target: str
    sort_by: Literal["volume_mm3", "voxel_count"] = "volume_mm3"
    top_k: int = 10
