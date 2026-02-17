from __future__ import annotations

from datetime import datetime
from typing import Dict, List

from pydantic import BaseModel, Field


class WebGLMeshItem(BaseModel):
    target: str
    color_hex: str
    opacity: float
    n_points: int
    n_faces: int
    points: List[float] = Field(default_factory=list, description="Flattened xyz array")
    polys: List[int] = Field(default_factory=list, description="VTK cell array [3, i0, i1, i2, ...]")
    normals: List[float] = Field(default_factory=list, description="Flattened normal array")


class WebGLMeshResponse(BaseModel):
    case_id: str
    targets_requested: List[str] = Field(default_factory=list)
    targets_served: List[str] = Field(default_factory=list)
    max_faces: int
    smooth_iters: int
    total_faces: int
    from_cache: bool
    axis_codes: List[str] = Field(default_factory=list, description="NIfTI voxel axes direction codes, e.g. ['R','A','S']")
    axis_origin: List[float] = Field(default_factory=list, description="World coord of voxel origin (0,0,0)")
    axis_vectors: List[List[float]] = Field(default_factory=list, description="Three unit vectors for i/j/k axes in world space")
    affine: List[float] = Field(default_factory=list, description="Flattened 4x4 affine matrix (row-major)")
    inverse_affine: List[float] = Field(default_factory=list, description="Flattened inverse affine matrix (row-major)")
    volume_shape: List[int] = Field(default_factory=list, description="Volume shape [nx, ny, nz] for index clamp")
    generated_at: datetime = Field(default_factory=datetime.utcnow)
    meshes: List[WebGLMeshItem] = Field(default_factory=list)


class WebGLPickMarker(BaseModel):
    x: int
    y: int


class WebGLPickSliceItem(BaseModel):
    plane: str
    slice_index: int
    width: int
    height: int
    marker: WebGLPickMarker
    image_base64: str = Field(default="", description="PNG image encoded with base64")


class WebGLPickSlicesResponse(BaseModel):
    case_id: str
    i: int
    j: int
    k: int
    window_center: float
    window_width: float
    views: Dict[str, WebGLPickSliceItem] = Field(default_factory=dict)
