from __future__ import annotations

from typing import Any, Dict

from backend.schemas.tools import ToolError, ToolResult
from backend.services.evidence_tool_service import EvidenceToolService


class ToolRegistry:
    def __init__(self, evidence_service: EvidenceToolService) -> None:
        self._evidence = evidence_service

    @staticmethod
    def _pick_target(value: Any, default: str) -> str:
        if isinstance(value, str):
            token = value.strip()
            return token or default
        if isinstance(value, list):
            for item in value:
                if isinstance(item, str) and item.strip():
                    return item.strip()
        return default

    def execute(self, case_id: str, tool_name: str, arguments: Dict[str, Any] | None = None) -> ToolResult:
        args = arguments or {}
        if tool_name == "get_case_overview":
            return self._evidence.get_case_overview(case_id=case_id)
        if tool_name == "get_slice":
            overlay_targets = args.get("overlay_targets")
            # Normalize common parameter name variants from model
            raw_index = args.get("index") or args.get("slice_index") or args.get("slice") or 0
            return self._evidence.get_slice(
                case_id=case_id,
                plane=str(args.get("plane", "axial")),
                index=int(raw_index),
                view_mode=str(args.get("view_mode", "raw")),
                overlay_targets=list(overlay_targets) if isinstance(overlay_targets, list) else [],
                alpha=float(args.get("alpha", 0.4)),
                window_center=float(args.get("window_center", -600.0)),
                window_width=float(args.get("window_width", 1500.0)),
            )
        if tool_name == "get_max_burden_slices":
            # Normalize: model may pass overlay_targets as the target
            target = args.get("target")
            if not target:
                ot = args.get("overlay_targets")
                if isinstance(ot, list) and ot:
                    target = ot[0]
                elif isinstance(ot, str):
                    target = ot
            return self._evidence.get_max_burden_slices(
                case_id=case_id,
                target=self._pick_target(target, default="cyst"),
                plane=str(args.get("plane", "auto")),
            )
        if tool_name == "get_lesion_instances":
            return self._evidence.get_lesion_instances(
                case_id=case_id,
                target=self._pick_target(args.get("target"), default="lung_nodules"),
                sort_by=str(args.get("sort_by", "volume_mm3")),
                top_k=int(args.get("top_k", 10)),
            )
        if tool_name == "get_laterality":
            return self._evidence.get_laterality(
                case_id=case_id,
                target=self._pick_target(args.get("target"), default="cyst"),
                metric=str(args.get("metric", "burden")),
            )
        return ToolResult(
            tool=tool_name,
            success=False,
            text=f"unknown tool: {tool_name}",
            data={},
            artifacts=[],
            error=ToolError(code="tool_not_found", message=f"unknown tool: {tool_name}", details={}),
        )

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_case_overview",
                    "description": (
                        "Get complete patient overview: case metadata, available segmentation targets, "
                        "and quantitative metrics for all lesion types (voxel count, volume in mm3, "
                        "connected components, max burden slice indices, fraction in lung). "
                        "Use this as the first tool call when you need to understand the patient's overall condition."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_slice",
                    "description": (
                        "Extract a single CT slice image. "
                        "Use view_mode='raw' for plain CT grayscale. "
                        "Use view_mode='overlay' with overlay_targets to get both the raw slice AND "
                        "a color-overlay slice showing segmented lesions. "
                        "Overlay colors: cyst=RED, lung_nodules=YELLOW, airway=CYAN, "
                        "lung_vessels=PURPLE, pleural_effusion=TEAL, lung=GREEN."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "plane": {
                                "type": "string",
                                "enum": ["axial", "coronal", "sagittal"],
                                "description": "Anatomical plane of the slice.",
                            },
                            "index": {
                                "type": "integer",
                                "minimum": 0,
                                "description": "Slice index along the chosen plane.",
                            },
                            "view_mode": {
                                "type": "string",
                                "enum": ["raw", "overlay"],
                                "default": "raw",
                                "description": "raw=grayscale CT only; overlay=CT with colored mask overlay.",
                            },
                            "overlay_targets": {
                                "type": "array",
                                "items": {"type": "string"},
                                "description": "Targets to overlay, e.g. ['cyst','lung_nodules']. Required when view_mode=overlay.",
                            },
                            "alpha": {"type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.4},
                            "window_center": {"type": "number", "default": -600.0},
                            "window_width": {"type": "number", "default": 1500.0},
                        },
                        "required": ["plane", "index"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_max_burden_slices",
                    "description": (
                        "Find the slice index with the highest lesion burden (most voxels) for a given target. "
                        "Returns slice indices and burden values for each anatomical plane. "
                        "Use this to locate the most affected slices before retrieving them with get_slice. "
                        "Set plane='auto' to get results for all three planes at once."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {
                                "type": "string",
                                "description": "Lesion target, e.g. 'cyst', 'lung_nodules', 'pleural_effusion'.",
                            },
                            "plane": {
                                "type": "string",
                                "enum": ["axial", "coronal", "sagittal", "auto"],
                                "default": "auto",
                                "description": "auto=return max burden for all 3 planes.",
                            },
                        },
                        "required": ["target"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_lesion_instances",
                    "description": (
                        "Get individual lesion-level measurements via connected-component analysis. "
                        "Returns each lesion's volume (mm3), voxel count, centroid coordinates, and bounding box. "
                        "Useful for understanding the size distribution and spatial locations of lesions."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {
                                "type": "string",
                                "description": "Lesion target, e.g. 'cyst', 'lung_nodules', 'pleural_effusion'.",
                            },
                            "sort_by": {
                                "type": "string",
                                "enum": ["volume_mm3", "voxel_count"],
                                "default": "volume_mm3",
                            },
                            "top_k": {
                                "type": "integer",
                                "minimum": 1,
                                "maximum": 50,
                                "default": 10,
                                "description": "Number of largest lesions to return.",
                            },
                        },
                        "required": ["target"],
                        "additionalProperties": False,
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_laterality",
                    "description": (
                        "Compare left vs right lung lesion distribution for a given target. "
                        "Returns left/right values, ratio, and dominant side. "
                        "Metric options: burden (fraction of lung occupied), volume (mm3), count (number of lesions)."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {
                                "type": "string",
                                "description": "Lesion target, e.g. 'cyst', 'lung_nodules', 'pleural_effusion'.",
                            },
                            "metric": {
                                "type": "string",
                                "enum": ["burden", "volume", "count"],
                                "default": "burden",
                            },
                        },
                        "required": ["target"],
                        "additionalProperties": False,
                    },
                },
            },
        ]
