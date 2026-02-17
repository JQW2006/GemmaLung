from __future__ import annotations

from typing import Any, Dict

from backend.schemas.tools import ToolError, ToolResult
from backend.services.evidence_tool_service import EvidenceToolService


class ToolRegistry:
    def __init__(self, evidence_service: EvidenceToolService) -> None:
        self._evidence = evidence_service

    def execute(self, case_id: str, tool_name: str, arguments: Dict[str, Any] | None = None) -> ToolResult:
        args = arguments or {}
        if tool_name == "load_case_context":
            return self._evidence.load_case_context(case_id=case_id, session_id=args.get("session_id"))
        if tool_name == "list_available_masks":
            return self._evidence.list_available_masks(case_id=case_id)
        if tool_name == "get_quant_table":
            return self._evidence.get_quant_table(
                case_id=case_id,
                targets=args.get("targets"),
                use_cached=bool(args.get("use_cached", True)),
                force_recompute=bool(args.get("force_recompute", False)),
            )
        if tool_name == "render_3d_combo":
            return self._evidence.render_3d_combo(
                case_id=case_id,
                combo_id=str(args.get("combo_id", "")),
                views=list(args.get("views", ["axial", "coronal", "sagittal"])),
                need_rotation_series=bool(args.get("need_rotation_series", True)),
                force_rerender=bool(args.get("force_rerender", False)),
            )
        if tool_name == "extract_slice":
            return self._evidence.extract_slice(
                case_id=case_id,
                plane=str(args.get("plane", "axial")),
                index=int(args.get("index", 0)),
                window_center=float(args.get("window_center", -600.0)),
                window_width=float(args.get("window_width", 1500.0)),
            )
        if tool_name == "extract_slice_overlay":
            return self._evidence.extract_slice_overlay(
                case_id=case_id,
                plane=str(args.get("plane", "axial")),
                index=int(args.get("index", 0)),
                overlay_targets=list(args.get("overlay_targets", [])),
                alpha=float(args.get("alpha", 0.4)),
                window_center=float(args.get("window_center", -600.0)),
                window_width=float(args.get("window_width", 1500.0)),
            )
        if tool_name == "find_max_burden_slice":
            return self._evidence.find_max_burden_slice(
                case_id=case_id,
                target=str(args.get("target", "")),
                plane=args.get("plane"),
            )
        if tool_name == "measure_lesion":
            return self._evidence.measure_lesion(
                case_id=case_id,
                target=str(args.get("target", "")),
                top_k=int(args.get("top_k", 5)),
                sort_by=str(args.get("sort_by", "volume_mm3")),
            )
        if tool_name == "compare_left_right":
            return self._evidence.compare_left_right(
                case_id=case_id,
                target=str(args.get("target", "")),
                metric=str(args.get("metric", "volume")),
            )
        if tool_name == "get_target_burden_triplet":
            return self._evidence.get_target_burden_triplet(
                case_id=case_id,
                target=str(args.get("target", "")),
                include_raw=bool(args.get("include_raw", False)),
                include_overlay=bool(args.get("include_overlay", True)),
                alpha=float(args.get("alpha", 0.4)),
                window_center=float(args.get("window_center", -600.0)),
                window_width=float(args.get("window_width", 1500.0)),
            )
        if tool_name == "build_structured_report":
            return self._evidence.build_structured_report(
                case_id=case_id,
                question_context=args.get("question_context"),
                include_sections=args.get("include_sections"),
            )
        return ToolResult(
            tool=tool_name,
            success=False,
            text=f"unknown tool: {tool_name}",
            data={},
            artifacts=[],
            error=ToolError(code="tool_not_found", message=f"unknown tool: {tool_name}", details={}),
        )
