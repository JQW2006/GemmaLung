from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

from backend.agent.controller import AgentController
from backend.schemas.agent import ChatMessage
from backend.schemas.tools import ToolError, ToolResult


class DummyLLMClient:
    def __init__(self, responses: List[Dict[str, Any]]) -> None:
        self._responses = list(responses)

    def chat_completion_response(self, **_: Any) -> Dict[str, Any]:
        if not self._responses:
            return {"content": "", "tool_calls": [], "raw": {}}
        return self._responses.pop(0)


@dataclass
class DummyToolRegistry:
    results: Dict[str, ToolResult]
    calls: List[Dict[str, Any]] | None = None

    def execute(self, case_id: str, tool_name: str, arguments: Dict[str, Any] | None = None) -> ToolResult:
        if self.calls is not None:
            self.calls.append({"case_id": case_id, "tool_name": tool_name, "arguments": dict(arguments or {})})
        if tool_name in self.results:
            return self.results[tool_name]
        return ToolResult(
            tool=tool_name,
            success=False,
            text="tool not configured",
            data={},
            artifacts=[],
            error=ToolError(code="tool_not_configured", message="tool not configured", details={}),
        )

    def tool_definitions(self) -> List[Dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "get_slice",
                    "description": "dummy",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ]


class DummyEvidenceService:
    def artifact_data_url(self, case_id: str, artifact_id: str) -> str | None:
        _ = case_id, artifact_id
        return "data:image/png;base64,AAAA"


def _ok(tool: str, data: Dict[str, Any], artifacts: List[str] | None = None) -> ToolResult:
    return ToolResult(
        tool=tool,
        success=True,
        text="ok",
        data=data,
        artifacts=list(artifacts or []),
        error=None,
    )


def _build_controller(responses: List[Dict[str, Any]], results: Dict[str, ToolResult]) -> AgentController:
    calls: List[Dict[str, Any]] = []
    return AgentController(
        llm_client=DummyLLMClient(responses=responses),  # type: ignore[arg-type]
        tool_registry=DummyToolRegistry(results=results, calls=calls),  # type: ignore[arg-type]
        evidence_service=DummyEvidenceService(),  # type: ignore[arg-type]
        default_max_steps=4,
    )


def test_free_chat_raw_slice_roundtrip() -> None:
    controller = _build_controller(
        responses=[
            {
                "content": "",
                "tool_calls": [
                    {"id": "call_1", "name": "get_slice", "arguments": '{"plane":"axial","index":100,"view_mode":"raw"}'}
                ],
                "raw": {"id": "r1"},
            },
            {"content": "Here is axial slice 100.", "tool_calls": [], "raw": {"id": "r2"}},
        ],
        results={
            "get_slice": _ok(
                "get_slice",
                {
                    "plane": "axial",
                    "index": 100,
                    "view_mode": "raw",
                    "artifact_id": "slices/cache/raw_axial_100.png",
                },
                artifacts=["slices/cache/raw_axial_100.png"],
            )
        },
    )

    resp = controller.run_turn(case_id="case0001", question="Show axial slice 100.")
    assert resp.response_mode == "free_chat"
    assert resp.answer == "Here is axial slice 100."
    assert resp.grounding_status == "grounded"
    assert len(resp.images) == 1
    assert resp.images[0].variant == "raw"


def test_free_chat_overlay_returns_raw_and_overlay() -> None:
    controller = _build_controller(
        responses=[
            {
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "name": "get_slice",
                        "arguments": '{"plane":"axial","index":100,"view_mode":"overlay","overlay_targets":["cyst"]}',
                    }
                ],
                "raw": {"id": "r1"},
            },
            {"content": "Overlay suggests focal cystic burden on this slice.", "tool_calls": [], "raw": {"id": "r2"}},
        ],
        results={
            "get_slice": _ok(
                "get_slice",
                {
                    "plane": "axial",
                    "index": 100,
                    "view_mode": "overlay",
                    "artifact_id": "slices/cache/overlay_axial_100.png",
                    "raw_artifact_id": "slices/cache/overlay_raw_axial_100.png",
                    "overlay_targets": ["cyst"],
                },
                artifacts=["slices/cache/overlay_raw_axial_100.png", "slices/cache/overlay_axial_100.png"],
            )
        },
    )

    resp = controller.run_turn(case_id="case0001", question="Analyze cyst on axial slice 100.")
    variants = [img.variant for img in resp.images]
    assert variants.count("raw") == 1
    assert variants.count("overlay") == 1
    assert "focal cystic burden" in resp.answer.lower()


def test_reasoning_trace_is_removed_from_final_answer() -> None:
    controller = _build_controller(
        responses=[
            {
                "content": (
                    "1. Identify the core question.\n"
                    "2. Process the tool output.\n"
                    "<unused95>Final answer: There are 2 lung nodules."
                ),
                "tool_calls": [],
                "raw": {"id": "r1"},
            }
        ],
        results={},
    )
    resp = controller.run_turn(case_id="case0001", question="How many nodules?")
    assert "Identify the core question" not in resp.answer
    assert "<unused95>" not in resp.answer
    assert resp.answer == "There are 2 lung nodules."


def test_tool_result_json_is_not_treated_as_final_answer() -> None:
    controller = _build_controller(
        responses=[
            {
                "content": '[{"tool":"get_lesion_index","success":true,"text":"ok","data":{"mode":"max_burden"}}]',
                "tool_calls": [],
                "raw": {"id": "r1"},
            }
        ],
        results={},
    )
    resp = controller.run_turn(case_id="case0001", question="Show axial slice 100 and analyze cyst.")
    assert "get_lesion_index" not in resp.answer
    assert "fallback_answer_used" in resp.safety_flags


def test_analysis_question_upgrades_get_slice_to_overlay() -> None:
    calls: List[Dict[str, Any]] = []
    registry = DummyToolRegistry(
        results={
            "get_slice": _ok(
                "get_slice",
                {
                    "plane": "axial",
                    "index": 100,
                    "view_mode": "overlay",
                    "artifact_id": "slices/cache/overlay_axial_100.png",
                    "raw_artifact_id": "slices/cache/overlay_raw_axial_100.png",
                    "overlay_targets": ["cyst"],
                },
                artifacts=["slices/cache/overlay_raw_axial_100.png", "slices/cache/overlay_axial_100.png"],
            )
        },
        calls=calls,
    )
    controller = AgentController(
        llm_client=DummyLLMClient(
            responses=[
                {
                    "content": "",
                    "tool_calls": [
                        {"id": "call_1", "name": "get_slice", "arguments": '{"plane":"axial","index":100}'}
                    ],
                    "raw": {"id": "r1"},
                },
                {"content": "Reviewed with overlay evidence.", "tool_calls": [], "raw": {"id": "r2"}},
            ]
        ),  # type: ignore[arg-type]
        tool_registry=registry,  # type: ignore[arg-type]
        evidence_service=DummyEvidenceService(),  # type: ignore[arg-type]
        default_max_steps=4,
    )
    resp = controller.run_turn(case_id="case0001", question="Analyze cyst findings on axial slice 100")
    assert resp.images and any(i.variant == "overlay" for i in resp.images)
    tool_call = next(c for c in calls if c["tool_name"] == "get_slice")
    assert tool_call["arguments"].get("view_mode") == "overlay"
    assert tool_call["arguments"].get("overlay_targets") == ["cyst"]


def test_count_nodules_uses_deterministic_trace_answer() -> None:
    controller = _build_controller(
        responses=[
            {
                "content": '[{"tool":"get_lesion_instances","success":true,"data":{"total_lesion_count":4}}]',
                "tool_calls": [
                    {
                        "id": "c1",
                        "name": "get_lesion_instances",
                        "arguments": '{"target":"lung_nodules","top_k":20}',
                    }
                ],
                "raw": {"id": "r1"},
            },
            {
                "content": "TOOL_RESULT_JSON: [{\"tool\":\"get_lesion_instances\",\"success\":true}]",
                "tool_calls": [],
                "raw": {"id": "r2"},
            },
        ],
        results={
            "get_lesion_instances": _ok(
                "get_lesion_instances",
                {"target": "lung_nodules", "total_lesion_count": 4, "lesions": []},
            )
        },
    )
    resp = controller.run_turn(case_id="case0001", question="这个患者有几个肺部结节")
    assert "4" in resp.answer
    assert "deterministic_trace_answer_used" in resp.safety_flags


def test_max_steps_without_final_answer_falls_back() -> None:
    controller = _build_controller(
        responses=[
            {"content": "", "tool_calls": [{"id": "c1", "name": "get_slice", "arguments": "{}"}], "raw": {"id": 1}},
            {"content": "", "tool_calls": [{"id": "c2", "name": "get_slice", "arguments": "{}"}], "raw": {"id": 2}},
        ],
        results={},
    )
    resp = controller.run_turn(case_id="case0001", question="test", max_steps=2)
    assert "not have enough usable evidence" in resp.answer.lower()
    assert "fallback_answer_used" in resp.safety_flags


def test_history_messages_are_accepted() -> None:
    controller = _build_controller(
        responses=[{"content": "Done.", "tool_calls": [], "raw": {"id": "r1"}}],
        results={},
    )
    resp = controller.run_turn(
        case_id="case0001",
        question="Continue.",
        history=[
            ChatMessage(role="user", content="Show axial slice 100"),
            ChatMessage(role="assistant", content="Shown."),
        ],
    )
    assert resp.answer == "Done."
