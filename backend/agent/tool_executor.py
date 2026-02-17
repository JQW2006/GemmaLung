from __future__ import annotations

import json
from typing import Any, Dict, List, Tuple

from backend.agent.tool_registry import ToolRegistry
from backend.schemas.agent import ToolTrace


class ToolExecutor:
    """Execute evidence tools and convert results into trace + message payload."""

    def __init__(self, tool_registry: ToolRegistry) -> None:
        self._registry = tool_registry

    def run_tool(
        self,
        case_id: str,
        step: int,
        tool_name: str,
        arguments: Dict[str, Any] | None = None,
    ) -> Tuple[ToolTrace, Dict[str, Any]]:
        args = arguments or {}
        tool_result = self._registry.execute(case_id=case_id, tool_name=tool_name, arguments=args)
        payload = {
            "tool": tool_result.tool,
            "success": tool_result.success,
            "text": tool_result.text,
            "data": tool_result.data,
            "error": tool_result.error.model_dump() if tool_result.error else None,
        }
        trace = ToolTrace(
            step=step,
            tool_name=tool_name,
            arguments=args,
            success=tool_result.success,
            text=tool_result.text,
            artifacts=tool_result.artifacts,
            error=tool_result.error.model_dump() if tool_result.error else None,
            data=tool_result.data,
        )
        return trace, payload

    def append_tool_exchange(
        self,
        messages: List[Dict[str, str]],
        model_output: str,
        tool_payload: Dict[str, Any],
    ) -> None:
        messages.append({"role": "assistant", "content": model_output})
        messages.append(
            {
                "role": "user",
                "content": "TOOL_RESULT_JSON:\n" + json.dumps(tool_payload, ensure_ascii=False),
            }
        )

    def append_bootstrap_result(
        self,
        messages: List[Dict[str, str]],
        tool_name: str,
        arguments: Dict[str, Any],
        payload: Dict[str, Any],
    ) -> None:
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(
                    {
                        "action": "tool",
                        "tool": tool_name,
                        "arguments": arguments,
                    },
                    ensure_ascii=False,
                ),
            }
        )
        messages.append(
            {
                "role": "user",
                "content": "TOOL_RESULT_JSON:\n" + json.dumps(payload, ensure_ascii=False),
            }
        )
